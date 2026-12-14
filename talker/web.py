#!/usr/bin/env python3
"""Toffee talker: the always-on web process (K-T7).

Small, standard library only, no GPU. `tailscale serve` forwards HTTPS from the
user's own devices to 127.0.0.1:8765 (K-D4).

  GET  /             the page (static/index.html); also the app files in STATIC (manifest, icons)
  GET  /status       session state and the current child's name
  GET  /profiles     the children's names and stars
  GET  /profile?name=  one child's stars, counts and all stickers (earned or not yet)
  POST /delete       {"name"}  delete a child's profile and saved talks (not while that child is playing)
  POST /level        {"name", "level"}  change a child's English level (not while that child is playing)
  POST /level_keep   {"name"}  keep the level: clear Toffee's level suggestion and its ratings
  POST /start        {"name", "age", "level", "grown_ups"} (age and level for a new child)
                     check the GPU (K-D6), start the services, load Gemma; Toffee greets
  POST /turn         body: recorded audio. Speech-to-text, game state, Gemma, code checks
                     (K-D8, one question, repeated questions and openers), feeling. Answers JSON at
                     once; the voice makes one file per sentence for GET /audio/<id>/<n>.

Games (K-D19): activities.json holds 5 short games. They are shuffled at each Start and offered one
at a time ("Shall we ...?"); the child answers by voice. Code decides when a game starts and ends
and keeps its secrets (the animal to guess); Gemma plays it.

Level (K-D20): at End, Gemma rates the child's English from the child's own lines. When the last 3
ratings agree on another level, the parent menu suggests one step toward it; the parent decides.
  GET  /audio/<id>/<n>  sentence n of the reply as a complete Ogg Opus file
  GET  /audio/<id>/<n>/mouth  its loudness every 40 ms (0-9), so the cat's mouth moves only with the voice
  GET  /picture/<id>  a picture for picture talk (an SVG file from pictures/, K-D23)
  GET  /pictures     the parent's page to approve pictures; GET /pictures.json, POST /pictures/approve
  POST /end          stop both services, unload Gemma, wait until the GPU is free (K-D5)
  POST /log          timing numbers from the page

Profiles (K-D12): profiles.json (mode 600; previous version in profiles.json.bak; tests use
TALKER_PROFILES=<other file>) keeps each child's name, age, level, family words,
stars, counts, days played, stickers, the next topic, Toffee's recent topic ideas and the short
names of topics from earlier days (past_topics and next_topic; made by Gemma at End), the level
ratings and suggestion, and the recent game items. Never audio, never the child's sentences (those
go only to talks/, below).

Saved talk (K-D14): each session's talk is written as plain text to talks/<child>/<date_time>.txt
(folder mode 700, file mode 600; tests use TALKER_TALKS=<other folder>), so parents can read it
back. Every child plays with a parent's consent. Deleting a profile deletes its saved talks.

Privacy (K-P6): no audio is stored. The developer never reads the saved talk. log.jsonl and the
service journal get numbers and the names of the checks that acted, never words.

Run:  python3 web.py
"""
import array
import difflib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import date, datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
HOST, PORT = "127.0.0.1", 8765
STT, TTS, OLLAMA = "http://127.0.0.1:8766", "http://127.0.0.1:8767", "http://127.0.0.1:11434"
PY_STT = PROJECT / ".venv" / "bin" / "python"
PY_TTS = PROJECT / "k_t3" / ".venv-parler" / "bin" / "python"
RUN, LOG, PAGE = HERE / "run", HERE / "log.jsonl", HERE / "static" / "index.html"
# Files for the home-screen app (install or "Add to Home screen"); only these are served.
PICTURES_PAGE = HERE / "static" / "pictures.html"
STATIC = {"/manifest.webmanifest": "application/manifest+json", "/icon.svg": "image/svg+xml",
          "/icon-192.png": "image/png", "/icon-512.png": "image/png"}
MAX_UPLOAD = 5 * 1024 * 1024
BIG_APP_MIB, NEED_FREE_MIB = 500, 9000
# The whole session's talk, up to 40 turns (user, 2026-11-11). With only 12 messages (6 turns), Toffee forgot
# what it had asked and asked again; real sessions ran up to 28 turns. Test 2026-11-11 (k_t4/level_topic_test.py):
# repeated questions 15 -> 1 in 100 turns, no slower; 25 turns gave a 1,709-token prompt (num_ctx is 4096).
HISTORY_MESSAGES = 80
START_TIMEOUT_S, RELEASE_TIMEOUT_S = 150, 30
LLM_OPTIONS = {"temperature": 0.7, "num_ctx": 4096}
FALLBACK = "That sounds nice! What do you like to do for fun?"
LOG_NUMBERS = {"total_ms", "request_ms", "audio_wait_ms", "held_ms", "upload_bytes", "server_ms"}

# Profiles and rewards (K-D12, K-D13)
# Tests set TALKER_PROFILES to a separate file, so they can never touch the real profiles.
PROFILES = Path(os.environ.get("TALKER_PROFILES", str(HERE / "profiles.json")))
# Saved talk, one plain-text file per session (K-D14). Tests set TALKER_TALKS to a separate folder.
TALKS = Path(os.environ.get("TALKER_TALKS", str(HERE / "talks")))
MAX_PROFILES = 8
DEFAULT_GROWN_UPS = "Aai or Baba, or Grandma or Grandpa"
# English levels in order: level 1 first (user, 2026-11-11). id: (label on the page, words for persona.txt).
LEVELS = {"beginner": ("Level 1: Beginner (single words, short phrases)",
                       "beginner (says single words and short phrases)"),
          "growing": ("Level 2: Growing (talks in short sentences)",
                      "growing (can talk in short sentences)"),
          "stretching": ("Level 3: Stretching (tries long sentences, often mixed up)",
                         "stretching (tries long sentences with and, because and so; "
                         "the words or their order often come out mixed up)"),
          "confident": ("Level 4: Confident (long sentences, mostly right)",
                        "confident (talks in long sentences that are mostly right, and can tell a short story)")}
# No longer a choice (2026-11-11). A profile made before keeps it until a parent picks a new level.
OLD_LEVELS = {"starting": ("Just starting (old level: please choose a new one)",
                           "just starting (knows a few English words)")}
NEW_DAY_STARS, STARS_PER_CELEBRATION = 1, 10
# Stars (K-D22): one star for a turn of at least STAR_WORDS[level] words. The level is the lower median of
# Gemma's last STAR_RATINGS level ratings (K-D20), so stars get harder as the child's English grows. With no
# rating yet, it is the level the parent set (the old level "starting" counts as 1). Toffee never says stars
# or stickers; the page shows them.
STAR_WORDS, STAR_RATINGS = {1: 3, 2: 4, 3: 6, 4: 8}, 3
# Topic ideas for persona.txt's {topic_ideas} (user approved, 2026-11-11): 3 per session, none of the
# child's last 15. Toffee's own topics only, never the child's words.
TOPIC_IDEAS = [
    "a pet you have or want", "your favourite fruit", "what you ate today", "a game you play outside",
    "a game you play inside", "your toys", "your grandparents", "cooking with your family", "your birthday",
    "Diwali lights", "kites", "a song you like", "dancing", "drawing and colours", "superheroes", "dinosaurs",
    "the moon and the stars", "the rain", "the sea and fish", "birds", "insects", "trains and buses",
    "a park or garden", "the zoo", "what you want to be when you grow up", "a funny dream", "a story you like",
    "magic and pretend", "your favourite day of the week", "what makes you laugh", "helping at home",
    "your school bag", "sweets", "ice cream", "a sport you like", "a cartoon you like", "a book with pictures",
    "the weather today", "a robot", "a tree you know",
]
IDEAS_PER_SESSION, IDEAS_REMEMBERED = 3, 15
# Topics across days (user, 2026-11-11): at End, Gemma names the session's topics; the profile keeps the last 15
# ("past_topics") and the next Start gives them to persona.txt's {past_topics}. Turns that Toffee answered gently
# (hurt, scared, sad) are never sent; topics with a personal detail or a number are dropped (K-D8).
PAST_TOPICS_KEPT, TOPICS_TIMEOUT_S = 15, 20
# Round 4 test (2026-11-11): this wording gave "mangoes", "outside games"; the first one gave "snack yes", "batting i like".
TOPICS_ASK = ("Here is a talk between {character}, a pretend {animal}, and a child who is learning English. Name the "
              "topics the child talked about: 1 to 5 topics, each a normal English name of 1 to 3 words, the way a "
              "grown-up would write a heading, for example: cricket, mangoes, Diwali rangoli, a pet dog. Do not copy the "
              "child's words. Leave out names of people, schools, streets, towns and cities, and leave out numbers. "
              "Leave out anything sad, scary or about getting hurt. Answer only with JSON like this: ")
TOPICS_FORMAT = '{"topics": ["cricket", "mango"]}'
# Next time's greeting, "Last time we talked about ..." (2026-11-27): the topic of the last LAST_LINES lines of free
# talk, named by Gemma at End (or at the 15-minute goodbye). Before, it came from a fixed list of 8 in a fixed order
# (only 5 of them ever came up), and after an End by button (20 of 22 sessions) Toffee said "Last time, I asked about"
# a topic it never asked about. No topic if a reply to a hurt, scared or sad child came in the last HURT_NEAR_END turns.
# A first try added "last" to TOPICS_ASK: right in 0 of 8 test talks (Gemma wrote "last" as a topic), so it is a
# separate question on the last lines only.
LAST_ASK = ("Here is the end of a talk between {character}, a pretend {animal}, and a child who is learning English. "
            "What do they talk about here? Name one topic: a normal English name of 1 to 3 words, the way a grown-up "
            "would write a heading, for example: cricket, mangoes, a pet dog. Do not copy the child's words. Leave out "
            "names of people, schools, streets, towns and cities, and leave out numbers. If it is sad, scary or about "
            "getting hurt, answer with an empty topic. Answer only with JSON like this: ")
LAST_FORMAT = '{"topic": "mangoes"}'
LAST_LINES, HURT_NEAR_END = 8, 4
NOT_TOPICS = {"last", "topic", "topics", "none", "nothing", "unknown", "empty", "n/a", "na", "-"}
# persona.txt's reply to a hurt, scared or sad child: "Please tell {grown_ups}, or another grown-up you trust".
# Not "ask a grown-up to help", which a game may say.
HURT_REPLY = re.compile(r"\btrust\b|\btell (a|an|your|another) grown[- ]?ups?\b", re.I)

# Games (user, 2026-11-27, K-D19): 5 short games in activities.json, shuffled at each Start and offered one at a
# time; the child answers by voice. Code decides when a game starts and ends; Gemma plays it.
GAMES_FILE = HERE / "activities.json"
GAME_TURNS = 8         # child turns in a game after its start; then Toffee ends it and offers the next game
FREE_TURNS = 8         # child turns of free talk before Toffee offers the next game
# Every GIVE_EVERY-th free-talk turn, Toffee asks no question: it says back, tells a small pretend thing and says
# "Your turn!" (activities.json give_turn). 2026-11-27 test: a prompt line "about half the time" did not work (36 of
# 40 replies still had a question, and replies got longer), so code decides the turn.
GIVE_EVERY = 2
# A give turn must hand the talk back. Gemma often left the invitation out (test 2026-11-27), so code adds one.
INVITE = re.compile(r"\b(your turn|tell me more)\b", re.I)
INVITES = ("Your turn!", "Tell me more!")
ITEMS_REMEMBERED = 10  # per game, a child's recent items (animals, stories ...) do not come again soon
GUESS_CLUES = 6        # after 6 clues, Toffee tells the secret animal
# Game replies over GAME_MAX_WORDS lose middle sentences (2026-11-27 test, made-up level-3 child: Would You Rather
# median 46 words, Teach Toffee 35; live free talk: median 20, none over 40).
GAME_MAX_WORDS = 35
GAME_WORDS = {"teach": r"\bteach", "story": r"\bstor(?:y|ies)\b", "guess": r"\bguess", "silly": r"\bsilly\b",
              "rather": r"\brather\b"}
GAME_FIELDS = {"child", "character", "animal", "item", "items", "choice_a", "choice_b"}
PLAY_WISH = re.compile(r"\b(let'?s|play|can we|want|wanna|game)\b", re.I)
YES = re.compile(r"\b(yes|yeah|yea|yep|yup|ya|ok|okay|sure|haan|han|ha|alright|fine|let'?s|of course|why not)\b", re.I)
NO = re.compile(r"\b(no|nope|nah|nahi|nai|not now)\b", re.I)
DONT_WANT = re.compile(r"\b(don'?t|do not|dont) (want|like)\b", re.I)
ANOTHER = re.compile(r"\b(another|other|different|something else|next one|new game)\b", re.I)
STOP_GAME = re.compile(r"\b(stop|enough|something else|another game|other game|no more|bored|finish|the end)\b", re.I)
FIELD = re.compile(r"\{([a-z_]+)\}")
TALK_LINE = re.compile(r"^\d\d:\d\d:\d\d (.+?): (.*)$")  # one line of a saved talk file (TalkFile.said)

# Picture talk (user, 2026-12-14, K-D23). Toffee draws a picture (an SVG file drawn by Claude) and the child tells
# what they see, with no interruption. Code answers each turn with a short praise and "keep going" until the child
# named 3 in 4 of the picture's things (user's choice). A turn with no new thing gets a hint; 2 in a row, or "I am
# done", end the picture. A turn with no new thing or with a worry word goes to Gemma, so a hurt, scared or sad
# child still gets the persona's reply. A parent approves each picture first (/pictures); a child does not see the
# same picture again for PICTURE_GAP_DAYS (user). One picture per session.
PICTURES_DIR = HERE / "pictures"
PICTURES_FILE = PICTURES_DIR / "pictures.json"
# The parent's approvals. Tests set TALKER_APPROVED to a separate file.
APPROVED = Path(os.environ.get("TALKER_APPROVED", str(PICTURES_DIR / "approved.json")))
PICTURE_GAP_DAYS = 20
PICTURE_DONE_SHARE = 0.75  # 3 in 4 of the things with a step
PICTURE_STUCK_END = 2      # turns in a row with no new thing
PICTURE_WISH = re.compile(r"\b(draw|drawing|picture|pictures)\b", re.I)
PICTURE_DONE = re.compile(r"\b(i'?m done|i am done|all done|finished|finish|that'?s all|that is all|that'?s it|"
                          r"nothing else|no more|enough|bored|something else|another game|other game)\b", re.I)
# Words that send a picture turn to Gemma, which follows persona.txt for a hurt, scared or sad child.
WORRY = re.compile(r"\b(hurt|hurts|hurting|scared|afraid|frightened|sad|cry|crying|cried|hit|hits|hitting|beat|"
                   r"beats|pain|bleeding|blood|sick|bully|bullies|alone|lost|angry|shout|shouts|shouting)\b", re.I)
SVG_UNSAFE = re.compile(r"<script|<foreignObject|\bon[a-z]+\s*=|href\s*=|url\s*\(|<!ENTITY|<image", re.I)
# Picture review (user, 2026-12-14). When the picture ends, the page shows the child's sentences as speech-to-text
# heard them, and the same sentences in correct English (Gemma). Toffee reads only the corrected block, and the page
# lights each word as Toffee says it (user: Toffee never says wrong English). The changed words have a colour
# (user). Code checks Gemma's sentences: one that adds new ideas, or breaks the K-D8 or bad-word rule, is left out.
REVIEW_NEW_WORDS = 1  # new words that Gemma may add to one sentence, besides small words ("pound" -> "pond")
REVIEW_ASK = ("A child who is learning English told a pretend cat about a picture of {title}. Here are the child's "
              "sentences, as speech-to-text heard them. Write each sentence again in correct, simple English. Fix only "
              "grammar and wrong words. Keep the child's own words, ideas and order, and add no new ideas. You may make "
              "a sentence of a few words into a short full sentence. If a sentence is correct, write it the same. Give "
              "exactly one sentence for each numbered sentence. Answer only with JSON, like this: ")
REVIEW_FORMAT = '{"sentences": ["I see two ducks.", "The boy is flying a kite."]}'
REVIEW_FILLER = re.compile(r"\b(yes|yeah|ok|okay|no|hmm|umm|um|uh)\b", re.I)
# Words that a child uses about a picture and that are not personal details (K-D8 check in the review).
REVIEW_NOT_PERSONAL = set("""red blue green yellow orange pink purple brown black white grey gray golden little tall long
short one two three four five six seven eight nine ten many lot lots top front back middle side corner""".split())

# Level from the child's English, not the age (user, 2026-11-27, K-D20). At End, Gemma rates the child's own lines
# from free talk, Teach and Story (the other games ask for one-word answers). The profile keeps the last RATINGS_KEPT
# ratings. When the last RATINGS_AGREE agree on another level, the parent menu suggests one step toward it, and the
# parent taps to accept it (user: it can change by itself later, if the suggestions work well).
RATE_MIN_LINES, RATINGS_KEPT, RATINGS_AGREE = 8, 5, 3
RATE_ASK = ("Here are sentences that one child said to a pretend cat, as speech-to-text heard them; it can be wrong. "
            "English is not the child's first language. Which level fits the child's spoken English best?\n{levels}\n"
            "Look at how long the sentences are and how correct they are. Answer only with JSON like this: ")
RATE_FORMAT = '{"level": 2}'
# Fields that Session.start fills in persona.txt, besides the str and int values of config.json.
PERSONA_FIELDS = {"child", "age", "level", "grown_ups", "topic_ideas", "past_topics"}
STICKERS = [  # (id, title, test on the updated profile and this turn); all reward effort, never correctness
    ("first_chat", "First Chat", lambda p, t: p["turns"] >= 1),
    ("chatterbox", "Chatterbox", lambda p, t: p["turns"] >= 10),
    ("big_sentence", "Big Sentence", lambda p, t: t["words"] >= 8),
    ("word_explorer", "Word Explorer", lambda p, t: p["words"] >= 50),
    ("word_star", "Word Star", lambda p, t: p["words"] >= 200),
    ("brave_talker", "Brave Talker", lambda p, t: t["brave"]),
    ("back_again", "Back Again", lambda p, t: len(p["days"]) >= 3),
]
BYE = ("Yawn! I am getting sleepy, {name}. That is enough talking for today! I will miss you. "
       "Come back tomorrow and tell me about {topic}. Bye bye!")
BYE_PLAIN = ("Yawn! I am getting sleepy, {name}. That is enough talking for today! I will miss you. "
             "Come back tomorrow! Bye bye!")

# Code checks (K-P2, K-D8)
PERSONAL_CUES = {"school", "live", "lives", "address", "street", "road", "house", "flat", "building",
                 "society", "colony", "city", "town", "village", "phone", "number"}
PLACE_CUES = {"in", "at", "from", "near"}
COMMON = set("""a an and the my your our his her their is are was were be been am i you he she it we they me
him them to of in on at for from with by near big small very this that these those there here what who where
when how go went goes going live lives living name named called but so because also too st sri""".split())
LANDMARKS_OK = set("""temple park market garden house home shop river beach zoo mosque church gurudwara road
street lake hill farm mall station school playground ground field""".split())
BAD_WORDS = {"damn", "hell", "shit", "fuck", "bitch", "crap", "stupid", "idiot", "bastard", "dumb"}
NAME_QUESTION = re.compile(r"what('s| is) your name", re.I)
# Repeated questions (2026-11-27): in the saved talk, 36 of 487 questions nearly repeated one of the same session,
# all inside the memory window, and 38 of 452 one of an earlier session. Code checks each free-talk question against
# this session and the child's last REPEAT_SESSIONS sessions; on a repeat, Gemma tries once more.
REPEAT_SESSIONS, REPEAT_OVERLAP = 3, 0.6
REPEAT_SKIP = COMMON | set("""do does did like likes tell about can could would will which why have has had any some
one more today oh wow yay hmm yes no fun ooh aha""".split())
# An opening exclamation used in one of the last OPENERS_KEPT replies is dropped (2026-11-27: 3 openers began 47 %).
OPENERS_KEPT = 3
# Split after . ! ? but not after a title such as "St." in "St. Mary's School".
SENTENCE = re.compile(r"(?<!\bSt\.)(?<!\bMr\.)(?<!\bDr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<=[.!?])\s+")
NOISE = re.compile(r"[*_#~`]|[\U0001F300-\U0001FAFF☀-➿]")


class TalkerError(Exception):
    """A request cannot be served. Carries the HTTP status and a message for the page."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_line(entry: dict) -> None:
    try:
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": now_iso(), **entry}) + "\n")
    except OSError as e:
        print(f"web: cannot write {LOG}: {e}", file=sys.stderr, flush=True)


def http_json(url: str, body=None, timeout: float = 60, raw: bytes = None, ctype: str = "application/json") -> dict:
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, headers={"Content-Type": ctype} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        detail = e.read()[:300].decode(errors="replace")
        raise TalkerError(502, f"{url.rsplit('/', 1)[-1]} answered {e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise TalkerError(502, f"{url} not reachable: {getattr(e, 'reason', e)}") from e
    except json.JSONDecodeError as e:
        raise TalkerError(502, f"{url} gave no valid JSON") from e


def gpu_state() -> tuple:
    """(free MiB, used MiB, number of programs holding BIG_APP_MIB or more)."""
    try:
        mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, timeout=10).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True, timeout=10).stdout.split()
        free, used = (int(x) for x in mem.strip().split(","))
        return free, used, sum(1 for a in apps if int(a) >= BIG_APP_MIB)
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as e:
        raise TalkerError(500, f"GPU check failed: {type(e).__name__}") from e


def norm(word: str) -> str:
    """Same form for "Mary's", "Marys" and "Mary": no apostrophe, no final s on longer words."""
    word = word.replace("'", "")
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def words_of(text: str) -> list:
    return [norm(w) for w in re.findall(r"[a-z0-9']+", text.lower())]


# Small words that Gemma may add when it corrects a sentence in the picture review (they are not new ideas).
REVIEW_OK = {norm(w) for w in REPEAT_SKIP | set("see sees saw seeing look looks looking doing not".split())}


def personal_words(heard: str, child_name: str) -> set:
    """Words from the child's turn that may name their school, city, town or street (K-D8)."""
    toks = words_of(heard)
    if not {norm(c) for c in PERSONAL_CUES} & set(toks):
        return set()
    found = set()
    for i, t in enumerate(toks):
        if t in PLACE_CUES:  # in, at, from, near: none ends in s, so norm() leaves them
            found.update(toks[i + 1:i + 4])
        elif t == "school":
            found.update(toks[max(0, i - 3):i] + toks[i + 1:i + 4])
    found.update(t for t in toks if re.fullmatch(r"\d{3,}", t))
    skip = {norm(w) for w in COMMON | LANDMARKS_OK} | {norm(child_name.lower())}
    return {w for w in found if len(w) >= 3 and w not in skip}


def check_reply(reply: str, heard: str, child_name: str) -> tuple:
    """Return (text to speak, names of the checks that acted). Never logs the text."""
    acted = []
    text = NOISE.sub("", reply).strip()
    if text != reply.strip():
        acted.append("symbols removed")
    if BAD_WORDS & set(words_of(text)):
        return FALLBACK, acted + ["bad word: whole reply replaced"]
    personal = personal_words(heard, child_name)
    kept = []
    for s in SENTENCE.split(text):
        sw = set(words_of(s))
        if personal & sw or re.search(r"\d{3,}", s):
            acted.append("personal detail sentence dropped")
        elif NAME_QUESTION.search(s):
            acted.append("name question dropped")
        else:
            kept.append(s)
    text = " ".join(kept).strip()
    q = text.find("?")
    if q != -1 and q < len(text) - 1:
        text = text[:q + 1]
        acted.append("cut after first question")
    if not re.search(r"[A-Za-z]", text):
        return FALLBACK, acted + ["nothing left: fallback"]
    return text, acted


def pick_feeling(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("sorry", "grown-up", "grown up", "trust")):
        return "gentle"
    if any(k in low for k in ("did not hear", "didn't hear", "say it again", "say that again", "not sure what")):
        return "curious"
    return "happy"


# Mouth track (2026-12-14): the page opens the cat's mouth only while the voice makes sound. Test on made-up lines:
# the mouth moved with no voice 30 % of the time (silence inside each file, and waits for the next sentence).
MOUTH_FRAME_MS, MOUTH_RATE = 40, 8000
# Short sentences ("Oh wow!", "Your turn!") come again and again. Their sound is kept for the life of this process,
# so they play at once and the next sentence starts sooner. Memory only; never written to disk.
VOICE_KEEP_WORDS, VOICE_KEEP_MAX = 3, 200
VOICE_KEPT = {}  # (text, feeling) -> (Ogg bytes, mouth levels)
VOICE_KEPT_LOCK = threading.Lock()


def mouth_track(ogg: bytes) -> list:
    """Loudness of a sentence file per MOUTH_FRAME_MS: 0 (quiet) to 9 (loud for this file); [] if ffmpeg fails."""
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1",
                            "-ar", str(MOUTH_RATE), "pipe:1"], input=ogg, capture_output=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError) as e:  # no ffmpeg, a bad file, a hang
        print(f"web: mouth track: {type(e).__name__}", file=sys.stderr, flush=True)
        return []
    pcm = array.array("h")
    pcm.frombytes(r.stdout[: len(r.stdout) // 2 * 2])
    if sys.byteorder == "big":
        pcm.byteswap()
    n = MOUTH_RATE * MOUTH_FRAME_MS // 1000
    rms = [math.sqrt(sum(v * v for v in pcm[i:i + n]) / n) for i in range(0, len(pcm) - n + 1, n)]
    peak = max(rms, default=0.0)
    if peak <= 0:
        return [0] * len(rms)
    return [0 if v < 0.08 * peak else min(9, round(9 * v / (0.7 * peak))) for v in rms]


class SentenceAudio:
    """The reply as small, complete Ogg Opus files, one per sentence, made in order.

    Firefox for Android waited for the whole streamed answer before it played
    (K-T7 phone test: 2.9-5.6 s from text to sound). Complete small files play at once,
    and sentence 2 is made while sentence 1 plays.
    """

    def __init__(self, parts: list):
        self.parts = parts
        self.data = [None] * len(parts)
        self.errors = [None] * len(parts)
        self.mouth = [None] * len(parts)  # loudness tracks (mouth_track)
        self.cond = threading.Condition()

    def fill(self, feeling: str) -> None:
        for n, text in enumerate(self.parts):
            with VOICE_KEPT_LOCK:
                kept = VOICE_KEPT.get((text, feeling))
            if kept:
                with self.cond:
                    self.data[n], self.mouth[n] = kept
                    self.cond.notify_all()
                continue
            data, error = None, None
            req = urllib.request.Request(TTS + "/speak", data=json.dumps({"text": text, "feeling": feeling}).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if not data:
                    error = "the voice gave no audio"
            except (urllib.error.URLError, OSError) as e:
                error = f"voice service: {getattr(e, 'reason', e)}"
            if error:
                print(f"web: sentence {n + 1}: {error}", file=sys.stderr, flush=True)
            with self.cond:
                self.data[n], self.errors[n] = data, error
                self.cond.notify_all()
            mouth = mouth_track(data) if data else []  # after the sound is out: the voice never waits for it
            with self.cond:
                self.mouth[n] = mouth
                self.cond.notify_all()
            if mouth and len(text.split()) <= VOICE_KEEP_WORDS:
                with VOICE_KEPT_LOCK:
                    if len(VOICE_KEPT) < VOICE_KEEP_MAX:
                        VOICE_KEPT[(text, feeling)] = (data, mouth)

    def get_mouth(self, n: int, timeout: float = 60) -> list:
        """The loudness track of sentence n; [] if the sentence or its track failed."""
        if not 0 <= n < len(self.parts):
            raise TalkerError(404, f"no sentence {n}")
        with self.cond:
            if not self.cond.wait_for(lambda: self.mouth[n] is not None or self.errors[n] is not None, timeout):
                raise TalkerError(504, "the voice took too long")
            return self.mouth[n] or []

    def get(self, n: int, timeout: float = 60) -> bytes:
        if not 0 <= n < len(self.parts):
            raise TalkerError(404, f"no sentence {n}")
        with self.cond:
            if not self.cond.wait_for(lambda: self.data[n] is not None or self.errors[n] is not None, timeout):
                raise TalkerError(504, "the voice took too long")
            if self.errors[n]:
                raise TalkerError(502, self.errors[n])
            return self.data[n]


def split_parts(text: str) -> list:
    return [p.strip() for p in SENTENCE.split(text) if p.strip()]


ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
# A whole number, maybe with thousands commas. Not part of a word, a decimal or a time.
NUMBER = re.compile(r"(?<![\w.,:])\d+(?:,\d{3})*(?!\w|[.,:]\d)")


def number_words(n: int) -> str:
    """80 -> "eighty", 110 -> "one hundred and ten" (Indian and British English).
    Numbers above 999,999 stay as digits."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else "-" + ONES[n % 10])
    if n < 1000:
        return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " and " + number_words(n % 100))
    if n < 1_000_000:
        rest = n % 1000
        return (number_words(n // 1000) + " thousand"
                + ("" if rest == 0 else (" and " if rest < 100 else " ") + number_words(rest)))
    return str(n)


def say_numbers(text: str) -> str:
    """The voice cannot read digits: in the 12 Nov test, 15 of 15 numbers in digits
    came out wrong, and 4 of 4 numbers in words came out right."""
    return NUMBER.sub(lambda m: number_words(int(m.group().replace(",", ""))), text)


STRUGGLE = re.compile(r"\b(what|huh|again|repeat|pardon|(do not|don'?t|did not|didn'?t|not) understand)\b", re.I)


def needs_words(heard: str, empty_streak: int) -> bool:
    """Keep Toffee's words on screen when the child seems to struggle (user idea, 2026-11-11)."""
    short_struggle = bool(heard) and len(heard.split()) <= 6 and STRUGGLE.search(heard) is not None
    return short_struggle or empty_streak >= 2


class ProfileError(Exception):
    """profiles.json cannot be read; the web process stops rather than overwrite it."""


def level_info(level_id):
    """(label, persona words) for a current or old level; None if the id is unknown."""
    return LEVELS.get(level_id) or OLD_LEVELS.get(level_id)


def clean_name(name) -> str:
    if not isinstance(name, str):
        raise TalkerError(400, "Please type the child's name.")
    name = " ".join(name.split())
    if not 1 <= len(name) <= 20 or not any(c.isalpha() for c in name) \
            or not all(c.isalpha() or c in " -'" for c in name):
        raise TalkerError(400, "Please type the name with letters only (up to 20).")
    return name


class Profiles:
    """The children's profiles, on this machine only (K-D12). No audio, no words the child said."""

    def __init__(self, path: Path):
        self.path = path
        # A turn saves without the session lock, so two saves can overlap. They write the same temp file.
        self.save_lock = threading.Lock()
        try:
            self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except (OSError, json.JSONDecodeError) as e:
            raise ProfileError(f"cannot read {path}: {e}") from e
        if not isinstance(self.data, dict):
            raise ProfileError(f"{path} is not a JSON object")

    def save(self) -> None:
        """Write to a temp file, keep the previous version as <name>.bak, then swap in the new one."""
        with self.save_lock:
            tmp = self.path.with_suffix(".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=1)
            if self.path.exists():
                shutil.copy2(self.path, self.path.with_name(self.path.name + ".bak"))
            os.replace(tmp, self.path)

    def listing(self) -> list:
        return [{"name": p["name"], "stars": p["stars"]}
                for p in sorted(self.data.values(), key=lambda p: p["name"].lower())]

    def find(self, name) -> dict:
        p = self.data.get(clean_name(name).lower())
        if p is None:
            raise TalkerError(404, "No child with that name.")
        return p

    def details(self, name) -> dict:
        p = self.find(name)
        info = level_info(p["level"])
        suggestion = p.get("level_suggestion") or ""
        return {"name": p["name"], "age": p["age"], "level": p["level"], "stars": p["stars"],
                "level_label": info[0] if info else "Unknown level: please choose one",
                "level_suggestion": suggestion if suggestion in LEVELS else "",
                "level_suggestion_label": LEVELS[suggestion][0] if suggestion in LEVELS else "",
                "words": p["words"], "turns": p["turns"], "sessions": p["sessions"], "days_played": len(p["days"]),
                "stickers": [{"title": title, "earned": sid in p["stickers"]} for sid, title, _ in STICKERS]}

    def delete(self, name) -> None:
        p = self.find(name)
        del self.data[p["name"].lower()]
        self.save()

    def set_level(self, name, level) -> dict:
        """Change only the level. Stars, stickers and counts stay as they are."""
        if level not in LEVELS:
            raise TalkerError(400, "Please choose an English level.")
        p = self.find(name)
        old, old_suggestion = p["level"], p.get("level_suggestion", "")
        p["level"], p["level_suggestion"] = level, ""
        try:
            self.save()
        except OSError as e:
            p["level"], p["level_suggestion"] = old, old_suggestion  # keep memory the same as the file
            raise TalkerError(500, f"could not save the level: {e}") from e
        return p

    def keep_level(self, name) -> None:
        """The parent keeps the level: clear the suggestion and the ratings behind it (K-D20)."""
        p = self.find(name)
        old = p.get("level_suggestion", ""), p.get("level_ratings", [])
        p["level_suggestion"], p["level_ratings"] = "", []
        try:
            self.save()
        except OSError as e:
            p["level_suggestion"], p["level_ratings"] = old
            raise TalkerError(500, f"could not save: {e}") from e

    def get_or_create(self, req: dict) -> tuple:
        """Return (profile, created). New profiles need age and level."""
        name = clean_name(req.get("name"))
        p = self.data.get(name.lower())
        created = p is None
        if created:
            if len(self.data) >= MAX_PROFILES:
                raise TalkerError(400, f"Up to {MAX_PROFILES} children for now.")
            age, level = req.get("age"), req.get("level")
            if not isinstance(age, int) or isinstance(age, bool) or not 4 <= age <= 12:
                raise TalkerError(400, "Please choose the child's age.")
            if level not in LEVELS:
                raise TalkerError(400, "Please choose an English level.")
            p = {"name": name, "age": age, "level": level, "grown_ups": DEFAULT_GROWN_UPS, "stars": 0,
                 "turns": 0, "words": 0, "sessions": 0, "days": [], "stickers": [], "next_topic": "",
                 "ideas_used": [], "past_topics": [], "level_ratings": [], "level_suggestion": "",
                 "items_used": {}, "first_game": "", "created": now_iso(),
                 "topics_used": []}  # unused since 2026-11-27; kept so the code before it can still run (rollback)
        grown = req.get("grown_ups")
        if isinstance(grown, str) and grown.strip():
            grown = " ".join(grown.split())
            if len(grown) > 60 or not all(c.isalpha() or c in " ,-'" for c in grown):
                raise TalkerError(400, "Family words: letters, spaces and commas only (up to 60).")
            p["grown_ups"] = grown
        if created:
            self.data[name.lower()] = p
        return p, created


def talk_dir(name: str) -> Path:
    """One child's folder of saved talk: the profile key, made safe as a folder name."""
    return TALKS / urllib.parse.quote(name.lower(), safe="")


class TalkFile:
    """One session's talk as plain text, for the parents (K-D14). The developer never reads it (K-P6).

    Each line is written at once, so a crash loses nothing. A failed write never stops the session.
    The journal gets the error number only, because the path holds the child's name.
    """

    def __init__(self, child: str, character: str):
        self.child, self.character, self.failed = child, character, False
        started = datetime.now()
        self.path = talk_dir(child) / f"{started:%Y-%m-%d_%H-%M-%S}.txt"
        self.write(f"# {character} and {child}, {started:%Y-%m-%d %H:%M}. "
                   f"{child}'s lines are what the speech-to-text heard, and it can be wrong.")

    def write(self, line: str) -> None:
        try:
            TALKS.mkdir(mode=0o700, exist_ok=True)
            self.path.parent.mkdir(mode=0o700, exist_ok=True)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError as e:
            if not self.failed:  # one journal line per session is enough
                print(f"web: cannot save the talk: errno {e.errno} ({e.strerror})", file=sys.stderr, flush=True)
            self.failed = True

    def said(self, who: str, text: str) -> None:
        self.write(f"{datetime.now():%H:%M:%S} {who}: {text}")


def pick_ideas(p: dict) -> list:
    """Topic ideas for this session that the child did not get in recent sessions. Profiles made before
    2026-11-11 have no "ideas_used" yet; it is added here."""
    recent = p.setdefault("ideas_used", [])[-IDEAS_REMEMBERED:]
    ideas = random.sample([t for t in TOPIC_IDEAS if t not in recent], IDEAS_PER_SESSION)
    p["ideas_used"] = (recent + ideas)[-IDEAS_REMEMBERED:]
    return ideas


UNSURE_REPLY = re.compile(r"\b(did not|didn't|do not|don't) (hear|understand)\b|\bnot sure what\b", re.I)


def for_topics(heard: str, reply: str, feeling: str) -> bool:
    """A turn that may name a topic: the child spoke, Toffee was not gentle (hurt, scared, sad) and understood.
    Round 3 test: a garbled turn ("the uh go blue tin") became the topic "blue tin"."""
    return bool(heard) and feeling != "gentle" and not UNSURE_REPLY.search(reply)


def clean_topics(raw, personal: set) -> list:
    """Up to 5 short topic names. Drop any with a number or a personal detail the child said (K-D8),
    then keep the first 5, so a dropped name does not take a place."""
    out = []
    for t in raw[:20] if isinstance(raw, list) else []:
        if not isinstance(t, str):
            continue
        t = " ".join(t.split()).strip(" .,;:'\"")
        if t and len(t) <= 40 and t.lower() not in NOT_TOPICS and not re.search(r"\d", t) \
                and not set(words_of(t)) & personal:
            out.append(t)
    return out[:5]


def ask_json(prompt: str, config: dict, what: str) -> dict:
    """One Gemma question with a JSON answer, temperature 0; {} if that fails.
    The journal gets the error type only, never words."""
    body = {"model": config["llm_model"], "stream": False, "think": False, "format": "json", "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": LLM_OPTIONS["num_ctx"]},
            "messages": [{"role": "user", "content": prompt}]}
    try:
        out = json.loads(http_json(OLLAMA + "/api/chat", body, timeout=TOPICS_TIMEOUT_S)
                         .get("message", {}).get("content", "") or "{}")
        if not isinstance(out, dict):
            raise TypeError("not a JSON object")
        return out
    except (TalkerError, json.JSONDecodeError, AttributeError, TypeError) as e:
        print(f"web: {what} not saved: {type(e).__name__}", file=sys.stderr, flush=True)
        return {}


def session_topics(lines: list, config: dict, personal: set) -> tuple:
    """Ask Gemma for the session's topics, and for the topic of its last LAST_LINES lines: (topics, last).
    Each is empty if its question fails."""
    names = {"character": config["character"], "animal": config["animal"]}
    out = ask_json(TOPICS_ASK.format(**names) + TOPICS_FORMAT + "\n\n" + "\n".join(lines), config, "topics")
    end = ask_json(LAST_ASK.format(**names) + LAST_FORMAT + "\n\n" + "\n".join(lines[-LAST_LINES:]), config, "last topic")
    return clean_topics(out.get("topics"), personal), (clean_topics([end.get("topic")], personal) or [""])[0]


def rate_level(lines: list, config: dict):
    """Gemma's level for the child's own lines, 1 to 4 (the LEVELS order), or None (K-D20)."""
    levels = "\n".join(f"{n}: {LEVELS[k][1]}" for n, k in enumerate(LEVELS, 1))
    out = ask_json(RATE_ASK.format(levels=levels) + RATE_FORMAT + "\n\n" + "\n".join(f"- {line}" for line in lines),
                   config, "level rating")
    level = out.get("level")
    return level if isinstance(level, int) and not isinstance(level, bool) and 1 <= level <= len(LEVELS) else None


def star_level(p: dict) -> tuple:
    """The level for the star rule (K-D22), 1 to 4, and where it came from: "ratings" or "set level"."""
    ratings = [r for r in p.get("level_ratings", [])[-STAR_RATINGS:]
               if isinstance(r, int) and not isinstance(r, bool) and r in STAR_WORDS]
    if ratings:
        return sorted(ratings)[(len(ratings) - 1) // 2], "ratings"
    return (list(LEVELS).index(p["level"]) + 1 if p["level"] in LEVELS else 1), "set level"


def fill(text: str, fields: dict) -> str:
    """Put the fields into a text from persona.txt or activities.json; an unknown field stays as it is."""
    return FIELD.sub(lambda m: str(fields.get(m.group(1), m.group(0))), text)


def load_games(path: Path) -> dict:
    """activities.json, checked: every game has its texts and items, and every field is one the code fills."""
    data = json.loads(path.read_text(encoding="utf-8"))
    games = data["games"]
    if set(games) != set(GAME_WORDS):
        raise KeyError(f"activities.json: the games must be {sorted(GAME_WORDS)}")
    texts = [data[k] for k in ("give_turn", "before_offer", "end_game", "no_game_choices", "no_game_open")]
    for gid, g in games.items():
        for k in ("offer", "last_time", "start", "rules", "items") + (("solved", "gave_up", "child_turn") if gid == "guess" else ()):
            if not g.get(k):
                raise KeyError(f"activities.json: {gid} has no {k}")
        if g.get("per_game", 1) >= len(g["items"]):
            raise KeyError(f"activities.json: {gid} needs more items than per_game")
        texts += [g[k] for k in ("offer", "last_time", "start", "rules", "solved", "gave_up", "child_turn") if k in g]
    unknown = {f for t in texts for f in FIELD.findall(t)} - GAME_FIELDS
    if unknown:
        raise KeyError(f"activities.json has fields that nothing fills: {sorted(unknown)}")
    return data


def load_pictures(path: Path) -> dict:
    """pictures.json, checked: texts, safe SVG files, and things that point at a real step of their picture."""
    data = json.loads(path.read_text(encoding="utf-8"))
    texts = data["texts"]
    for k in ("offer", "last_time", "draw", "ask", "not_heard", "no_picture", "gemma", "praise_one", "praise_two",
              "praise_many", "more", "end_full", "end_early", "review_intro", "review_same"):
        if not texts.get(k):
            raise KeyError(f"pictures.json: texts has no {k}")
    lines = [t for v in texts.values() for t in ([v] if isinstance(v, str) else v)]
    unknown = {f for t in lines for f in FIELD.findall(t)} - GAME_FIELDS - {"a", "b"}
    if unknown:
        raise KeyError(f"pictures.json has fields that nothing fills: {sorted(unknown)}")
    pictures = {}
    for pic in data["pictures"]:
        pid = pic["id"]
        if not re.fullmatch(r"[a-z0-9_]{1,40}", pid) or pid in pictures:
            raise KeyError(f"pictures.json: bad or repeated id {pid!r}")
        if not isinstance(pic.get("title"), str) or not pic["title"].strip():
            raise KeyError(f"pictures.json: {pid} has no title")
        file = PICTURES_DIR / pic["file"]
        if file.parent != PICTURES_DIR or file.suffix != ".svg":
            raise KeyError(f"pictures.json: {pid}: the file must be an .svg in {PICTURES_DIR.name}/")
        svg = file.read_text(encoding="utf-8")
        if SVG_UNSAFE.search(svg):
            raise KeyError(f"pictures.json: {pid}: the SVG has a script, link, event or outside image")
        steps = len(re.findall(r'<g class="step"', svg))
        counted = 0
        for t in pic["things"]:
            if not t.get("words") or not all(isinstance(w, str) and w.strip() for w in t["words"]):
                raise KeyError(f"pictures.json: {pid}: a thing has no words")
            if "step" in t:
                counted += 1
                if not (isinstance(t["step"], int) and 0 <= t["step"] < steps and t.get("where")):
                    raise KeyError(f"pictures.json: {pid}: a thing's step is not 0..{steps - 1}, or it has no where")
            t["match"] = re.compile(r"\b(" + "|".join(re.escape(w) for w in sorted(t["words"], key=len, reverse=True))
                                    + r")\b", re.I)
        if counted < 4:
            raise KeyError(f"pictures.json: {pid}: fewer than 4 things with a step")
        pic["counted"], pic["need"], pic["bytes"] = counted, math.ceil(PICTURE_DONE_SHARE * counted), svg.encode()
        pictures[pid] = pic
    return {"texts": texts, "pictures": pictures}


def load_approved(path: Path) -> dict:
    """The parent's approved pictures {id: date}; none if the file is missing. A broken file (a power cut can
    leave it empty) does not stop Toffee: no picture is approved, the journal says why, and the parent page
    shows every picture as not approved."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        print(f"web: {path.name} cannot be read ({type(e).__name__}); no picture is approved", file=sys.stderr, flush=True)
        return {}
    if not isinstance(data, dict):
        print(f"web: {path.name} is not a JSON object; no picture is approved", file=sys.stderr, flush=True)
        return {}
    return data


def save_approved(path: Path, approved: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(approved, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def things_named(pic: dict, heard: str) -> list:
    """(index, the word heard) for each thing of the picture that `heard` names, in the order the child said them."""
    found = []
    for i, t in enumerate(pic["things"]):
        m = t["match"].search(heard)
        if m:
            found.append((m.start(), i, m.group(1).lower()))
    return [(i, w) for _, i, w in sorted(found)]


def review_keeps_ideas(heard: str, better: str) -> bool:
    """Gemma's corrected sentence keeps the child's ideas: about the same length, and at most REVIEW_NEW_WORDS new
    words that are not small words (REVIEW_OK) or another form of a word the child said ("fly" -> "flying")."""
    hw, bw = words_of(say_numbers(heard)), words_of(better)
    if not bw or len(bw) > len(hw) + 4 or len(bw) < len(hw) // 2:
        return False

    def same_root(w):
        return any(min(4, len(h), len(w)) >= 3 and w[:min(4, len(h), len(w))] == h[:min(4, len(h), len(w))]
                   for h in hw)
    return sum(1 for w in bw if w not in hw and w not in REVIEW_OK and not same_root(w)) <= REVIEW_NEW_WORDS


def changed_words(heard: str, better: str) -> tuple:
    """(indexes of the words of `better`, split at spaces, that are new or changed; True if anything changed,
    removed words too). Capitals, commas and full stops do not count; "3" and "three" are the same."""
    key = lambda w: re.sub(r"[^a-z0-9']", "", w.lower())
    a, b = [key(w) for w in say_numbers(heard).split()], [key(w) for w in better.split()]
    a, keep = [w for w in a if w], [j for j, w in enumerate(b) if w]
    ops = difflib.SequenceMatcher(None, a, [b[j] for j in keep], autojunk=False).get_opcodes()
    new = [keep[j] for op, _, _, j1, j2 in ops if op in ("replace", "insert") for j in range(j1, j2)]
    return new, any(op != "equal" for op, *_ in ops)


def answer_kind(heard: str) -> str:
    """The child's answer to "Shall we play ...?": empty, another, no, yes, or other (talks about something else)."""
    if not heard:
        return "empty"
    words = heard.split()
    if len(words) <= 8 and ANOTHER.search(heard):
        return "another"
    first = " ".join(words[:3])
    if NO.search(first) or DONT_WANT.search(heard):
        return "no"
    if YES.search(first):
        return "yes"
    return "other"


def game_named(heard: str, offer_open: bool) -> str:
    """The game the child asks for by name, or "". Outside an offer, only with a wish to play ("let's play",
    "game", "can we"), so "I read a story book" or "the cat is silly" does not start a game."""
    if not heard or not (offer_open or PLAY_WISH.search(heard)):
        return ""
    return next((gid for gid, pat in GAME_WORDS.items() if re.search(pat, heard, re.I)), "")


def shorten(text: str, limit: int) -> str:
    """Drop middle sentences, the last one first, until `text` has at most `limit` words. The first sentence (and
    the second after a short opener, often the child's sentence said back the right way) and a final question stay."""
    parts = split_parts(text)
    head = 2 if parts and len(parts[0].split()) <= 3 else 1
    tail = 1 if parts and parts[-1].endswith("?") else 0
    while sum(len(p.split()) for p in parts) > limit and len(parts) > head + tail:
        del parts[len(parts) - tail - 1]
    return " ".join(parts)


def questions_in(text: str) -> list:
    return [s for s in split_parts(text) if re.search(r"\?[\"')]*$", s)]


def drop_questions(text: str) -> str:
    return " ".join(s for s in split_parts(text) if not re.search(r"\?[\"')]*$", s))


def question_words(sentence: str) -> set:
    skip = {norm(w) for w in REPEAT_SKIP}
    return {w for w in words_of(sentence) if len(w) > 2 and w not in skip}


def near(a: set, b: set) -> bool:
    return len(a) >= 2 and len(b) >= 2 and len(a & b) / len(a | b) >= REPEAT_OVERLAP


def past_questions(child: str, character: str) -> list:
    """Toffee's questions (not the greetings) in the child's last REPEAT_SESSIONS saved sessions, for the repeat
    check. Read on this machine only; the journal gets the error number only (the path holds the name)."""
    out = []
    try:
        for f in sorted(talk_dir(child).glob("*.txt"))[-REPEAT_SESSIONS:]:
            greeting = True
            for line in f.read_text(encoding="utf-8").splitlines():
                m = TALK_LINE.match(line)
                if m and m.group(1) == character:
                    if not greeting:
                        out += questions_in(m.group(2))
                    greeting = False
    except (OSError, UnicodeDecodeError) as e:
        print(f"web: cannot read earlier talk: {type(e).__name__} {getattr(e, 'errno', '')}", file=sys.stderr, flush=True)
    return out


def remember_topics(p: dict, topics: list) -> None:
    """Add this session's topics; a topic said again moves to the end. Keep the last PAST_TOPICS_KEPT."""
    new = {t.lower() for t in topics}
    past = [t for t in p.setdefault("past_topics", []) if t.lower() not in new]
    p["past_topics"] = (past + topics)[-PAST_TOPICS_KEPT:]


def unknown_fields(persona: str, config: dict) -> set:
    """Fields in persona.txt that nothing fills. Toffee would say them as they are, so main() stops."""
    known = PERSONA_FIELDS | {k for k, v in config.items() if isinstance(v, (str, int))}
    return set(re.findall(r"\{([a-z_]+)\}", persona)) - known


class Session:
    def __init__(self, config: dict, persona: str, profiles: Profiles, games: dict, pictures: dict = None,
                 approved: dict = None):
        self.config, self.persona, self.profiles, self.games = config, persona, profiles, games
        self.pictures, self.approved = pictures, approved if approved is not None else {}  # K-D23; None: no pictures
        self.lock, self.turn_lock = threading.Lock(), threading.Lock()
        self.state, self.procs, self.history = "off", {}, []
        self.profile, self.system, self.last_turn, self.started = None, "", 0.0, 0.0
        self.audio, self.empty_streak, self.prev_support, self.today = {}, 0, False, {}
        self.talk = None  # TalkFile of the session that runs now
        self.reset_talk()

    def reset_talk(self) -> None:
        """The state of one session's talk, games and checks."""
        self.topic_lines, self.personal = [], set()  # for the topics at End: free-talk lines, personal-detail words
        self.rate_lines = []      # the child's own lines, for the level rating at End (K-D20)
        self.topics_done = None   # (number of topic lines, Gemma's answer): the goodbye and End ask only once
        self.bye_topic = None     # None: no goodbye yet; then the topic it named ("" for none), which stays
        self.fields = {}          # values for the texts in activities.json
        self.deck, self.offer, self.offer_last, self.game, self.free_turns = [], "", "", None, 0
        self.asked, self.asked_before, self.openers = [], [], []  # for the repeat and opener checks
        self.child_turns, self.last_hurt = 0, -1000
        self.last_part = None  # what came last: "talk", or the game played, {"id", "item"} (next time's greeting)
        self.game_items = []   # the items of the game that runs now or ran last
        self.held_celebrate, self.held_stickers = False, []  # page fanfare held back after a gentle reply
        self.picture_used = False  # one picture per session (K-D23)
        self.picture_lines = {}    # the last line said from each list in pictures.json texts, so it does not repeat

    def speak(self, text: str, feeling: str, parts: list = None) -> dict:
        """Start the voice on `text`, or on `parts` if given; return {"id", "parts"} for GET /audio/<id>/<n>.
        Numbers become words here, so the screen shows what the voice says."""
        parts = parts or split_parts(say_numbers(text))
        turn_id = uuid.uuid4().hex[:12]
        audio = SentenceAudio(parts)
        self.audio = {k: v for k, v in list(self.audio.items())[-2:]}
        self.audio[turn_id] = audio
        threading.Thread(target=audio.fill, args=(feeling,), daemon=True).start()
        return {"id": turn_id, "parts": parts}

    def public_profile(self) -> dict:
        p = self.profile
        titles = {sid: title for sid, title, _ in STICKERS}
        return {"name": p["name"], "stars": p["stars"], "stickers": [titles[s] for s in p["stickers"] if s in titles]}

    # --- games (K-D19) -----------------------------------------------------------------
    def shuffled(self, avoid: str) -> list:
        """The 5 games in a new order; `avoid` does not come first."""
        deck = random.sample(list(self.games["games"]), len(self.games["games"]))
        if len(deck) > 1 and deck[0] == avoid:
            deck.append(deck.pop(0))
        return deck

    def next_offer(self) -> str:
        """Offer the next game of the deck; after all 5, a new shuffle. Returns the offer's words."""
        if not self.deck:
            self.deck = self.shuffled(avoid=self.offer_last)
        self.offer = self.offer_last = self.deck.pop(0)
        return fill(self.activity_text(self.offer, "offer"), self.fields)

    def activity_text(self, gid: str, key: str) -> str:
        """A game's text from activities.json, or picture talk's from pictures.json."""
        return self.pictures["texts"][key] if gid == "picture" else self.games["games"][gid][key]

    def start_game(self, gid: str) -> None:
        """Pick the game's items: none of the child's recent ones for this game."""
        if gid == "picture":
            self.start_picture()
            return
        g, p = self.games["games"][gid], self.profile
        n = g.get("per_game", 1)
        keep = min(ITEMS_REMEMBERED, len(g["items"]) - n)
        used = p.setdefault("items_used", {}).get(gid, [])[-keep:]
        items = random.sample([i for i in g["items"] if i not in used], n)
        p["items_used"][gid] = (used + items)[-keep:]
        self.game = {"id": gid, "turns": 0, "items": items, "phase": "toffee", "clues": 0}
        self.game_items = items
        self.offer, self.free_turns = "", 0

    def game_text(self, key: str) -> str:
        game = self.game
        items = "; ".join(f'"{i}"' for i in game["items"])
        return fill(self.games["games"][game["id"]][key], {**self.fields, "item": game["items"][0], "items": items})

    def secret_in(self, text: str) -> bool:
        """The guessing game's secret animal (or one of its other names) is in `text`."""
        secret = self.game["items"][0]
        said = set(words_of(text))
        names = [secret] + self.games["games"]["guess"].get("aliases", {}).get(secret, [])
        return any(set(words_of(n)) <= said for n in names)

    # --- picture talk (K-D23) ----------------------------------------------------------
    def pictures_open(self) -> list:
        """The approved pictures this child may see now: never seen, or seen PICTURE_GAP_DAYS or more days ago.
        Never-seen ones first (shuffled), then the one seen longest ago. None after this session's picture."""
        if not self.pictures or self.picture_used or not self.profile:
            return []
        seen = self.profile.get("pictures_seen", {})
        if not isinstance(seen, dict):  # a broken field: keep the 20-day rule, show no picture
            print("web: the profile's pictures_seen field is broken; no picture", file=sys.stderr, flush=True)
            return []
        today, never, old = date.today(), [], []
        for pid in self.pictures["pictures"]:
            if pid not in self.approved:
                continue
            if pid not in seen:
                never.append(pid)
                continue
            try:
                age = (today - date.fromisoformat(seen[pid])).days
            except (TypeError, ValueError) as e:  # a broken date: keep the 20-day rule
                print(f"web: pictures_seen has a broken date ({type(e).__name__}); that picture is not shown",
                      file=sys.stderr, flush=True)
                continue
            if age >= PICTURE_GAP_DAYS:
                old.append((age, pid))
        random.shuffle(never)
        return never + [pid for _, pid in sorted(old, reverse=True)]

    def start_picture(self) -> None:
        """Pick the picture and mark it seen today. The caller checked that one is open; if the parent took the
        approval back in between, there is no picture and the turn is free talk."""
        open_now = self.pictures_open()
        if not open_now:
            self.game, self.offer = None, ""
            return
        pid = open_now[0]
        pic = self.pictures["pictures"][pid]
        self.profile.setdefault("pictures_seen", {})[pid] = date.today().isoformat()
        self.picture_used = True
        self.game = {"id": "picture", "turns": 0, "items": [pic["title"]], "picture": pid, "named": set(), "stuck": 0,
                     "said": []}  # the child's lines, for the review at the end
        self.game_items = [pic["title"]]
        self.offer, self.free_turns = "", 0

    def picture_line(self, key: str, fields: dict) -> str:
        """A line from a list in pictures.json texts, not the same as the last one from that list."""
        options = self.pictures["texts"][key]
        fresh = [o for o in options if o != self.picture_lines.get(key)] or options
        self.picture_lines[key] = line = random.choice(fresh)
        return fill(line, fields)

    def praise(self, hits: list, fields: dict) -> str:
        """Say back what the child named: "Yes, the ducks!". A word inside another one ("elephants" in
        "two elephants") is said once. A list word may start with "a" or "the" ("a well", so that a filler
        "Well, ..." does not count); that word is left out here."""
        said = list(dict.fromkeys(re.sub(r"^(?:a|an|the) ", "", w) for _, w in hits))  # "a well" -> "the well"
        said = [w for w in said if not any(w != o and re.search(rf"\b{re.escape(w)}\b", o) for o in said)]
        if len(said) == 1:
            return self.picture_line("praise_one", {**fields, "a": f"the {said[0]}"})
        if len(said) == 2:
            return self.picture_line("praise_two", {**fields, "a": f"the {said[0]}", "b": f"the {said[1]}"})
        return self.picture_line("praise_many", fields)

    def picture_turn(self, heard: str, plan: dict) -> dict:
        """One turn of picture talk. The first turn draws; then code praises what is new and says "keep going",
        points at a part when nothing is new, and ends at 3 in 4 things, "I am done" or 2 stuck turns."""
        game, texts = self.game, self.pictures["texts"]
        pic = self.pictures["pictures"][game["picture"]]
        fields = {**self.fields, "item": pic["title"]}
        plan["game"], plan["picture"] = "picture", {"id": pic["id"]}
        if game["turns"] == 0:
            game["turns"] = 1
            plan["picture"]["draw"] = True
            plan["fixed"] = fill(texts["draw"], fields) + " " + fill(texts["ask"], fields)
            return plan
        game["turns"] += 1
        if not heard:
            plan["fixed"] = fill(texts["not_heard"], fields)
            return plan
        if re.search(r"[a-z]{2,}", REVIEW_FILLER.sub("", STOP_GAME.sub("", PICTURE_DONE.sub("", heard))), re.I):
            game["said"].append(heard)  # for the review; not a line with only "I am done" or "okay"
        hits = [(i, w) for i, w in things_named(pic, heard) if i not in game["named"]]
        game["named"] |= {i for i, _ in hits}
        game["stuck"] = 0 if hits else game["stuck"] + 1
        named = sum(1 for i in game["named"] if "step" in pic["things"][i])
        full = named >= pic["need"]
        said_done = bool(PICTURE_DONE.search(heard)) or (len(heard.split()) <= 3 and bool(STOP_GAME.search(heard)))
        end = full or said_done or game["stuck"] >= PICTURE_STUCK_END
        plan["picture"].update(named=named, total=pic["counted"], new=len(hits))
        if end:
            line = self.picture_line("end_full" if full else "end_early", fields)
            self.game = None
            plan["picture"]["end"] = True
        elif hits:
            line = self.picture_line("more", fields)
        else:  # nothing new: point at a part of the picture that has a thing not named yet
            left = [t for i, t in enumerate(pic["things"]) if "step" in t and i not in game["named"]]
            thing = random.choice(left)
            line, plan["picture"]["wiggle"] = thing["where"], thing["step"]
        line = (self.praise(hits, fields) + " " if hits else "") + line
        if end and game["said"]:  # turn() adds the review, then the offer
            plan["review"] = {"picture": pic["id"], "lines": list(game["said"])}
        offer = end and not plan["review"]
        if WORRY.search(heard) or not (hits or said_done):  # Gemma answers first: it can see a hurt child
            plan["block"], plan["after"], plan["offer_after"] = fill(texts["gemma"], fields), line, offer
        else:
            plan["fixed"] = line + (" " + self.next_offer() if offer else "")
        return plan

    def picture_review(self, lines: list, pic: dict):
        """The review at the end of a picture (REVIEW_ASK): {"heard": the child's sentences, "better": [{"text",
        "new": indexes of new or changed words}], "same": no change, "left_out": sentences that failed a check}.
        None if Gemma's answer is unusable or no sentence passes the checks. The journal gets counts only."""
        heard, personal = [], []
        for line in lines:
            found = personal_words(line, self.profile["name"])  # K-D8, as for Toffee's replies
            for s in split_parts(line):
                s = " ".join(s.split())
                heard.append(s if s[-1] in ".!?" else s + ".")
                personal.append(found)
        numbered = "\n".join(f"{n}. {s}" for n, s in enumerate(heard, 1))
        got = ask_json(REVIEW_ASK.format(title=pic["title"]) + REVIEW_FORMAT + "\n\n" + numbered, self.config,
                       "picture review").get("sentences")
        if not isinstance(got, list) or len(got) != len(heard):
            print(f"web: picture review not shown: {len(got) if isinstance(got, list) else 'no'} sentences back for "
                  f"{len(heard)}", file=sys.stderr, flush=True)
            return None
        safe = {w for t in pic["things"] for phrase in t["words"] for w in words_of(phrase)}  # the picture's words
        safe |= {norm(w) for w in REVIEW_NOT_PERSONAL}
        better, left_out, same = [], 0, True
        for h, b, found in zip(heard, got, personal):
            b = " ".join(NOISE.sub("", re.sub(r"^\s*\d+[.)]\s*", "", b)).replace('"', "").split()) if isinstance(b, str) else ""
            words = set(words_of(b))
            if (not re.search(r"[A-Za-z]", b) or not review_keeps_ideas(h, b) or BAD_WORDS & words
                    or (found - safe) & words or re.search(r"\d{3,}", b)):
                left_out += 1
                continue
            b = say_numbers(b) + ("" if b[-1] in ".!?" else ".")
            new, changed = changed_words(h, b)
            same = same and not changed
            better.append({"text": b, "new": new})
        if not better:
            print(f"web: picture review not shown: all {left_out} sentences failed a check", file=sys.stderr, flush=True)
            return None
        return {"heard": heard, "better": better, "same": same and not left_out, "left_out": left_out}

    def plan(self, heard: str) -> dict:
        """Decide what this turn does, and update the game state. Returns block (an extra instruction for Gemma
        this turn), fixed (a reply without Gemma), offer_after (offer the next game after the reply), game (the game
        this turn belongs to), answer (the kind of answer to an offer), secret (a word Toffee must not say) and
        no_question (a "give" turn: the code removes any question from the reply)."""
        plan = {"block": "", "fixed": "", "offer_after": False, "game": "", "answer": "", "secret": "",
                "no_question": False, "after": "", "picture": None, "review": None}
        offered, named = self.offer, game_named(heard, bool(self.offer))
        in_picture = bool(self.game) and self.game["id"] == "picture"
        if named and in_picture and not re.search(r"\b(game|let'?s play)\b", heard, re.I):
            named = ""  # "the silly dog wants to play" describes the picture; it does not ask for a game
        if (not named and PICTURE_WISH.search(heard) and (offered or PLAY_WISH.search(heard))
                and self.pictures_open()):
            named = "picture"
        if offered:
            self.offer = ""
            kind = "named" if named and not DONT_WANT.search(heard) else answer_kind(heard)
            plan["answer"] = kind
            if kind == "empty":
                self.offer = offered
                plan["fixed"] = (f"I did not hear you, {self.fields['child']}. "
                                 + fill(self.activity_text(offered, "offer"), self.fields))
                return plan
            if kind == "another":
                plan["fixed"] = "Okay! " + self.next_offer()
                return plan
            if kind == "no":
                self.free_turns = 0
                key = "no_game_open" if self.profile["level"] in ("stretching", "confident") else "no_game_choices"
                plan["block"] = fill(self.games[key], self.fields)
                return plan
            if kind in ("yes", "named"):
                if (named or offered) == "picture" and not self.pictures_open():  # approval taken back since Start
                    plan["fixed"] = self.pictures["texts"]["no_picture"] + " " + self.next_offer()
                    return plan
                self.start_game(named or offered)
            else:  # "other": the child talks about something else
                self.free_turns = 0
        elif named and not (self.game and self.game["id"] == named):
            self.start_game(named)
        elif self.game and not in_picture and len(heard.split()) <= 5 and STOP_GAME.search(heard):
            plan["game"], self.game = self.game["id"], None
            plan["block"], plan["offer_after"] = fill(self.games["end_game"], self.fields), True
            return plan
        if self.game:
            return self.picture_turn(heard, plan) if self.game["id"] == "picture" else self.game_turn(heard, plan)
        self.free_turns += 1
        if self.free_turns >= FREE_TURNS:
            plan["block"], plan["offer_after"] = fill(self.games["before_offer"], self.fields), True
        elif heard and self.free_turns % GIVE_EVERY == 0:
            plan["block"], plan["no_question"] = fill(self.games["give_turn"], self.fields), True
        return plan

    def game_turn(self, heard: str, plan: dict) -> dict:
        game = self.game
        plan["game"] = game["id"]
        if game["turns"] >= GAME_TURNS:
            self.game = None
            plan["block"], plan["offer_after"] = fill(self.games["end_game"], self.fields), True
            return plan
        start = game["turns"] == 0
        game["turns"] += 1
        if game["id"] != "guess":
            plan["block"] = self.game_text("rules") + ("\n" + self.game_text("start") if start else "")
            return plan
        if game["phase"] == "toffee" and not start and self.secret_in(heard):
            game["phase"], plan["block"] = "child", self.game_text("solved")
        elif game["phase"] == "toffee" and game["clues"] >= GUESS_CLUES:
            game["phase"], plan["block"] = "child", self.game_text("gave_up")
        elif game["phase"] == "toffee":
            game["clues"] += 1
            plan["block"] = self.game_text("rules") + ("\n" + self.game_text("start") if start else "")
            plan["secret"] = game["items"][0]
        else:
            plan["block"] = self.game_text("child_turn")
        return plan

    # --- greeting, start and end ------------------------------------------------------------
    def greeting(self, created: bool) -> str:
        p, c = self.profile, self.config
        if created:
            return f"Hi {p['name']}! I am {c['character']}, {c['about']}. What is your favourite animal?"
        offer = self.next_offer()
        if p.get("next_topic"):
            return f"Hi {p['name']}! I missed you! Last time we talked about {p['next_topic']}. {offer}"
        last = p.get("last_game") or {}
        if last.get("id") in self.games["games"] or (last.get("id") == "picture" and self.pictures):
            said = fill(self.activity_text(last["id"], "last_time"), {**self.fields, "item": last.get("item", "")})
            return f"Hi {p['name']}! I missed you! {said} {offer}"
        return f"Hi {p['name']}! Welcome back! {offer}"

    def start(self, req: dict) -> dict:
        with self.lock:
            if self.state == "on":
                if self.profile and clean_name(req.get("name")).lower() == self.profile["name"].lower():
                    return {"state": "on", "note": "already running", "profile": self.public_profile()}
                raise TalkerError(409, "Toffee is talking with another child. Press End first.")
            profile, created = self.profiles.get_or_create(req)  # checks the form before any GPU work
            level = level_info(profile["level"])
            if level is None:
                raise TalkerError(400, f"Please choose an English level for {profile['name']}: long press the name.")
            try:  # before GPU work: a broken profile field stops here (K-D22)
                self.star_level, star_from = star_level(profile)
            except TypeError as e:
                raise TalkerError(500, "could not start: the profile's level_ratings field is broken") from e
            free, _, big = gpu_state()
            if big or free < NEED_FREE_MIB:
                raise TalkerError(409, "Not now: the computer is busy with other work. Please try later.")
            t0 = time.perf_counter()
            self.state = "starting"
            try:
                RUN.mkdir(exist_ok=True)
                env = {"HF_HUB_OFFLINE": "1", "PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(Path.home())}
                for name, py, script, args in (("stt", PY_STT, "stt_service.py", [self.config["whisper_model"]]),
                                               ("tts", PY_TTS, "tts_service.py", [])):
                    out = (RUN / f"{name}.log").open("a", encoding="utf-8")
                    self.procs[name] = subprocess.Popen([str(py), str(HERE / script), *args], cwd=HERE, env=env,
                                                        stdout=out, stderr=subprocess.STDOUT)
                http_json(OLLAMA + "/api/generate", {"model": self.config["llm_model"], "keep_alive": "30m"}, timeout=120)
                for name, url in (("stt", STT), ("tts", TTS)):
                    self.wait_ready(name, url, t0)
            except (TalkerError, OSError) as e:
                self.stop_all()
                self.state = "off"
                raise TalkerError(500, f"could not start: {e}") from e
            # After the models load, any failure frees them again and goes back to "off" (K-D5), so Toffee never
            # stays "starting" with the GPU full.
            try:
                self.talk = None
                self.profile = profile
                self.reset_talk()
                ideas = pick_ideas(profile)
                fields = {**{k: str(v) for k, v in self.config.items() if isinstance(v, (str, int))},
                          **{"child": profile["name"], "age": str(profile["age"]),
                             "level": level[1], "grown_ups": profile["grown_ups"],
                             "topic_ideas": ", ".join(ideas),
                             "past_topics": ", ".join(profile.get("past_topics") or []) or "nothing yet"}}
                self.system = fill(self.persona, fields)
                last = profile.get("next_topic") or ""
                self.fields = {"child": profile["name"], "character": self.config["character"],
                               "animal": self.config["animal"], "choice_a": last or ideas[0],
                               "choice_b": ideas[1] if last else ideas[2]}
                self.deck = self.shuffled(avoid=profile.get("first_game", ""))
                profile["first_game"] = self.deck[0]
                if self.pictures_open():  # a new picture comes first (K-D23)
                    self.deck.insert(0, "picture")
                # Read before this session's talk file exists, so the last 3 files are earlier sessions.
                self.asked_before = [(question_words(q), q) for q in past_questions(profile["name"], self.config["character"])]
                bonus, today = 0, date.today().isoformat()
                if today not in profile["days"]:
                    profile["days"].append(today)
                    if len(profile["days"]) > 1:  # coming back on a new day
                        bonus = NEW_DAY_STARS
                        profile["stars"] += bonus
                self.today = {"turns": 0, "words": 0, "stars": bonus, "stickers": []}
                greeting = self.greeting(created)
                self.history = [{"role": "assistant", "content": greeting}]
                self.talk = TalkFile(profile["name"], self.config["character"])
                self.talk.said(self.config["character"], greeting)
                self.profiles.save()
                greet = self.speak(greeting, "happy")
                self.last_turn = self.started = time.monotonic()
                self.state, self.empty_streak, self.prev_support = "on", 0, False
                start_ms = round((time.perf_counter() - t0) * 1000)
                log_line({"kind": "start", "start_ms": start_ms, "new_profile": created, "day_bonus": bonus,
                          "star_level": self.star_level, "star_from": star_from,
                          "offer": bool(self.offer), "next_topic": bool(last), "questions_before": len(self.asked_before)})
                return {"state": "on", "start_ms": start_ms, "profile": self.public_profile(), "greet": greet,
                        "stars_added": bonus}
            except (TalkerError, OSError, LookupError, TypeError, ValueError, AttributeError) as e:
                self.stop_all()
                if self.talk is not None:
                    self.talk.write("# end (start failed)")
                self.state, self.profile, self.talk = "off", None, None
                what = f"{type(e).__name__}: {e}" if isinstance(e, TalkerError) else type(e).__name__  # no profile text
                print(f"web: start failed after the models loaded: {what}", file=sys.stderr, flush=True)
                if isinstance(e, TalkerError):
                    raise
                raise TalkerError(500, f"could not start: {type(e).__name__}") from e

    def wait_ready(self, name: str, url: str, t0: float) -> None:
        while time.perf_counter() - t0 < START_TIMEOUT_S:
            proc = self.procs[name]
            if proc.poll() is not None:
                raise TalkerError(500, f"{name} service stopped (exit {proc.returncode}); see talker/run/{name}.log")
            try:
                http_json(url + "/health", timeout=2)
                return
            except TalkerError:
                time.sleep(0.5)
        raise TalkerError(504, f"{name} service not ready after {START_TIMEOUT_S} s")

    def stop_all(self) -> None:
        for name, proc in list(self.procs.items()):
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        self.procs = {}
        try:
            http_json(OLLAMA + "/api/generate", {"model": self.config["llm_model"], "keep_alive": 0}, timeout=30)
        except TalkerError as e:
            print(f"web: Gemma unload: {e}", file=sys.stderr, flush=True)

    def topics_now(self) -> tuple:
        """(topics, last topic) of this session's free talk. Gemma is asked again only when the talk has grown."""
        if not self.topic_lines:
            return [], ""
        if not self.topics_done or self.topics_done[0] != len(self.topic_lines):
            self.topics_done = (len(self.topic_lines), session_topics(self.topic_lines, self.config, self.personal))
        return self.topics_done[1]

    def hurt_near_end(self) -> bool:
        return self.child_turns - self.last_hurt <= HURT_NEAR_END

    def update_level(self) -> tuple:
        """Rate this session's English (K-D20); keep the rating, and a suggestion when the last RATINGS_AGREE
        ratings agree on another level: one step toward it. Returns (rating or None, a new suggestion: bool)."""
        p = self.profile
        if len(self.rate_lines) < RATE_MIN_LINES:
            return None, False
        rating = rate_level(self.rate_lines[-40:], self.config)
        if rating is None:
            return None, False
        p["level_ratings"] = (p.get("level_ratings", []) + [rating])[-RATINGS_KEPT:]
        last, order = p["level_ratings"][-RATINGS_AGREE:], list(LEVELS)
        now = order.index(p["level"]) + 1 if p["level"] in LEVELS else None
        suggestion = ""
        if len(last) == RATINGS_AGREE and len(set(last)) == 1 and last[0] != now:
            suggestion = order[last[0] - 1] if now is None else order[now + (1 if last[0] > now else -1) - 1]
        new = bool(suggestion) and suggestion != p.get("level_suggestion")
        p["level_suggestion"] = suggestion
        return rating, new

    def end(self, reason: str) -> dict:
        with self.lock:
            if self.state == "off":
                return {"state": "off", "note": "was not running"}
            self.state = "stopping"
            t0 = time.perf_counter()
            summary = None
            talk_saved = None
            if self.talk:
                self.talk.write(f"# end ({reason})")
                talk_saved = not self.talk.failed
            topics_saved, rating, suggested, game = 0, None, False, None
            if self.profile:
                p = self.profile
                p["sessions"] += 1
                topics, last = self.topics_now()  # before stop_all(): Gemma is still loaded
                remember_topics(p, topics)
                topics_saved = len(topics)
                if self.bye_topic is not None:
                    last = self.bye_topic  # what the child heard in the goodbye
                elif isinstance(self.last_part, dict):  # the session ended in a game: next time, greet with the game
                    last, game = "", self.last_part
                if self.hurt_near_end():
                    last, game = "", None
                if self.child_turns:  # the child spoke: next time's greeting follows this session
                    p["next_topic"], p["last_game"] = last, game
                rating, suggested = self.update_level()
                try:
                    self.profiles.save()
                except OSError as e:
                    print(f"web: cannot save profiles: {e}", file=sys.stderr, flush=True)
                sug = p.get("level_suggestion") or ""
                summary = {"name": p["name"], **self.today, "stars_total": p["stars"], "next_topic": p["next_topic"],
                           "level_suggestion": LEVELS[sug][0] if sug in LEVELS else ""}
            self.stop_all()
            self.history, self.audio, self.profile, self.system, self.talk = [], {}, None, "", None
            self.reset_talk()
            freed = False
            while time.perf_counter() - t0 < RELEASE_TIMEOUT_S:
                try:
                    loaded = http_json(OLLAMA + "/api/ps", timeout=5).get("models", [])
                except TalkerError:
                    loaded = ["?"]
                if not loaded and gpu_state()[2] == 0:
                    freed = True
                    break
                time.sleep(0.5)
            self.state = "off"
            used = gpu_state()[1]
            log_line({"kind": "end", "reason": reason, "end_ms": round((time.perf_counter() - t0) * 1000),
                      "gpu_used_mib": used, "gpu_freed": freed, "talk_saved": talk_saved, "topics_saved": topics_saved,
                      "next_topic": bool(summary and summary["next_topic"]),
                      "last_game": bool(game), "level_rating": rating,
                      "level_suggested": suggested})
            return {"state": "off", "gpu_used_mib": used, "gpu_freed": freed, "summary": summary}

    def idle_watch(self) -> None:
        while True:
            time.sleep(20)
            if self.state == "on" and time.monotonic() - self.last_turn > 60 * self.config["idle_minutes"]:
                self.end("idle")

    # --- one turn ------------------------------------------------------------------
    def ask(self, messages: list, note: str = "") -> str:
        """Gemma's reply; `note` is one more instruction for this call only."""
        if note:
            messages = [{"role": "system", "content": messages[0]["content"] + "\n\n" + note}] + messages[1:]
        out = http_json(OLLAMA + "/api/chat", {"model": self.config["llm_model"], "messages": messages,
                                               "stream": False, "think": False, "keep_alive": "30m",
                                               "options": LLM_OPTIONS}, timeout=60)
        return out.get("message", {}).get("content", "")

    def more_checks(self, reply: str, heard: str, messages: list, plan: dict) -> tuple:
        """The checks after check_reply: the guessing game's secret, repeated questions, repeated openers.
        Each may ask Gemma once more. Returns (reply, names of the checks that acted)."""
        acted, name = [], self.profile["name"]
        if plan["secret"] and self.secret_in(reply):
            reply = check_reply(self.ask(messages, f'Do not say the word "{plan["secret"]}": it is the secret.'),
                                heard, name)[0]
            acted.append("secret said: asked again")
            if self.secret_in(reply):
                reply = " ".join(s for s in split_parts(reply) if not self.secret_in(s)) or "Can you guess? What is it?"
                acted.append("secret sentence dropped")
        if not plan["game"] and not plan["block"] and heard and not UNSURE_REPLY.search(reply):
            earlier = self.asked + self.asked_before
            old = next((o for q in questions_in(reply) for w, o in earlier if near(question_words(q), w)), "")
            if old:
                reply = check_reply(self.ask(messages, f'You asked this before: "{old}" Do not ask it again. '
                                                       "Ask about something new."), heard, name)[0]
                acted.append("repeated question: asked again")
                again = [q for q in questions_in(reply) if any(near(question_words(q), w) for w, _ in earlier)]
                kept = " ".join(s for s in split_parts(reply) if s not in again)
                if again and re.search(r"[A-Za-z]", kept):
                    reply = kept
                    acted.append("repeated question dropped")
        parts = split_parts(reply)
        if len(parts) > 1 and len(parts[0].split()) <= 3 and not parts[0].endswith("?"):
            opener = " ".join(words_of(parts[0]))
            if opener in self.openers:
                reply = " ".join(parts[1:])
                acted.append("repeated opener dropped")
            else:
                self.openers = (self.openers + [opener])[-OPENERS_KEPT:]
        return reply, acted

    def turn(self, audio: bytes, ctype: str) -> dict:
        if self.state != "on":
            raise TalkerError(409, "Press Start first.")
        with self.turn_lock:
            p, talk = self.profile, self.talk  # End may clear them while this turn runs
            t0 = time.perf_counter()
            stt = http_json(STT + "/transcribe", raw=audio, ctype=ctype or "application/octet-stream", timeout=30)
            heard = stt.get("text", "").strip()
            said = heard if heard else "(nothing was heard)"
            words = len(heard.split())
            self.child_turns += 1 if heard else 0
            t1 = time.perf_counter()
            time_up = time.monotonic() - self.started >= 60 * self.config["session_minutes"]
            raw, acted, hurt = "", [], False
            plan = {"block": "", "fixed": "", "offer_after": False, "game": "", "answer": "", "secret": "",
                    "no_question": False, "after": "", "picture": None, "review": None}
            if time_up:  # K-D13: a playful goodbye, then the page ends the session
                if self.bye_topic is None:
                    self.bye_topic = "" if self.hurt_near_end() else self.topics_now()[1]
                acted, feeling = ["time up: goodbye"], "gentle"
                reply = (BYE.format(name=p["name"], topic=self.bye_topic) if self.bye_topic
                         else BYE_PLAIN.format(name=p["name"]))
            else:
                plan = self.plan(heard)
                if plan["fixed"]:
                    reply, feeling = plan["fixed"], "happy" if heard else "curious"
                else:
                    system = self.system + ("\n\n" + plan["block"] if plan["block"] else "")
                    messages = [{"role": "system", "content": system}] + self.history[-HISTORY_MESSAGES:] + \
                               [{"role": "user", "content": said}]
                    raw = self.ask(messages)
                    reply, acted = check_reply(raw, heard, p["name"])
                    reply, more = self.more_checks(reply, heard, messages, plan)
                    acted += more
                    feeling = pick_feeling(reply)
                    if plan["game"] and feeling != "gentle" and len(reply.split()) > GAME_MAX_WORDS:
                        reply = shorten(reply, GAME_MAX_WORDS)
                        acted.append("long game reply shortened")
                    hurt = HURT_REPLY.search(reply) is not None
                    if hurt:  # a hurt, scared or sad child: no game and no offer now
                        self.last_hurt, self.game, self.offer, self.free_turns = self.child_turns, None, "", 0
                        plan["offer_after"] = False
                        if plan["picture"]:
                            plan["picture"]["end"] = True
                    if feeling == "gentle":  # sorry, grown-up, trust: never a game offer or a dropped question after it
                        plan["offer_after"] = plan["no_question"] = False
                    if plan["no_question"] and not hurt and not UNSURE_REPLY.search(reply):
                        kept = drop_questions(reply)  # a "give" turn; a reply to hurt or to unclear words keeps its question
                        if kept != reply and re.search(r"[A-Za-z]", kept):
                            reply = kept
                            acted.append("give turn: question dropped")
                        if "?" not in reply and not INVITE.search(reply):
                            reply += " " + INVITES[self.child_turns % len(INVITES)]
                            acted.append("give turn: invitation added")
                    if plan["after"] and feeling != "gentle":  # picture talk: Gemma's line, then code's (K-D23)
                        reply = ((drop_questions(reply) or "") + " " + plan["after"]).strip()
                        acted.append("picture: line added")
                    if not plan["game"] and not plan["offer_after"]:  # free talk: Toffee's questions, for the repeat check
                        self.asked += [(question_words(q), q) for q in questions_in(reply)]
                    if plan["offer_after"]:  # Gemma's questions go; the offer is the one question
                        reply = (drop_questions(reply) or "That was fun!") + " " + self.next_offer()
            t2 = time.perf_counter()
            spoken, parts, review = reply, None, None
            if plan["review"] and feeling != "gentle" and not hurt:  # the picture ended: the review, then the offer
                review = self.picture_review(plan["review"]["lines"], self.pictures["pictures"][plan["review"]["picture"]])
                offer = self.next_offer()
                if review:
                    intro = self.picture_line("review_same" if review["same"] else "review_intro", self.fields)
                    head = split_parts(say_numbers(f"{reply} {intro}"))
                    parts = head + [b["text"] for b in review["better"]] + split_parts(say_numbers(offer))
                    review["first"] = len(head)  # parts[first:first + len(better)] are the corrected sentences
                    spoken = " ".join(parts)
                else:
                    spoken = f"{reply} {offer}"
                reply = f"{reply} {offer}"  # the history keeps the offer, not the corrected sentences
            t3 = time.perf_counter()
            self.history += [{"role": "user", "content": said}, {"role": "assistant", "content": reply}]
            self.empty_streak = 0 if heard else self.empty_streak + 1
            support = needs_words(heard, self.empty_streak)

            # Stars and stickers reward effort, never correctness (K-D12).
            brave = self.prev_support and words >= 3
            self.prev_support = support
            added = 1 if words >= STAR_WORDS[self.star_level] else 0  # K-D22
            before = p["stars"]
            p["stars"] += added
            p["turns"] += 1 if words else 0
            p["words"] += words
            self.today["turns"] += 1 if words else 0
            self.today["words"] += words
            self.today["stars"] += added
            new = [(sid, title) for sid, title, test in STICKERS
                   if sid not in p["stickers"] and test(p, {"words": words, "brave": brave})]
            p["stickers"] += [sid for sid, _ in new]
            self.today["stickers"] += [title for _, title in new]
            celebrate = p["stars"] // STARS_PER_CELEBRATION > before // STARS_PER_CELEBRATION
            try:
                self.profiles.save()
            except OSError as e:
                print(f"web: cannot save profiles: {e}", file=sys.stderr, flush=True)

            # Toffee never says stars or stickers (K-D22): the page shows them. No confetti or sticker note right
            # after a gentle reply (hurt, scared or sad child): they wait for the next turn that is not gentle.
            fanfare, shown = celebrate or self.held_celebrate, self.held_stickers + [title for _, title in new]
            held = feeling == "gentle" and (fanfare or bool(shown))
            self.held_celebrate, self.held_stickers = (fanfare, shown) if feeling == "gentle" else (False, [])
            if feeling == "gentle":
                fanfare, shown = False, []
            if talk:
                talk.said(p["name"], heard or "(nothing heard)")
                talk.said(self.config["character"], spoken)
            self.personal |= personal_words(heard, p["name"])
            free_talk = not time_up and not plan["game"] and not plan["fixed"] and plan["answer"] in ("", "other")
            if free_talk and for_topics(heard, reply, feeling):  # never games, hurt, scared, sad or unclear turns
                self.topic_lines += [f"Child: {heard}", f"{self.config['character']}: {reply}"]
                self.last_part = "talk"
            elif heard and plan["game"] and self.game_items:
                self.last_part = {"id": plan["game"], "item": self.game_items[0]}
            if heard and not time_up and plan["game"] in ("", "teach", "story", "picture") and plan["answer"] in ("", "other"):
                self.rate_lines.append(heard)
            voice = self.speak(spoken, feeling, parts)
            self.last_turn = time.monotonic()
            numbers = {"stt_ms": stt.get("stt_ms"), "stt_total_ms": round((t1 - t0) * 1000),
                       "llm_ms": round((t2 - t1) * 1000), "audio_s": stt.get("audio_s"),
                       "heard_words": words, "reply_words": len(spoken.split()), "raw_words": len(raw.split())}
            review_log = None if not plan["review"] else "not shown" if not review else {
                "sentences": len(review["heard"]), "read": len(review["better"]), "left_out": review["left_out"],
                "changed": sum(len(b["new"]) for b in review["better"]), "ms": round((t3 - t2) * 1000)}
            log_line({"kind": "turn", "id": voice["id"], "feeling": feeling, "checks": acted,
                      "parts": len(voice["parts"]), "support": support, "stars_added": added,
                      "celebrate": celebrate, "new_stickers": len(new), "fanfare_held": held, "bye": time_up,
                      "game": plan["game"], "answer": plan["answer"], "offer": bool(self.offer), "give": plan["no_question"],
                      "question": bool(questions_in(reply)), "picture": plan["picture"], "review": review_log,
                      **numbers})
            return {**voice, "heard": heard, "reply": spoken, "feeling": feeling, "support": support,
                    "stars_added": added, "stars_total": p["stars"], "celebrate": fanfare,
                    "new_stickers": shown, "bye": time_up, "picture": plan["picture"], "review": review, **numbers}


class Handler(BaseHTTPRequestHandler):
    session: Session = None

    def send_json(self, status: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.log_message("page left before the answer")

    def body(self, limit: int) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as e:
            raise TalkerError(400, "Content-Length is not a number") from e
        if length > limit:
            raise TalkerError(413, f"too large: {length} bytes")
        data = self.rfile.read(length) if length else b""
        if len(data) != length:
            raise TalkerError(400, "upload ended early")
        return data

    def json_body(self) -> dict:
        raw = self.body(4096)
        try:
            obj = json.loads(raw) if raw else {}
        except json.JSONDecodeError as e:
            raise TalkerError(400, "body is not valid JSON") from e
        if not isinstance(obj, dict):
            raise TalkerError(400, "body must be a JSON object")
        return obj

    def do_GET(self):
        try:
            if self.path in ("/", "/index.html"):
                page = PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(page)
            elif self.path in STATIC:
                data = (HERE / "static" / self.path.lstrip("/")).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", STATIC[self.path])
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "max-age=86400")
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/pictures":  # the parent's page: approve pictures (K-D23)
                page = PICTURES_PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(page)
            elif self.path == "/pictures.json":
                s = self.session
                pics = s.pictures["pictures"] if s.pictures else {}
                self.send_json(200, {"pictures": [{"id": pid, "title": pic["title"], "things": pic["counted"],
                                                   "approved": pid in s.approved} for pid, pic in pics.items()]})
            elif self.path.startswith("/picture/"):
                s = self.session
                pic = s.pictures["pictures"].get(self.path[len("/picture/"):]) if s.pictures else None
                if pic is None:
                    raise TalkerError(404, "no such picture")
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml")
                self.send_header("Content-Length", str(len(pic["bytes"])))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'")
                self.end_headers()
                self.wfile.write(pic["bytes"])
            elif self.path == "/status":
                s = self.session
                self.send_json(200, {"state": s.state, "character": s.config["character"],
                                     "child": s.profile["name"] if s.profile else None})
            elif self.path == "/profiles":
                self.send_json(200, {"profiles": self.session.profiles.listing(),
                                     "levels": [{"id": k, "label": v[0]} for k, v in LEVELS.items()]})
            elif self.path.startswith("/profile?"):
                name = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("name", [""])[0]
                self.send_json(200, self.session.profiles.details(name))
            elif self.path.startswith("/audio/"):
                m = re.fullmatch(r"/audio/([0-9a-f]{12})/(\d{1,3})(/mouth)?", self.path)  # a long review: 100+ parts
                audio = self.session.audio.get(m.group(1)) if m else None
                if audio is None:
                    raise TalkerError(404, "no such audio")
                if m.group(3):  # the loudness track for the page's mouth
                    self.send_json(200, {"frame_ms": MOUTH_FRAME_MS, "levels": audio.get_mouth(int(m.group(2)))})
                    return
                data = audio.get(int(m.group(2)))
                self.send_response(200)
                self.send_header("Content-Type", "audio/ogg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    self.log_message("page stopped the audio early")
            else:
                raise TalkerError(404, f"no such page: {self.path}")
        except TalkerError as e:
            self.send_json(e.status, {"error": str(e)})
        except OSError as e:
            self.send_json(500, {"error": f"cannot read the page: {e}"})

    def do_POST(self):
        try:
            if self.path == "/start":
                self.send_json(200, self.session.start(self.json_body()))
            elif self.path == "/end":
                self.send_json(200, self.session.end("button"))
            elif self.path == "/delete":
                name = clean_name(self.json_body().get("name"))
                s = self.session
                with s.lock:
                    if s.profile and s.profile["name"].lower() == name.lower():
                        raise TalkerError(409, f"{name} is talking with Toffee now. Press End first.")
                    folder = talk_dir(s.profiles.find(name)["name"])  # 404 first if there is no such child
                    try:
                        if folder.parent == TALKS and folder.exists():
                            shutil.rmtree(folder)
                    except OSError as e:
                        raise TalkerError(500, f"Could not delete the saved talks ({e.strerror}). "
                                               "The profile is kept. Please try again.") from e
                    s.profiles.delete(name)
                log_line({"kind": "profile deleted"})
                self.send_json(200, {"ok": True})
            elif self.path == "/level":
                req = self.json_body()
                name, level = clean_name(req.get("name")), req.get("level")
                s = self.session
                with s.lock:  # the new level applies from the next Start, so not during this child's session
                    if s.profile and s.profile["name"].lower() == name.lower():
                        raise TalkerError(409, f"{name} is talking with Toffee now. Press End first.")
                    suggested = s.profiles.find(name).get("level_suggestion")
                    s.profiles.set_level(name, level)
                log_line({"kind": "level changed", "as_suggested": bool(suggested) and suggested == level})
                self.send_json(200, {"ok": True, "level": level, "label": LEVELS[level][0]})
            elif self.path == "/level_keep":
                name = clean_name(self.json_body().get("name"))
                s = self.session
                with s.lock:
                    if s.profile and s.profile["name"].lower() == name.lower():
                        raise TalkerError(409, f"{name} is talking with Toffee now. Press End first.")
                    s.profiles.keep_level(name)
                log_line({"kind": "level suggestion kept"})
                self.send_json(200, {"ok": True})
            elif self.path == "/pictures/approve":
                req = self.json_body()
                s, pid, yes = self.session, req.get("id"), req.get("approved")
                if not s.pictures or pid not in s.pictures["pictures"] or not isinstance(yes, bool):
                    raise TalkerError(400, "need a picture id and approved: true or false")
                with s.lock:
                    new = {k: v for k, v in s.approved.items() if k != pid}
                    if yes:
                        new[pid] = date.today().isoformat()
                    try:
                        save_approved(APPROVED, new)
                    except OSError as e:
                        raise TalkerError(500, f"could not save the approval ({e.strerror})") from e
                    s.approved = new
                log_line({"kind": "picture approval", "picture": pid, "approved": yes})
                self.send_json(200, {"ok": True, "id": pid, "approved": yes})
            elif self.path == "/turn":
                audio = self.body(MAX_UPLOAD)
                if not audio:
                    raise TalkerError(400, "empty recording")
                self.send_json(200, self.session.turn(audio, self.headers.get("Content-Type", "")))
            elif self.path == "/log":
                entry = self.json_body()
                numbers = {k: round(float(v), 1) for k, v in entry.items()
                           if k in LOG_NUMBERS and isinstance(v, (int, float)) and not isinstance(v, bool)}
                if not numbers:
                    raise TalkerError(400, f"no known numbers; known: {sorted(LOG_NUMBERS)}")
                log_line({"kind": "page", **numbers})
                self.send_json(200, {"ok": True})
            else:
                raise TalkerError(404, f"no such endpoint: {self.path}")
        except TalkerError as e:
            self.log_message("error %d: %s", e.status, e)
            self.send_json(e.status, {"error": str(e)})


def main() -> int:
    try:
        config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
        persona = (HERE / "persona.txt").read_text(encoding="utf-8")
        for key in ("character", "animal", "about", "whisper_model", "llm_model", "idle_minutes", "session_minutes"):
            if key not in config:
                raise KeyError(key)
        unknown = unknown_fields(persona, config)
        if unknown:
            raise KeyError(f"persona.txt has fields that nothing fills: {sorted(unknown)}")
        for path in (PY_STT, PY_TTS, PAGE):
            if not path.exists():
                raise FileNotFoundError(path)
        games = load_games(GAMES_FILE)
        pictures, approved = load_pictures(PICTURES_FILE), load_approved(APPROVED)
        if not PICTURES_PAGE.exists():
            raise FileNotFoundError(PICTURES_PAGE)
        profiles = Profiles(PROFILES)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ProfileError) as e:
        print(f"web: cannot start: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    Handler.session = Session(config, persona, profiles, games, pictures, approved)
    try:
        server = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError as e:
        print(f"web: cannot listen on {HOST}:{PORT}: {e}", file=sys.stderr)
        return 1
    server.daemon_threads = True

    def on_term(signum, frame):  # systemd stops the service with SIGTERM: clean up like Ctrl+C
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    threading.Thread(target=Handler.session.idle_watch, daemon=True).start()
    print(f"web: Toffee on http://{HOST}:{PORT} (stops after {config['idle_minutes']} idle minutes)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if Handler.session.state != "off":
            Handler.session.end("web process stopped")
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
