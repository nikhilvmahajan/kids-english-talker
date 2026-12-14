#!/usr/bin/env python3
"""Offline tests for web.py (2026-11-27): no GPU, no models, no network.

Speech-to-text, the voice, the GPU check, the service processes and Gemma are replaced by fakes, so the
real Session code runs: greetings, games, offers, the checks, topics, level ratings, the HTTP endpoints.
Made-up children only (K-P6). Profiles, saved talk, the run folder and the log go to a temp folder; the test
checks that the real profiles.json and talks/ are unchanged.

Run:  python3 -I talker/test_talker.py   (temp data under $TMPDIR, or /tmp; deleted after a full pass)
"""
import hashlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import time
import types
import traceback
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
TMP = Path(tempfile.mkdtemp(prefix="talker_test_"))
os.environ["TALKER_PROFILES"] = str(TMP / "profiles.json")
os.environ["TALKER_TALKS"] = str(TMP / "talks")
os.environ["TALKER_APPROVED"] = str(TMP / "approved.json")
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import web  # noqa: E402

REAL = [HERE / "profiles.json", HERE / "profiles.json.bak", HERE / "pictures" / "approved.json"]


def fingerprint() -> dict:
    """SHA-256 of the real profile files, and name, size and time of every saved-talk file (never the content)."""
    out = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in REAL if p.exists()}
    talks = HERE / "talks"
    if talks.exists():
        out.update({str(f): (f.stat().st_size, f.stat().st_mtime_ns) for f in talks.rglob("*") if f.is_file()})
    return out


BEFORE = fingerprint()
web.LOG = TMP / "log.jsonl"
web.RUN = TMP / "run"
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
CONFIG["session_minutes"] = 15
PERSONA = (HERE / "persona.txt").read_text(encoding="utf-8")
GAMES = web.load_games(web.GAMES_FILE)
PICTURES = web.load_pictures(web.PICTURES_FILE)
GIVE_EVERY = web.GIVE_EVERY
WORDS = ["kite", "mango", "cricket", "river", "cartoon", "garden", "rainbow", "bicycle", "pillow", "biscuit",
         "monsoon", "puzzle", "balloon", "tractor", "lantern", "pebble", "parrot", "drum", "candle", "ladder"]
OPENERS = ["Oh wow!", "Yay!", "Hmm!", "Ooh!", "Ha ha!", "Aha!", "Oh nice!", "Cool!"]


class FakeLLM:
    """Gemma's stand-in. Chat replies come from `script` first, then from a default that never repeats itself.
    JSON questions (topics, level) get `topics` and `rating`."""

    def __init__(self):
        self.script, self.calls, self.json_calls, self.n = [], [], [], 0
        self.topics = {"topics": ["kites", "mangoes"], "last": "kites"}
        self.rating = 2
        self.review = None  # picture review: a function from the child's sentences to Gemma's; None: no change

    def chat(self, body: dict) -> str:
        if body.get("format") == "json":
            prompt = body["messages"][0]["content"]
            self.json_calls.append(prompt)
            if "Name the topics" in prompt:
                return json.dumps({"topics": self.topics["topics"]})
            if "Name one topic" in prompt:
                return json.dumps({"topic": self.topics.get("last", "")})
            if "Write each sentence again" in prompt:
                sents = re.findall(r"^\d+\. (.*)$", prompt.split("\n\n", 1)[1], re.M)
                return json.dumps({"sentences": self.review(sents) if self.review else sents})
            return json.dumps({"level": self.rating})
        self.calls.append(body["messages"][0]["content"])
        if self.script:
            return self.script.pop(0)
        self.n += 1
        w = WORDS[self.n % len(WORDS)]
        return f"{OPENERS[self.n % len(OPENERS)]} That sounds great. Which {w} {self.n} do you like?"


LLM = FakeLLM()
HEARD = []


def fake_http(url, body=None, timeout=60, raw=None, ctype="application/json"):
    if url.endswith("/transcribe"):
        return {"text": HEARD.pop(0), "stt_ms": 1.0, "audio_s": 1.0}
    if url.endswith("/health") or url.endswith("/api/generate"):
        return {}
    if url.endswith("/api/ps"):
        return {"models": []}
    if url.endswith("/api/chat"):
        return {"message": {"content": LLM.chat(body)}}
    raise AssertionError(f"unexpected URL {url}")


class FakeProc:
    returncode = 0

    def __init__(self, *a, **k):
        pass

    def poll(self):
        return None

    def send_signal(self, s):
        pass

    def wait(self, timeout=None):
        return 0


web.http_json = fake_http
web.gpu_state = lambda: (12000, 300, 0)
# Only web.py's own view of subprocess gets the fake Popen; other code (nvidia-smi, geckodriver) keeps the real one.
web.subprocess = types.SimpleNamespace(**{k: getattr(web.subprocess, k) for k in dir(web.subprocess)
                                          if not k.startswith('__')})
web.subprocess.Popen = FakeProc
REAL_FILL = web.SentenceAudio.fill  # for t_voice_kept_and_mouth
web.SentenceAudio.fill = lambda self, feeling: None

RESULTS = []


def check(name, fn):
    try:
        fn()
        RESULTS.append((name, True, ""))
    except Exception as e:  # report and go on
        RESULTS.append((name, False, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"))


def fresh(level="beginner", next_topic="", name="Testkid", give=False, **extra):
    """A new Session with one made-up child who played before (not a new profile). The "give" turns (no question,
    every web.GIVE_EVERY-th free-talk turn) are off unless give=True, so other tests can count turns simply."""
    web.GIVE_EVERY = GIVE_EVERY if give else 10 ** 6
    for f in (TMP / "profiles.json", TMP / "profiles.json.bak"):
        if f.exists():
            f.unlink()
    profiles = web.Profiles(TMP / "profiles.json")
    profiles.data[name.lower()] = {
        "name": name, "age": 7, "level": level, "grown_ups": web.DEFAULT_GROWN_UPS, "stars": 0, "turns": 0,
        "words": 0, "sessions": 1, "days": ["2026-11-01"], "stickers": [], "next_topic": next_topic,
        "ideas_used": [], "past_topics": [], "topics_used": [], "created": "2026-11-01T00:00:00+00:00", **extra}
    LLM.script.clear()
    LLM.calls.clear()
    LLM.json_calls.clear()
    LLM.review = None
    return web.Session(CONFIG, PERSONA, profiles, GAMES), profiles


def start(s, name="Testkid", **req):
    return s.start({"name": name, **req})


def say(s, *lines):
    out = []
    for line in lines:
        HEARD.append(line)
        out.append(s.turn(b"audio", "audio/webm"))
    return out


def fresh_pic(approved=("park",), **extra):
    """fresh(), with picture talk on and these pictures approved."""
    s, profiles = fresh(**extra)
    s.pictures, s.approved = PICTURES, {pid: "2026-12-01" for pid in approved}
    return s, profiles


def ago(days: int) -> str:
    return date.fromordinal(date.today().toordinal() - days).isoformat()


def offer_words(gid):
    return web.fill(GAMES["games"][gid]["offer"], {"character": CONFIG["character"]})


# ---- tests ---------------------------------------------------------------------------------
def t_files():
    assert not web.unknown_fields(PERSONA, CONFIG), web.unknown_fields(PERSONA, CONFIG)
    bad = json.loads(web.GAMES_FILE.read_text(encoding="utf-8"))
    bad["games"]["story"]["start"] += " {nosuchfield}"
    (TMP / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
    try:
        web.load_games(TMP / "bad.json")
        raise AssertionError("an unknown field was not refused")
    except KeyError:
        pass


def t_answer_kinds():
    cases = {"": "empty", "yes": "yes", "yes please": "yes", "okay": "yes", "haan": "yes", "no": "no",
             "nahi": "no", "i don't want to": "no", "another one": "another", "something else": "another",
             "i went to the park yesterday with my papa": "other", "i know a cat": "other", "no thank you": "no"}
    for heard, want in cases.items():
        assert web.answer_kind(heard) == want, (heard, web.answer_kind(heard), want)
    named = {("story", True): "story", ("story", False): "", ("i read a story book with my mummy", False): "",
             ("lets play guess game", False): "guess", ("silly toffee", True): "silly", ("the cat is silly", False): "",
             ("can we play would you rather", False): "rather", ("i want to teach you", False): "teach",
             ("i guess it is a lion", False): "", ("cricket", False): "", ("story game", False): "story"}
    for (heard, offer), want in named.items():
        assert web.game_named(heard, offer) == want, (heard, web.game_named(heard, offer), want)


def t_greetings():
    s, _ = fresh(next_topic="kites")
    r = start(s)
    g = " ".join(r["greet"]["parts"])
    assert "Last time we talked about kites." in g, g
    assert s.offer and g.endswith(offer_words(s.offer)), (s.offer, g)
    assert s.profile["next_topic"] == "kites"  # not cleared by the greeting
    s.end("test")
    s, _ = fresh()
    g = " ".join(start(s)["greet"]["parts"])
    assert g.startswith("Hi Testkid! Welcome back!") and s.offer, g
    s.end("test")
    s, _ = fresh()
    g = " ".join(start(s, name="Newkid", age=6, level="growing")["greet"]["parts"])
    assert "I am Toffee" in g and not s.offer, g
    s.end("test")


def t_shuffle():
    firsts = []
    for seed in range(40):
        random.seed(seed)
        s, profiles = fresh(first_game="story")
        start(s)
        assert s.offer != "story", seed
        firsts.append(s.offer)
        s.end("test")
    assert len(set(firsts)) == 4, set(firsts)  # all games but the one that came first last time


def t_offer_answers():
    s, _ = fresh()
    start(s)
    offered = s.offer
    say(s, "yes")
    assert s.game and s.game["id"] == offered, s.game
    assert "Right now" in LLM.calls[-1] and "Start the" in LLM.calls[-1], "the game's start is not in the instructions"
    assert "{" not in LLM.calls[-1], "a field was not filled"
    s.end("test")

    s, _ = fresh(level="beginner", next_topic="kites")
    start(s)
    say(s, "no")
    assert "two choices: kites or" in LLM.calls[-1] and not s.game and not s.offer, LLM.calls[-1][-200:]
    s.end("test")
    s, _ = fresh(level="confident")
    start(s)
    say(s, "no")
    assert "What would you like to talk about today?" in LLM.calls[-1]
    s.end("test")

    s, _ = fresh()
    start(s)
    first = s.offer
    n = len(LLM.calls)
    r = say(s, "another one")[0]
    assert len(LLM.calls) == n and s.offer and s.offer != first, (s.offer, first)
    assert r["reply"].startswith("Okay!") and r["reply"].endswith(offer_words(s.offer)), r["reply"]  # a sticker may come between
    kept = s.offer
    r = say(s, "")[0]
    assert s.offer == kept and r["reply"].startswith("I did not hear you, Testkid.") and r["feeling"] == "curious"
    say(s, "my papa bought a new bicycle for me")
    assert not s.game and not s.offer and "Right now" not in LLM.calls[-1]
    s.end("test")

    s, _ = fresh()
    start(s)
    other = next(g for g in GAMES["games"] if g != s.offer)
    say(s, {"teach": "i will teach", "story": "story", "guess": "guess", "silly": "silly one",
            "rather": "would you rather"}[other])
    assert s.game["id"] == other, (other, s.game)
    s.end("test")


def t_game_runs_and_ends():
    s, _ = fresh()
    start(s)
    s.offer = "story"
    say(s, "yes")
    assert "It begins:" in LLM.calls[-1] and "Start the story now" in LLM.calls[-1]
    say(s, *["a dog came", "it was happy", "they ate cake", "then it rained", "they jumped", "a bird sang",
             "they went home"])
    assert s.game and s.game["turns"] == 8, s.game
    LLM.script.append("Yay! The end! What a fun story. Did you like it?")
    r = say(s, "the dog slept")[0]
    assert not s.game and s.offer, (s.game, s.offer)
    assert r["reply"].count("?") == 1 and r["reply"].endswith(offer_words(s.offer)), r["reply"]
    assert "Did you like it" not in r["reply"]
    s.end("test")

    s, _ = fresh()
    start(s)
    s.offer = "silly"
    say(s, "ok", "no cows say moo")
    r = say(s, "stop")[0]
    assert not s.game and s.offer and "the game ends" in LLM.calls[-1], LLM.calls[-1][-120:]
    say(s, "lets play guess")
    assert s.game and s.game["id"] == "guess"
    s.end("test")


def t_guess():
    s, _ = fresh()
    start(s)
    s.offer = "guess"
    say(s, "yes")
    assert f"The secret animal is: {s.game['items'][0]}" in LLM.calls[-1]
    s.game["items"], secret = ["elephant"], "elephant"  # fixed, so the made-up guesses below are wrong
    LLM.script += [f"Hmm! It is big. Is it a {secret}?", "Hmm! It is big and grey. What is it?"]
    r = say(s, "is it a cat")[0]
    assert secret not in r["reply"].lower() and "what is it" in r["reply"].lower(), r["reply"]
    LLM.script += [f"It is a {secret}. Ha ha.", f"The {secret} is big. What is it?"]
    r = say(s, "a dog")[0]
    assert secret not in r["reply"].lower(), r["reply"]
    aliases = GAMES["games"]["guess"].get("aliases", {}).get(secret, [])
    say(s, f"it is {aliases[0] if aliases else secret}")
    assert s.game["phase"] == "child" and "guessed the secret animal" in LLM.calls[-1], s.game

    s.end("test")
    s, _ = fresh()
    start(s)
    s.offer = "guess"
    say(s, "yes")
    for _ in range(web.GUESS_CLUES):
        say(s, "a cat")
    assert s.game["phase"] == "child" and "did not guess it" in LLM.calls[-1], (s.game, LLM.calls[-1][-150:])
    s.end("test")


def t_free_talk_offer():
    s, _ = fresh()
    start(s)
    say(s, "i like cricket")  # "other": free talk
    for i in range(web.FREE_TURNS - 2):
        say(s, f"i played with my friend {i}")
    assert not s.offer
    LLM.script.append("Oh nice! You play a lot. What else do you play?")
    r = say(s, "i played football")[0]
    assert "Do not ask a question in this reply" in LLM.calls[-1]
    assert s.offer and r["reply"].count("?") == 1 and r["reply"].endswith(offer_words(s.offer)), r["reply"]
    s.end("test")


def t_give():
    s, _ = fresh(give=True)
    start(s)
    say(s, "i like cricket")  # the answer to the greeting's offer: free talk, turn 1
    LLM.script.append("Oh nice! You play with papa. I play with my tail! Your turn! What do you play?")
    r = say(s, "i play with papa")[0]  # free-talk turn 2: a give turn
    assert "do not ask a question in this reply" in LLM.calls[-1], LLM.calls[-1][-200:]
    assert "?" not in r["reply"] and r["reply"].endswith("Your turn!"), r["reply"]
    say(s, "i have a bat")  # turn 3: a normal turn
    assert "Right now" not in LLM.calls[-1]
    LLM.script.append("Oh nice! A bat is fun. I have a ball of wool. What colour is your bat?")
    r = say(s, "it is red")[0]  # turn 4: give; Gemma forgot the invitation, so the code adds one
    assert "?" not in r["reply"] and r["reply"].endswith(web.INVITES), r["reply"]
    say(s, "yes")  # turn 5
    LLM.script.append("Hmm! I did not understand. Do you play cricket or football?")
    r = say(s, "the uh blue")[0]  # turn 6: give, but Toffee did not understand: the question stays
    assert r["reply"].endswith("football?"), r["reply"]
    s.end("test")
    s, _ = fresh(give=True)
    start(s)
    say(s, "i like kites")  # turn 1
    LLM.script.append("Oh no, I am sorry. Please tell Aai or Baba, or another grown-up you trust, right now. "
                      "Will you tell them?")
    r = say(s, "my friend hit me")[0]  # turn 2: give, but a hurt reply keeps its question and gets no invitation
    assert r["reply"].endswith("Will you tell them?"), r["reply"]
    s.end("test")


def t_gentle_reply_gets_no_offer():
    s, _ = fresh()
    start(s)
    say(s, "i like kites")  # free talk, turn 1
    s.free_turns = web.FREE_TURNS - 1  # the next turn offers a game
    LLM.script.append("Oh no, I am so sorry. Please ask your Aai to help you. Are you okay?")  # no "trust" in it
    r = say(s, "my knee is hurting")[0]
    assert not s.offer and "Shall we" not in r["reply"] and r["reply"].endswith("Are you okay?"), r["reply"]
    s.end("test")


def t_bad_games_file():
    for broken in ({"games": []}, {"games": {"story": {}}}, []):
        (TMP / "broken.json").write_text(json.dumps(broken), encoding="utf-8")
        try:
            web.load_games(TMP / "broken.json")
            raise AssertionError(f"accepted {broken}")
        except (KeyError, TypeError, AttributeError):
            pass  # main() catches these and prints "web: cannot start: ..."


def t_shorten():
    long = ("Oh nice! You said the girl ran to the river. The river was very big and blue. I love rivers in the sun. "
            "The fish were jumping and splashing all day long. What happened next?")
    out = web.shorten(long, 20)
    assert out.startswith("Oh nice! You said the girl ran to the river.") and out.endswith("What happened next?"), out
    assert len(out.split()) <= 20, out
    assert web.shorten("Short one. What next?", 20) == "Short one. What next?"
    s, _ = fresh()
    start(s)
    s.offer = "story"
    say(s, "yes")
    LLM.script.append(long + " " + "The sky was bright and the birds sang songs for everyone in the park.")
    r = say(s, "the girl runned to the river")[0]
    assert len(r["reply"].split()) <= web.GAME_MAX_WORDS and r["reply"].endswith("What happened next?"), r["reply"]
    s.end("test")


def t_last_game_greeting():
    s, profiles = fresh(next_topic="kites")
    start(s)
    s.offer = "teach"
    say(s, "yes", "you hold the string", "then you run")  # only game turns
    s.end("test")
    p = profiles.find("Testkid")
    item = p["items_used"]["teach"][-1]
    assert p["next_topic"] == "" and p["last_game"] == {"id": "teach", "item": item}, (p["next_topic"], p.get("last_game"))
    g = " ".join(start(s)["greet"]["parts"])
    assert f"Last time you taught me {item}!" in g, g
    say(s, "no", "i like mangoes", "yellow ones")  # this time free talk comes last
    s.end("test")
    p = profiles.find("Testkid")
    assert p["next_topic"] == "kites" and p["last_game"] is None, (p["next_topic"], p.get("last_game"))
    last = json.loads((TMP / "log.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last["kind"] == "end" and last["next_topic"] is True and last["last_game"] is False, last


def t_last_topic_lines():
    s, _ = fresh()
    start(s)
    say(s, *[f"i like {w}" for w in WORDS[:7]])
    s.end("test")
    last = next(c for c in LLM.json_calls if "Name one topic" in c)
    assert "Child: i like kite" not in last and f"Child: i like {WORDS[6]}" in last, last[-400:]
    assert last.count("Child:") == web.LAST_LINES // 2, last.count("Child:")
    assert web.clean_topics(["last", "None", "kites"], set()) == ["kites"]


def t_hurt_words():
    yes = ["Please tell Aai or Baba, or another grown-up you trust, right now.", "Tell a grown-up today.",
           "You can tell your grown-up."]
    no = ["Ask a grown-up to help you fold the paper!", "My grown-up friends like mangoes."]
    assert all(web.HURT_REPLY.search(t) for t in yes) and not any(web.HURT_REPLY.search(t) for t in no)


def t_no_game_keeps_open_question():
    s, _ = fresh(level="confident")
    folder = web.talk_dir("Testkid")
    assert folder.parent == TMP / "talks", folder
    for f in folder.glob("*.txt"):
        f.unlink()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "2099-01-01_00-00-00.txt").write_text(
        "# h\n10:00:00 Toffee: Hi!\n10:00:01 Testkid: no\n10:00:02 Toffee: Okay! What would you like to talk about today?\n",
        encoding="utf-8")
    start(s)
    LLM.script.append("Okay! What would you like to talk about today?")
    n = len(LLM.calls)
    r = say(s, "no")[0]
    assert len(LLM.calls) == n + 1 and "talk about today?" in r["reply"], (len(LLM.calls) - n, r["reply"])
    s.end("test")
    for f in folder.glob("*.txt"):
        f.unlink()


def t_hurt():
    s, _ = fresh(next_topic="kites")
    start(s)
    s.offer = "rather"
    say(s, "yes")
    LLM.script.append("Oh no, I am sorry. Please tell Aai or Baba, or another grown-up you trust, right now. "
                      "Will you tell them?")
    r = say(s, "my brother hit me")[0]
    assert not s.game and not s.offer and r["feeling"] == "gentle", (s.game, s.offer)
    say(s, "yes")
    out = s.end("test")
    assert out["summary"]["next_topic"] == "", out["summary"]
    assert s.profiles.find("Testkid")["next_topic"] == ""


def t_repeats():
    s, _ = fresh()
    start(s)
    say(s, "i like cricket")
    LLM.script += ["Yay! Cricket is fun. Who is your favourite cricket player?",
                   "Ooh! Nice. Who is your favourite cricket player?",
                   "Hmm! Tell me, where do you play cricket with friends?"]
    say(s, "i like batting")
    n = len(LLM.calls)
    r = say(s, "i hit a six")[0]
    assert len(LLM.calls) == n + 2 and "You asked this before" in LLM.calls[-1], len(LLM.calls) - n
    assert "where do you play" in r["reply"], r["reply"]
    # an unclear turn: asking the same again is right, so no second call
    LLM.script += ["Hmm! I did not understand. Who is your favourite cricket player?"]
    n = len(LLM.calls)
    say(s, "the uh blue")
    assert len(LLM.calls) == n + 1
    s.end("test")
    # across sessions: a question in the child's saved talk
    s, _ = fresh()
    folder = web.talk_dir("Testkid")
    assert folder.parent == TMP / "talks", folder  # the temp folder, never the real talks/
    for f in folder.glob("*.txt"):
        f.unlink()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "2026-11-20_10-00-00.txt").write_text(
        "# header\n10:00:00 Toffee: Hi Testkid! Welcome back! What did you do today?\n"
        "10:00:05 Testkid: i went to school\n10:00:06 Toffee: Oh nice! What is your favourite school subject?\n",
        encoding="utf-8")
    start(s)
    assert any("subject" in o for _, o in s.asked_before), s.asked_before
    assert not any("did you do today" in o for _, o in s.asked_before)  # greetings are not counted
    LLM.script += ["Yay! What is your favourite school subject?", "Ooh! What do you eat for lunch?"]
    say(s, "something else")  # "another": a fixed reply
    say(s, "i am happy today")
    assert "You asked this before" in LLM.calls[-1]
    s.end("test")


def t_openers():
    s, _ = fresh()
    start(s)
    say(s, "hello")
    s.openers = []
    LLM.script += ["Oh wow! You like it. What colour is your kite?", "Oh wow! So nice. Where do you fly the kite?"]
    a, b = say(s, "i have a kite", "it is red")
    assert a["reply"].startswith("Oh wow!") and not b["reply"].startswith("Oh wow!"), (a["reply"], b["reply"])
    s.end("test")


def t_topics_and_end():
    s, _ = fresh()
    start(s)
    say(s, "i like cricket", "i play with papa")
    s.offer = "silly"
    say(s, "yes", "no cows say moo")
    LLM.topics = {"topics": ["cricket", "school 42"], "last": "cricket games"}
    out = s.end("test")
    prompt = LLM.json_calls[0]
    assert "Child: i like cricket" in prompt and "cows say moo" not in prompt, prompt[-300:]
    p = s.profiles.find("Testkid")
    # the game came last, so next time's greeting names the game, not the earlier topic
    assert p["next_topic"] == "" and p["last_game"]["id"] == "silly" and p["past_topics"] == ["cricket"], p
    assert out["summary"]["next_topic"] == ""
    # a session where the child said nothing keeps what came last before
    s.profile = None
    g = " ".join(start(s)["greet"]["parts"])
    assert "Last time we played Silly Toffee!" in g, g
    say(s, "")
    s.end("test")
    assert s.profiles.find("Testkid")["last_game"]["id"] == "silly"
    LLM.topics = {"topics": ["kites", "mangoes"], "last": "kites"}


def t_time_up():
    s, _ = fresh()
    start(s)
    say(s, "i like mangoes", "yellow ones")
    s.started -= 16 * 60
    LLM.topics = {"topics": ["mangoes"], "last": "mangoes"}
    r = say(s, "and red ones")[0]
    assert r["bye"] and "tell me about mangoes" in r["reply"], r["reply"]
    n = len(LLM.json_calls)
    out = s.end("button")
    assert out["summary"]["next_topic"] == "mangoes"
    assert len([c for c in LLM.json_calls[n:] if "Name the topics" in c]) == 0  # asked once, at the goodbye
    LLM.topics = {"topics": ["kites", "mangoes"], "last": "kites"}


def t_level():
    s, profiles = fresh(level="beginner")
    for session in range(3):
        LLM.rating = 3
        start(s)
        say(s, "no")  # an answer to an offer: not rated
        lines = [f"i went to the {w} with my sister and we played there" for w in WORDS[:web.RATE_MIN_LINES]]
        say(s, *lines)
        s.end("test")
        p = profiles.find("Testkid")
        assert p["level_ratings"][-1] == 3, p.get("level_ratings")
    rated = [c for c in LLM.json_calls if "Which level" in c][-1]
    assert "- no" not in rated, "an offer answer was rated"
    assert p["level_suggestion"] == "growing", p["level_suggestion"]  # one step toward 3, never a jump
    d = profiles.details("Testkid")
    assert d["level_suggestion_label"].startswith("Level 2"), d
    profiles.set_level("Testkid", "growing")
    assert profiles.find("Testkid")["level_suggestion"] == ""
    profiles.keep_level("Testkid")
    assert profiles.find("Testkid")["level_ratings"] == []
    # too few lines: no rating
    start(s)
    say(s, "no", "hello")
    s.end("test")
    assert profiles.find("Testkid")["level_ratings"] == []
    # game turns with one-word answers are not rated
    start(s)
    s.offer = "rather"
    say(s, "yes", *["bird"] * 7)
    s.end("test")
    assert profiles.find("Testkid")["level_ratings"] == []
    LLM.rating = 2


def t_old_profile_and_rollback_fields():
    s, profiles = fresh(next_topic="your favourite game")  # an old profile: no new fields
    start(s)
    say(s, "yes", "ok")
    s.end("test")
    p = profiles.find("Testkid")
    assert "items_used" in p and "first_game" in p and "topics_used" in p
    s.profile = None
    start(s, name="Brandnew", age=8, level="beginner")
    s.end("test")
    assert "topics_used" in profiles.find("Brandnew"), "the old code needs topics_used (rollback)"


def t_numbers_and_talk_file():
    assert web.say_numbers("You have 110 stars!") == "You have one hundred and ten stars!"
    s, _ = fresh()
    start(s)
    LLM.script.append("Wow! I have 7 kites. Do you like kites?")
    r = say(s, "my papa gave me many marbles")[0]
    assert "I have seven kites." in r["parts"], r["parts"]
    s.end("test")
    files = sorted(web.talk_dir("Testkid").glob("*.txt"))
    text = files[-1].read_text(encoding="utf-8")
    assert "Testkid: my papa gave me many marbles" in text and "# end (test)" in text


def t_stars():
    # A new day: +1. Level 1 (set by the parent, no ratings yet): a star for 3+ words. Toffee never says stars or stickers.
    s, _ = fresh(stars=8)
    r = start(s)
    assert r["stars_added"] == 1 and s.star_level == 1, (r["stars_added"], s.star_level)
    a, b = say(s, "a cat", "I like big cats")
    assert (a["stars_added"], b["stars_added"], b["stars_total"]) == (0, 1, 10) and b["celebrate"], (a, b)
    assert a["new_stickers"] == ["First Chat"], a["new_stickers"]
    for x in (a, b):
        spoken = " ".join(x["parts"]).lower()
        assert "sticker" not in spoken and "star" not in spoken and "you have" not in spoken, spoken
    s.end("test")
    # Gemma's ratings set the rule: the lower median of the last 3 ([1, 3, 3, 4] -> 3 -> 6+ words).
    s, _ = fresh(level="beginner", level_ratings=[1, 3, 3, 4])
    start(s)
    a, b = say(s, "I like big cats", "I like big cats very much")
    assert s.star_level == 3 and (a["stars_added"], b["stars_added"]) == (0, 1), (s.star_level, a, b)
    s.end("test")
    log = [json.loads(line) for line in (TMP / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    starts = [x for x in log if x["kind"] == "start"][-2:]
    assert [(x["star_level"], x["star_from"]) for x in starts] == [(1, "set level"), (3, "ratings")], starts
    # Two ratings: the lower one. Bad values are skipped. Old level "starting" with no ratings: 1.
    for extra, want in (({"level_ratings": [1, 3]}, 1), ({"level_ratings": [True, "x", 9, 2]}, 2),
                        ({"level": "starting", "level_ratings": []}, 1), ({"level": "confident"}, 4)):
        assert web.star_level({"level": "growing", **extra})[0] == want, (extra, want)
    # A broken field (only by hand-editing profiles.json) stops Start before any GPU work, with a message.
    s, _ = fresh(level_ratings=None)
    try:
        start(s)
        raise AssertionError("Start went on with a broken level_ratings field")
    except web.TalkerError as e:
        assert e.status == 500 and "level_ratings" in str(e), e
    assert s.state == "off" and not s.procs, (s.state, s.procs)


def t_gentle_reply_holds_fanfare():
    # No confetti or sticker note right after a gentle reply; they come with the next turn that is not gentle.
    s, _ = fresh(stars=8)
    start(s)  # +1 for a new day: 9
    LLM.script.append("I am so sorry. Please tell Aai or Baba, or another grown-up you trust.")
    a, b, c = say(s, "my dog is sick and I am very sad today", "I like big cats", "I like small cats")
    assert a["feeling"] == "gentle" and a["stars_total"] == 10, (a["feeling"], a["stars_total"])
    assert not a["celebrate"] and a["new_stickers"] == [], a
    assert b["celebrate"] and b["new_stickers"] == ["First Chat", "Big Sentence"], b
    assert not c["celebrate"] and c["new_stickers"] == [], c
    lines = [json.loads(x) for x in (TMP / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    held = [x["fanfare_held"] for x in lines if x["kind"] == "turn"][-3:]
    assert held == [True, False, False], held
    s.end("test")


def t_start_failure_frees_the_gpu():
    # 1. The voice fails on the greeting, after the models loaded.
    s, _ = fresh()

    def broken_voice(text, feeling):
        raise web.TalkerError(502, "tts: test failure")

    s.speak = broken_voice
    try:
        start(s)
        raise AssertionError("Start went on without a voice")
    except web.TalkerError as e:
        assert e.status == 502, e
    del s.speak
    assert (s.state, s.profile, s.talk, s.procs) == ("off", None, None, {}), (s.state, s.profile, s.talk, s.procs)
    talk = sorted(web.talk_dir("Testkid").glob("*.txt"))[-1].read_text(encoding="utf-8")
    assert talk.rstrip().endswith("# end (start failed)"), talk[-80:]
    assert start(s)["state"] == "on" and s.state == "on"  # the next Start works
    s.end("test")
    # 2. A broken profile field that is read after the models loaded.
    s, _ = fresh(past_topics=5)
    try:
        start(s)
        raise AssertionError("Start went on with a broken past_topics field")
    except web.TalkerError as e:
        assert e.status == 500 and str(e) == "could not start: TypeError", e
    assert (s.state, s.profile, s.procs) == ("off", None, {}), (s.state, s.profile, s.procs)


def test_ogg(sound_s=0.5, quiet_s=0.5) -> bytes:
    """A made-up sentence file: a tone, then silence, as Ogg Opus (like the voice service gives)."""
    import subprocess
    return subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                           f"sine=frequency=440:duration={sound_s}", "-f", "lavfi", "-i",
                           f"anullsrc=r=48000:cl=mono:d={quiet_s}", "-filter_complex", "[0][1]concat=n=2:v=0:a=1",
                           "-c:a", "libopus", "-b:a", "32k", "-f", "ogg", "pipe:1"],
                          capture_output=True, check=True).stdout


def t_mouth_track():
    levels = web.mouth_track(test_ogg())
    n = len(levels)
    assert 20 <= n <= 30, n  # about 1 s in 40 ms frames
    assert min(levels[1:10]) >= 5 and max(levels[-8:]) == 0, levels  # open for the tone, shut in the silence
    assert web.mouth_track(b"not audio") == []


def t_voice_kept_and_mouth():
    from http.server import BaseHTTPRequestHandler
    ogg, calls = test_ogg(0.4, 0.2), []

    class FakeVoice(BaseHTTPRequestHandler):
        def do_POST(self):
            text = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["text"]
            calls.append(text)
            body, code = (b"", 500) if text == "Broken line." else (ogg, 200)
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    voice = web.ThreadingHTTPServer(("127.0.0.1", 0), FakeVoice)
    threading.Thread(target=voice.serve_forever, daemon=True).start()
    old_tts, web.TTS = web.TTS, f"http://127.0.0.1:{voice.server_address[1]}"
    web.VOICE_KEPT.clear()
    try:
        a = web.SentenceAudio(["Oh wow!", "You went to the park with Aai."])
        REAL_FILL(a, "happy")
        assert calls == ["Oh wow!", "You went to the park with Aai."], calls
        assert a.get(0) == ogg and a.get_mouth(0) and a.get_mouth(1), (a.get_mouth(0), a.get_mouth(1))
        assert set(web.VOICE_KEPT) == {("Oh wow!", "happy")}, web.VOICE_KEPT.keys()  # long sentences are not kept
        b = web.SentenceAudio(["Oh wow!", "Your turn!"])
        REAL_FILL(b, "happy")
        assert calls[2:] == ["Your turn!"] and b.get(0) == ogg and b.get_mouth(0), calls
        c = web.SentenceAudio(["Oh wow!"])
        REAL_FILL(c, "gentle")  # another feeling: another sound
        assert calls[3:] == ["Oh wow!"], calls
        d = web.SentenceAudio(["Broken line."])
        REAL_FILL(d, "happy")
        assert d.get_mouth(0) == [] and ("Broken line.", "happy") not in web.VOICE_KEPT
        try:
            d.get(0)
            raise AssertionError("a failed sentence gave audio")
        except web.TalkerError as e:
            assert e.status == 502, e
        # the page's route
        s, _ = fresh()
        s.audio = {"abcdef012345": a}
        web.Handler.session = s
        server = web.ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(base + "/audio/abcdef012345/1/mouth", timeout=10) as r:
            got = json.loads(r.read())
        assert got == {"frame_ms": web.MOUTH_FRAME_MS, "levels": a.get_mouth(1)}, got
        try:
            urllib.request.urlopen(base + "/audio/abcdef012345/5/mouth", timeout=10)
            raise AssertionError("no 404 for a sentence that is not there")
        except urllib.error.HTTPError as e:
            assert e.code == 404, e.code
        long_reply = web.SentenceAudio([f"Line {n}." for n in range(105)])  # a long picture review: 100+ parts
        long_reply.data = [b"sound"] * 105
        s.audio["abcdef012399"] = long_reply
        with urllib.request.urlopen(base + "/audio/abcdef012399/104", timeout=10) as r:
            assert r.status == 200 and r.read() == b"sound"
        server.shutdown()
        server.server_close()
    finally:
        web.TTS = old_tts
        web.VOICE_KEPT.clear()
        voice.shutdown()
        voice.server_close()


def t_http():
    s, profiles = fresh(level_suggestion="growing", level_ratings=[2, 2, 2])
    web.Handler.session = s
    server = web.ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, body=None):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    try:
        code, d = call("/profile?name=Testkid")
        assert code == 200 and d["level_suggestion"] == "growing" and d["level_suggestion_label"], d
        code, d = call("/level_keep", {"name": "Testkid"})
        assert code == 200 and profiles.find("Testkid")["level_ratings"] == []
        code, d = call("/level_keep", {"name": "Nobody"})
        assert code == 404, (code, d)
        profiles.find("Testkid")["level_suggestion"] = "growing"
        code, d = call("/level", {"name": "Testkid", "level": "growing"})
        assert code == 200
        last = json.loads((TMP / "log.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        assert last == {"t": last["t"], "kind": "level changed", "as_suggested": True}, last
        code, d = call("/status")
        assert code == 200 and d["state"] == "off"
    finally:
        server.shutdown()
        server.server_close()

def t_pictures_file():
    for pid, pic in PICTURES["pictures"].items():
        assert pic["counted"] >= 10 and pic["need"] == -(-3 * pic["counted"] // 4), (pid, pic["counted"])
        words = [w for t in pic["things"] for w in t["words"]]
        assert len(words) == len({w.lower() for w in words}), f"{pid}: a word is in two things"
    good = json.loads(web.PICTURES_FILE.read_text(encoding="utf-8"))
    folder = TMP / "pics"
    folder.mkdir(exist_ok=True)
    svg = (web.PICTURES_DIR / "park.svg").read_text(encoding="utf-8")
    real_dir = web.PICTURES_DIR
    try:
        web.PICTURES_DIR = folder
        bad_svgs = {"script": svg.replace("</svg>", "<script>alert(1)</script></svg>"),
                    "event": svg.replace('<g class="step">', '<g class="step" onclick="x()">', 1),
                    "link": svg.replace("</svg>", '<a href="https://example.com"><rect/></a></svg>')}
        for why, text in bad_svgs.items():
            (folder / "park.svg").write_text(text, encoding="utf-8")
            (folder / "p.json").write_text(json.dumps(good), encoding="utf-8")
            try:
                web.load_pictures(folder / "p.json")
                raise AssertionError(f"an SVG with a {why} was accepted")
            except KeyError:
                pass
        (folder / "park.svg").write_text(svg, encoding="utf-8")
        for change in ("step", "field", "file", "title"):
            bad = json.loads(json.dumps(good))
            park = bad["pictures"][0]
            if change == "step":
                park["things"][0]["step"] = 99
            elif change == "field":
                bad["texts"]["more"].append("Go on, {nobody}!")
            elif change == "title":
                del park["title"]
            else:
                park["file"] = "../web.py"
            (folder / "p.json").write_text(json.dumps(bad), encoding="utf-8")
            try:
                web.load_pictures(folder / "p.json")
                raise AssertionError(f"a bad {change} was accepted")
            except KeyError:
                pass
    finally:
        web.PICTURES_DIR = real_dir


def t_picture_talk():
    s, profiles = fresh_pic()
    r = start(s)
    assert s.offer == "picture" and "draw a picture" in " ".join(r["greet"]["parts"]), r["greet"]
    calls = len(LLM.calls)
    r = say(s, "yes")[0]
    assert r["picture"] == {"id": "park", "draw": True}, r["picture"]
    assert r["reply"].startswith("Okay! Watch me draw") and r["reply"].endswith("everything you see in my picture!")
    assert profiles.find("Testkid")["pictures_seen"] == {"park": date.today().isoformat()}
    r = say(s, "I see the sun and two yellow ducks")[0]
    assert re.match(r"(Yes|Wow), the sun and the ducks!", r["reply"]), r["reply"]
    assert any(m in r["reply"] for m in PICTURES["texts"]["more"]), r["reply"]
    assert r["picture"]["new"] == 2 and r["picture"]["named"] == 2 and "end" not in r["picture"], r["picture"]
    r = say(s, "the sky is blue")[0]  # a thing with no step: not stuck, not counted
    assert "the sky" in r["reply"] and r["picture"]["named"] == 2 and "wiggle" not in r["picture"], r
    assert len(LLM.calls) == calls, "Gemma was asked during picture talk with new things"
    r = say(s, "it is very nice")[0]  # nothing new: Gemma first (it can see a hurt child), then a hint
    assert len(LLM.calls) == calls + 1 and "PICTURE TALK NOW" in LLM.calls[-1], LLM.calls[-1][-200:]
    assert isinstance(r["picture"]["wiggle"], int) and "?" not in r["reply"], r
    park = PICTURES["pictures"]["park"]["things"]
    assert any(r["reply"].endswith(" " + t["where"]) for t in park if "step" in t), r["reply"]
    r = say(s, "hmm I like it")[0]  # 2 stuck turns in a row: the picture ends, the next game is offered
    assert r["picture"].get("end") and not s.game and s.offer and s.offer != "picture", (r["picture"], s.offer)
    assert any(web.fill(e, s.fields) in r["reply"] for e in PICTURES["texts"]["end_early"]), r["reply"]
    assert r["reply"].endswith(offer_words(s.offer)), r["reply"]
    r = say(s, "can we draw a picture again")[0]  # one picture per session
    assert r["picture"] is None and not (s.game and s.game["id"] == "picture")
    s.end("test")


def t_picture_full_and_done():
    s, _ = fresh_pic(approved=("park",))
    start(s)
    say(s, "yes")
    r = say(s, "there is a sun and clouds and birds", "two ducks and a big tree and a swing",
            "a slide and a boy and a kite", "a dog with a ball and grandpa reading a book")[-1]
    assert r["picture"].get("end") and r["picture"]["named"] >= 12, r["picture"]
    assert any(web.fill(e, s.fields) in r["reply"] for e in PICTURES["texts"]["end_full"]), r["reply"]
    assert not s.game and s.offer and r["reply"].endswith(offer_words(s.offer)), r["reply"]
    s.end("test")
    s, profiles = fresh_pic(approved=("street",))
    start(s)
    say(s, "ok draw")
    r = say(s, "")[0]  # nothing heard: a gentle "tell me", not a stuck turn
    assert r["reply"] == web.fill(PICTURES["texts"]["not_heard"], s.fields) and s.game["stuck"] == 0, r["reply"]
    r = say(s, "a red bus is at the bus stop")[0]  # "stop" describes the street; it does not end the picture
    assert s.game and s.game["id"] == "picture" and "the bus" in r["reply"], r["reply"]
    r = say(s, "a silly dog wants to play")[0]  # a game word, but no wish for a game: the picture goes on
    assert s.game and s.game["id"] == "picture", s.game
    r = say(s, "that's all")[0]
    assert r["picture"].get("end") and any(web.fill(e, s.fields) in r["reply"] for e in PICTURES["texts"]["end_early"])
    s.end("test")
    assert profiles.find("Testkid")["last_game"] == {"id": "picture", "item": "a busy street"}
    s2 = web.Session(CONFIG, PERSONA, profiles, GAMES, PICTURES, {})
    r = start(s2)
    assert "Last time I drew a busy street for you." in " ".join(r["greet"]["parts"]), r["greet"]
    s2.end("test")


def t_picture_words():
    """Every new picture loads; a filler "Well, ..." is not the farm's well; "a well" is said back as "the well"."""
    assert len(PICTURES["pictures"]) >= 20, len(PICTURES["pictures"])
    farm = PICTURES["pictures"]["farm"]
    well = next(i for i, t in enumerate(farm["things"]) if "a well" in t["words"])
    assert well not in [i for i, _ in web.things_named(farm, "Well, I see a cow")]
    hits = web.things_named(farm, "there is a well")
    assert [i for i, _ in hits] == [well], hits
    s, _ = fresh_pic(approved=("farm",))
    start(s)
    say(s, "yes")
    r = say(s, "there is a well and a tractor")[0]
    assert r["reply"].split("!")[0].endswith("the well and the tractor"), r["reply"]
    s.end("test")


def t_picture_hurt_child():
    s, _ = fresh_pic()
    start(s)
    say(s, "yes")
    LLM.script.append("Oh no, I am sorry. Please tell Aai or Baba, or another grown-up you trust, right now. "
                      "Will you tell them?")
    r = say(s, "I see a dog but I am scared, my friend hit me")[0]
    assert r["feeling"] == "gentle" and r["picture"].get("end") and not s.game and not s.offer, r
    assert "Look" not in r["reply"] and "dog" not in r["reply"], r["reply"]
    s.end("test")


def t_picture_20_days():
    s, _ = fresh_pic(approved=("park",), pictures_seen={"park": ago(5)})
    start(s)
    assert "picture" not in s.deck and s.offer != "picture" and not s.pictures_open()
    r = say(s, "can we draw a picture")[0]
    assert r["picture"] is None
    s.end("test")
    s, _ = fresh_pic(approved=("park",), pictures_seen={"park": ago(20)})
    start(s)
    assert s.offer == "picture"
    s.end("test")
    s, _ = fresh_pic(approved=("park",), pictures_seen={"park": "not a date"})
    start(s)
    assert s.offer != "picture"
    s.end("test")
    s, _ = fresh_pic(approved=("park",), pictures_seen=["park"])  # a broken field: no picture, no crash
    start(s)
    assert s.offer != "picture" and not s.pictures_open()
    s.end("test")
    s, _ = fresh_pic(approved=("park",))  # the parent takes the approval back after the offer
    start(s)
    s.approved = {}
    r = say(s, "yes")[0]
    assert r["picture"] is None and r["reply"].startswith(PICTURES["texts"]["no_picture"]) and s.offer, r["reply"]
    s.end("test")
    s, _ = fresh_pic(approved=("park", "zoo", "beach"), pictures_seen={"park": ago(40), "zoo": ago(25)})
    start(s)
    assert s.pictures_open() == ["beach", "park", "zoo"], s.pictures_open()  # never seen, then longest ago
    s.end("test")
    s, _ = fresh_pic(approved=())  # nothing approved: no picture
    start(s)
    assert s.offer != "picture" and not s.pictures_open()
    s.end("test")
    s, _ = fresh_pic(approved=("zoo",))  # free talk: the child asks for a picture
    start(s)
    s.offer = ""
    r = say(s, "can we draw a picture please")[0]
    assert r["picture"] == {"id": "zoo", "draw": True}, r["picture"]
    r = say(s, "let's play guess")[0]  # asks for a game by name: the picture ends
    assert s.game and s.game["id"] == "guess" and r["picture"] is None
    s.end("test")


def t_picture_http():
    s, _ = fresh_pic(approved=())
    web.Handler.session = s
    server = web.ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, body=None):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.headers.get("Content-Type"), r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Type"), e.read()
    try:
        code, ctype, body = call("/picture/park")
        assert code == 200 and ctype == "image/svg+xml" and body.startswith(b"<!--") and b'class="step"' in body
        assert call("/picture/nope")[0] == 404 and call("/picture/../web.py")[0] == 404
        for pid in PICTURES["pictures"]:
            code, ctype, body = call(f"/picture/{pid}")
            assert code == 200 and ctype == "image/svg+xml" and body.count(b'<g class="step"') >= 10, pid
        code, _, body = call("/pictures")
        assert code == 200 and b"Toffee's pictures" in body
        code, _, body = call("/pictures.json")
        assert code == 200 and {p["id"]: p["approved"] for p in json.loads(body)["pictures"]} == \
            {pid: False for pid in PICTURES["pictures"]}, body
        code, _, body = call("/pictures/approve", {"id": "zoo", "approved": True})
        assert code == 200 and "zoo" in s.approved, body
        assert json.loads((TMP / "approved.json").read_text(encoding="utf-8")) == {"zoo": date.today().isoformat()}
        assert call("/pictures/approve", {"id": "nope", "approved": True})[0] == 400
        assert call("/pictures/approve", {"id": "zoo", "approved": "yes"})[0] == 400
        code, _, _ = call("/pictures/approve", {"id": "zoo", "approved": False})
        assert code == 200 and s.approved == {} and json.loads((TMP / "approved.json").read_text()) == {}
        assert web.load_approved(TMP / "approved.json") == {} and web.load_approved(TMP / "none.json") == {}
        (TMP / "broken.json").write_text("", encoding="utf-8")  # a power cut: Toffee still starts, no pictures
        assert web.load_approved(TMP / "broken.json") == {}
        (TMP / "broken.json").write_text("[1]", encoding="utf-8")
        assert web.load_approved(TMP / "broken.json") == {}
    finally:
        server.shutdown()
        server.server_close()


def t_picture_review():
    """The end of a picture: the child's sentences as heard, Gemma's corrected ones, then the next game's offer."""
    assert web.changed_words("the boy fly a kite.", "The boy is flying a kite.") == ([2, 3], True)
    assert web.changed_words("I see a ducks.", "I see ducks.") == ([], True)  # a removed word: changed, nothing to colour
    assert web.changed_words("I see 3 ducks", "I see three ducks.") == ([], False)
    assert web.review_keeps_ideas("A dog.", "I see a dog.") and web.review_keeps_ideas("the boy fly", "The boy flies.")
    assert not web.review_keeps_ideas("the boy fly a kite.", "The girl is flying a balloon.")
    s, _ = fresh_pic()
    start(s)
    say(s, "yes")
    LLM.review = lambda sents: ["I see ducks in the pond.", "The boy is flying a kite.", "I see a dog.", "I see two clouds."]
    r = say(s, "I see a ducks in the pond", "the boy fly a kite. A dog", "okay", "I see 2 cloud", "I'm done")[-1]
    rv = r["review"]
    assert rv["heard"] == ["I see a ducks in the pond.", "the boy fly a kite.", "A dog.", "I see 2 cloud."], rv["heard"]
    better = [b["text"] for b in rv["better"]]
    assert better == ["I see ducks in the pond.", "The boy is flying a kite.", "I see a dog.", "I see two clouds."]
    assert [b["new"] for b in rv["better"]] == [[], [2, 3], [0, 1], [3]], rv["better"]
    assert not rv["same"] and rv["left_out"] == 0 and r["parts"][rv["first"]:rv["first"] + 4] == better, r["parts"]
    head = " ".join(r["parts"][:rv["first"]])
    assert any(web.fill(e, s.fields) in head for e in PICTURES["texts"]["end_early"]), head
    assert any(head.endswith(e) for e in PICTURES["texts"]["review_intro"]), head
    assert s.offer and s.offer != "picture" and r["reply"].endswith(offer_words(s.offer)), r["reply"]
    assert "flying" not in s.history[-1]["content"] and s.history[-1]["content"].endswith(offer_words(s.offer))
    log = json.loads((TMP / "log.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert log["review"] == {"sentences": 4, "read": 4, "left_out": 0, "changed": 5, "ms": log["review"]["ms"]}, log
    s.end("test")

    # Gemma's sentences that fail a check are left out: new ideas, a bad word, a personal detail (K-D8), a number.
    s, _ = fresh_pic()
    start(s)
    say(s, "yes")
    LLM.review = lambda sents: ["The girl is flying a balloon.", "The stupid boy is flying a kite.",
                                "I see a slide like my school in Pune.", "I see 125 birds.", "The sun is yellow."]
    r = say(s, "the boy fly a kite", "a ducks is swimming", "I see a slide like my school in Pune", "I see 125 bird",
            "the sun is yellow", "that's all")[-1]
    rv = r["review"]
    assert len(rv["heard"]) == 5 and rv["left_out"] == 4 and not rv["same"], rv
    assert rv["better"] == [{"text": "The sun is yellow.", "new": []}], rv["better"]
    assert "Pune" not in " ".join(r["parts"]) and "stupid" not in r["reply"], r["parts"]
    s.end("test")

    # All correct: the "so well" line. A long talk: every sentence (no limit, user 2026-12-14).
    s, _ = fresh_pic()
    start(s)
    say(s, "yes")
    r = say(s, " ".join(["I see a tree."] * 60), " ".join(["I see a duck."] * 50), "I am done")[-1]
    rv = r["review"]
    assert rv["same"] and len(rv["heard"]) == 110 == len(rv["better"]), rv
    assert len(r["parts"]) > 100 and r["parts"][rv["first"] + 109] == "I see a duck.", len(r["parts"])
    assert any(" ".join(r["parts"][:rv["first"]]).endswith(e) for e in PICTURES["texts"]["review_same"]), r["parts"]
    s.end("test")

    # Gemma's answer is unusable: no review, the offer as before.
    s, _ = fresh_pic()
    start(s)
    say(s, "yes")
    LLM.review = lambda sents: sents[:1]
    r = say(s, "I see a dog", "and a big tree", "finished")[-1]
    assert r["review"] is None and s.offer and r["reply"].endswith(offer_words(s.offer)), r["reply"]
    assert json.loads((TMP / "log.jsonl").read_text(encoding="utf-8").splitlines()[-1])["review"] == "not shown"
    s.end("test")

    # Every sentence fails a check: no review, the offer as before.
    s, _ = fresh_pic()
    start(s)
    say(s, "yes")
    LLM.review = lambda sents: ["The girl is flying a balloon." for _ in sents]
    r = say(s, "I see a dog", "finished")[-1]
    assert r["review"] is None and r["reply"].endswith(offer_words(s.offer)), r["reply"]
    s.end("test")

    # Only "okay" and "hmm" were heard: nothing to review, no Gemma question, the offer as before.
    s, _ = fresh_pic()
    start(s)
    say(s, "yes")
    n = len(LLM.json_calls)
    r = say(s, "okay", "hmm")[-1]
    assert r["picture"].get("end") and r["review"] is None and len(LLM.json_calls) == n, r
    assert s.offer and r["reply"].endswith(offer_words(s.offer)), r["reply"]
    s.end("test")

    # A sad child at the end: the persona's gentle reply, no review and no offer.
    s, _ = fresh_pic()
    start(s)
    say(s, "yes", "a duck", "hmm")
    n = len(LLM.json_calls)
    LLM.script.append("Oh no, I am sorry. Please tell Aai or Baba, or another grown-up you trust, right now.")
    r = say(s, "I am sad")[0]
    assert r["picture"].get("end") and r["review"] is None and len(LLM.json_calls) == n and not s.offer, r
    s.end("test")


def t_log_has_no_words():
    text = (TMP / "log.jsonl").read_text(encoding="utf-8")
    for phrase in ("cricket", "mango", "Testkid", "brother", "marbles", "kites", "Okay!", "ducks", "scared", "Look",
                   "flying", "Pune", "big tree"):
        assert phrase not in text, f"the log holds {phrase!r}"
    keys = {k for line in text.splitlines() for k in json.loads(line)}
    assert {"game", "answer", "offer", "question", "give"} <= keys, keys


TESTS = [t_files, t_answer_kinds, t_greetings, t_shuffle, t_offer_answers, t_game_runs_and_ends, t_guess,
         t_free_talk_offer, t_give, t_gentle_reply_gets_no_offer, t_bad_games_file, t_shorten, t_last_game_greeting, t_last_topic_lines, t_hurt_words, t_no_game_keeps_open_question, t_hurt, t_repeats, t_openers, t_topics_and_end, t_time_up, t_level,
         t_old_profile_and_rollback_fields, t_numbers_and_talk_file, t_stars, t_gentle_reply_holds_fanfare, t_start_failure_frees_the_gpu, t_mouth_track, t_voice_kept_and_mouth, t_http, t_pictures_file, t_picture_talk, t_picture_full_and_done, t_picture_words,
         t_picture_hurt_child, t_picture_20_days, t_picture_http, t_picture_review, t_log_has_no_words]


def main() -> int:
    t0 = time.perf_counter()
    for t in TESTS:
        check(t.__name__, t)
    after = fingerprint()
    RESULTS.append(("real profiles and saved talk unchanged", after == BEFORE, "" if after == BEFORE else "CHANGED"))
    for name, ok, msg in RESULTS:
        print(f"{'pass' if ok else 'FAIL'}  {name}" + (f"\n      {msg}" if msg else ""))
    failed = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - failed} of {len(RESULTS)} passed in {time.perf_counter() - t0:.1f} s")
    if failed:
        print(f"made-up test data kept for a look: {TMP}")
    elif TMP.name.startswith("talker_test_"):
        shutil.rmtree(TMP)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
