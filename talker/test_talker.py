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
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TMP = Path(tempfile.mkdtemp(prefix="talker_test_"))
os.environ["TALKER_PROFILES"] = str(TMP / "profiles.json")
os.environ["TALKER_TALKS"] = str(TMP / "talks")
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import web  # noqa: E402

REAL = [HERE / "profiles.json", HERE / "profiles.json.bak"]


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

    def chat(self, body: dict) -> str:
        if body.get("format") == "json":
            prompt = body["messages"][0]["content"]
            self.json_calls.append(prompt)
            if "Name the topics" in prompt:
                return json.dumps({"topics": self.topics["topics"]})
            if "Name one topic" in prompt:
                return json.dumps({"topic": self.topics.get("last", "")})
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
    return web.Session(CONFIG, PERSONA, profiles, GAMES), profiles


def start(s, name="Testkid", **req):
    return s.start({"name": name, **req})


def say(s, *lines):
    out = []
    for line in lines:
        HEARD.append(line)
        out.append(s.turn(b"audio", "audio/webm"))
    return out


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
    s, _ = fresh(stars=105)  # +3 for a new day at Start, +2 for 5 or more words: 110, a celebration
    start(s)
    r = say(s, "my papa gave me many marbles")[0]
    assert r["celebrate"] and "You have one hundred and ten stars!" in " ".join(r["parts"]), r["parts"]
    s.end("test")
    files = sorted(web.talk_dir("Testkid").glob("*.txt"))
    text = files[-1].read_text(encoding="utf-8")
    assert "Testkid: my papa gave me many marbles" in text and "# end (test)" in text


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


def t_log_has_no_words():
    text = (TMP / "log.jsonl").read_text(encoding="utf-8")
    for phrase in ("cricket", "mango", "Testkid", "brother", "marbles", "kites", "Okay!"):
        assert phrase not in text, f"the log holds {phrase!r}"
    keys = {k for line in text.splitlines() for k in json.loads(line)}
    assert {"game", "answer", "offer", "question", "give"} <= keys, keys


TESTS = [t_files, t_answer_kinds, t_greetings, t_shuffle, t_offer_answers, t_game_runs_and_ends, t_guess,
         t_free_talk_offer, t_give, t_gentle_reply_gets_no_offer, t_bad_games_file, t_shorten, t_last_game_greeting, t_last_topic_lines, t_hurt_words, t_no_game_keeps_open_question, t_hurt, t_repeats, t_openers, t_topics_and_end, t_time_up, t_level,
         t_old_profile_and_rollback_fields, t_numbers_and_talk_file, t_http, t_log_has_no_words]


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
