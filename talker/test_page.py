#!/usr/bin/env python3
"""Page checks in headless Firefox (2026-11-27): the level suggestion in the parent menu and the summary at End.

Uses the fakes of test_talker.py (made-up children, temp files, no GPU) and drives Firefox through geckodriver's
WebDriver HTTP interface, with no extra Python packages. Needs `firefox` and `geckodriver` on the PATH.

Run:  python3 -I talker/test_page.py
"""
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
REAL_POPEN = subprocess.Popen  # test_talker replaces subprocess.Popen with a fake for web.py
import test_talker as T  # noqa: E402  (sets the temp profiles and the fakes)

web = T.web
CANNED_END = ("(() => { const real = window.fetch; window.fetch = (path, opts) => String(path).startsWith('end') ? "
              "Promise.resolve(new Response(JSON.stringify(%s), {status: 200})) : real(path, opts); })()")


# The test browser stays off Mozilla's services (settings, updates, telemetry, safe browsing).
QUIET = {"services.settings.server": "http://127.0.0.1:1/v1", "app.update.enabled": False,
         "network.captive-portal-service.enabled": False, "network.connectivity-service.enabled": False,
         "browser.safebrowsing.malware.enabled": False, "browser.safebrowsing.phishing.enabled": False,
         "browser.safebrowsing.downloads.enabled": False, "toolkit.telemetry.enabled": False,
         "datareporting.healthreport.uploadEnabled": False, "app.normandy.enabled": False,
         "extensions.update.enabled": False, "browser.newtabpage.enabled": False,
         "media.autoplay.default": 0}  # the picture check plays short test sounds with no tap


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Browser:
    def __init__(self):
        self.port = free_port()
        self.proc = REAL_POPEN(["geckodriver", "--port", str(self.port)], stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        for _ in range(50):
            try:
                self.call("GET", "/status")
                break
            except OSError:
                time.sleep(0.2)
        else:
            raise RuntimeError("geckodriver did not start")
        caps = {"capabilities": {"alwaysMatch": {"moz:firefoxOptions": {"args": ["-headless"], "prefs": QUIET}}}}
        self.sid = self.call("POST", "/session", caps)["value"]["sessionId"]

    def call(self, method, path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method=method,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def go(self, url):
        self.call("POST", f"/session/{self.sid}/url", {"url": url})

    def js(self, script, *args):
        return self.call("POST", f"/session/{self.sid}/execute/sync", {"script": script, "args": list(args)})["value"]

    def wait(self, script, what, timeout=10):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.js(script):
                return
            time.sleep(0.1)
        raise AssertionError(f"timed out: {what}")

    def close(self):
        try:
            self.call("DELETE", f"/session/{self.sid}")
        finally:
            self.proc.terminate()
            self.proc.wait(timeout=10)


def main() -> int:
    s, profiles = T.fresh(level_suggestion="growing", level_ratings=[2, 2, 2])
    web.Handler.session = s
    server = web.ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/"
    results, b = [], None

    def check(name, fn):
        try:
            fn()
            results.append((name, True, ""))
        except Exception as e:
            results.append((name, False, f"{type(e).__name__}: {e}"))
    try:
        b = Browser()
        b.go(base)
        b.js("window.__errs = []; window.addEventListener('error', (e) => window.__errs.push(e.message));")
        check("the page lists the child", lambda: b.wait(
            "return [...document.querySelectorAll('#kids button')].some((x) => x.textContent.includes('Testkid'))",
            "child button"))

        def suggestion_shown():
            b.js("openMenu('Testkid'); document.querySelector('#mlevel').click();")
            b.wait("return document.querySelector('#mbody').textContent.includes('Toffee suggests: Level 2')",
                   "suggestion line")
            names = b.js("return [...document.querySelectorAll('#mbody button')].map((x) => x.textContent)")
            assert names[:2] == ["Use this level", "Keep the level now"] and "Save level" in names, names
        check("the level menu shows the suggestion", suggestion_shown)

        def use_it():
            b.js("[...document.querySelectorAll('#mbody button')].find((x) => x.textContent === 'Use this level').click()")
            b.wait("return document.querySelector('#mbody').textContent.startsWith('Saved: Level 2')", "saved text")
            p = profiles.find("Testkid")
            assert p["level"] == "growing" and p["level_suggestion"] == "", p
        check("'Use this level' saves it and clears the suggestion", use_it)

        def no_suggestion():
            b.js("closeMenu(); openMenu('Testkid'); document.querySelector('#mlevel').click();")
            b.wait("return document.querySelector('#mbody').textContent.startsWith('Now:')", "level menu")
            assert "suggests" not in b.js("return document.querySelector('#mbody').textContent")
        check("no suggestion: the old level menu only", no_suggestion)

        def keep_it():
            profiles.find("Testkid").update(level_suggestion="stretching", level_ratings=[3, 3, 3])
            b.js("closeMenu(); openMenu('Testkid'); document.querySelector('#mlevel').click();")
            b.wait("return document.querySelector('#mbody').textContent.includes('Toffee suggests')", "suggestion")
            b.js("[...document.querySelectorAll('#mbody button')].find((x) => x.textContent === 'Keep the level now').click()")
            b.wait("return document.querySelector('#mbody').textContent.startsWith('Kept.')", "kept text")
            p = profiles.find("Testkid")
            assert p["level_suggestion"] == "" and p["level_ratings"] == [] and p["level"] == "growing", p
        check("'Keep the level now' clears the suggestion and ratings", keep_it)

        def summary(next_topic, suggestion, want, not_want):
            b.go(base)
            b.js(CANNED_END % json.dumps({"state": "off", "gpu_freed": True, "summary": {
                "name": "Testkid", "words": 12, "stars": 5, "stickers": [], "next_topic": next_topic,
                "level_suggestion": suggestion}}))
            b.js("end(false);")
            b.wait("return document.querySelector('#bubble').textContent.includes('Testkid said 12 words')", "summary")
            text = b.js("return document.querySelector('#bubble').textContent")
            assert all(w in text for w in want) and not any(w in text for w in not_want), text
        check("summary with no next topic and a suggestion", lambda: summary(
            "", "Level 3: Stretching", ["See you soon!", "Toffee suggests a new English level, Level 3"],
            ["tell Toffee about", "undefined"]))
        check("summary with a next topic and no suggestion", lambda: summary(
            "kites", "", ["Next time, tell Toffee about kites!"], ["suggests", "undefined"]))
        check("summary from the old server (no level_suggestion field)", lambda: summary(
            "your favourite game", None, ["tell Toffee about your favourite game!"], ["suggests", "undefined", "null"]))
        def mouth_follows_track():
            b.go(base)
            got = b.js("""window.__el = {currentTime: 0.05, paused: false, ended: false};
                lipSync(window.__el, {frame_ms: 40, levels: [0, 9, 0, 3]});
                return document.querySelector('#mouthOpen').style.transform;""")
            assert got == "scaleY(1)", got  # 50 ms: frame 1, level 9
            b.js("window.__el.currentTime = 0.13;")
            b.wait("return document.querySelector('#mouthOpen').style.transform === 'scaleY(0.333333)'", "level 3")
            b.js("window.__el.ended = true;")
            b.wait("return document.querySelector('#mouthOpen').style.transform === 'scaleY(0)'", "mouth shut at the end")
            b.js("stopLipSync();")
            assert b.js("return document.querySelector('#mouthOpen').style.transform") == ""
            # No track (unknown sentence: 404): null, so the page uses the old mouth animation.
            assert b.js("return mouthTrack({id: '000000000000'}, 0)") is None
        check("the mouth follows the voice's loudness track", mouth_follows_track)

        # Picture talk (K-D23): made-up voice files (a tone), the real park picture.
        s.pictures = T.PICTURES
        voice = web.SentenceAudio(["Okay!", "Watch me draw.", "Now tell me everything you see!"])
        voice.data = [T.test_ogg(0.3, 0.1)] * 3
        voice.mouth = [[]] * 3
        s.audio["abcdef0123ff"] = voice

        def draws_then_asks():
            b.go(base)
            b.js("window.__errs = []; window.addEventListener('error', (e) => window.__errs.push(e.message));")
            assert b.js("""const t0 = performance.now();
                return showPicture({id: 'park', draw: true}).then((d) => {
                  d.done.then(() => { window.__drawn = performance.now() - t0; });
                  playVoice({id: 'abcdef0123ff', parts: ['Okay!', 'Watch me draw.', 'Now tell me everything you see!']},
                            'happy', true, {waitLast: d.done, onLast: () => { window.__last = performance.now() - t0; }})
                    .then(() => { window.__said = performance.now() - t0; });
                  return true; });""")
            time.sleep(2)
            mid = b.js("""const svg = document.querySelector('#picbox svg');
                return {picture: document.body.classList.contains('picture'), pencil: svg.lastChild.querySelectorAll('polygon').length,
                        hidden: [...svg.querySelectorAll('g.step *')].filter((e) => parseFloat(e.style.strokeDashoffset) > 0).length,
                        cat: document.querySelector('#catbox').getBoundingClientRect().width,
                        last: window.__last || null}""")
            assert mid["picture"] and mid["pencil"] == 4 and mid["hidden"] > 20 and mid["last"] is None, mid
            b.wait("return window.__said > 0", "the voice ends", timeout=25)
            t = b.js("return {drawn: window.__drawn, last: window.__last, said: window.__said, "
                     "bubble: document.querySelector('#bubble').textContent}")
            assert 6000 < t["drawn"] < 13500 and t["last"] >= t["drawn"], t  # "Now tell me..." after the drawing
            assert t["bubble"] == "Okay! Watch me draw. Now tell me everything you see!", t
            done = b.js("""const svg = document.querySelector('#picbox svg');
                return {left: [...svg.querySelectorAll('g.step *')].filter((e) => e.style.strokeDashoffset).length,
                        pencil: [...svg.children].filter((e) => !e.classList.contains('step') && !e.classList.contains('bg')).length}""")
            assert done == {"left": 0, "pencil": 0}, done
            print(f"      (drawing took {t['drawn'] / 1000:.1f} s; the last sentence began at {t['last'] / 1000:.1f} s)")
        check("Toffee draws the picture, then asks the child to tell it", draws_then_asks)

        def tap_finishes_drawing():
            b.js("hidePicture(true); window.__d2 = false;")
            b.js("return showPicture({id: 'zoo', draw: true}).then((d) => { d.done.then(() => { window.__d2 = true; }); return true; })")
            time.sleep(1)
            assert b.js("return window.__d2") is False
            b.js("finishDrawing();")
            b.wait("return window.__d2 === true", "drawing finished at once", timeout=2)
            assert b.js("return [...document.querySelectorAll('#picbox g.step *')].every((e) => !e.style.strokeDashoffset)")
        check("a tap on the talk button finishes the drawing at once", tap_finishes_drawing)

        def hint_and_hide():
            b.js("wiggle(2);")
            assert b.js("return document.querySelectorAll('#picbox g.step')[2].classList.contains('wiggle')")
            b.wait("return !document.querySelectorAll('#picbox g.step')[2].classList.contains('wiggle')", "wiggle stops", 4)
            b.js("hidePicture();")
            b.wait("return !document.body.classList.contains('picture') && !document.querySelector('#picbox').children.length",
                   "picture hidden", 3)
            # A page that missed the start (reload): the picture shows complete, with no drawing.
            assert b.js("return showPicture({id: 'beach'}).then((d) => d.done).then(() => "
                        "[...document.querySelectorAll('#picbox g.step *')].every((e) => !e.style.strokeDashoffset))")
            b.js("hidePicture(true);")
        check("a hint wiggles a part; the picture hides at the end", hint_and_hide)

        # Picture review: made-up sentences; each corrected sentence is a tone of 1.2 s, then 0.3 s of quiet.
        parts = ["Thank you!", "Read it with me!", "I see two ducks.", "The boy is flying a kite.", "Shall we play?"]
        review_voice = web.SentenceAudio(parts)
        short, long_ = T.test_ogg(0.3, 0.1), T.test_ogg(1.2, 0.3)
        review_voice.data = [short, short, long_, long_, short]
        review_voice.mouth = [web.mouth_track(d) for d in review_voice.data]
        s.audio["abcdef012301"] = review_voice

        def review_reads_along():
            b.js("showPicture({id: 'park'});")
            b.wait("return !!document.querySelector('#picbox svg')", "a picture to replace")
            b.js("""window.__lit = [];
                new MutationObserver(() => {
                  const n = document.querySelector('#rbetter .now');
                  if (!n) return;
                  const words = [...document.querySelectorAll(`#rbetter span[data-s="${n.dataset.s}"]`)];
                  const key = `${n.dataset.s}:${words.indexOf(n)}`;
                  if (!window.__lit.length || window.__lit[window.__lit.length - 1][0] !== key) window.__lit.push([key, performance.now()]);
                }).observe(document.querySelector('#rbetter'), {subtree: true, attributes: true, attributeFilter: ['class']});
                const rv = {heard: ['I see two duck.', 'the boy fly a kite.'], first: 2, same: false, left_out: 0,
                            better: [{text: 'I see two ducks.', new: [3]}, {text: 'The boy is flying a kite.', new: [2, 3]}]};
                showReview(rv);
                window.__done = false;
                playVoice({id: 'abcdef012301', parts: %s}, 'happy', true, {review: rv}).then(() => { window.__done = true; });""" % json.dumps(parts))
            shown = b.js("""return {review: document.body.classList.contains('review'), picture: document.querySelector('#picbox').children.length,
                heard: document.querySelector('#rheard').textContent,
                fix: [...document.querySelectorAll('#rbetter .fix')].map((e) => e.textContent)}""")
            assert shown == {"review": True, "picture": 0, "heard": "I see two duck. the boy fly a kite.",
                             "fix": ["ducks.", "is", "flying"]}, shown
            b.wait("return document.querySelector('#catbox').getBoundingClientRect().width === 96", "the cat is small", 3)
            b.wait("return window.__done", "the voice ends", timeout=15)
            lit = b.js("return window.__lit")
            keys = [k for k, _ in lit]
            assert keys == [f"0:{j}" for j in range(4)] + [f"1:{j}" for j in range(6)], keys  # every word, in order
            t = {k: ms for k, ms in lit}
            span = (t["0:3"] - t["0:0"]) / 1000  # the last word of 1.2 s of sound, weights 1.3+1.3+1.3 of 5.9: ~0.8 s
            assert 0.5 < span < 1.05, span
            after = b.js("return {now: document.querySelectorAll('#rbetter .now').length, "
                         "bubble: document.querySelector('#bubble').textContent}")
            assert after == {"now": 0, "bubble": "Thank you! Read it with me! Shall we play?"}, after
            b.js("hideReview();")
            assert not b.js("return document.body.classList.contains('review')")
            print(f"      (the last word of the first sentence lit {span:.2f} s after the first word)")
        check("the picture review shows both blocks and lights each word as Toffee reads", review_reads_along)
        check("no JavaScript errors", lambda: (lambda errs: (_ for _ in ()).throw(AssertionError(errs)) if errs
                                               else None)(b.js("return window.__errs || []")))

        def approve_page():
            s.approved = {}
            b.go(base + "pictures")
            b.wait(f"return document.querySelectorAll('.card').length === {len(T.PICTURES['pictures'])}", "a card per picture")
            b.wait("const i = document.querySelector('.card img'); return i.complete && i.naturalWidth > 0",
                   "the first picture loads", 5)  # the others load lazily, when scrolled to
            b.js("document.querySelector('.card button').click();")
            b.wait("return document.querySelector('.card .state').textContent.startsWith('Approved')", "approved text")
            assert list(s.approved) == ["park"], s.approved
            b.js("document.querySelector('.card button').click();")
            b.wait("return document.querySelector('.card .state').textContent.startsWith('Not approved')", "taken back")
            assert s.approved == {}, s.approved
        check("the parent page approves a picture and takes it back", approve_page)
    finally:
        if b:
            b.close()
        server.shutdown()
        server.server_close()
    after = T.fingerprint()
    results.append(("real profiles and saved talk unchanged", after == T.BEFORE, ""))
    for name, ok, msg in results:
        print(f"{'pass' if ok else 'FAIL'}  {name}" + (f"\n      {msg}" if msg else ""))
    failed = sum(1 for _, ok, _ in results if not ok)
    print(f"\n{len(results) - failed} of {len(results)} passed")
    if not failed and T.TMP.name.startswith("talker_test_"):
        T.shutil.rmtree(T.TMP)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
