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
         "extensions.update.enabled": False, "browser.newtabpage.enabled": False}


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
        check("no JavaScript errors", lambda: (lambda errs: (_ for _ in ()).throw(AssertionError(errs)) if errs
                                               else None)(b.js("return window.__errs || []")))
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
