"""Open the page in headless Firefox, go through the countries and report what it shows. Needs the agent on :8080.

    python3 tests/page.py <folder for screenshots>
    python3 tests/page.py <folder> call th "what to type" voxcpm2 paxa typhoonqwen     # press Load, start a call, type a message"""
import base64, json, shutil, socket, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
OUT, PORT = sys.argv[1], 4455


class Browser:
    """Firefox's own control port (Marionette): messages are <length>:<json>."""
    def __init__(self):
        base = Path.home() / "snap/firefox/common"
        self.profile = tempfile.mkdtemp(prefix="page_test_", dir=base if base.exists() else None)
        Path(self.profile, "user.js").write_text(f'user_pref("marionette.port", {PORT});\nuser_pref("media.navigator.streams.fake", true);\n'
            'user_pref("media.navigator.permission.disabled", true);\nuser_pref("media.autoplay.default", 0);\n')
        self.proc = subprocess.Popen(["firefox", "--headless", "--marionette", "--no-remote", "--profile", self.profile, "--width=1300", "--height=1500"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            try: self.sock = socket.create_connection(("127.0.0.1", PORT), timeout=90); break
            except OSError: time.sleep(0.5)
        self.n = 0; self.read(); self.call("WebDriver:NewSession", {})
    def read(self):
        size = b""
        while (c := self.sock.recv(1)) != b":": size += c
        data = b""
        while len(data) < int(size): data += self.sock.recv(int(size) - len(data))
        return json.loads(data)
    def call(self, name, args):
        self.n += 1; m = json.dumps([0, self.n, name, args]).encode(); self.sock.sendall(str(len(m)).encode() + b":" + m)
        _, _, error, result = self.read()
        if error: raise SystemExit(f"{name}: {error}")
        return result.get("value") if isinstance(result, dict) else result
    def js(self, code, *args): return self.call("WebDriver:ExecuteScript", {"script": code, "args": list(args), "sandbox": None})
    def close(self):
        try: self.call("Marionette:Quit", {"flags": ["eForceQuit"]})
        except Exception: self.proc.terminate()
        self.proc.wait(20); shutil.rmtree(self.profile, ignore_errors=True)


SHOWN = """const q=i=>document.getElementById(i), o=i=>[...q(i).options].map(x=>(x.selected?'*':'')+x.textContent), v=i=>{const n=q(i); return n.offsetParent!==null};
return {country:o('countrySelect'), language:o('languageSelect'), voice:o('voiceSelect'), descriptionShown:v('voiceDesc'), temperatureShown:v('ttsTemp'), temperature:q('ttsTemp').value,
 replies:o('sttSelect'), compare:o('compareSelect'), stt:q('sttList').innerText, tts:q('ttsList').innerText, sttNote:q('sttNote').innerText, ttsNote:q('ttsNote').innerText,
 suggestions:q('suggestions').innerText, notice:q('notice').innerText, status:q('modelStatus').innerText, memory:q('sttMemory').innerText, errors:window.__errors||[]}"""
browser = Browser(); js = browser.js
try:
    browser.call("WebDriver:Navigate", {"url": "http://localhost:8080/"})
    for _ in range(40):
        if js("return document.getElementById('countrySelect').options.length"): break
        time.sleep(0.5)
    js("window.__errors=[]; addEventListener('error',e=>__errors.push(e.message)); addEventListener('unhandledrejection',e=>__errors.push(String(e.reason)))")
    def choose(c): js("const n=document.getElementById('countrySelect'); n.value=arguments[0]; n.dispatchEvent(new Event('change'))", c)
    if sys.argv[2:3] == ["call"]:
        c, words, voice, *listeners = sys.argv[3:]
        choose(c); time.sleep(2)
        models = lambda kind: json.loads(urllib.request.urlopen(f"http://localhost:8080/api/{kind}").read())["models"]
        label = "const r=[...document.querySelectorAll(arguments[0]+' .stt-row')].find(x=>x.querySelector('.stt-name span').textContent===arguments[1]);"
        for kind, box, key in [("tts", "#ttsList", voice)] + [("stt", "#sttList", k) for k in listeners]:
            name = next(m["label"] for m in models(kind) if m["key"] == key)
            print("pressed:", js(label + "const b=r.querySelector('button'), t=b.textContent; if(/Load|Switch/.test(t)) b.click(); return arguments[1]+': '+t", box, name))
            for _ in range(200):
                time.sleep(2); state = js(label + "return r.querySelector('.stt-status').textContent", box, name)
                if state in ("Ready", "Stopped"): break
            print("  ", state, "| loaded voices:", [m["label"] for m in models("tts") if m["status"] != "off"], "| note:", js("return document.getElementById('ttsNote').innerText+document.getElementById('sttNote').innerText"))
        for n, k in zip(("sttSelect", "compareSelect"), listeners): js("const n=document.getElementById(arguments[0]); n.value=arguments[1]; n.dispatchEvent(new Event('change'))", n, k)
        time.sleep(6); print("status:", js("return document.getElementById('modelStatus').innerText"))
        js("document.getElementById('callBtn').click()"); time.sleep(12)
        js("document.getElementById('textInput').value=arguments[0]; document.getElementById('textSend').click()", words); time.sleep(25)
        print(js("return document.getElementById('transcript').innerText")); print("notice:", js("return document.getElementById('notice').innerText"), "| errors:", js("return __errors"))
        Path(OUT, "page_call.png").write_bytes(base64.b64decode(browser.call("WebDriver:TakeScreenshot", {"full": True})))
        raise SystemExit
    for c in js("return [...document.getElementById('countrySelect').options].map(o=>o.value)") + ["in"]:
        choose(c)
        time.sleep(4)
        print(f"===== {c}")
        for k, v in js(SHOWN).items(): print(f"  {k}: {v!r}" if not isinstance(v, str) or "\n" not in v else f"  {k}:\n    " + v.replace("\n", "\n    "))
        Path(OUT, f"page_{c}.png").write_bytes(base64.b64decode(browser.call("WebDriver:TakeScreenshot", {"full": True})))
finally:
    browser.close()
