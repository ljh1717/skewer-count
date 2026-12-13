import json, subprocess, time, urllib.request, os, sys
import websocket

CHROME = r"C:/Program Files/Google/Chrome/Application/chrome.exe"
PORT = 9251
PROF = os.path.join(os.environ.get("TEMP", "."), "cprof_bench")
proc = subprocess.Popen([CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
    "--incognito", f"--remote-debugging-port={PORT}", f"--user-data-dir={PROF}",
    "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    tabs = None
    for _ in range(40):
        try:
            tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json", timeout=2))
            break
        except Exception:
            time.sleep(0.5)
    pg = [t for t in tabs if t["type"] == "page"][0]
    ws = websocket.create_connection(pg["webSocketDebuggerUrl"], timeout=60)
    n = [0]
    def cmd(m, **p):
        n[0] += 1
        ws.send(json.dumps({"id": n[0], "method": m, "params": p}))
        while True:
            r = json.loads(ws.recv())
            if r.get("id") == n[0]:
                return r
    def ev(e):
        r = cmd("Runtime.evaluate", expression=e, returnByValue=True)
        res = r.get("result", {}).get("result", {})
        return res.get("value")

    cmd("Page.enable")
    cmd("Runtime.enable")
    cmd("Page.navigate", url=sys.argv[1])
    for i in range(45):
        time.sleep(2)
        txt = ev("document.getElementById('out') ? document.getElementById('out').textContent : 'NOEL'")
        print(f"[{i}] {str(txt)[:200]!r}", flush=True)
        if txt and "DONE" in str(txt):
            break
    ws.close()
finally:
    proc.terminate()
