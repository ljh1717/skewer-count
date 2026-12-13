"""打开一个页面，等指定文本出现，然后把 DOM 内容打印出来。"""
import json, subprocess, time, urllib.request, os, sys
import websocket

CHROME = r"C:/Program Files/Google/Chrome/Application/chrome.exe"
PORT = 9231
PROFILE = os.path.join(os.environ.get("TEMP", "."), "cdp_profile_v2")

proc = subprocess.Popen([
    CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
    "--incognito", "--disable-dev-shm-usage", f"--remote-debugging-port={PORT}",
    "--window-size=1280,900", f"--user-data-dir={PROFILE}", "about:blank",
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    tabs = None
    for _ in range(60):
        try:
            tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json")); break
        except Exception: time.sleep(0.5)
    page = [t for t in tabs if t["type"] == "page"][0]
    ws = websocket.create_connection(page["webSocketDebuggerUrl"], timeout=300)
    _id = [0]
    def cmd(m, **p):
        _id[0] += 1
        ws.send(json.dumps({"id": _id[0], "method": m, "params": p}))
        while True:
            r = json.loads(ws.recv())
            if r.get("id") == _id[0]: return r
    def ev(e):
        r = cmd("Runtime.evaluate", expression=e, returnByValue=True)
        return r.get("result", {}).get("result", {}).get("value")

    cmd("Page.enable"); cmd("Runtime.enable")
    cmd("Page.navigate", url=sys.argv[1])
    for _ in range(120):
        time.sleep(1)
        txt = ev("document.getElementById('out')?.textContent || ''")
        if "DONE" in txt: break
    print(txt)
    ws.close()
finally:
    proc.terminate()
    try: proc.wait(timeout=5)
    except Exception: proc.kill()
