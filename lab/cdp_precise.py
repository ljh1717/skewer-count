import json, subprocess, time, urllib.request, os, sys, base64
import websocket

CHROME = r"C:/Program Files/Google/Chrome/Application/chrome.exe"
PORT = 9261
OUT = r"D:/yolo_test/lab_out"
PROF = os.path.join(os.environ.get("TEMP", "."), "cprof_precise")
proc = subprocess.Popen([CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
    "--incognito", "--hide-scrollbars", f"--remote-debugging-port={PORT}",
    "--window-size=414,896", f"--user-data-dir={PROF}", "about:blank"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    tabs = None
    for _ in range(40):
        try:
            tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json", timeout=2)); break
        except Exception: time.sleep(0.5)
    pg = [t for t in tabs if t["type"] == "page"][0]
    ws = websocket.create_connection(pg["webSocketDebuggerUrl"], timeout=120)
    n = [0]
    def cmd(m, **p):
        n[0] += 1
        ws.send(json.dumps({"id": n[0], "method": m, "params": p}))
        while True:
            r = json.loads(ws.recv())
            if r.get("id") == n[0]: return r
    def ev(e):
        r = cmd("Runtime.evaluate", expression=e, returnByValue=True)
        return r.get("result", {}).get("result", {}).get("value")
    def shot(name):
        r = cmd("Page.captureScreenshot", format="png")
        open(os.path.join(OUT, name), "wb").write(base64.b64decode(r["result"]["data"]))

    cmd("Page.enable"); cmd("Runtime.enable")
    cmd("Emulation.setDeviceMetricsOverride", width=414, height=896, deviceScaleFactor=2, mobile=True)
    cmd("Page.navigate", url=sys.argv[1])

    for i in range(90):
        time.sleep(1)
        c = ev("document.getElementById('tvCount')?.textContent")
        st = ev("document.getElementById('tvStatus')?.textContent")
        if c and c != "--" and st and "识别" not in st and "准备" not in st and "读取" not in st:
            break
    print(f"首次识别: count={c} status={st!r}", flush=True)
    vis = ev("!document.getElementById('btnPrecise').hidden")
    print(f"精准按钮可见={vis}", flush=True)
    shot("p1.png")

    if vis:
        t0 = time.time()
        ev("document.getElementById('btnPrecise').click()")
        for i in range(90):
            time.sleep(1)
            st2 = ev("document.getElementById('tvStatus')?.textContent")
            if st2 and ("融合" in st2 or "失败" in st2):
                break
        cost = time.time() - t0
        c2 = ev("document.getElementById('tvCount')?.textContent")
        print(f"精准后: count={c2} 耗时={cost:.1f}s status={st2!r}", flush=True)
        shot("p2.png")
    ws.close()
finally:
    proc.terminate()
