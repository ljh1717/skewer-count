"""用 CDP 直接驱动 Chrome（selenium 的 chromedriver 与 Chrome 157 小版本不匹配）。"""
import json, subprocess, time, urllib.request, base64, os, sys
import websocket

CHROME = r"C:/Program Files/Google/Chrome/Application/chrome.exe"
PORT = 9222
OUT = r"D:/yolo_test/lab_out"
PROFILE = os.path.join(os.environ.get("TEMP", "."), "cdp_profile_gc")

proc = subprocess.Popen([
    CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars", "--incognito",
    "--disable-dev-shm-usage", f"--remote-debugging-port={PORT}",
    "--window-size=414,896", f"--user-data-dir={PROFILE}", "about:blank",
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

try:
    tabs = None
    for _ in range(60):
        try:
            tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
            break
        except Exception:
            time.sleep(0.5)
    if not tabs:
        print("Chrome 没起来"); sys.exit(1)

    page = [t for t in tabs if t["type"] == "page"][0]
    ws = websocket.create_connection(page["webSocketDebuggerUrl"], timeout=180)
    _id = [0]

    def cmd(method, **params):
        _id[0] += 1
        ws.send(json.dumps({"id": _id[0], "method": method, "params": params}))
        while True:
            m = json.loads(ws.recv())
            if m.get("id") == _id[0]:
                return m

    def ev(expr):
        r = cmd("Runtime.evaluate", expression=expr, returnByValue=True)
        res = r.get("result", {}).get("result", {})
        return res.get("value")

    def shot(name):
        r = cmd("Page.captureScreenshot", format="png")
        p = os.path.join(OUT, name)
        open(p, "wb").write(base64.b64decode(r["result"]["data"]))
        return p

    cmd("Page.enable")
    cmd("Runtime.enable")
    cmd("Emulation.setDeviceMetricsOverride", width=414, height=896,
        deviceScaleFactor=2, mobile=True)

    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080/?img=test/09.jpg"
    tag = sys.argv[2] if len(sys.argv) > 2 else "cdp"
    cmd("Page.navigate", url=url)

    # 等模型下载 + 推理
    cnt = st = None
    for _ in range(150):
        time.sleep(1)
        cnt = ev("document.getElementById('tvCount')?.textContent")
        st = ev("document.getElementById('tvStatus')?.textContent")
        if cnt and cnt != "--" and st and "识别" not in st and "准备" not in st and "读取" not in st:
            break
    print(f"count={cnt}  status={st}")

    vis = False
    txt = ""
    for _ in range(20):
        vis = ev("!document.getElementById('reviewBar').hidden")
        txt = ev("document.getElementById('rvText').textContent")
        if vis:
            break
        time.sleep(0.3)
    print(f"提示条={vis}  文本={txt!r}")
    print("截图:", shot(f"{tag}_1.png"))

    if vis:
        ev("document.getElementById('btnReview').click()")
        time.sleep(1.0)
        print("核对中:", ev("document.getElementById('rvText').textContent"))
        print("截图:", shot(f"{tag}_2.png"))
        ev("document.getElementById('btnDrop').click()")
        time.sleep(1.0)
        print("删一个后 count =", ev("document.getElementById('tvCount').textContent"),
              "|", ev("document.getElementById('rvText').textContent"))
        print("截图:", shot(f"{tag}_3.png"))

    ws.close()
finally:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
