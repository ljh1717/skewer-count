import time, sys, os
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By

os.makedirs(r"D:/yolo_test/lab_out", exist_ok=True)
opt = Options()
opt.add_argument("--headless=new")
opt.add_argument("--window-size=390,860")
opt.add_argument("--hide-scrollbars")
opt.add_experimental_option("mobileEmulation", {
    "deviceMetrics": {"width": 390, "height": 860, "pixelRatio": 2, "touch": True, "mobile": True}})
d = webdriver.Chrome(options=opt)
#d.set_page_load_timeout(90)
try:
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080/?img=test/09.jpg"
    tag = sys.argv[2] if len(sys.argv) > 2 else "shot"
    d.get(url)

    # 等推理完成
    for i in range(120):
        cnt = d.execute_script("return document.getElementById('tvCount').textContent")
        st  = d.execute_script("return document.getElementById('tvStatus').textContent")
        if cnt not in ("--", "", None) and "识别" not in st and "准备" not in st:
            break
        time.sleep(1)
    print("count =", cnt, "| status =", st)

    # 等提示条（可疑度是异步算的）
    for i in range(25):
        vis = d.execute_script("return !document.getElementById('reviewBar').hidden")
        if vis: break
        time.sleep(0.4)
    txt = d.execute_script("return document.getElementById('rvText').textContent")
    print("reviewBar visible =", vis, "|", txt)

    d.save_screenshot(rf"D:/yolo_test/lab_out/{tag}_1.png")

    if vis:
        d.execute_script("document.getElementById('btnReview').click()")
        time.sleep(0.8)
        d.save_screenshot(rf"D:/yolo_test/lab_out/{tag}_2.png")
        t2 = d.execute_script("return document.getElementById('rvText').textContent")
        print("after review:", t2)
        d.execute_script("document.getElementById('btnDrop').click()")
        time.sleep(0.8)
        d.save_screenshot(rf"D:/yolo_test/lab_out/{tag}_3.png")
        c3 = d.execute_script("return document.getElementById('tvCount').textContent")
        t3 = d.execute_script("return document.getElementById('rvText').textContent")
        print("after drop: count =", c3, "|", t3)
finally:
    d.quit()
