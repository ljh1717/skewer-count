#!/usr/bin/env python3
"""本地开发服务器。

比 `python -m http.server` 多做两件事：
  1. 下发 COOP / COEP 响应头 —— 没有它 SharedArrayBuffer 用不了，
     onnxruntime 会退回单线程，测出来的速度会慢一倍，白测。
  2. 给 .wasm / .onnx / .mjs 补正确的 Content-Type —— 否则模块加载会报错。

用法：
    python serve.py           # 监听 8080，手机连同一 WiFi 可访问
    python serve.py 9000      # 换端口
"""

import http.server
import os
import socket
import socketserver
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).parent.resolve()


class Handler(http.server.SimpleHTTPRequestHandler):
    # 补几个 Python 默认不认识的 MIME
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
        ".onnx": "application/octet-stream",
        ".json": "application/json",
    }

    def end_headers(self):
        # 这两行是多线程 WASM 的前提，缺一不可
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")

        # 模型、运行时、图片这类大文件必须让浏览器缓存起来，
        # 否则每次刷新都要重下 28 MB。HTML/CSS/JS 强制不缓存，改完刷新就生效。
        # （CSS 以前也缓存 1 天，结果改样式后手机上看不到，排查了半天）
        path = self.path.split("?")[0].lower()
        if path.endswith((".onnx", ".wasm", ".mjs", ".jpg", ".jpeg", ".png")):
            self.send_header("Cache-Control", "public, max-age=86400")
        else:
            self.send_header("Cache-Control", "no-store")

        super().end_headers()

    def log_message(self, fmt, *args):
        # 只打状态码，别刷屏
        sys.stderr.write(f"  {args[1] if len(args) > 1 else ''} {args[0] if args else ''}\n")


def local_ip() -> str:
    """拿到本机在局域网里的地址，用来给手机输。"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


class Server(socketserver.ThreadingTCPServer):
    # 端口释放后立刻可重用，避免反复重启时报 Address already in use
    allow_reuse_address = True
    daemon_threads = True


def main():
    # 优先级：命令行参数 > PORT 环境变量 > 8080
    # 云端托管时会注入 PORT，本地开发则用 8080
    if len(sys.argv) > 1:
        port = int(sys.argv[1])
    else:
        port = int(os.environ.get("PORT", 8080))

    handler = partial(Handler, directory=str(ROOT))

    with Server(("0.0.0.0", port), handler) as httpd:
        ip = local_ip()
        print()
        print("  签子计数器 · 网页版本地服务")
        print("  " + "-" * 46)
        print(f"  电脑上打开:  http://localhost:{port}")
        print(f"  手机上打开:  http://{ip}:{port}")
        print()
        print("  手机要和电脑连同一个 WiFi。")
        print("  Ctrl+C 停止。")
        print()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n  已停止。")


if __name__ == "__main__":
    main()
