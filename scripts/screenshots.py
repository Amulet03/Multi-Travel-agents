"""用本机 Chrome（Playwright，无需另外下载浏览器）打开正在运行的界面并截图，同时做一次真实浏览器冒烟检查。

    streamlit run app.py --server.port 8765 --server.headless true   # 另开终端
    python scripts/screenshots.py http://localhost:8765 docs/screenshots
依赖：pip install playwright（仅用于截图，不是运行项目所必需）。
"""
from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

TABS = {1: "① 导入笔记", 2: "② 确认地点", 3: "③ 出行条件", 4: "④ 选城市", 5: "⑤ 行程", 6: "⑥ 修改与复核"}


def main(base: str, out: str) -> None:
    Path(out).mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True)
        page = b.new_page(viewport={"width": 1500, "height": 1100})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        for n, name in TABS.items():
            page.goto(f"{base}/?tab={n}", wait_until="networkidle")
            page.get_by_role("tab", name=name).wait_for(timeout=30000)
            page.wait_for_timeout(2500)
            page.screenshot(path=f"{out}/tab{n}.png", full_page=True)
            body = page.inner_text("body")
            print(n, name, "| 字符数", len(body), "| 有异常提示" if ("Traceback" in body or "Error:" in body) else "| 正常",
                  "| svg", page.locator("svg[viewBox='0 0 720 440']").count())
        print("页面脚本错误：", errors or "无")
        b.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8765", sys.argv[2] if len(sys.argv) > 2 else "docs/screenshots")
