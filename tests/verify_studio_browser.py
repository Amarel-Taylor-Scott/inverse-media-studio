"""Headless Playwright browser verification for Inverse Media Studio index.html."""

from __future__ import annotations

import functools
import http.server
import socketserver
import sys
import threading
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs" / "studio_qa"
    out_dir.mkdir(parents=True, exist_ok=True)

    handler = functools.partial(_Quiet, directory=str(root))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    console_errors: list[str] = []
    page_errors: list[str] = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=True,
                args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"],
            )
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle")
            page.wait_for_timeout(600)

            desktop_overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            page.screenshot(path=str(out_dir / "studio_desktop_scene.png"), full_page=False)

            page.select_option("#presetSelect", "orbital_ring_world")
            page.select_option("#lookSelect", "monolith_metallic")
            page.wait_for_timeout(400)
            page.screenshot(path=str(out_dir / "studio_desktop_orbital_ring.png"), full_page=False)

            page.click('button[data-mode="performer"]')
            page.select_option("#presetSelect", "dance_stage")
            page.select_option("#lookSelect", "photoreal_pbr")
            page.wait_for_timeout(400)
            page.screenshot(path=str(out_dir / "studio_desktop_performer.png"), full_page=False)

            page.click('button[data-mode="music"]')
            page.wait_for_timeout(400)
            page.screenshot(path=str(out_dir / "studio_desktop_music.png"), full_page=False)

            page.click('button[data-mode="avsync"]')
            page.wait_for_timeout(400)
            page.screenshot(path=str(out_dir / "studio_desktop_avsync.png"), full_page=False)

            mobile = browser.new_page(viewport={"width": 390, "height": 844})
            mobile.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle")
            mobile.wait_for_timeout(400)
            mobile_overflow = mobile.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            mobile.close()
            browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()

    print(
        f"BROWSER_QA desktop_overflow={desktop_overflow} mobile_overflow={mobile_overflow} "
        f"console_errors={len(console_errors)} page_errors={len(page_errors)}"
    )
    if console_errors or page_errors or desktop_overflow > 0 or mobile_overflow > 0:
        print("ERRORS:", console_errors, page_errors)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
