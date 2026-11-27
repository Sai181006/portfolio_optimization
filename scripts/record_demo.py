"""Record docs/images/demo.gif from the running app. Needs Google Chrome.

uv run streamlit run app.py --server.headless true --server.port 8501
uv run --with playwright python scripts/record_demo.py
"""

import io
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

URL = "http://localhost:8501"
OUT = Path(__file__).resolve().parents[1] / "docs" / "images" / "demo.gif"
SIZE = {"width": 1200, "height": 800}


def settle(page):
    """Wait until the app has finished running and charts have drawn."""
    time.sleep(2)
    page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=180_000)
    time.sleep(2)


def main():
    frames = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        page = browser.new_page(viewport=SIZE, color_scheme="light")
        page.goto(URL)
        page.get_by_role("button", name="Run analysis").wait_for(timeout=60_000)
        settle(page)

        def capture():
            image = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
            frames.append(image.resize((900, 600), Image.Resampling.LANCZOS))

        capture()
        page.get_by_role("button", name="Run analysis").click()
        settle(page)
        capture()
        page.get_by_role("tab", name="Frontier").click()
        settle(page)
        capture()
        page.get_by_role("tab", name="Backtest").click()
        page.get_by_role("button", name="Run backtest").click()
        settle(page)
        capture()
        page.get_by_text("Verdict against equal weight").scroll_into_view_if_needed()
        settle(page)
        capture()
        page.get_by_role("tab", name="Risk").click()
        page.get_by_text("Simulation model").first.scroll_into_view_if_needed()
        settle(page)
        capture()
        browser.close()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        OUT, save_all=True, append_images=frames[1:], duration=2500, loop=0, optimize=True
    )
    print(f"Saved {OUT} with {len(frames)} frames, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
