"""Drive the Streamlit app in headless Chromium, validate the demos, and capture screenshots.

Usage (development only, requires the dev-only "browser" dependency group):
    uv sync --group dev --group browser
    uv run playwright install chromium
    uv run python scripts/capture_screenshots.py

The app runs in mock mode with a clean environment, so no credentials or network model
access are used. Screenshots are written to docs/images/ at 1440x1000.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Browser, Locator, Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "images"
VIEWPORT = {"width": 1440, "height": 1000}
READY_TIMEOUT_MS = 60_000

# Questions and expected text (rendered form) for each built-in demonstration.
DEMOS = [
    ("Specific employee policy", "16 weeks", "answered"),
    ("Numerical security requirement", "20 characters", "answered"),
    ("Cross-document question", "acknowledged within 15 minutes", "answered"),
    ("Media operations question", "Checksums must be verified", "answered"),
    ("Unrelated question", "do not contain enough evidence", "insufficient_evidence"),
]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def start_app(port: int) -> subprocess.Popen[bytes]:
    env = {key: value for key, value in os.environ.items() if key != "OPENAI_API_KEY"}
    env.update(
        IDA_EMBEDDING_PROVIDER="mock",
        IDA_ANSWER_PROVIDER="mock",
        PYTHONUNBUFFERED="1",
    )
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "streamlit_app.py",
        "--server.headless=true",
        f"--server.port={port}",
        "--browser.gatherUsageStats=false",
    ]
    return subprocess.Popen(  # noqa: S603 - fixed local command
        command,
        cwd=ROOT,
        env=env,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def wait_for_health(port: int, process: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 60
    url = f"http://127.0.0.1:{port}/_stcore/health"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Streamlit exited before it became healthy.")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:  # noqa: S310 - localhost
                if response.read().decode().strip() == "ok":
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError("Streamlit did not become healthy within 60 seconds.")


def stop_app(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def settle(page: Page) -> None:
    """Wait until Streamlit has finished running and no status widget is visible."""
    page.wait_for_load_state("networkidle")
    status = page.locator('[data-testid="stStatusWidget"]')
    expect(status).to_have_count(0, timeout=READY_TIMEOUT_MS)
    page.wait_for_timeout(400)


def assert_no_app_errors(page: Page) -> None:
    exceptions = page.locator('[data-testid="stException"]')
    if exceptions.count():
        raise AssertionError(f"Streamlit reported {exceptions.count()} exception(s).")
    errors = page.locator('[data-testid="stAlertContentError"]')
    if errors.count():
        raise AssertionError(f"The app shows an error: {errors.first.inner_text()}")


def ask(page: Page, purpose: str) -> None:
    page.get_by_role("button", name=purpose, exact=True).click()
    settle(page)
    page.get_by_role("button", name="Get answer").click()
    settle(page)


def capture(page: Page, name: str, target: Locator | None = None) -> Path:
    if target is not None:
        target.scroll_into_view_if_needed()
        page.wait_for_timeout(300)
    path = OUT_DIR / name
    page.screenshot(path=str(path), full_page=False)
    return path


def run(browser: Browser, port: int) -> list[Path]:
    page = browser.new_page(viewport=VIEWPORT, device_scale_factor=1)
    base = f"http://127.0.0.1:{port}"
    page.goto(base, wait_until="networkidle", timeout=READY_TIMEOUT_MS)
    expect(page.get_by_text("Intelligent Document Assistant").first).to_be_visible(
        timeout=READY_TIMEOUT_MS
    )
    settle(page)
    assert_no_app_errors(page)

    page.get_by_role("button", name="Load samples").click()
    expect(page.get_by_text("Synthetic sample library indexed.")).to_be_visible(
        timeout=READY_TIMEOUT_MS
    )
    settle(page)
    expect(page.get_by_text("· synthetic").first).to_be_visible()
    assert_no_app_errors(page)
    shots = [capture(page, "dashboard.png")]

    # Demo 1: grounded answer, then the answer screenshot.
    purpose, expected, status = DEMOS[0]
    ask(page, purpose)
    expect(page.get_by_text("Answered from the indexed documents")).to_be_visible()
    expect(page.get_by_text(expected, exact=False).first).to_be_visible()
    assert_no_app_errors(page)
    shots.append(
        capture(page, "answer.png", page.get_by_text("Answered from the indexed documents"))
    )

    # Remaining demos: every answer must match its expected status and text.
    results: dict[str, str] = {purpose: status}
    for purpose, expected, status in DEMOS[1:]:
        ask(page, purpose)
        if status == "answered":
            expect(page.get_by_text("Answered from the indexed documents")).to_be_visible()
        else:
            expect(page.get_by_text("Insufficient evidence")).to_be_visible()
        expect(page.get_by_text(expected, exact=False).first).to_be_visible()
        assert_no_app_errors(page)
        results[purpose] = status

    # Citations: demo 3 cites two documents. Expand both expanders for the screenshot.
    ask(page, DEMOS[2][0])
    sources = page.get_by_text("Sources (", exact=False).first
    sources.click()
    page.get_by_text("Retrieved passages and similarity scores").click()
    settle(page)
    expect(page.get_by_text("incident-response-runbook.txt").first).to_be_visible()
    expect(page.get_by_text("information-security-policy.docx").first).to_be_visible()
    assert_no_app_errors(page)
    shots.append(capture(page, "citations.png", sources))

    # Insufficient evidence: unrelated question.
    ask(page, DEMOS[4][0])
    expect(page.get_by_text("Insufficient evidence")).to_be_visible()
    assert_no_app_errors(page)
    shots.append(
        capture(page, "insufficient-evidence.png", page.get_by_text("Insufficient evidence"))
    )

    print("Demo outcomes:")
    for purpose, status in results.items():
        print(f"  {purpose}: {status}")
    page.close()
    return shots


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    port = free_port()
    process = start_app(port)
    try:
        wait_for_health(port, process)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            try:
                shots = run(browser, port)
            finally:
                browser.close()
    finally:
        stop_app(process)

    for shot in shots:
        size = shot.stat().st_size
        if size == 0:
            raise SystemExit(f"Empty screenshot: {shot}")
        print(f"Wrote {shot.relative_to(ROOT)} ({size:,} bytes)")


if __name__ == "__main__":
    main()
