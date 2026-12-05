"""Download the local CPU report generation LLM (Qwen2.5-1.5B-Instruct Q4_K_M) from Hugging Face.

Downloads `qwen2.5-1.5b-instruct-q4_k_m.gguf` from `Qwen/Qwen2.5-1.5B-Instruct-GGUF`
into `backend/models/llm/` using resumable streaming HTTPS, skipping valid existing
files and verifying GGUF header integrity.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import httpx

REPO_ID = os.getenv("REPORT_LLM_HF_REPO_ID", "Qwen/Qwen2.5-1.5B-Instruct-GGUF")
MODEL_FILENAME = os.getenv(
    "REPORT_LLM_FILENAME", "qwen2.5-1.5b-instruct-q4_k_m.gguf"
)
SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
DEFAULT_TARGET_DIR = BACKEND_DIR / "models" / "llm"
MIN_EXPECTED_BYTES = 500 * 1024 * 1024  # Q4_K_M 1.5B GGUF is ~1.0 GB
CHUNK_SIZE = 1024 * 1024  # 1 MiB
MAX_RETRIES = 10


def _format_size(num_bytes: int) -> str:
    """Return a human-readable size string alongside exact byte count."""
    mb = num_bytes / (1024 * 1024)
    return f"{mb:.2f} MB ({num_bytes:,} bytes)"


def _is_valid_gguf(path: Path, expected_bytes: int | None = None) -> bool:
    """Verify that the target GGUF file exists, matches expected size, and starts with 'GGUF'."""
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size < MIN_EXPECTED_BYTES:
        return False
    if expected_bytes is not None and size != expected_bytes:
        return False
    try:
        with path.open("rb") as handle:
            magic = handle.read(4)
        return magic == b"GGUF"
    except OSError:
        return False


def _download_with_resume(
    url: str,
    dest_path: Path,
    token: str | None = None,
) -> int | None:
    """Stream download `url` to `dest_path` using HTTP Range resume on transient errors."""
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    headers: dict[str, str] = {"User-Agent": "chest-xray-genai-downloader/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    expected_total: int | None = None
    last_reported_mb = -1

    for attempt in range(1, MAX_RETRIES + 1):
        existing_size = part_path.stat().st_size if part_path.is_file() else 0
        req_headers = dict(headers)
        if existing_size > 0:
            req_headers["Range"] = f"bytes={existing_size}-"

        try:
            timeout = httpx.Timeout(connect=30.0, read=60.0, write=30.0, pool=30.0)
            with httpx.Client(follow_redirects=True, timeout=timeout) as client:
                with client.stream("GET", url, headers=req_headers) as response:
                    if response.status_code == 416 and expected_total is not None and existing_size >= expected_total:
                        break
                    response.raise_for_status()

                    if response.status_code == 200:
                        existing_size = 0
                        mode = "wb"
                        content_len = response.headers.get("Content-Length")
                        if content_len and content_len.isdigit():
                            expected_total = int(content_len)
                    elif response.status_code == 206:
                        mode = "ab"
                        content_range = response.headers.get("Content-Range", "")
                        if "/" in content_range:
                            total_str = content_range.rsplit("/", 1)[-1]
                            if total_str.isdigit():
                                expected_total = int(total_str)
                    else:
                        raise RuntimeError(f"Unexpected HTTP status {response.status_code}")

                    if expected_total is not None and attempt == 1:
                        print(f"[INFO] Expected size: {_format_size(expected_total)}")

                    downloaded = existing_size
                    with part_path.open(mode) as handle:
                        for chunk in response.iter_bytes(chunk_size=CHUNK_SIZE):
                            if not chunk:
                                continue
                            handle.write(chunk)
                            downloaded += len(chunk)
                            current_mb = int(downloaded // (50 * 1024 * 1024)) * 50
                            if current_mb > last_reported_mb:
                                last_reported_mb = current_mb
                                if expected_total:
                                    pct = (downloaded / expected_total) * 100.0
                                    print(
                                        f"[DOWN] {downloaded / (1024 * 1024):.1f} / "
                                        f"{expected_total / (1024 * 1024):.1f} MB ({pct:.1f}%)",
                                        flush=True,
                                    )
                                else:
                                    print(
                                        f"[DOWN] {downloaded / (1024 * 1024):.1f} MB",
                                        flush=True,
                                    )

            actual_size = part_path.stat().st_size if part_path.is_file() else 0
            if expected_total is None or actual_size >= expected_total:
                break
            print(
                f"[WARN] Stream ended early ({actual_size}/{expected_total} bytes); resuming...",
                flush=True,
            )
        except Exception as exc:
            wait_s = min(15, 2 * attempt)
            print(
                f"[WARN] Attempt {attempt}/{MAX_RETRIES} interrupted ({type(exc).__name__}: {exc}); "
                f"retrying in {wait_s}s...",
                flush=True,
            )
            time.sleep(wait_s)
    else:
        raise RuntimeError(f"Exceeded {MAX_RETRIES} download retries for {url}")

    part_path.replace(dest_path)
    return expected_total


def download_report_model(target_dir: Path = DEFAULT_TARGET_DIR) -> int:
    """Download and verify the GGUF model into `target_dir`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    token = os.getenv("HF_TOKEN") or None
    dest_path = target_dir / MODEL_FILENAME
    url = f"https://huggingface.co/{REPO_ID}/resolve/main/{MODEL_FILENAME}"

    print(f"Repository : {REPO_ID}")
    print(f"Filename   : {MODEL_FILENAME}")
    print(f"Destination: {dest_path}")
    print("-" * 60)

    if _is_valid_gguf(dest_path):
        print(
            f"[SKIP] {MODEL_FILENAME} already exists and is valid "
            f"({_format_size(dest_path.stat().st_size)})"
        )
        return 0

    try:
        expected_bytes = _download_with_resume(url=url, dest_path=dest_path, token=token)
    except Exception as exc:
        print(f"[ERROR] Failed to download '{MODEL_FILENAME}': {exc}", file=sys.stderr)
        return 1

    if not _is_valid_gguf(dest_path, expected_bytes=expected_bytes):
        print(
            f"[ERROR] Downloaded file failed GGUF verification: {dest_path}",
            file=sys.stderr,
        )
        return 1

    print(
        f"[OK] Verified {MODEL_FILENAME} ({_format_size(dest_path.stat().st_size)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(download_report_model())
