"""Download the pre-trained Cura chest X-ray ensemble files from Hugging Face.

Downloads only the required model weights and configuration files from
`mjrq/cura-chest-xray` into `backend/models/cura/`, skipping valid existing files
and verifying integrity after download.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

REPO_ID = os.getenv("CURA_HF_REPO_ID", "mjrq/cura-chest-xray")
SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
DEFAULT_TARGET_DIR = BACKEND_DIR / "models" / "cura"

REQUIRED_FILES: tuple[str, ...] = (
    "densenet121_best.safetensors",
    "densenet169_best.safetensors",
    "convnext_tiny_best.safetensors",
    "config.json",
    "ensemble_thresholds.json",
)


def _format_size(num_bytes: int) -> str:
    """Return a human-readable size string alongside exact byte count."""
    mb = num_bytes / (1024 * 1024)
    return f"{mb:.2f} MB ({num_bytes:,} bytes)"


def _is_valid_file(path: Path) -> bool:
    """Verify that a downloaded file exists, is non-empty, and parses cleanly."""
    if not path.is_file():
        return False

    size = path.stat().st_size
    if size <= 0:
        return False

    if path.suffix == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False

    if path.suffix == ".safetensors":
        try:
            from safetensors import safe_open

            with safe_open(str(path), framework="pt", device="cpu") as handle:
                if not list(handle.keys()):
                    return False
        except Exception:
            return False

    return True


def download_cura_models(target_dir: Path = DEFAULT_TARGET_DIR) -> int:
    """Download and verify the required Cura model files into `target_dir`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    token = os.getenv("HF_TOKEN") or None

    print(f"Repository : {REPO_ID}")
    print(f"Destination: {target_dir}")
    print("-" * 60)

    for filename in REQUIRED_FILES:
        dest_path = target_dir / filename
        if _is_valid_file(dest_path):
            print(f"[SKIP] {filename} already exists and is valid ({_format_size(dest_path.stat().st_size)})")
            continue

        print(f"[DOWN] Downloading {filename} ...")
        try:
            cached_file = Path(
                hf_hub_download(
                    repo_id=REPO_ID,
                    filename=filename,
                    token=token,
                )
            )
            shutil.copy2(cached_file, dest_path)
        except HfHubHTTPError as exc:
            print(
                f"[ERROR] Hugging Face HTTP error while downloading '{filename}': {exc}",
                file=sys.stderr,
            )
            return 1
        except LocalEntryNotFoundError as exc:
            print(
                f"[ERROR] File '{filename}' could not be retrieved from cache or hub: {exc}",
                file=sys.stderr,
            )
            return 1
        except OSError as exc:
            print(
                f"[ERROR] Network or filesystem error while downloading '{filename}': {exc}",
                file=sys.stderr,
            )
            return 1
        except Exception as exc:
            print(
                f"[ERROR] Unexpected error while downloading '{filename}': {exc}",
                file=sys.stderr,
            )
            return 1

    print("-" * 60)
    print("Verifying downloaded files:")

    total_bytes = 0
    missing_or_invalid: list[str] = []

    for filename in REQUIRED_FILES:
        dest_path = target_dir / filename
        if not _is_valid_file(dest_path):
            missing_or_invalid.append(filename)
            print(f"  [FAIL] {filename} (missing or invalid)")
            continue

        size = dest_path.stat().st_size
        total_bytes += size
        print(f"  [OK]   {filename:<32} {_format_size(size)}")

    if missing_or_invalid:
        print(
            f"[ERROR] Verification failed for: {', '.join(missing_or_invalid)}",
            file=sys.stderr,
        )
        return 1

    print("-" * 60)
    print(f"All {len(REQUIRED_FILES)} Cura files verified. Total size: {_format_size(total_bytes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(download_cura_models())
