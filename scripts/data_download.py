"""Download raw text datasets for LLM-from-scratch experiments.

Usage:
    python scripts/data_download.py
    python scripts/data_download.py --dataset tinyshakespeare
    python scripts/data_download.py --dataset tinyshakespeare --force
"""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlretrieve

REPO_ROOT = Path(__file__).resolve().parent.parent

DATASETS: dict[str, dict[str, str]] = {
    "tinyshakespeare": {
        "url": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "filename": "tinyshakespeare/input.txt",
    },
}


def download_dataset(name: str, data_dir: Path, force: bool = False) -> Path:
    """Download a registered dataset atomically to `data_dir`."""
    if name not in DATASETS:
        supported = ", ".join(sorted(DATASETS))
        raise ValueError(f"Unknown dataset '{name}'. Supported: {supported}")

    spec = DATASETS[name]
    dest = data_dir / spec["filename"]
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force:
        print(f"[skip] {dest} already exists ({dest.stat().st_size:,} bytes). Use --force to re-download.")
        return dest

    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    print(f"[download] {name} -> {dest}")
    try:
        urlretrieve(spec["url"], tmp_path)
        if tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded file is empty: {spec['url']}")
        tmp_path.replace(dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    print(f"[done] saved {dest.stat().st_size:,} bytes")
    return dest


def inspect_text_file(path: Path) -> None:
    """Print basic corpus statistics useful before tokenization or modeling."""
    raw_bytes = path.read_bytes()
    text = raw_bytes.decode("utf-8")
    chars = sorted(set(text))

    print("\n--- Corpus Summary ---")
    print(f"Path:        {path}")
    print(f"Bytes:       {len(raw_bytes):,}")
    print(f"Chars:       {len(text):,}")
    print(f"Bytes/char:  {len(raw_bytes) / len(text):.4f}")
    print(f"Vocab size:  {len(chars)} unique chars")
    print(f"Vocab:       {''.join(chars)!r}")
    print(f"\nFirst 200 chars:\n{text[:200]}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download datasets into data/.")
    parser.add_argument(
        "--dataset",
        default="tinyshakespeare",
        choices=sorted(DATASETS),
        help="Dataset to download (default: tinyshakespeare).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Output root directory (default: <repo>/data).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the file already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = download_dataset(args.dataset, args.data_dir, force=args.force)
    inspect_text_file(path)


if __name__ == "__main__":
    main()
