"""Download the IFAB Laws of the Game PDF into data/raw/ (not committed).

The PDF is IFAB's document, so the repo keeps only this script, not the file.
Usage:  uv run python -m scripts.download_laws [--force]
"""

import argparse
import sys
from pathlib import Path

import httpx

SEASON = "2026/27"
URL = "https://www.theifab.com/downloads/laws-of-the-game-202627-single-pages?l=en"
DEST = Path(__file__).resolve().parents[1] / "data" / "raw" / "laws_of_the_game_2026_27_en.pdf"


def download(url: str = URL, dest: Path = DEST, force: bool = False) -> Path:
    if dest.exists() and not force:
        size_mb = dest.stat().st_size / 1e6
        print(f"Already have {dest.name} ({size_mb:.1f} MB); use --force to refresh")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    headers = {"User-Agent": "football-rag/0.1 (portfolio project)"}
    with httpx.stream("GET", url, follow_redirects=True, timeout=120, headers=headers) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)

    # Make sure we got a PDF and not an HTML error page.
    if tmp.read_bytes()[:5] != b"%PDF-":
        tmp.unlink()
        raise RuntimeError(f"Downloaded file is not a PDF (final URL: {r.url})")
    tmp.replace(dest)
    print(f"Saved IFAB Laws of the Game {SEASON} → {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    try:
        download(force=parser.parse_args().force)
    except Exception as exc:
        sys.exit(f"Download failed: {exc}")
