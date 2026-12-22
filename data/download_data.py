"""Download the UCI Machine Learning Repository Ecoli dataset.

Source:
    UCI Machine Learning Repository — Ecoli Dataset
    https://archive.ics.uci.edu/ml/machine-learning-databases/ecoli/
"""

from pathlib import Path
import urllib.request

BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/ecoli"
FILES = ("ecoli.data", "ecoli.names")


def download_ecoli(target_dir: Path | None = None) -> None:
    if target_dir is None:
        target_dir = Path(__file__).resolve().parent
    target_dir.mkdir(parents=True, exist_ok=True)
    for fname in FILES:
        dest = target_dir / fname
        url = f"{BASE_URL}/{fname}"
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
        print(f"  Saved {dest.stat().st_size:,} bytes")


if __name__ == "__main__":
    download_ecoli()
