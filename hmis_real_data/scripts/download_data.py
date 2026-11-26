"""Download the real HMIS data used by this project into data/raw/hmis (works on Windows, macOS and Linux).

HMIS (Health Management Information System, Ministry of Health & Family Welfare) publishes
district x month item-wise reports for every state, incl. medicine stock positions and disease
case counts. hmis.mohfw.gov.in is not reachable from outside India, so we use a public GitHub
mirror of the official CSV exports, pinned to a commit. Needs git on PATH.

Run: uv run python scripts/download_data.py
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

MIRROR = "https://github.com/dcs-sastra/Kosaksi-Pasapugazh-and-experiments"
COMMIT = "fa0f3b83e15e5cc0f9ea6c824f257042ced7e4c2"
YEARS = ["2017-2018", "2018-2019", "2019-2020"]  # one consistent report format (items 19.x stock, 10.x/11.x disease)
DEST = Path(__file__).resolve().parent.parent / "data" / "raw" / "hmis"


def git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        git("clone", "-q", "--filter=blob:none", "--no-checkout", MIRROR, tmp)
        git("sparse-checkout", "set", *[f"data/raw/Health - HMIS/{y}" for y in YEARS], cwd=tmp)
        git("checkout", "-q", COMMIT, cwd=tmp)
        DEST.mkdir(parents=True, exist_ok=True)
        for y in YEARS:
            shutil.rmtree(DEST / y, ignore_errors=True)
            shutil.move(str(Path(tmp, "data/raw/Health - HMIS", y, y)), DEST / y)
    print(f"downloaded HMIS {', '.join(YEARS)} -> {DEST}")


if __name__ == "__main__":
    main()
