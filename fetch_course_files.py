"""Fetch original ML2 homework support files for local use."""
import argparse
import gzip
import shutil
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
BASE = "https://raw.githubusercontent.com/usamec/ml2/master/hw1a/"

def fetch(name):
    target = ROOT / name
    if target.exists():
        print(f"Already present: {name}")
        return target
    temporary = ROOT / (name + ".download")
    try:
        with urlopen(BASE + name, timeout=60) as response, temporary.open("wb") as out:
            shutil.copyfileobj(response, out)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Downloaded: {name}")
    return target

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=["none", "easy", "hard", "all"], default="none")
    args = parser.parse_args()
    for name in ("generator.py", "evaluate.py"):
        fetch(name)
    if args.data in ("easy", "all"):
        fetch("eval_easy.json")
    if args.data in ("hard", "all"):
        archive = fetch("eval_hard.json.gz")
        target = ROOT / "eval_hard.json"
        if not target.exists():
            temporary = ROOT / "eval_hard.json.download"
            try:
                with gzip.open(archive, "rb") as source, temporary.open("wb") as out:
                    shutil.copyfileobj(source, out)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            print(f"Extracted: {target.name}")

if __name__ == "__main__":
    main()
