"""Fetch the OpenNeuro snapshot using resumable transfers and atomic renames."""

import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path("data/ds004408")
url = "https://s3.amazonaws.com/openneuro.org/"
manifest = Path("manifest.json")


def fetch(item):
    f, (size, digest) = item
    p = root / f
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = Path(str(p) + ".part")
    for attempt in range(10):
        if p.exists() and p.stat().st_size == size:
            return
        if not tmp.exists() or tmp.stat().st_size < size:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "-C",
                    "-",
                    "--connect-timeout",
                    "20",
                    "--speed-limit",
                    "1000",
                    "--speed-time",
                    "60",
                    "-o",
                    str(tmp),
                    url + "ds004408/" + f,
                ],
                check=False,
            )
        if tmp.exists() and tmp.stat().st_size >= size:
            if tmp.stat().st_size == size and (
                "-" in digest or hashlib.md5(tmp.read_bytes()).hexdigest() == digest
            ):
                tmp.replace(p)
                return
            tmp.unlink()
        time.sleep(2)
    print("FAILED", f, flush=True)


if __name__ == "__main__":
    files = json.loads(manifest.read_text())
    print(len(files), sum(x[0] for x in files.values()), flush=True)

    def order(f):
        if not f.startswith("sub"):
            return (0, 0) if ".wav" not in f else (int(f[13:15]), 0)
        s, r = int(f[4:7]), int(f.split("run-")[1][:2])
        return (r, s) if s == 1 else (20 + s, r)

    with ThreadPoolExecutor(6) as ex:
        for i, _ in enumerate(
            ex.map(fetch, sorted(files.items(), key=lambda x: order(x[0])))
        ):
            if i % 10 == 0:
                print(i, flush=True)
