"""Download and verify the Scrawler-open site model. All inference is local."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

REVISION = "877ff5905a1d6fe4e2097d78c97046040ee15eae"
URL = f"https://huggingface.co/levossadtchi/Scrawler-open/resolve/{REVISION}/"
HOME = Path(os.environ.get("HANDWRITTEN_GEN_HOME", Path.home() / ".cache/handwrittenGen/site")).expanduser().resolve()
FILES = json.loads(Path(__file__).with_name("site.json").read_text(encoding="utf-8"))


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(path, spec):
    size, digest = spec
    return path.is_file() and path.stat().st_size == size and sha(path) == digest


def check():
    missing = [key for key, spec in FILES.items() if not verified(HOME / key, spec)]
    if missing:
        raise SystemExit("Missing or invalid site weights in " + str(HOME) + ": "
                         + ", ".join(missing) + "\nRun python -m handwritten_gen.weights")


def download(key, spec, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as f:
        tmp = Path(f.name)
    try:
        req = Request(URL + key, headers={"User-Agent": "handwrittenGen/0.1"})
        with urlopen(req, timeout=90) as response, tmp.open("wb") as file:
            while chunk := response.read(1024 * 1024):
                if file.tell() + len(chunk) > spec[0]:
                    raise ValueError(f"Oversized checkpoint: {key}")
                file.write(chunk)
        if not verified(tmp, spec):
            raise ValueError(f"Size or SHA-256 mismatch: {key}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing files without network access")
    args = parser.parse_args()
    if not args.check:
        print("Scrawler-open site · Lev Ossadtchi · CC BY-NC 4.0 · https://creativecommons.org/licenses/by-nc/4.0/")
        for key, spec in FILES.items():
            path = HOME / key
            if verified(path, spec):
                continue
            if path.exists():
                raise SystemExit(f"Unexpected file at {path}. Move it aside or set HANDWRITTEN_GEN_HOME.")
            print("Downloading", key, flush=True)
            for attempt in range(3):
                try:
                    download(key, spec, path)
                    break
                except (URLError, TimeoutError, ConnectionError) as err:
                    if attempt == 2:
                        raise SystemExit(f"Download failed for {key} ({err}). Retry or use the manual setup.") from err
                    time.sleep(2 ** attempt)
    check()
    print(f"Verified {len(FILES)} files in {HOME}")


if __name__ == "__main__":
    main()
