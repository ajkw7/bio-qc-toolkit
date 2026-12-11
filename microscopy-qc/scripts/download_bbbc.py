#!/usr/bin/env python3
"""Download and unpack Broad Bioimage Benchmark Collection archives.

    python scripts/download_bbbc.py URL [URL ...] -d data/BBBC006

Each zip is unpacked into its own sub-folder (named after the zip) so that folder names
such as ``BBBC006_v1_images_z_16`` stay available as metadata. Look up the exact file URLs
on the dataset page, e.g. https://bbbc.broadinstitute.org/BBBC006 - this script does not
guess them. Zip members with absolute paths or ``..`` are skipped.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path


def safe_extract(zf: zipfile.ZipFile, dest: Path) -> int:
    dest = dest.resolve()
    n = 0
    for info in zf.infolist():
        target = (dest / info.filename).resolve()
        if dest not in target.parents and target != dest:
            print(f"  skipping unsafe path: {info.filename}", file=sys.stderr)
            continue
        zf.extract(info, dest)
        n += not info.is_dir()
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("urls", nargs="+")
    ap.add_argument("-d", "--dest", default="data", help="download folder (default: data)")
    ap.add_argument("--keep-zip", action="store_true")
    args = ap.parse_args(argv)

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for url in args.urls:
        name = url.rstrip("/").rsplit("/", 1)[-1]
        zpath = dest / name
        if not zpath.exists():
            print(f"downloading {url}")
            with urllib.request.urlopen(url) as r, open(zpath, "wb") as f:
                shutil.copyfileobj(r, f)
        out = dest / zpath.stem
        with zipfile.ZipFile(zpath) as zf:
            n = safe_extract(zf, out)
        print(f"  {n} files -> {out}")
        if not args.keep_zip:
            zpath.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
