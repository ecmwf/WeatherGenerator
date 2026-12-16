# ruff: noqa: T201
"""Move one raw latent inference run from scratch to the raw archive, unchanged.

usage: move_raw.py RUN_DIR DEST_ROOT [--delete-source]

RUN_DIR is a lat<YYYYMMDD>t<HHMM>sdnbraw or ...sdnbrt run (4 rank zips of the WeatherGenerator
output, 8 inits x 41 latent states). It is copied byte for byte to DEST_ROOT/<YYYY>/<run>/:
  1. every file is copied while its SHA-256 is computed from the source bytes;
  2. the copy is read back and its SHA-256 must match;
  3. the copied zips are opened and checked: each sample has latent steps 0..40 whose
     valid_interval is [base + 6h*k, base + 6h*(k+1)); duplicate and missing inits of the
     run's 48-h block are reported (the data loader wraps around past unloadable samples);
  4. MANIFEST.json (files, sizes, SHA-256, inits per zip, duplicates, missing) is written.
With --delete-source the scratch run is removed only after all of that succeeded.
"""

import argparse
import hashlib
import json
import pathlib
import re
import shutil
import sys
import time

import numpy as np
import zarr
from zarr.storage import ZipStore

RUN_NAME = re.compile(r"lat(\d{8})t(\d{4})(sdnbraw|sdnbrt)")
# the run tag says which input streams the run used
INPUTS = {
    "sdnbraw": "the checkpoint's own streams",
    "sdnbrt": "checkpoint streams with production/streams_rt merged over them",
}
STEPS = 41
INITS_PER_RUN = 8
STEP = np.timedelta64(6, "h")
BLOCK = 64 * 2**20


def copy_hashing(src: pathlib.Path, dst: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        while chunk := fi.read(BLOCK):
            h.update(chunk)
            fo.write(chunk)
    return h.hexdigest()


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(BLOCK):
            h.update(chunk)
    return h.hexdigest()


def check_zip(path: pathlib.Path) -> list[str]:
    """Base times of the samples in one rank zip, after checking their latent steps."""
    root = zarr.open_group(ZipStore(path, mode="r"), mode="r")
    bases = []
    for sample in sorted(root.group_keys(), key=int):
        lat = root[sample]["latent"]
        steps = sorted(int(k) for k in lat.group_keys())
        if steps != list(range(STEPS)):
            raise ValueError(f"{path.name}:{sample} has steps {steps[:3]}..{steps[-3:]}")
        base = None
        for k in range(STEPS):
            vi = lat[str(k)]["valid_interval"][:].astype("datetime64[s]")
            base = vi[0] if base is None else base
            if not (vi[0] == base + k * STEP and vi[1] == base + (k + 1) * STEP):
                raise ValueError(f"{path.name}:{sample} step {k}: valid_interval {vi}")
        bases.append(str(base))
    return bases


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("run_dir")
    ap.add_argument("dest_root")
    ap.add_argument("--delete-source", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    src = pathlib.Path(args.run_dir)
    m = RUN_NAME.fullmatch(src.name)
    if not m:
        raise ValueError(f"{src.name} is not a raw production run (lat...sdnbraw or sdnbrt)")
    day, hhmm, tag = m.groups()
    zips = sorted(src.glob("validation_chkpt*_rank*.zip"))
    if len(zips) != 4:
        raise ValueError(f"{src}: {len(zips)} rank zips, expected 4")
    dst = pathlib.Path(args.dest_root) / day[:4] / src.name
    if (dst / "MANIFEST.json").exists():
        raise FileExistsError(f"{dst} is already complete")
    dst.mkdir(parents=True, exist_ok=True)

    files = {}
    for f in sorted(p for p in src.iterdir() if p.is_file()):
        digest = copy_hashing(f, dst / f.name)
        if sha256(dst / f.name) != digest:
            raise ValueError(f"{dst / f.name}: copy differs from the source")
        if (dst / f.name).stat().st_size != f.stat().st_size:
            raise ValueError(f"{dst / f.name}: size differs from the source")
        files[f.name] = {"bytes": f.stat().st_size, "sha256": digest}
        print(f"  copied {f.name} ({f.stat().st_size / 1e9:.2f} GB)", flush=True)

    inits = {z.name: check_zip(dst / z.name) for z in zips}
    first = np.datetime64(f"{day[:4]}-{day[4:6]}-{day[6:]}T{hhmm[:2]}:{hhmm[2:]}", "s")
    expected = [str(b) for b in first + STEP * np.arange(INITS_PER_RUN)]
    found = [b for bases in inits.values() for b in bases]
    if len(found) != INITS_PER_RUN:
        raise ValueError(f"{src.name}: {len(found)} samples, expected {INITS_PER_RUN}")
    unexpected = sorted(set(found) - set(expected))
    if unexpected:
        raise ValueError(f"{src.name}: inits outside its 48-h block: {unexpected}")
    duplicates = sorted({b for b in found if found.count(b) > 1})
    missing = [b for b in expected if b not in found]

    manifest = {
        "run": src.name,
        "model": "sdnbfpve (sdnbfpve_latest.chkpt)",
        "inputs": INPUTS[tag],
        "files": files,
        "inits": inits,
        "duplicates": duplicates,
        "missing": missing,
        "pairing": "state k of base time b covers [b + 6h*k, b + 6h*(k+1))",
        "moved_from": str(src),
        "created": np.datetime_as_string(np.datetime64("now", "s")) + "Z",
        "mover_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
    }
    (dst / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))

    if args.delete_source:
        shutil.rmtree(src)
    print(
        json.dumps(
            {
                "run": src.name,
                "dest": str(dst),
                "gb": round(sum(v["bytes"] for v in files.values()) / 1e9, 2),
                "duplicates": duplicates,
                "missing": missing,
                "source_deleted": args.delete_source,
                "seconds": round(time.time() - t0),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main())
