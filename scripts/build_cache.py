# -*- coding: utf-8 -*-
import os, sys, argparse, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from visage import data as D, cache as C
ROOT_DATA = os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--conditions", default="rgb_full")
    ap.add_argument("--R", type=int, default=160)
    ap.add_argument("--protocol", default="letterbox")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "work", "cache"))
    args = ap.parse_args()
    rows = D.load_split_manifest(os.path.join(ROOT, "deliverables/data_manifest.csv"), os.path.join(ROOT, "deliverables/split_candidate.csv"), split_value=args.split)
    for c in args.conditions.split(","):
        t0 = time.time()
        path, meta = C.build_cache(rows, ROOT_DATA, c, args.R, args.protocol, args.out_dir, split_value=args.split)
        size = os.path.getsize(path) / (1024 ** 3)
        print(f"built {c} {args.split} {len(rows)} imgs {size:.2f} GiB in {time.time()-t0:.1f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
