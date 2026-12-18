# -*- coding: utf-8 -*-
"""Read-only shared float32 preprocessing cache (npy memmap) keyed by data/sampling identifiers."""
import os, json, hashlib
import numpy as np
import cv2
from . import sampling as S, data as D


def _impl_hashes():
    base = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for fn in ("sampling.py", "data.py"):
        out[fn] = hashlib.sha256(open(os.path.join(base, fn), "rb").read()).hexdigest()
    return out


def cache_key(split_csv: str, split_value: str, condition_id: str, R: int, protocol: str, manifest_csv: str = None, rows=None) -> str:
    h = hashlib.sha256()
    h.update(open(split_csv, "rb").read())
    if manifest_csv and os.path.exists(manifest_csv):
        h.update(open(manifest_csv, "rb").read())
    # bind implementation sources + library versions so stale caches are not reused across changes
    for fn, sha in sorted(_impl_hashes().items()):
        h.update(f"|{fn}={sha}".encode())
    h.update(f"|cv2={cv2.__version__}|numpy={np.__version__}".encode())
    # row subsetting is handled by row_ids mapping in the cache meta; key binds split+manifest content
    h.update(f"|{split_value}|{condition_id}|{R}|{protocol}|f32raw_v4".encode())
    return h.hexdigest()[:24]


def build_cache(rows, dataset_root, condition_id, R, protocol, out_dir, split_value="", split_csv="deliverables/split_candidate.csv", manifest_csv="deliverables/data_manifest.csv"):
    os.makedirs(out_dir, exist_ok=True)
    key = cache_key(split_csv, split_value, condition_id, R, protocol, manifest_csv=manifest_csv, rows=rows)
    path = os.path.join(out_dir, f"{condition_id}_{split_value}_R{R}_{protocol}_{key}.npy")
    meta_path = path + ".json"
    if os.path.exists(meta_path) and os.path.exists(path):
        meta = json.load(open(meta_path, encoding="utf-8"))
        if meta.get("key") == key and meta.get("n") == len(rows):
            return path, meta_path
    n = len(rows)
    lock_path = path + ".lock"
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(lock_fd, str(os.getpid()).encode()); os.close(lock_fd)
    except FileExistsError:
        raise RuntimeError(f"cache build already in progress (lock exists): {lock_path}")
    tmp_path = path + f".tmp.{os.getpid()}.npy"
    try:
        arr = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float32, shape=(n, 3, R, R))
        for i, r in enumerate(sorted(rows, key=lambda x: x["image_id"])):
            p = os.path.join(dataset_root, r["relative_image_path"])
            bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(p)
            t = S.sample_condition_content_first(bgr, condition_id, R) if protocol == "content_first" else S.sample_condition(bgr, condition_id, R)
            arr[i] = t.astype(np.float32)
            if (i + 1) % 500 == 0:
                print("  cached", i + 1, "/", n, flush=True)
        arr.flush(); del arr
        os.replace(tmp_path, path)
        meta = {"condition": condition_id, "split": split_value, "R": R, "protocol": protocol, "dtype": "float32", "scale": "raw 0..255 code values",
                "n": n, "key": key, "ordered_by": "image_id",
                "impl_sha256": _impl_hashes(), "cv2": cv2.__version__, "numpy": np.__version__,
                "row_ids": [r["image_id"] for r in sorted(rows, key=lambda x: x["image_id"])]}
        meta_tmp = meta_path + f".tmp.{os.getpid()}"
        json.dump(meta, open(meta_tmp, "w", encoding="utf-8"), indent=2)
        os.replace(meta_tmp, meta_path)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        try:
            os.remove(lock_path)
        except OSError:
            pass
    return path, meta_path
