import csv, os, sys, time
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
from huggingface_hub import snapshot_download

ROOT = "/root/autodl-tmp/VISAGE"
DATA_DIR = os.path.join(ROOT, "data", "TiROD")
MANIFEST_CSV = os.path.join(ROOT, "deliverables", "tirod_manifest.csv")
SPLIT_CSV = os.path.join(ROOT, "deliverables", "tirod_split.csv")

ACTIVE_SPLITS = {"train", "val", "id_test", "venue_high", "venue_low", "venue_fog", "venue_rain"}
PATTERNS = [
    "Domain1/High/*", "Domain2/High/*", "Domain3/High/*", "Domain4/High/*",
    "Domain5/High/*", "Domain5/Low/*", "Domain5/High_Fog/*", "Domain5/High_Rain/*",
    "Domain5/Low_Fog/*", "Domain5/Low_Rain/*",
]


def count_missing():
    active_ids = set()
    with open(SPLIT_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["split"] in ACTIVE_SPLITS:
                active_ids.add(r["image_id"])
    needed = []
    with open(MANIFEST_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["image_id"] in active_ids:
                needed.append(r["relative_image_path"].replace("\\", "/"))
    miss = [p for p in needed if not os.path.exists(os.path.join(DATA_DIR, p))]
    return len(needed), len(miss)


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    for attempt in range(1, 10):
        tot, miss = count_missing()
        print(f"[TiROD] attempt={attempt} missing={miss}/{tot}", flush=True)
        if miss == 0:
            print(f"[TiROD] READY: all {tot} active images verified!", flush=True)
            sys.exit(0)
        try:
            snapshot_download(
                repo_id="pastifra/TiROD",
                repo_type="dataset",
                revision="e2c32d1d82889064cb3c81d1efb183a7b81644f0",
                local_dir=DATA_DIR,
                allow_patterns=PATTERNS,
                max_workers=24,
            )
        except Exception as e:
            print(f"[TiROD] download error (attempt {attempt}): {e}", flush=True)
            time.sleep(10)
    tot, miss = count_missing()
    if miss > 0:
        raise SystemExit(f"[TiROD] FAILED: still missing {miss}/{tot} images")
    print(f"[TiROD] READY: all {tot} active images verified!", flush=True)
