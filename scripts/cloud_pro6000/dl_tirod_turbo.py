import csv, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib3
from urllib3.util.retry import Retry

ROOT = "/root/autodl-tmp/VISAGE"
DATA_DIR = os.path.join(ROOT, "data", "TiROD")
MANIFEST_CSV = os.path.join(ROOT, "deliverables", "tirod_manifest.csv")
SPLIT_CSV = os.path.join(ROOT, "deliverables", "tirod_split.csv")
BASE = "https://hf-mirror.com/datasets/pastifra/TiROD/resolve/e2c32d1d82889064cb3c81d1efb183a7b81644f0"
ACTIVE_SPLITS = {"train", "val", "id_test", "venue_high", "venue_low", "venue_fog", "venue_rain"}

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

todo = [p for p in needed if not (os.path.exists(os.path.join(DATA_DIR, p)) and os.path.getsize(os.path.join(DATA_DIR, p)) > 100)]
print(f"[TURBO-TIROD] total={len(needed)} already={len(needed)-len(todo)} todo={len(todo)}", flush=True)
if not todo:
    sys.exit(0)

http = urllib3.PoolManager(
    num_pools=4,
    maxsize=64,
    retries=Retry(total=5, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504]),
    timeout=urllib3.Timeout(connect=10.0, read=30.0),
)

done = [0]
fail = [0]
lock = threading.Lock()
t0 = time.time()

def fetch_one(rel):
    dst = os.path.join(DATA_DIR, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = f"{BASE}/{rel}"
    for att in range(4):
        try:
            r = http.request("GET", url, preload_content=True)
            if r.status == 200 and len(r.data) > 100:
                tmp = dst + ".tmp"
                with open(tmp, "wb") as f:
                    f.write(r.data)
                os.replace(tmp, dst)
                with lock:
                    done[0] += 1
                    c = done[0]
                    if c % 200 == 0 or c == len(todo):
                        dt = max(time.time() - t0, 1e-3)
                        print(f"[TURBO-TIROD] {c}/{len(todo)} ({100*c/len(todo):.1f}%) | {c/dt:.1f} img/s | ETA {(len(todo)-c)/(c/dt)/60:.1f}m", flush=True)
                return True
        except Exception:
            time.sleep(0.5 * (att + 1))
    with lock:
        fail[0] += 1
    return False

with ThreadPoolExecutor(max_workers=48) as ex:
    list(ex.map(fetch_one, todo))

miss = [p for p in needed if not (os.path.exists(os.path.join(DATA_DIR, p)) and os.path.getsize(os.path.join(DATA_DIR, p)) > 100)]
print(f"[TURBO-TIROD] DONE in {time.time()-t0:.1f}s | remaining_missing={len(miss)}", flush=True)
sys.exit(0 if len(miss) == 0 else 1)
