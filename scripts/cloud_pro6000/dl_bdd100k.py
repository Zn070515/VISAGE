import csv, hashlib, os, sys, threading, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = "/root/autodl-tmp/VISAGE"
URL = "http://dl.yf.io/bdd100k/bdd100k_images_100k.zip"
EXPECTED_SIZE = 5669071832
EXPECTED_SHA256 = "afd149eadb49657ef5ad7bb6e9d77cc8b7927a576ee2b475b720028274e02784"
DATA_DIR = os.path.join(ROOT, "data", "BDD100K")
RAW_DIR = os.path.join(DATA_DIR, "_raw")
ZIP_PATH = os.path.join(RAW_DIR, "bdd100k_images_100k.zip")
PART_DIR = os.path.join(RAW_DIR, "parts")
MANIFEST_CSV = os.path.join(ROOT, "deliverables", "bdd100k_manifest.csv")


def check_already_ready():
    wanted = []
    with open(MANIFEST_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            wanted.append(r["relative_image_path"].replace("\\", "/"))
    missing = [rel for rel in wanted if not os.path.exists(os.path.join(DATA_DIR, rel))]
    return len(wanted), len(missing)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_multipart(n_parts=16):
    os.makedirs(PART_DIR, exist_ok=True)
    if os.path.exists(ZIP_PATH) and os.path.getsize(ZIP_PATH) == EXPECTED_SIZE:
        print("[BDD100K] Zip already complete, skipping download.", flush=True)
        return
    chunk_size = (EXPECTED_SIZE + n_parts - 1) // n_parts
    ranges = [(i, i * chunk_size, min(EXPECTED_SIZE - 1, (i + 1) * chunk_size - 1), os.path.join(PART_DIR, f"part_{i:02d}.bin")) for i in range(n_parts)]
    done_bytes = [sum(os.path.getsize(pp) for _, _, _, pp in ranges if os.path.exists(pp))]
    lock = threading.Lock()
    t0 = time.time()
    start_bytes = done_bytes[0]

    def fetch_part(idx, lo, hi, pp):
        target_len = hi - lo + 1
        for attempt in range(10):
            cur = os.path.getsize(pp) if os.path.exists(pp) else 0
            if cur == target_len:
                return
            if cur > target_len:
                os.remove(pp)
                cur = 0
            req = urllib.request.Request(URL, headers={"Range": f"bytes={lo + cur}-{hi}"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    status = getattr(r, "status", 200)
                    if status not in (200, 206):
                        raise RuntimeError(f"HTTP {status}")
                    mode = "ab" if (cur > 0 and status == 206) else "wb"
                    if mode == "wb" and cur > 0:
                        with lock:
                            done_bytes[0] -= cur
                        cur = 0
                    with open(pp, mode) as f:
                        while True:
                            buf = r.read(1 << 19)
                            if not buf:
                                break
                            f.write(buf)
                            with lock:
                                done_bytes[0] += len(buf)
                if os.path.getsize(pp) == target_len:
                    return
            except Exception as e:
                print(f"[BDD100K part {idx:02d}] retry {attempt+1}/10: {e}", flush=True)
                time.sleep(min(2 ** attempt, 15))
        raise RuntimeError(f"part {idx:02d} failed after retries")

    stop_ev = threading.Event()
    def reporter():
        while not stop_ev.wait(10.0):
            with lock:
                b = done_bytes[0]
            dt = max(time.time() - t0, 1e-6)
            spd = (b - start_bytes) / dt / (1024 * 1024)
            print(f"[BDD100K] {b/1e9:.2f}/{EXPECTED_SIZE/1e9:.2f} GB ({100*b/EXPECTED_SIZE:.1f}%) | {spd:.1f} MB/s", flush=True)

    rep = threading.Thread(target=reporter, daemon=True)
    rep.start()
    try:
        with ThreadPoolExecutor(max_workers=n_parts) as ex:
            futs = [ex.submit(fetch_part, *rg) for rg in ranges]
            for f in as_completed(futs):
                f.result()
    finally:
        stop_ev.set()
        rep.join(timeout=2.0)

    print("[BDD100K] Concatenating parts...", flush=True)
    with open(ZIP_PATH, "wb") as out_f:
        for _, _, _, pp in ranges:
            with open(pp, "rb") as pf:
                while True:
                    buf = pf.read(8 << 20)
                    if not buf:
                        break
                    out_f.write(buf)
            os.remove(pp)
    try:
        os.rmdir(PART_DIR)
    except OSError:
        pass
    print(f"[BDD100K] Downloaded in {time.time()-t0:.1f}s", flush=True)


def verify_and_extract():
    got = sha256_file(ZIP_PATH)
    if got != EXPECTED_SHA256:
        raise SystemExit(f"SHA-256 mismatch: {got}")
    print("[BDD100K] SHA-256 OK", flush=True)
    wanted = []
    with open(MANIFEST_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            wanted.append(r["relative_image_path"].replace("\\", "/"))
    t0 = time.time()
    with zipfile.ZipFile(ZIP_PATH) as zf:
        for i, rel in enumerate(wanted, 1):
            dst = os.path.join(DATA_DIR, rel)
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with zf.open(rel) as src, open(dst, "wb") as out:
                out.write(src.read())
            if i % 5000 == 0:
                print(f"[BDD100K] extracted {i}/{len(wanted)} ({time.time()-t0:.1f}s)", flush=True)
    os.remove(ZIP_PATH)
    try:
        os.rmdir(RAW_DIR)
    except OSError:
        pass
    tot, miss = check_already_ready()
    assert miss == 0, f"Still missing {miss}/{tot}"
    print(f"[BDD100K] READY: all {tot} manifest images verified!", flush=True)


if __name__ == "__main__":
    tot, miss = check_already_ready()
    if miss == 0:
        print(f"[BDD100K] Already ready ({tot} images).", flush=True)
        sys.exit(0)
    download_multipart(16)
    verify_and_extract()
