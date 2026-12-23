# -*- coding: utf-8 -*-
"""One-way sync: deliverables/*.md -> reports/*.md (sanitized public mirror).

Rules (ROADMAP_AND_NEXT_PLAN.md Stage 0):
- deliverables/ is the local master copy; reports/ is a read-only mirror.
- Never edit reports/ by hand; always edit deliverables/ and run this script.
- A file fails the sync if it contains private path patterns (see PRIVATE_PATTERNS).
"""
import os, re, sys, argparse, hashlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DELIV = os.path.join(ROOT, "deliverables")
REPS = os.path.join(ROOT, "reports")
PRIVATE_PATTERNS = [
    r"E:[/\\]Archive",
    r"C:[/\\]Users[/\\]16275",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="report drift; do not write")
    args = ap.parse_args()
    names = sorted(f for f in os.listdir(REPS) if f.endswith(".md"))
    drifted, synced, skipped = [], [], []
    for name in names:
        src = os.path.join(DELIV, name)
        dst = os.path.join(REPS, name)
        if not os.path.exists(src):
            skipped.append(name)
            continue
        data = open(src, "rb").read()
        text = data.decode("utf-8", errors="replace")
        hits = [p for p in PRIVATE_PATTERNS if re.search(p, text)]
        if hits:
            print(f"REFUSED {name}: private path pattern(s) {hits}")
            skipped.append(name)
            continue
        old = open(dst, "rb").read()
        if hashlib.sha256(old).hexdigest() == hashlib.sha256(data).hexdigest():
            continue
        drifted.append(name)
        if not args.check:
            with open(dst, "wb") as f:
                f.write(data)
            synced.append(name)
    print(f"drifted={len(drifted)} synced={len(synced)} skipped={len(skipped)}")
    for n in drifted:
        print(("DRIFT " if args.check else "SYNC  ") + n)
    for n in skipped:
        print("SKIP  " + n)
    if args.check and drifted:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
