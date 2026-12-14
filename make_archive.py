"""Build the versioned archive of code, configuration, manuscript sources and result
summaries (results/raw caches and benchmark files excluded), plus SHA256SUMS.
Usage: python make_archive.py VERSION  ->  ../archive/RC-NNA_v<VERSION>.zip"""
import hashlib, os, sys, zipfile
ROOT = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(ROOT)
VER = sys.argv[1] if len(sys.argv) > 1 else "1.0.0"
SKIP_DIRS = {"__pycache__", ".pytest_cache"}
SKIP_PREFIX = ("research/results/raw", "research/data/raw")
OUT = os.path.join(TOP, "archive"); os.makedirs(OUT, exist_ok=True)
zpath = os.path.join(OUT, f"RC-NNA_v{VER}.zip")
files = []
for sub in ("research", "manuscript"):
    for d, dn, fn in os.walk(os.path.join(TOP, sub)):
        dn[:] = sorted(x for x in dn if x not in SKIP_DIRS)
        rel = os.path.relpath(d, TOP)
        if rel.startswith(SKIP_PREFIX):
            dn[:] = []; continue
        for f in sorted(fn):
            if f.endswith((".aux", ".log", ".out", ".pyc")):
                continue
            files.append(os.path.join(rel, f))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
lines = [f"{sha(os.path.join(TOP, f))}  {f}" for f in files]
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(os.path.join(TOP, f), f"RC-NNA_v{VER}/{f}")
    z.writestr(f"RC-NNA_v{VER}/SHA256SUMS_files.txt", "\n".join(lines) + "\n")
# keep the hashes of earlier archives; replace only the line of this version (revision 4)
_sp = os.path.join(OUT, "SHA256SUMS.txt")
_old = [l for l in open(_sp).read().splitlines() if l.strip() and not l.endswith("  " + os.path.basename(zpath))] if os.path.exists(_sp) else []
with open(_sp, "w") as fh:
    fh.write("\n".join(_old + [f"{sha(zpath)}  {os.path.basename(zpath)}"]) + "\n")
print(zpath, len(files), "files", os.path.getsize(zpath) // 1024, "KB")
