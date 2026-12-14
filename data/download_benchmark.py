"""Download the 49 clustering-data-v1 v1.2.0 benchmark files used in the paper
into data/raw/ and verify each file against the SHA-256 in manifest_benchmark.json.

The benchmark files are NOT redistributed with this archive (their licences vary by
source; see https://github.com/gagolews/clustering-data-v1). Usage:
    python data/download_benchmark.py            # download and verify
    python data/download_benchmark.py --verify   # verify existing files only
Exit status 1 if any file is missing or has a different hash.
"""
import hashlib, json, os, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(verify_only=False):
    man = json.load(open(os.path.join(HERE, "manifest_benchmark.json")))
    os.makedirs(RAW, exist_ok=True)
    bad = []
    for key, rec in man.items():
        stem = key.replace("/", "__")
        for kind, url, want in (("data", rec["url"], rec["sha256_data"]),
                                ("labels0", rec["url"].replace(".data.gz", ".labels0.gz"), rec["sha256_labels"])):
            dst = os.path.join(RAW, f"{stem}.{kind}.gz")
            if not os.path.exists(dst) and not verify_only:
                urllib.request.urlretrieve(url, dst)
            ok = os.path.exists(dst) and sha256(dst) == want
            if not ok:
                bad.append(dst)
            print(("ok  " if ok else "FAIL"), os.path.relpath(dst, HERE))
    print(f"{len(man)} data sets, {2 * len(man) - len(bad)} of {2 * len(man)} files verified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main("--verify" in sys.argv))
