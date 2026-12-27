#!/usr/bin/env python3
import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

MODEL_REPO = "Mia-AiLab/Cyber-Frost-35B-EXL3-3.5bpw"
MODEL_REVISION = "297ce0b3b9ee94b34f59fe441c65da8cc33548f6"
DRAFTER_REPO = "Blackfrost-AI/Cyber-Frost-35B-DFlash2"
DRAFTER_REVISION = "25e32e51fafed76458fcd12c9581183178f2f0f5"
TOKENIZER_REPO = "Qwen/Qwen4-35B-A3B"
TOKENIZER_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
TOKENIZER_SHA256 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
PRINT_LOCK = threading.Lock()


def log(message):
    with PRINT_LOCK:
        print(message, flush=True)


def api_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "strixWin-installer/1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def model_files(repo, revision):
    url = f"https://huggingface.co/api/models/{repo}/tree/{revision}"
    return [item for item in api_json(url) if item.get("type") == "file"]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            block = source.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def download(repo, revision, item, destination, force=False):
    expected_size = int(item["size"])
    expected_hash = item.get("lfs", {}).get("oid")
    if destination.exists() and destination.stat().st_size == expected_size and not force:
        log(f"OK      {destination} ({expected_size / 1e9:.2f} GB)")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{urllib.parse.quote(item['path'])}"
    for attempt in range(6):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"User-Agent": "strixWin-installer/1"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=600) as response:
                if offset and response.status != 206:
                    offset = 0
                mode = "ab" if offset else "wb"
                with partial.open(mode) as output:
                    total = offset + int(response.headers.get("Content-Length") or expected_size - offset)
                    last_percent = -10
                    while True:
                        block = response.read(8 * 1024 * 1024)
                        if not block:
                            break
                        output.write(block)
                        offset += len(block)
                        percent = int(offset * 100 / max(1, total))
                        if percent >= last_percent + 10:
                            last_percent = percent
                            log(f"FETCH   {item['path']}: {percent}% ({offset / 1e9:.2f}/{total / 1e9:.2f} GB)")
            if offset != expected_size:
                raise IOError(f"size mismatch: got {offset}, expected {expected_size}")
            if expected_hash and sha256_file(partial) != expected_hash:
                raise IOError("SHA-256 mismatch")
            os.replace(partial, destination)
            log(f"OK      {item['path']} ({expected_size / 1e9:.2f} GB)")
            return
        except (OSError, urllib.error.URLError, urllib.error.HTTPError) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code == 416 and partial.exists():
                if partial.stat().st_size == expected_size:
                    os.replace(partial, destination)
                    return
                partial.unlink()
            if attempt == 5:
                raise RuntimeError(f"Failed downloading {item['path']}: {error}") from error
            delay = 2 ** attempt
            log(f"RETRY   {item['path']} in {delay}s: {error}")
            time.sleep(delay)


def main():
    parser = argparse.ArgumentParser(description="Download pinned strixWin model artifacts with resume support.")
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--only", choices=("all", "model", "drafter", "tokenizer"), default="all")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    jobs = []
    if args.only in ("all", "model"):
        for item in model_files(MODEL_REPO, MODEL_REVISION):
            jobs.append((MODEL_REPO, MODEL_REVISION, item, root / "models/cyber-frost" / item["path"]))
    if args.only in ("all", "drafter"):
        wanted = {"config.json", "model.safetensors"}
        for item in model_files(DRAFTER_REPO, DRAFTER_REVISION):
            if item["path"] in wanted:
                jobs.append((DRAFTER_REPO, DRAFTER_REVISION, item, root / "cyber_dflash2" / item["path"]))
    if args.only in ("all", "tokenizer"):
        item = {"path": "tokenizer-compat/tokenizer.json", "size": 13305274}
        jobs.append((TOKENIZER_REPO, TOKENIZER_REVISION, item, root / "tokenizer/tokenizer.json"))

    missing = sum(int(item["size"]) for _, _, item, destination in jobs
                  if args.force or not destination.exists() or destination.stat().st_size != int(item["size"]))
    free = shutil.disk_usage(root.parent if root.parent.exists() else pathlib.Path.cwd()).free
    if missing > free:
        raise SystemExit(f"Need {missing / 1e9:.1f} GB for downloads but only {free / 1e9:.1f} GB is free")
    log(f"Downloading {len(jobs)} files; {missing / 1e9:.2f} GB remains")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(download, repo, revision, item, destination, args.force)
                   for repo, revision, item, destination in jobs]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    tokenizer = root / "tokenizer/tokenizer.json"
    if args.only in ("all", "tokenizer") and sha256_file(tokenizer) != TOKENIZER_SHA256:
        raise SystemExit("Tokenizer SHA-256 mismatch")
    manifest = {
        "model": {"repo": MODEL_REPO, "revision": MODEL_REVISION, "path": "models/cyber-frost"},
        "drafter": {"repo": DRAFTER_REPO, "revision": DRAFTER_REVISION, "path": "cyber_dflash2"},
        "tokenizer": {"repo": TOKENIZER_REPO, "revision": TOKENIZER_REVISION,
                      "path": "tokenizer/tokenizer.json", "sha256": TOKENIZER_SHA256},
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "install-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"Artifacts ready under {root}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
