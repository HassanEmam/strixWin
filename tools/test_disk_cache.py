import json, os, pathlib, sys, time, urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 18081
mode = sys.argv[2] if len(sys.argv) > 2 else "write"
cache_dir = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else pathlib.Path("build/test_prompt_cache")
base = f"http://127.0.0.1:{port}"

def request(payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(base + "/v1/completions", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.loads(response.read())

def health():
    deadline = time.time() + 240
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as response:
                if response.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("server did not become healthy")

rules_a = int(os.environ.get("DISK_A_RULES", "180"))
rules_b = int(os.environ.get("DISK_B_RULES", "180"))
prompt_a = "".join(f"Archive rule {i}: preserve token {i} and its exact ordering for later recall. " for i in range(rules_a))
payload_a = {"model": "cyber-frost", "prompt": prompt_a, "temperature": 0, "max_tokens": 1}
prompt_b = "".join(f"Separate archive {i}: retain unrelated value {i} without sharing the first prompt. " for i in range(rules_b))
payload_b = {"model": "cyber-frost", "prompt": prompt_b, "temperature": 0, "max_tokens": 1}
health()
expected_path = cache_dir / "expected.json"
if mode == "write":
    start = time.perf_counter()
    first = request(payload_a)
    cold_s = time.perf_counter() - start
    request(payload_b)
    deadline = time.time() + 240
    while not list(cache_dir.glob("*.swprompt")) and time.time() < deadline:
        time.sleep(0.1)
    files = list(cache_dir.glob("*.swprompt"))
    assert files, "asynchronous SSD spill did not complete"
    start = time.perf_counter()
    restored = request(payload_a)
    restore_s = time.perf_counter() - start
    assert restored["choices"][0]["text"] == first["choices"][0]["text"], (first, restored)
    reused = restored["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert reused == restored["usage"]["prompt_tokens"], (reused, restored)
    expected_path.write_text(json.dumps({"text": first["choices"][0]["text"], "prompt_tokens": first["usage"]["prompt_tokens"]}))
    print(json.dumps({"cold_s": cold_s, "restore_s": restore_s, "reused": reused,
                      "prompt_tokens": restored["usage"]["prompt_tokens"],
                      "spill_bytes": sum(p.stat().st_size for p in files)}))
elif mode == "restore":
    expected = json.loads(expected_path.read_text())
    start = time.perf_counter()
    restored = request(payload_a)
    restore_s = time.perf_counter() - start
    assert restored["choices"][0]["text"] == expected["text"], (expected, restored)
    reused = restored["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert reused == expected["prompt_tokens"], (reused, expected, restored)
    print(json.dumps({"restart_restore_s": restore_s, "reused": reused,
                      "prompt_tokens": restored["usage"]["prompt_tokens"]}))
else:
    raise SystemExit("mode must be write or restore")
