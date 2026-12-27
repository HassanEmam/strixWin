import json, os, sys, time, urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 18081
base = f"http://127.0.0.1:{port}"
rules = int(os.environ.get("PAGED_RULES", "2200"))
prompt = "".join(f"Paged rule {i}: preserve value {i} and its exact position across generation. " for i in range(rules))
payload = {"model": "cyber-frost", "prompt": prompt, "temperature": 0, "max_tokens": 3}

def request():
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as response:
        result = json.loads(response.read())
    return result, time.perf_counter() - start

deadline = time.time() + 240
while True:
    try:
        with urllib.request.urlopen(base + "/health", timeout=5) as response:
            if response.status == 200:
                break
    except Exception:
        pass
    if time.time() > deadline:
        raise RuntimeError("server did not become healthy")
    time.sleep(1)

first, cold_s = request()
repeat, repeat_s = request()
reused = repeat["usage"]["prompt_tokens_details"]["cached_tokens"]
expected = repeat["usage"]["prompt_tokens"]
assert repeat["choices"][0]["text"] == first["choices"][0]["text"], (first, repeat)
if os.environ.get("EXPECT_HIT", "1") != "0":
    assert reused == expected, (reused, expected, repeat)
print(json.dumps({"prompt_tokens": expected, "reused": reused, "cold_s": cold_s,
                  "repeat_s": repeat_s, "text": repeat["choices"][0]["text"]}))
