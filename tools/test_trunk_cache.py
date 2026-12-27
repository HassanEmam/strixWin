import json, sys, time, urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 18081
base = f"http://127.0.0.1:{port}"
prompt = "".join(f"Trunk rule {i}: retain the exact value {i} for the next decoding mode. " for i in range(180))

def request(temperature):
    payload = {"model": "cyber-frost", "prompt": prompt, "temperature": temperature,
               "max_tokens": 1, "seed": 123}
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as response:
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

greedy, greedy_s = request(0)
sampled, sampled_s = request(0.8)
reused, reused_s = request(0)
sampled_reuse = sampled["usage"]["prompt_tokens_details"]["cached_tokens"]
trunk_reuse = reused["usage"]["prompt_tokens_details"]["cached_tokens"]
assert sampled_reuse == 0, sampled
assert trunk_reuse == reused["usage"]["prompt_tokens"], reused
assert reused["choices"][0]["text"] == greedy["choices"][0]["text"], (greedy, reused)
print(json.dumps({"prompt_tokens": reused["usage"]["prompt_tokens"], "plain_to_mtp_reused": sampled_reuse,
                  "mtp_to_plain_reused": trunk_reuse, "initial_greedy_s": greedy_s,
                  "sampled_prefill_s": sampled_s, "trunk_restore_s": reused_s}))
