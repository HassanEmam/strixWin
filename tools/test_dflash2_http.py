import json, sys, time, urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 18081
base = f"http://127.0.0.1:{port}"

def request(path, payload):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as response:
        return response.read().decode(), response.headers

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

payload = {"model": "cyber-frost", "prompt": "The capital of France is", "temperature": 0, "max_tokens": 32}
first, _ = request("/v1/completions", payload)
second, _ = request("/v1/completions", payload)
a, b = json.loads(first), json.loads(second)
text = a["choices"][0]["text"]
assert text == b["choices"][0]["text"], (a, b)
expected_prefix = " Paris. The capital of Spain is Madrid. The capital of Germany is Berlin."
assert text.startswith(expected_prefix), text
print("DFLASH greedy exact/deterministic:", repr(text))

sampled = dict(payload, temperature=0.8, seed=123, max_tokens=16)
s1, _ = request("/v1/completions", sampled)
s2, _ = request("/v1/completions", sampled)
assert json.loads(s1)["choices"][0]["text"] == json.loads(s2)["choices"][0]["text"]
print("Sampled-MTP fallback deterministic")

stream = dict(payload, max_tokens=24, stream=True)
body, headers = request("/v1/completions", stream)
assert headers.get("Content-Type", "").startswith("text/event-stream")
assert "data: [DONE]" in body
parts = [json.loads(line[5:])["choices"][0].get("text", "") for line in body.split("\n\n") if line.startswith("data:") and line[5:].strip() != "[DONE]"]
streamed_text = "".join(parts)
assert streamed_text.startswith(expected_prefix), parts
print("DFLASH SSE streaming exact")

with urllib.request.urlopen(base + "/metrics", timeout=10) as response:
    metrics = response.read().decode()
assert "strixwin_request_errors_total 0" in metrics
print("DFLASH HTTP TESTS PASSED")
