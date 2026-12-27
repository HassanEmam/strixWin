"""End-to-end functional test of strixWin OpenAI HTTP server on localhost."""
import json, sys, time, urllib.request, urllib.error

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18081
BASE = f"http://127.0.0.1:{PORT}"

def req(method, path, payload=None, timeout=180):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8"), resp.headers

def metric_from(body, name):
    prefix = name + " "
    for line in body.splitlines():
        if line.startswith(prefix):
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(name)

# Wait for health
t0 = time.time()
while True:
    try:
        st, body, _ = req("GET", "/health", timeout=5)
        if st == 200:
            print("HEALTH OK after", round(time.time() - t0, 1), "s:", body)
            break
    except Exception:
        pass
    if time.time() - t0 > 240:
        raise SystemExit("Server did not become healthy in 240s")
    time.sleep(2.0)

st, body, _ = req("GET", "/v1/models")
j = json.loads(body)
assert st == 200 and j["object"] == "list" and j["data"][0]["id"], body
model_info = j["data"][0]
assert model_info["context_length"] > 0, model_info
assert model_info["max_model_context_length"] >= model_info["context_length"], model_info
assert model_info["supports_vision"] is False, model_info
assert model_info["model_vision_capable"] is True, model_info
assert model_info["supported_modalities"] == ["text"], model_info
assert model_info["flash_attention"] is True, model_info
assert model_info["attention_backend"] == "vulkan-online-softmax", model_info
assert model_info["architecture"], model_info
print("MODELS OK:", model_info["id"], "context=", model_info["context_length"],
      "model_context=", model_info["max_model_context_length"], "served_modalities=", model_info["supported_modalities"])

vision_payload = {
    "model": "cyber-frost",
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe this image"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
    ]}],
    "max_tokens": 1,
}
try:
    req("POST", "/v1/chat/completions", vision_payload)
    raise AssertionError("vision request unexpectedly succeeded")
except urllib.error.HTTPError as e:
    error_body = e.read().decode("utf-8")
    assert e.code == 400 and "Vision input is not implemented" in error_body, error_body
    print("VISION unsupported-input rejection OK")

# 1. Chat non-stream, plain string content, greedy
chat_payload = {
    "model": "cyber-frost",
    "messages": [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
    "temperature": 0, "max_tokens": 48, "seed": 123,
}
st, body, _ = req("POST", "/v1/chat/completions", chat_payload)
j = json.loads(body)
assert st == 200, body
ch = j["choices"][0]
msg = ch["message"]
print("CHAT non-stream:", json.dumps({"content": msg.get("content"), "reasoning_len": len(msg.get("reasoning_content") or ""), "finish": ch["finish_reason"], "usage": j["usage"]}, ensure_ascii=False))

# 2. Chat non-stream with content-parts array + enable_thinking false
p2 = dict(chat_payload)
p2["messages"] = [{"role": "user", "content": [{"type": "text", "text": "What is 2+3? Reply with just the number."}]}]
p2["enable_thinking"] = False
p2["max_tokens"] = 24
st, body, _ = req("POST", "/v1/chat/completions", p2)
j2 = json.loads(body)
assert st == 200 and j2["choices"][0]["message"]["content"], body
print("CHAT content-parts + enable_thinking=false:", repr(j2["choices"][0]["message"]["content"]))

# 3. Determinism with seed on temperature=1
ps = dict(chat_payload)
ps["temperature"] = 0.8
ps["max_tokens"] = 16
_, b1, _ = req("POST", "/v1/chat/completions", ps)
_, b2, _ = req("POST", "/v1/chat/completions", ps)
s1 = json.loads(b1)["choices"][0]["message"]
s2 = json.loads(b2)["choices"][0]["message"]
assert s1 == s2, f"seed determinism failed: {s1} != {s2}"
print("SEED determinism OK:", repr(s1.get("content") or s1.get("reasoning_content")))

# 4. SSE chat stream
p3 = dict(chat_payload)
p3["stream"] = True
p3["max_tokens"] = 32
t0 = time.time()
st, body, hdrs = req("POST", "/v1/chat/completions", p3)
elapsed = time.time() - t0
assert st == 200 and "text/event-stream" in hdrs.get("Content-Type", "")
lines = [l for l in body.split("\n\n") if l.strip()]
assert lines[-1].strip() == "data: [DONE]", lines[-1]
chunks = [json.loads(l[5:].strip()) for l in lines[:-1] if l.startswith("data:")]
assert len(chunks) >= 2, f"too few SSE chunks: {len(chunks)}"
deltas = [c["choices"][0]["delta"] for c in chunks]
full_c = "".join(d.get("content", "") for d in deltas)
full_r = "".join(d.get("reasoning_content", "") for d in deltas)
assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
print(f"SSE CHAT OK: {len(chunks)} chunks in {elapsed:.2f}s content={full_c!r} reasoning_len={len(full_r)}")

# 5. /v1/completions greedy + stop string
pc = {"model": "cyber-frost", "prompt": "The capital of France is", "temperature": 0, "max_tokens": 32}
st, body, _ = req("POST", "/v1/completions", pc)
jc = json.loads(body)
txt = jc["choices"][0]["text"]
assert "Paris" in txt, txt
print("COMPLETIONS greedy:", repr(txt), jc["choices"][0]["finish_reason"])

pstop = dict(pc)
pstop["prompt"] = "The capital of France is Paris. The capital of Spain is Madrid. The capital of"
pstop["stop"] = ["Madrid"]
st, body, _ = req("POST", "/v1/completions", pstop)
js = json.loads(body)
t2 = js["choices"][0]["text"]
assert "Madrid" not in t2, t2
print("STOP trim OK:", repr(t2), js["choices"][0]["finish_reason"])

# 6. /v1/completions SSE stream
p4 = dict(pc)
p4["stream"] = True
p4["max_tokens"] = 16
st, body, _ = req("POST", "/v1/completions", p4)
lines = [l for l in body.split("\n\n") if l.strip()]
assert lines[-1].strip() == "data: [DONE]"
ct = "".join(json.loads(l[5:].strip())["choices"][0]["text"] for l in lines[:-1] if l.startswith("data:"))
print("SSE COMPLETIONS OK:", repr(ct))

# 7. Two concurrent client requests (server mutex must serialize cleanly)
import threading
errs = []
def worker(idx):
    try:
        st, b, _ = req("POST", "/v1/chat/completions", chat_payload)
        j = json.loads(b)
        assert st == 200 and "choices" in j
    except Exception as e:
        errs.append(e)
ths = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
for t in ths: t.start()
for t in ths: t.join()
assert not errs, errs
print("CONCURRENT 2-client requests OK")

_, metrics_before_live, _ = req("GET", "/metrics")
live_payload = dict(chat_payload)
live_payload["messages"] = [{"role": "user", "content": "Count from 1 to 30, separating each number with a comma."}]
live_payload["enable_thinking"] = False
live_payload["stream"] = True
live_payload["max_tokens"] = 64
live_errors = []
def live_worker():
    try:
        st, b, _ = req("POST", "/v1/chat/completions", live_payload)
        assert st == 200 and "data: [DONE]" in b
    except Exception as e:
        live_errors.append(e)
live_thread = threading.Thread(target=live_worker)
live_thread.start()
live_decode_samples = []
live_prefill_seen = False
while live_thread.is_alive():
    _, live_metrics, _ = req("GET", "/metrics", timeout=10)
    if metric_from(live_metrics, "strixwin_active_request") == 1:
        if metric_from(live_metrics, "strixwin_active_request_decoding") == 1:
            active_completion = metric_from(live_metrics, "strixwin_active_request_completion_tokens")
            if active_completion > 0:
                live_decode_samples.append((active_completion,
                    metric_from(live_metrics, "strixwin_completion_tokens_total"),
                    metric_from(live_metrics, "strixwin_active_request_decode_seconds")))
        elif metric_from(live_metrics, "strixwin_active_request_prefill_seconds") > 0:
            live_prefill_seen = True
    time.sleep(0.02)
live_thread.join()
assert not live_errors, live_errors
assert live_decode_samples, "No live decode metrics observed"
assert live_decode_samples[-1][1] > metric_from(metrics_before_live, "strixwin_completion_tokens_total")
assert live_decode_samples[-1][2] > 0
_, metrics_after_live, _ = req("GET", "/metrics")
assert metric_from(metrics_after_live, "strixwin_active_request") == 0
assert metric_from(metrics_after_live, "strixwin_completion_tokens_total") >= live_decode_samples[-1][1]
print("LIVE METRICS OK:", "prefill_seen=", live_prefill_seen,
      "active_completion_samples=", [int(s[0]) for s in live_decode_samples[:8]])

cache_a = {"model": "cyber-frost", "prompt": "Prefix cache regression A: alpha unique suffix.", "temperature": 0, "max_tokens": 1}
cache_b = {"model": "cyber-frost", "prompt": "Prefix cache regression B: beta unrelated prompt.", "temperature": 0, "max_tokens": 1}
_, cache_a1_body, _ = req("POST", "/v1/completions", cache_a)
cache_a1 = json.loads(cache_a1_body)
_, _, _ = req("POST", "/v1/completions", cache_b)
_, cache_a2_body, _ = req("POST", "/v1/completions", cache_a)
cache_a2 = json.loads(cache_a2_body)
_, cache_metrics, _ = req("GET", "/metrics")
last_reused = None
for line in cache_metrics.splitlines():
    if line.startswith("strixwin_last_prefix_reused_tokens "):
        last_reused = int(float(line.rsplit(" ", 1)[1]))
assert last_reused == cache_a1["usage"]["prompt_tokens"], (last_reused, cache_a1["usage"], cache_metrics)
assert cache_a2["choices"][0]["text"] == cache_a1["choices"][0]["text"], (cache_a1, cache_a2)
print("PREFIX CACHE A-B-A LRU OK:", last_reused, "tokens reused")

continuation_prompt = "The capital of France is"
continuation_base = {"model": "cyber-frost", "prompt": continuation_prompt, "temperature": 0}
_, continuation_8_body, _ = req("POST", "/v1/completions", dict(continuation_base, max_tokens=8))
continuation_8 = json.loads(continuation_8_body)
first_8 = continuation_8["choices"][0]["text"]
_, continuation_next_body, _ = req("POST", "/v1/completions", {
    "model": "cyber-frost", "prompt": continuation_prompt + first_8, "temperature": 0, "max_tokens": 1})
continuation_next = json.loads(continuation_next_body)
_, continuation_9_body, _ = req("POST", "/v1/completions", dict(continuation_base, max_tokens=9))
continuation_9 = json.loads(continuation_9_body)
first_9 = continuation_9["choices"][0]["text"]
assert first_9.startswith(first_8), (first_8, first_9)
assert continuation_next["choices"][0]["text"] == first_9[len(first_8):], (continuation_next, first_8, first_9)
assert continuation_next["usage"]["prompt_tokens_details"]["cached_tokens"] > 0, continuation_next
print("GENERATION FRONTIER CACHE OK:", continuation_next["usage"]["prompt_tokens_details"]["cached_tokens"],
      "tokens reused with continuous next-token match")

semantic_system = "".join(f"Stable rule {i}: inspect valve {i}, retain tool definitions, and preserve this context exactly. " for i in range(300))
def semantic_payload(question):
    return {"model": "cyber-frost", "messages": [{"role": "system", "content": semantic_system},
            {"role": "user", "content": question}], "temperature": 0, "max_tokens": 1,
            "enable_thinking": False, "seed": 123}
_, semantic_old_body, _ = req("POST", "/v1/chat/completions", semantic_payload("What is the first maintenance rule?"))
_, semantic_new_body, _ = req("POST", "/v1/chat/completions", semantic_payload("What is the last maintenance rule?"))
semantic_old = json.loads(semantic_old_body)
semantic_new = json.loads(semantic_new_body)
semantic_reused = semantic_new["usage"]["prompt_tokens_details"]["cached_tokens"]
assert 256 <= semantic_reused < semantic_new["usage"]["prompt_tokens"], semantic_new
_, semantic_repeat_body, _ = req("POST", "/v1/chat/completions", semantic_payload("What is the last maintenance rule?"))
semantic_repeat = json.loads(semantic_repeat_body)
assert semantic_repeat["choices"][0]["message"]["content"] == semantic_new["choices"][0]["message"]["content"]
assert semantic_repeat["usage"]["prompt_tokens_details"]["cached_tokens"] == semantic_new["usage"]["prompt_tokens"]
print("SEMANTIC PREFIX CACHE OK:", semantic_reused, "of", semantic_new["usage"]["prompt_tokens"], "tokens reused after question change")

st, metrics_body, metrics_headers = req("GET", "/metrics")
assert st == 200 and metrics_headers.get("Content-Type", "").startswith("text/plain"), metrics_headers
required_metrics = [
    "strixwin_requests_total", "strixwin_requests_in_flight",
    "strixwin_prompt_tokens_total", "strixwin_completion_tokens_total",
    "strixwin_prefill_seconds_total", "strixwin_decode_seconds_total",
    "strixwin_prefill_tokens_per_second", "strixwin_decode_tokens_per_second",
    "strixwin_last_request_prefill_tokens_per_second", "strixwin_last_request_decode_tokens_per_second",
    "strixwin_time_to_first_token_seconds_total", "strixwin_average_time_to_first_token_seconds",
    "strixwin_last_time_to_first_token_seconds", "strixwin_flash_attention_enabled",
    "strixwin_prefix_cache_hits_total", "strixwin_prefix_reused_tokens_total", "strixwin_last_prefix_reused_tokens",
    "strixwin_active_request", "strixwin_active_request_decoding", "strixwin_active_request_elapsed_seconds",
    "strixwin_active_request_prompt_tokens", "strixwin_active_request_completion_tokens",
    "strixwin_active_request_prefix_reused_tokens", "strixwin_active_request_prefill_seconds",
    "strixwin_active_request_decode_seconds", "strixwin_active_request_prefill_tokens_per_second",
    "strixwin_active_request_decode_tokens_per_second", "strixwin_active_request_time_to_first_token_seconds",
    "strixwin_context_length", "strixwin_model_context_length", "strixwin_uptime_seconds",
]
for name in required_metrics:
    assert any(line.startswith(name + " ") for line in metrics_body.splitlines()), name

def metric_value(name):
    return metric_from(metrics_body, name)

assert metric_value("strixwin_requests_total") >= 9, metrics_body
assert metric_value("strixwin_requests_in_flight") == 0, metrics_body
assert metric_value("strixwin_prompt_tokens_total") > 0, metrics_body
assert metric_value("strixwin_completion_tokens_total") > 0, metrics_body
assert metric_value("strixwin_prefill_tokens_per_second") > 0, metrics_body
assert metric_value("strixwin_decode_tokens_per_second") > 0, metrics_body
assert metric_value("strixwin_time_to_first_token_seconds_total") > 0, metrics_body
assert metric_value("strixwin_last_time_to_first_token_seconds") > 0, metrics_body
assert metric_value("strixwin_flash_attention_enabled") == 1, metrics_body
assert metric_value("strixwin_prefix_cache_hits_total") > 0, metrics_body
assert metric_value("strixwin_prefix_reused_tokens_total") > 0, metrics_body
assert metric_value("strixwin_model_context_length") == model_info["max_model_context_length"], metrics_body
print("METRICS OK:", "requests=", metric_value("strixwin_requests_total"),
      "prefill_tok_s=", round(metric_value("strixwin_prefill_tokens_per_second"), 2),
      "decode_tok_s=", round(metric_value("strixwin_decode_tokens_per_second"), 2))
print("ALL HTTP TESTS PASSED")
