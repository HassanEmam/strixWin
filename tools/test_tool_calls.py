import json, sys, urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8090
base = f"http://127.0.0.1:{port}"
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city",
         "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
payload = {"model": "cyber-frost", "messages": [{"role": "user", "content": "What is the weather in Paris? Use the available tool."}],
           "tools": tools, "tool_choice": "required", "temperature": 0, "max_tokens": 128, "enable_thinking": False}

def request(body):
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as response:
        return response.read().decode()

body = json.loads(request(payload))
choice = body["choices"][0]
message = choice["message"]
assert choice["finish_reason"] == "tool_calls", body
assert message["content"] is None, message
assert len(message["tool_calls"]) == 1, message
call = message["tool_calls"][0]
assert call["type"] == "function" and call["id"], call
assert call["function"]["name"] == "get_weather", call
assert json.loads(call["function"]["arguments"])["city"] == "Paris", call
print("NON-STREAM TOOL CALL OK:", call)

stream = request(dict(payload, stream=True))
assert "<function=" not in stream and "<tool_call>" not in stream, stream
chunks = [json.loads(line[5:]) for line in stream.split("\n\n") if line.startswith("data:") and line[5:].strip() != "[DONE]"]
stream_calls = []
finish = None
for chunk in chunks:
    delta = chunk["choices"][0]["delta"]
    stream_calls.extend(delta.get("tool_calls", []))
    if chunk["choices"][0].get("finish_reason"):
        finish = chunk["choices"][0]["finish_reason"]
assert finish == "tool_calls", chunks[-2:]
assert len(stream_calls) == 1 and stream_calls[0]["function"]["name"] == "get_weather", stream_calls
assert json.loads(stream_calls[0]["function"]["arguments"])["city"] == "Paris", stream_calls
print("STREAM TOOL CALL OK:", stream_calls[0])

none_body = dict(payload, tool_choice="none", stream=False)
none_response = json.loads(request(none_body))
assert "tool_calls" not in none_response["choices"][0]["message"], none_response
print("TOOL_CHOICE NONE OK")
print("ALL TOOL CALL TESTS PASSED")
