# strixWin

strixWin is a native C++20 and Vulkan inference server for **Cyber-Frost 35B (Qwen4-35B-A3B MoE, EXL3)** on
**AMD Strix Halo** (`gfx1151`, Radeon 8060S). It includes the model loader, tokenizer, chat templates, compute kernels,
speculative decoding, prompt caching, and OpenAI-compatible HTTP API.

The runtime has **no ROCm, HIP, PyTorch, llama.cpp, or exllamav3 dependency**. PLE n-gram tables stream from SSD rather
than occupying VRAM.

## Features

- Native Vulkan compute with online-softmax flash attention and compact-index QSA.
- MTP speculative decoding for greedy and sampled requests.
- Optional native Cyber-Frost DFlash2 drafting for greedy requests.
- Optional exact suffix lookup for repetitive code, JSON, and tool output.
- Structured OpenAI tool calls in normal and streaming responses.
- Semantic prompt checkpoints, reference-counted paged KV, and asynchronous SSD prompt spill.
- Live Prometheus metrics, request timing, token rates, and prefix-cache statistics.
- Background start/stop scripts with health checks and PID-scoped shutdown.

Current served modality is **text only**. The model configuration advertises vision capability, but strixWin does not yet
include a vision encoder or media-token pipeline.

## Requirements

- Windows 11 x64.
- AMD Strix Halo with a current Adrenalin/Vulkan driver.
- Approximately **130 GB free disk space** for the model, generated pack cache, prompt snapshots, and build files.
- Internet access for the initial tool and model downloads.

The installer can provision the remaining prerequisites automatically:

- Git
- Visual Studio 2022 C++ Build Tools
- CMake and Ninja
- Python 3
- Vulkan SDK 1.4.357.0

## Quick start

Open PowerShell in the repository root:

```powershell
# Install missing tools, download pinned artifacts, and build strixWin.
powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1

# Start the server in the background.
powershell -ExecutionPolicy Bypass -File .\scripts\start-server.ps1
```

The server is ready when the script prints its PID and health URL:

- API: `http://127.0.0.1:8090`
- Health: `http://127.0.0.1:8090/health`
- Metrics: `http://127.0.0.1:8090/metrics`

Stop it with:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\stop-server.ps1
```

The default launch uses **MTP D2**, paged prompt KV, and **64 GiB asynchronous SSD prompt caching**.

### What the installer downloads

Artifacts are pinned to tested revisions and stored under the Git-ignored `pack_cache/` directory:

| Artifact | Destination |
|---|---|
| Cyber-Frost 35B EXL3 3.5 bpw | `pack_cache/models/cyber-frost` |
| Qwen tokenizer | `pack_cache/tokenizer` |
| Cyber-Frost DFlash2 drafter | `pack_cache/cyber_dflash2` |

The model download is approximately **59.4 GB**. Interrupted downloads resume from `.part` files. Re-run
`scripts/install.ps1` to continue; available LFS/SHA-256 checksums are verified before files are installed.

Useful installer options:

```powershell
# Skip system-tool installation.
.\scripts\install.ps1 -SkipToolchain

# Skip model downloads.
.\scripts\install.ps1 -SkipModel

# Download and install without compiling.
.\scripts\install.ps1 -SkipBuild

# Change download parallelism.
.\scripts\install.ps1 -DownloadWorkers 4
```

## Server modes

### Recommended general server: MTP D2

```powershell
.\scripts\start-server.ps1
```

This is the best general-purpose configuration from the mixed six-prompt benchmark. Sampled requests use exact sampled
MTP with Vulkan top-k candidate selection.

### Native DFlash2

```powershell
.\scripts\stop-server.ps1
.\scripts\start-server.ps1 -DFlash2
```

DFlash2 handles **greedy requests only**. The process still enables MTP for sampled requests. DFlash2 currently disables
prompt-prefix snapshots while active, so MTP D2 is preferable for cache-heavy multi-turn workloads.

Override the drafter location through the executable's `--dflash2_dir` option or place it in
`pack_cache/cyber_dflash2`.

### Prompt lookup for repetitive output

```powershell
.\scripts\stop-server.ps1
.\scripts\start-server.ps1 -PromptLookup
```

Prompt lookup searches for an earlier occurrence of the latest committed token sequence and verifies up to three proposed
tokens with the target model. It is intended for repeated code, JSON, template, and tool-call output. It takes precedence
over MTP for greedy requests.

### Custom options

```powershell
# Listen on another port.
.\scripts\start-server.ps1 -Port 9000

# Disable asynchronous SSD prompt spill.
.\scripts\start-server.ps1 -NoDiskCache

# Use model/tokenizer directories not downloaded by the installer.
.\scripts\start-server.ps1 -ModelDir "D:\models\cyber-frost" -TokenizerDir "D:\models\tokenizer"

# Change serving context and prefill chunk size.
.\scripts\start-server.ps1 -MaxContext 131072 -ChunkSize 4096

# Stop a custom-port instance.
.\scripts\stop-server.ps1 -Port 9000
```

The model supports up to **1,048,576 tokens** natively. The default serving context is **131,072 tokens** to bound KV
memory use.

## Logs and process state

`start-server.ps1` writes state and logs under:

```text
pack_cache/server/
├── server-<port>.json
├── server-<port>.out.log
└── server-<port>.err.log
```

The stop script checks both the recorded PID and executable path, so it does not stop unrelated strixWin processes.

## OpenAI-compatible API

Endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Readiness |
| `GET /v1/models` | Model, context, modality, and attention information |
| `POST /v1/chat/completions` | Chat generation, tools, and SSE |
| `POST /v1/completions` | Text completion and SSE |
| `GET /metrics` | Live Prometheus metrics |

### Chat completion

```powershell
$body = @{
    model = "cyber-frost"
    messages = @(
        @{ role = "user"; content = "Explain Rayleigh scattering in two sentences." }
    )
    temperature = 0
    max_tokens = 128
} | ConvertTo-Json -Depth 10

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8090/v1/chat/completions" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

Set `"stream": true` for Server-Sent Events. Thinking controls, tool-result ordering, stop strings, seeds, temperature,
top-p, top-k, and min-p are supported.

### Structured tool calls

Supply OpenAI function schemas and optionally set `tool_choice` to `required`:

```json
{
  "model": "cyber-frost",
  "messages": [
    { "role": "user", "content": "What is the weather in Paris? Use the tool." }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
          "type": "object",
          "properties": { "city": { "type": "string" } },
          "required": ["city"]
        }
      }
    }
  ],
  "tool_choice": "required",
  "temperature": 0,
  "max_tokens": 128
}
```

Pure tool calls return `content: null`, structured `message.tool_calls`, and `finish_reason: "tool_calls"`:

```json
{
  "name": "get_weather",
  "arguments": "{\"city\":\"Paris\"}"
}
```

Both wrapped `<tool_call>` and bare `<function=...>` model output are parsed. Streaming responses emit structured
`delta.tool_calls` without raw markup. `tool_choice: "none"` removes the schemas and disables tool parsing.

## Metrics

`/metrics` includes:

- Requests in flight, completion counts, errors, and finish reasons.
- Live prefill/decode token counts and rates.
- Aggregate and last-request TTFT.
- Prefix-cache hits and reused tokens.
- Serving/model context lengths.
- Flash-attention status and process uptime.

Example:

```powershell
Invoke-RestMethod "http://127.0.0.1:8090/metrics"
```

## Prompt cache controls

The defaults require no configuration:

- Four LRU entries.
- Reference-counted 2,048-token pages.
- Semantic system/tool and conversation checkpoints.
- Sixteen GiB in-memory attention-state budget.
- Sixty-four GiB asynchronous SSD spill budget when started through `start-server.ps1`.

Advanced environment variables can be set before launching the executable manually:

| Variable | Default | Purpose |
|---|---:|---|
| `STRIXWIN_PREFIX_CACHE_ENTRIES` | `4` | LRU entries, 1–4 |
| `STRIXWIN_PREFIX_CACHE_GIB` | `16` | In-memory attention budget |
| `STRIXWIN_PREFIX_CACHE_PAGED` | `1` | Shared paged KV; `0` selects contiguous entries |
| `STRIXWIN_PREFIX_CACHE_DISK` | script: `1` | Enable SSD spill |
| `STRIXWIN_PREFIX_CACHE_DISK_GIB` | script: `64` | SSD prompt-cache budget |
| `STRIXWIN_PREFIX_CACHE_DISK_DIR` | `pack_cache/prompt_cache` | Spill directory |

## Decoding performance

### Greedy decode: six prompts, two interleaved repetitions, 64 tokens

| Mode | Mean decode rate | Exact outputs |
|---|---:|---:|
| Plain | 37.914 tok/s | Reference |
| MTP D2 | **45.305 tok/s** | 12/12 |
| Native DFlash2 | **42.109 tok/s** | 12/12 |

DFlash2 reached **51.156/50.878 tok/s** on a high-acceptance prompt, compared with **47.140/48.379 tok/s** for D2.
D2 remained faster on the overall mixed suite.

### Concurrent sampled decode: prose, temperature 1, thinking enabled

These results use **sampled MTP D2**, including when the process is started with `--dflash2`.

| Concurrent streams | Aggregate decode | Reported per-stream rate | TTFT |
|---:|---:|---:|---:|
| 1 | **47.4 tok/s** | 47.4 tok/s | **0.425 s** |
| 2 | **48.0 tok/s** | 48.6 tok/s | **6.53 s** |
| 3 | **47.4 tok/s** | 48.5 tok/s | **11.49 s** |
| 4 | **32.0 tok/s** | 32.6 tok/s | **25.86 s** |

### Concurrent sampled decode: prose, temperature 1, thinking disabled

| Concurrent streams | Aggregate decode | Reported per-stream rate | TTFT |
|---:|---:|---:|---:|
| 1 | **39.9 tok/s** | 39.9 tok/s | **0.433 s** |
| 2 | **43.1 tok/s** | 43.8 tok/s | **6.07 s** |
| 3 | **45.8 tok/s** | 46.7 tok/s | **11.84 s** |
| 4 | **44.7 tok/s** | 45.8 tok/s | **17.38 s** |

Performance varies with GPU temperature, background CPU/GPU activity, context length, and prompt-cache reuse.

## Prefill performance

Measured with the DFlash2-enabled server. DFlash2 currently disables prompt-prefix snapshots while active.

| Nominal prompt size | Prompt tokens | TTFT | Prefill rate |
|---:|---:|---:|---:|
| 4K | 4,387 | **3.64 s** | **1,384.2 tok/s** |
| 8K | 8,744 | **7.01 s** | **1,337.5 tok/s** |
| 16K | 17,488 | **16.59 s** | **1,085.2 tok/s** |
| 32K | 34,959 | **49.82 s** | **708.4 tok/s** |

A separate cooled 37,002-token MTP benchmark measured **1,053.64 tok/s**, up from **1,030.34 tok/s** with the previous
attention kernel, with byte-identical logits. Long sequential runs can throttle the shared APU; allow GPU cooldowns when
comparing prefill settings.

For more aggressive long-context prefill, an optional reduced-attention budget is available:

```powershell
.\scripts\stop-server.ps1
$env:STRIXWIN_QSA_PREFILL_BUDGET = "1024"
.\scripts\start-server.ps1
```

The same 37K benchmark reached **1,132.09 tok/s** with this setting. It is approximate and changes attention selection and
logits, so validate output quality for your workload. Decode keeps the checkpoint attention budget. Remove the environment
variable and restart the server to restore exact prefill.

## Manual build

The lifecycle scripts are recommended. To build directly:

```powershell
powershell -NoProfile -Command "& '.\scripts\build.bat'; exit $LASTEXITCODE"
```

Output defaults to `build/win-release/`. `build.bat` discovers VS2022 and the Vulkan SDK and deliberately clears ROCm/HIP
environment paths. Set `BUILD_DIR` before invocation for an isolated build directory.

## Verification

With the server running:

```powershell
.\build\win-release\test_core.exe
python .\tools\test_http.py 8090
python .\tools\test_tool_calls.py 8090
```

Optional speculative-decoding benchmarks:

```powershell
.\build\win-release\test_mtp.exe 96
.\build\win-release\test_dflash2.exe 64
```

Run GPU tests one process at a time on an otherwise quiet machine.

## Troubleshooting

**PowerShell cannot find the script.** Run from the repository root, or use a quoted absolute path:

```bash
powershell -ExecutionPolicy Bypass -File 'C:\path\to\strixWin\scripts\start-server.ps1'
```

**The server exits during model loading.** Confirm that the model and tokenizer directories contain `config.json` and
`tokenizer.json`, then check `pack_cache/server/server-8090.err.log`.

**A download was interrupted.** Re-run `scripts/install.ps1`; completed files are reused and partial downloads resume.

**Port 8090 is already serving strixWin.** The start script reports the existing healthy server. Choose another `-Port` or
stop the tracked instance first.

**Tool calls arrive as text.** Rebuild and restart the server. Current builds emit structured `tool_calls` for valid
wrapped and bare Qwen function markup.

**Performance drops during long runs.** Allow the GPU to cool and close other GPU/CPU-heavy workloads before comparing
benchmark results.

## License

See `LICENSE`. Model and drafter artifacts retain their respective upstream licenses.
