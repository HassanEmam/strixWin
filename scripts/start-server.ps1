[CmdletBinding()]
param(
    [int]$Port = 8090,
    [string]$ListenHost = "0.0.0.0",
    [int]$MaxContext = 131072,
    [int]$ChunkSize = 4096,
    [string]$ModelDir = "",
    [string]$TokenizerDir = "",
    [switch]$DFlash2,
    [switch]$PromptLookup,
    [switch]$NoDiskCache,
    [switch]$Build,
    [int]$HealthTimeoutSeconds = 300
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$PackCache = Join-Path $Root "pack_cache"
$StateDir = Join-Path $PackCache "server"
$StatePath = Join-Path $StateDir "server-$Port.json"
$Executable = Join-Path $Root "build\win-release\strixwin.exe"
$HealthUrl = "http://${ListenHost}:$Port/health"

function Test-Health {
    try {
        $response = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 5
        return $response.status -eq "ok"
    } catch { return $false }
}

if (Test-Health) {
    Write-Host "strixWin is already responding at http://${ListenHost}:$Port"
    exit 0
}
if ($Build -or -not (Test-Path $Executable)) {
    & (Join-Path $PSScriptRoot "build.bat")
    if ($LASTEXITCODE -ne 0) { throw "Build failed with exit code $LASTEXITCODE" }
}
if (-not $ModelDir) { $ModelDir = $env:STRIXWIN_MODEL_DIR }
if (-not $ModelDir) {
    $candidate = Join-Path $PackCache "models\cyber-frost"
    if (Test-Path (Join-Path $candidate "config.json")) { $ModelDir = $candidate }
}
if (-not $ModelDir) {
    $legacy = "C:\Users\hassa\.cache\huggingface\hub\models--Mia-AiLab--Cyber-Frost-35B-EXL3-3.5bpw\snapshots\297ce0b3b9ee94b34f59fe441c65da8cc33548f6"
    if (Test-Path (Join-Path $legacy "config.json")) { $ModelDir = $legacy }
}
if (-not $ModelDir -or -not (Test-Path (Join-Path $ModelDir "config.json"))) {
    throw "Cyber-Frost model not found. Run scripts\install.ps1 or pass -ModelDir."
}
if (-not $TokenizerDir) { $TokenizerDir = $env:STRIXWIN_TOKENIZER_DIR }
if (-not $TokenizerDir) {
    $candidate = Join-Path $PackCache "tokenizer"
    if (Test-Path (Join-Path $candidate "tokenizer.json")) { $TokenizerDir = $candidate }
}
if (-not $TokenizerDir) {
    $legacy = "C:\Users\hassa\inference\.cyber-frost-stage"
    if (Test-Path (Join-Path $legacy "tokenizer.json")) { $TokenizerDir = $legacy }
}
if (-not $TokenizerDir -or -not (Test-Path (Join-Path $TokenizerDir "tokenizer.json"))) {
    throw "tokenizer.json not found. Run scripts\install.ps1 or pass -TokenizerDir."
}

New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
$stdout = Join-Path $StateDir "server-$Port.out.log"
$stderr = Join-Path $StateDir "server-$Port.err.log"
if ($NoDiskCache) {
    Remove-Item Env:STRIXWIN_PREFIX_CACHE_DISK -ErrorAction SilentlyContinue
} else {
    $env:STRIXWIN_PREFIX_CACHE_DISK = "1"
    if (-not $env:STRIXWIN_PREFIX_CACHE_DISK_GIB) { $env:STRIXWIN_PREFIX_CACHE_DISK_GIB = "64" }
}
$env:STRIXWIN_PREFIX_CACHE_PAGED = "1"
$arguments = @(
    "serve",
    "--model_dir", "`"$ModelDir`"",
    "--tokenizer_dir", "`"$TokenizerDir`"",
    "--pack_cache", "`"$PackCache`"",
    "--host", $ListenHost,
    "--port", $Port,
    "--max_ctx", $MaxContext,
    "--chunk_size", $ChunkSize,
    "--mtp",
    "--num_draft_tokens", 2
)
if ($DFlash2) {
    $drafter = Join-Path $PackCache "cyber_dflash2"
    if (-not (Test-Path (Join-Path $drafter "model.safetensors"))) {
        throw "DFlash2 drafter not found at $drafter. Run scripts\install.ps1."
    }
    $arguments += @("--dflash2", "--dflash2_dir", "`"$drafter`"")
}
if ($PromptLookup) { $arguments += "--prompt_lookup" }

Write-Host "Starting strixWin on http://${ListenHost}:$Port ..."
$process = Start-Process -FilePath $Executable -ArgumentList $arguments -WindowStyle Hidden `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
$state = @{
    pid = $process.Id
    port = $Port
    host = $ListenHost
    executable = $Executable
    model_dir = $ModelDir
    tokenizer_dir = $TokenizerDir
    stdout = $stdout
    stderr = $stderr
    started = (Get-Date).ToString("o")
}
$state | ConvertTo-Json | Set-Content -Path $StatePath -Encoding UTF8

$deadline = (Get-Date).AddSeconds($HealthTimeoutSeconds)
while ((Get-Date) -lt $deadline) {
    if (Test-Health) {
        Write-Host "strixWin is ready at http://${ListenHost}:$Port (PID $($process.Id))"
        Write-Host "Metrics: http://${ListenHost}:$Port/metrics"
        Write-Host "Logs:   $stdout"
        Write-Host "Stop:   powershell -ExecutionPolicy Bypass -File `"$PSScriptRoot\stop-server.ps1`" -Port $Port"
        exit 0
    }
    if ($process.HasExited) {
        $details = ""
        if (Test-Path $stderr) { $details = (Get-Content $stderr -Tail 20) -join "`n" }
        Remove-Item $StatePath -ErrorAction SilentlyContinue
        throw "strixWin exited with code $($process.ExitCode). $details"
    }
    Start-Sleep -Seconds 2
    $process.Refresh()
}
Stop-Process -Id $process.Id -ErrorAction SilentlyContinue
Remove-Item $StatePath -ErrorAction SilentlyContinue
throw "Server did not become healthy within $HealthTimeoutSeconds seconds. See $stderr"
