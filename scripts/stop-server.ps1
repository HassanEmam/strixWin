[CmdletBinding()]
param(
    [int]$Port = 8090,
    [int]$WaitSeconds = 15
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$StatePath = Join-Path $Root "pack_cache\server\server-$Port.json"
if (-not (Test-Path $StatePath)) {
    Write-Host "No tracked strixWin server for port $Port."
    exit 0
}
$state = Get-Content $StatePath -Raw | ConvertFrom-Json
$process = Get-Process -Id $state.pid -ErrorAction SilentlyContinue
if (-not $process) {
    Remove-Item $StatePath -ErrorAction SilentlyContinue
    Write-Host "Server PID $($state.pid) is not running; removed stale state."
    exit 0
}
$expected = [IO.Path]::GetFullPath([string]$state.executable)
$actual = [IO.Path]::GetFullPath([string]$process.Path)
if ($process.ProcessName -ne "strixwin" -or $actual -ne $expected) {
    throw "PID $($state.pid) belongs to $actual, not $expected. Refusing to stop it."
}
Write-Host "Stopping strixWin PID $($state.pid) on port $Port..."
Stop-Process -Id $process.Id
try {
    Wait-Process -Id $process.Id -Timeout $WaitSeconds -ErrorAction Stop
} catch {
    Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
}
Remove-Item $StatePath -ErrorAction SilentlyContinue
Write-Host "strixWin stopped."
