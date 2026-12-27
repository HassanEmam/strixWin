[CmdletBinding()]
param(
    [switch]$SkipToolchain,
    [switch]$SkipModel,
    [switch]$SkipBuild,
    [int]$DownloadWorkers = 3
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$PackCache = Join-Path $Root "pack_cache"
$VulkanVersion = "1.4.357.0"
$VulkanDir = "C:\VulkanSDK\$VulkanVersion"

function Refresh-Path {
    $machine = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $user = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$machine;$user"
}

function Get-VcVars {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $found = & $vswhere -latest -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
            -find "VC\Auxiliary\Build\vcvars64.bat" | Select-Object -First 1
        if ($found) { return $found }
    }
    foreach ($edition in "Community", "BuildTools", "Professional", "Enterprise") {
        $candidate = "C:\Program Files\Microsoft Visual Studio\2022\$edition\VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path $candidate) { return $candidate }
    }
    return $null
}

function Install-WingetPackage {
    param([string]$Id, [string]$Override = "")
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "winget is required to install $Id automatically. Install App Installer from Microsoft Store or install $Id manually."
    }
    Write-Host "Installing $Id..."
    $arguments = @("install", "--id", $Id, "-e", "--source", "winget",
                   "--accept-package-agreements", "--accept-source-agreements", "--silent")
    if ($Override) { $arguments += @("--override", $Override) }
    & winget @arguments
    if ($LASTEXITCODE -ne 0) { throw "winget failed for $Id with exit code $LASTEXITCODE" }
    Refresh-Path
}

if (-not $SkipToolchain) {
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Install-WingetPackage "Git.Git" }
    if (-not (Get-VcVars)) {
        Install-WingetPackage "Microsoft.VisualStudio.2022.BuildTools" `
            "--wait --quiet --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
    }
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) { Install-WingetPackage "Kitware.CMake" }
    if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) { Install-WingetPackage "Ninja-build.Ninja" }
    if (-not (Get-Command python -ErrorAction SilentlyContinue)) { Install-WingetPackage "Python.Python.3.11" }

    if (-not (Test-Path (Join-Path $VulkanDir "Bin\glslc.exe"))) {
        $installerName = "vulkansdk-windows-X64-$VulkanVersion.exe"
        $downloadDir = Join-Path $PackCache "downloads"
        New-Item -ItemType Directory -Force -Path $downloadDir | Out-Null
        $installer = Join-Path $downloadDir $installerName
        if (-not (Test-Path $installer)) {
            $url = "https://sdk.lunarg.com/sdk/download/$VulkanVersion/windows/$installerName"
            Write-Host "Downloading Vulkan SDK $VulkanVersion..."
            Invoke-WebRequest -Uri $url -OutFile $installer
        }
        Write-Host "Installing Vulkan SDK $VulkanVersion..."
        $process = Start-Process -FilePath $installer -ArgumentList "/S" -Wait -PassThru
        if ($process.ExitCode -ne 0) { throw "Vulkan SDK installer failed with exit code $($process.ExitCode)" }
    }
    Refresh-Path
}

$missing = @()
if (-not (Get-VcVars)) { $missing += "MSVC C++ Build Tools" }
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) { $missing += "CMake" }
if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) { $missing += "Ninja" }
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { $missing += "Python 3" }
if (-not (Test-Path (Join-Path $VulkanDir "Bin\glslc.exe"))) { $missing += "Vulkan SDK $VulkanVersion" }
if ($missing.Count) { throw "Missing prerequisites: $($missing -join ', ')" }

if (-not $SkipModel) {
    Write-Host "Downloading pinned Cyber-Frost, tokenizer, and DFlash2 artifacts..."
    & python (Join-Path $PSScriptRoot "download_models.py") --root $PackCache --workers $DownloadWorkers
    if ($LASTEXITCODE -ne 0) { throw "Model download failed with exit code $LASTEXITCODE" }
}

if (-not $SkipBuild) {
    Write-Host "Building strixWin..."
    & (Join-Path $PSScriptRoot "build.bat")
    if ($LASTEXITCODE -ne 0) { throw "Build failed with exit code $LASTEXITCODE" }
}

$executable = Join-Path $Root "build\win-release\strixwin.exe"
if (-not $SkipBuild -and -not (Test-Path $executable)) { throw "Build completed without producing $executable" }
Write-Host ""
Write-Host "Installation complete. Start the server with:"
Write-Host "  powershell -ExecutionPolicy Bypass -File `"$PSScriptRoot\start-server.ps1`""
