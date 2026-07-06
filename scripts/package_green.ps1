param(
    [string]$OutputDir = "dist",
    [string]$PackageName = ""
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$sourceRoot = (Resolve-Path (Join-Path $root "..\AIPhoto")).Path
$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
if (!$PackageName) { $PackageName = "ZhuanghaoAI-Cutout-Home-$timestamp" }

$outRoot = Join-Path $root $OutputDir
$stage = Join-Path $outRoot $PackageName
$zip = Join-Path $outRoot "$PackageName.zip"
if (!(Test-Path $outRoot)) { New-Item -ItemType Directory -Path $outRoot | Out-Null }
if (Test-Path $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
if (Test-Path $zip) { Remove-Item -LiteralPath $zip -Force }
New-Item -ItemType Directory -Path $stage -Force | Out-Null

foreach ($item in @("src", "web", "models", "scripts", "launcher", "pyproject.toml", "start_launcher.bat", "README.md")) {
    $src = Join-Path $root $item
    if (Test-Path $src) {
        Copy-Item -LiteralPath $src -Destination (Join-Path $stage $item) -Recurse -Force
    }
}
New-Item -ItemType Directory -Path (Join-Path $stage "data\history") -Force | Out-Null

$venv = Join-Path $root ".venv-cuda12"
if (!(Test-Path $venv)) { $venv = Join-Path $sourceRoot ".venv-cuda12" }
if (!(Test-Path $venv)) { throw "Cannot find .venv-cuda12." }
Copy-Item -LiteralPath $venv -Destination (Join-Path $stage ".venv-cuda12") -Recurse -Force

$cfgPath = Join-Path $venv "pyvenv.cfg"
if (Test-Path $cfgPath) {
    $homeLine = Get-Content $cfgPath | Where-Object { $_ -match '^home\s*=' } | Select-Object -First 1
    $pythonHome = ($homeLine -replace '^home\s*=\s*', '').Trim()
    if (Test-Path (Join-Path $pythonHome "python.exe")) {
        New-Item -ItemType Directory -Path (Join-Path $stage "runtime") -Force | Out-Null
        Copy-Item -LiteralPath $pythonHome -Destination (Join-Path $stage "runtime\python") -Recurse -Force
    }
}

$stageCfg = Join-Path $stage ".venv-cuda12\pyvenv.cfg"
if (Test-Path $stageCfg) {
@"
home = runtime\python
include-system-site-packages = false
version = 3.13.3
executable = runtime\python\python.exe
command = runtime\python\python.exe -m venv .venv-cuda12
"@ | Set-Content -Path $stageCfg -Encoding ASCII
}

Get-ChildItem -Path $stage -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Get-ChildItem -Path $stage -Recurse -Directory -Filter ".pytest_cache" | Remove-Item -Recurse -Force

$readme = @"
Zhuanghao Cutout Home Edition

1. Double click start_launcher.bat.
2. Select port and Local/LAN mode.
3. Click the start button in the launcher.

This is a local offline cutout tool for home, learning, and personal non-commercial use.
It contains no cloud API keys, no account system, and no OSS integration.
"@
$readme | Set-Content -Path (Join-Path $stage "START_HERE.txt") -Encoding ASCII

Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $zip -Force
Write-Host "Package created: $zip"
