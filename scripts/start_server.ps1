param(
    [string]$HostName = "127.0.0.1",
    [int]$Port = 18081,
    [string]$Device = "cuda",
    [string]$VenvPath = ".venv-cuda12"
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$python = Join-Path $root "$VenvPath\Scripts\python.exe"
if (!(Test-Path $python)) {
    $python = Join-Path $root "runtime\python\python.exe"
}
if (!(Test-Path $python)) {
    $python = Join-Path $root "..\AIPhoto\.venv-cuda12\Scripts\python.exe"
}
if (!(Test-Path $python)) {
    throw "Python runtime not found. Expected .venv-cuda12, runtime\python, or sibling AIPhoto\.venv-cuda12."
}

$runtimePython = Join-Path $root "runtime\python\python.exe"
$venvCfg = Join-Path $root "$VenvPath\pyvenv.cfg"
if ((Test-Path $runtimePython) -and (Test-Path $venvCfg)) {
    $runtimeHome = Join-Path $root "runtime\python"
    @"
home = $runtimeHome
include-system-site-packages = false
version = 3.13.3
executable = $runtimePython
command = $runtimePython -m venv $VenvPath
"@ | Set-Content -Path $venvCfg -Encoding ASCII
}

$env:PYTHONPATH = Join-Path $root "src"
$env:MATTING_STUDIO_DEVICE = $Device
$env:MATTING_STUDIO_GPU_MEMORY_MODE = "conservative"
$env:MATTING_STUDIO_MODEL_PATH = "models\birefnet_portrait_fp16.onnx"
$env:MATTING_STUDIO_VITMATTE_MODEL_PATH = "models\vitmatte_small_fp32.onnx"

Write-Host "Zhuanghao Cutout: http://$HostName`:$Port"
& $python -m uvicorn --factory matting_studio.main:create_app --app-dir "src" --host $HostName --port $Port
