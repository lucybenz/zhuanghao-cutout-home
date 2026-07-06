@echo off
setlocal
cd /d "%~dp0"

rem Zhuanghao Cutout launcher.
rem This file is ASCII-only for Windows cmd compatibility.

powershell -NoProfile -ExecutionPolicy Bypass -File "launcher\MattingStudioLauncher.ps1"
