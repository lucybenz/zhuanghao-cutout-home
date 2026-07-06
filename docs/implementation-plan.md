# Matting Studio Portable Implementation Plan

> For agentic workers: build a standalone offline matting workstation in `D:\Project\YuTongA1\MattingStudioPortable`.

**Goal:** Create a green portable, offline web client for high-quality portrait/object matting with history and manual brush correction.

**Architecture:** A local FastAPI server serves a static multilingual web UI and local API. The backend uses only copied local ONNX matting modules from AIPhoto: BiRefNet/RMBG, zoom refine, ViTMatte, guided-filter alpha refinement, and edge decontamination. A PowerShell WinForms launcher lets the user select port and localhost/LAN mode.

**Tech Stack:** Python 3.13, FastAPI, Pillow, OpenCV, ONNX Runtime GPU, vanilla HTML/CSS/JS, PowerShell WinForms.

## Tasks

- Create minimal Python package and settings.
- Implement history store and offline matting service.
- Implement API routes and static web UI.
- Implement manual erase/restore brush in browser and mask update API.
- Implement launcher UI with custom port and LAN mode.
- Implement packaging script using bundled Python and existing CUDA venv.
- Verify with pytest and local browser/API smoke tests.
