"""Loader for the ComfyUI nodes of Kiteretsu77/CodecOPSD, which live in that repo's comfyui/ subfolder.

Nothing from CodecOPSD is stored here. At import the pinned upstream commit is fetched into ./_upstream.
CodecOPSD's own licence applies to that code (research use free; commercial or service use needs the authors' licence).
"""
import importlib.util
import os
import subprocess
import sys

_REPO = "https://github.com/Kiteretsu77/CodecOPSD"
_COMMIT = "bae7954c77f23c68a7d07f569b9525136d8341bb"
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_upstream")
_PKG = os.path.join(_ROOT, "comfyui")


def _git(*args):
    subprocess.run(["git", "-C", _ROOT, *args], check=True)


if not os.path.isfile(os.path.join(_PKG, "__init__.py")):
    os.makedirs(_ROOT, exist_ok=True)
    _git("init", "-q")
    _git("remote", "add", "origin", _REPO)
    _git("sparse-checkout", "set", "comfyui")
    _git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", _COMMIT)
    _git("checkout", "-q", "FETCH_HEAD")

_spec = importlib.util.spec_from_file_location("codecopsd_comfy", os.path.join(_PKG, "__init__.py"),
                                               submodule_search_locations=[_PKG])
_mod = importlib.util.module_from_spec(_spec)
sys.modules["codecopsd_comfy"] = _mod
_spec.loader.exec_module(_mod)
comfy_entrypoint = _mod.comfy_entrypoint

# CodecOPSD's bf16 VLM attention raised "cuDNN Frontend error: No valid execution plans built" (RTX 4090, torch 2.11
# cu130, 2026-12-08). The other SDPA backends handle it.
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
__all__ = ["comfy_entrypoint"]
