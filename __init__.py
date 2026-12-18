"""Loader for the ComfyUI nodes of Kiteretsu77/CodecOPSD, which live in that repo's comfyui/ subfolder.

Nothing from CodecOPSD is stored here. At import the pinned upstream commit is fetched into ./_upstream.
CodecOPSD's own licence applies to that code (research use free; commercial or service use needs the authors' licence).
"""
import importlib.util
import os
import subprocess
import sys

_REPO = "https://github.com/Kiteretsu77/CodecOPSD"
_COMMIT = "67ecb1ec2bce67e5fdf75e7c4f37d8ced4da6ede"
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

# CodecOPSD's bf16 VLM attention (GQA + mask) raised "cuDNN Frontend error: No valid execution plans built" on an RTX 4090
# with torch 2.11 cu130 (2026-12-08). ComfyUI's comfy.ops.scaled_dot_product_attention opens its own
# sdpa_kernel(SDPA_BACKEND_PRIORITY, set_priority=True), which overrides any outer context, so the only lever is that
# list. Drop CUDNN_ATTENTION from it while the encode node runs (the DiT keeps it), then put it back.
import logging
import torch
from torch.nn.attention import SDPBackend

_Enc = sys.modules["codecopsd_comfy.nodes"].CodecOPSDRef2VAEncode
_orig = _Enc.execute.__func__


def _execute(cls, *args, **kwargs):
    import comfy.ops as cops
    prio = getattr(cops, "SDPA_BACKEND_PRIORITY", None)
    if prio is None:
        return _orig(cls, *args, **kwargs)
    saved = list(prio)
    prio[:] = [b for b in prio if b != SDPBackend.CUDNN_ATTENTION]
    logging.info("[CodecOPSDLoader] encode with cuDNN attention removed from the SDPA priority list")
    try:
        return _orig(cls, *args, **kwargs)
    finally:
        prio[:] = saved


_Enc.execute = classmethod(_execute)

__all__ = ["comfy_entrypoint"]
