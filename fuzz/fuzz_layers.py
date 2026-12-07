#!/usr/bin/env python3
"""Atheris harness: CPU layer math (alpha fallback, depth AO, engine relight QA).

Targets ``build2p5d.alpha_of`` (threshold fallback, ``models={}``),
``build2p5d.ao_from_depth``, and ``build2p5d.relight_qa``.

Properties:

* ``alpha_of(rgb, {})`` returns a finite ``float32`` array of shape ``(H, W)``
  strictly within ``[0.0, 1.0]`` for any image size ``>= 1x1``; pure pale-grey
  background ``(200, 200, 195)`` yields ``0.0`` everywhere;
* ``ao_from_depth(depth, mask)`` returns a finite array matching ``depth.shape``
  bounded to ``[0.35, 1.0]`` when ``mask`` is in ``[0.0, 1.0]``, equals ``1.0``
  where ``mask == 0``, and equals ``1.0`` everywhere on constant depth maps;
* ``relight_qa`` handles any non-empty subset of ``config.DIRECTIONS`` plus
  degenerate normals/roughness/alpha without raising or producing NaNs, and
  writes a valid RGB PNG of exact size ``(4 * 320, rows * 340 + 28)``.

Run: ``python fuzz/fuzz_layers.py -atheris_runs=100000 fuzz/corpus/layers``
"""

from __future__ import annotations

import contextlib
import io
import shutil
import sys

import numpy as np
from PIL import Image

from fuzz_common import Provider, instrument, main, scratch_dir

with instrument(__name__ == "__main__"):
    import build2p5d
    import config


def _check_alpha(p: Provider) -> None:
    h = p.int_in_range(1, 24)
    w = p.int_in_range(1, 24)
    mode = p.int_in_range(0, 3)
    if mode == 0:
        arr = np.broadcast_to(np.array([200, 200, 195], dtype=np.uint8), (h, w, 3)).copy()
    elif mode == 1:
        arr = np.zeros((h, w, 3), dtype=np.uint8)
    elif mode == 2:
        arr = np.full((h, w, 3), 255, dtype=np.uint8)
    else:
        n = h * w * 3
        raw = p.bytes(n)
        if len(raw) < n:
            raw = raw + b"\xc8" * (n - len(raw))
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).copy()

    rgb = Image.fromarray(arr, "RGB")
    alpha = build2p5d.alpha_of(rgb, {})
    assert alpha.shape == (h, w), f"alpha shape mismatch: {alpha.shape} vs {(h, w)}"
    assert alpha.dtype == np.float32
    assert bool(np.isfinite(alpha).all()), "alpha contains non-finite values"
    assert float(alpha.min()) >= 0.0 and float(alpha.max()) <= 1.0

    if mode == 0:
        assert float(alpha.max()) == 0.0, f"pale-grey bg produced non-zero alpha: {alpha.max()}"
    elif mode == 1 and h >= 3 and w >= 3:
        assert float(alpha.min()) == 1.0, f"solid black fg produced <1 alpha: {alpha.min()}"


def _check_ao(p: Provider) -> None:
    h = p.int_in_range(1, 24)
    w = p.int_in_range(1, 24)
    kind = p.int_in_range(0, 3)
    if kind == 0:
        val = p.float_in_range(-1000.0, 1000.0)
        depth = np.full((h, w), val, dtype=np.float32)
    elif kind == 1:
        lo = p.float_in_range(-500.0, 500.0)
        hi = lo + p.float_in_range(0.0, 500.0)
        depth = np.linspace(lo, hi, h * w, dtype=np.float32).reshape(h, w)
    else:
        n = h * w
        raw = p.bytes(n)
        if len(raw) < n:
            raw = raw + b"\x00" * (n - len(raw))
        scale = p.float_in_range(0.001, 1000.0)
        offset = p.float_in_range(-500.0, 500.0)
        depth = (np.frombuffer(raw, dtype=np.uint8).reshape(h, w).astype(np.float32) / 255.0) * scale + offset

    mraw = p.bytes(h * w)
    if len(mraw) < h * w:
        mraw = mraw + b"\xff" * (h * w - len(mraw))
    mask = np.frombuffer(mraw, dtype=np.uint8).reshape(h, w).astype(np.float32) / 255.0
    if p.bool():
        mask = (mask > 0.5).astype(np.float32)

    ao = build2p5d.ao_from_depth(depth, mask)
    assert ao.shape == (h, w)
    assert bool(np.isfinite(ao).all()), "ao_from_depth produced non-finite values"
    assert float(ao.min()) >= 0.35 - 1e-5, f"ao below 0.35 floor: {ao.min()}"
    assert float(ao.max()) <= 1.0 + 1e-5, f"ao above 1.0 ceiling: {ao.max()}"

    bg = mask == 0.0
    if bool(np.any(bg)):
        assert bool(np.allclose(ao[bg], 1.0, atol=1e-5)), "ao darkened background pixels where mask == 0"
    if kind == 0:
        assert bool(np.allclose(ao, 1.0, atol=1e-5)), "flat depth map should have ao == 1.0"


def _check_relight_qa(p: Provider) -> None:
    bitmask = p.int_in_range(1, (1 << len(config.DIRECTIONS)) - 1)
    dirs = [d for i, d in enumerate(config.DIRECTIONS) if bitmask & (1 << i)]
    asset = scratch_dir() / "relight_asset"
    out_png = scratch_dir() / "relight_qa.png"
    if asset.exists():
        shutil.rmtree(asset)
    for layer in ("albedo", "normal", "mask"):
        (asset / layer).mkdir(parents=True, exist_ok=True)

    try:
        for d in dirs:
            n_val = p.pick((0, 128, 255))
            r_val = p.int_in_range(0, 255)
            a_val = p.int_in_range(0, 255)
            Image.new("RGBA", (8, 8), (180, 120, 90, a_val)).save(asset / "albedo" / f"{d}.png")
            Image.new("RGBA", (8, 8), (n_val, n_val, n_val, a_val)).save(asset / "normal" / f"{d}.png")
            Image.new("RGBA", (8, 8), (200, r_val, 0, a_val)).save(asset / "mask" / f"{d}.png")

        with contextlib.redirect_stdout(io.StringIO()):
            build2p5d.relight_qa(asset, out_png)
        assert out_png.is_file()
        with Image.open(out_png) as img:
            expected_rows = (len(dirs) + 3) // 4
            assert img.mode == "RGB"
            assert img.size == (4 * 320, expected_rows * 340 + 28)
    finally:
        shutil.rmtree(asset, ignore_errors=True)
        out_png.unlink(missing_ok=True)


def check_layers(data: bytes) -> None:
    p = Provider(data)
    op = p.int_in_range(0, 7)
    if op == 0:
        _check_relight_qa(p)
    elif op % 2 == 1:
        _check_alpha(p)
    else:
        _check_ao(p)


def TestOneInput(data: bytes) -> None:
    check_layers(data)


if __name__ == "__main__":
    sys.exit(main(TestOneInput))
