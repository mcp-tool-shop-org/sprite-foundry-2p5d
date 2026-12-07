#!/usr/bin/env python3
"""Atheris harness: union bounding-box and foot-anchored framing invariants.

Targets ``build2p5d._union_bbox`` and ``build2p5d._frame``.

Properties:

* ``_union_bbox`` returns ``None`` if and only if no mask has any pixel
  strictly above ``0.5``;
* otherwise ``_union_bbox`` returns ``(x0, y0, x1, y1)`` with
  ``0 <= x0 < x1 <= W`` and ``0 <= y0 < y1 <= H`` that tightly encloses every
  foreground pixel across all masks and is invariant to mask order;
* ``_frame`` always returns a ``PIL.Image.Image`` of exact size
  ``(side, side)`` and requested mode (``"L"`` or ``"RGB"``), is deterministic,
  and foot-anchors a tightly cropped mask onto the exact bottom edge
  (``y == side - 1``) centered horizontally within 1 pixel.

Run: ``python fuzz/fuzz_framing.py -atheris_runs=100000 fuzz/corpus/framing``
"""

from __future__ import annotations

import sys

import numpy as np
from PIL import Image

from fuzz_common import Provider, instrument, main

with instrument(__name__ == "__main__"):
    import build2p5d

RESAMPLES = (Image.NEAREST, Image.BOX, Image.LANCZOS)


def _make_mask(p: Provider, h: int, w: int) -> np.ndarray:
    kind = p.int_in_range(0, 4)
    if kind == 0:
        return np.zeros((h, w), dtype=np.float32)
    if kind == 1:
        return np.full((h, w), 0.5, dtype=np.float32)  # exact threshold boundary (not > 0.5)
    if kind == 2:
        arr = np.zeros((h, w), dtype=np.float32)
        for _ in range(p.int_in_range(1, 6)):
            y = p.int_in_range(0, h - 1)
            x = p.int_in_range(0, w - 1)
            arr[y, x] = 0.501 if p.bool() else 1.0
        return arr
    if kind == 3:
        arr = np.zeros((h, w), dtype=np.float32)
        y0 = p.int_in_range(0, h - 1)
        y1 = p.int_in_range(y0, h - 1)
        x0 = p.int_in_range(0, w - 1)
        x1 = p.int_in_range(x0, w - 1)
        arr[y0 : y1 + 1, x0 : x1 + 1] = 1.0
        return arr
    raw = p.bytes(h * w)
    if len(raw) < h * w:
        raw = raw + b"\x00" * (h * w - len(raw))
    return np.frombuffer(raw, dtype=np.uint8).reshape(h, w).astype(np.float32) / 255.0


def check_framing(data: bytes) -> None:
    p = Provider(data)
    h = p.int_in_range(1, 40)
    w = p.int_in_range(1, 40)
    count = p.int_in_range(0, 4)
    masks = [_make_mask(p, h, w) for _ in range(count)]

    bbox = build2p5d._union_bbox(masks)
    any_fg = any(bool(np.any(m > 0.5)) for m in masks)

    if not any_fg:
        assert bbox is None, f"expected None for empty masks, got {bbox!r}"
        return

    assert bbox is not None
    x0, y0, x1, y1 = (int(v) for v in bbox)
    assert 0 <= x0 < x1 <= w, f"invalid x bounds {bbox!r} for width {w}"
    assert 0 <= y0 < y1 <= h, f"invalid y bounds {bbox!r} for height {h}"

    # Permutation invariance.
    rev = build2p5d._union_bbox(list(reversed(masks)))
    assert rev == bbox, f"order dependent bbox: {bbox!r} vs {rev!r}"

    # Coverage + tightness across the union.
    union = np.zeros((h, w), dtype=bool)
    for m in masks:
        union |= m > 0.5
    ys, xs = np.where(union)
    assert int(xs.min()) == x0 and int(xs.max()) + 1 == x1
    assert int(ys.min()) == y0 and int(ys.max()) + 1 == y1

    # _frame invariants on L and RGB modes.
    side = p.int_in_range(8, 64)
    resample = p.pick(RESAMPLES)
    l_arr = (union.astype(np.uint8)) * 255

    framed_l = build2p5d._frame(l_arr, (x0, y0, x1, y1), side, resample, "L")
    framed_l_2 = build2p5d._frame(l_arr, (x0, y0, x1, y1), side, resample, "L")
    assert framed_l.size == (side, side) and framed_l.mode == "L"
    assert framed_l.tobytes() == framed_l_2.tobytes(), "_frame('L') is not deterministic"

    rgb_arr = np.dstack([l_arr, l_arr // 2, np.full_like(l_arr, 17)])
    framed_rgb = build2p5d._frame(rgb_arr, (x0, y0, x1, y1), side, resample, "RGB")
    assert framed_rgb.size == (side, side) and framed_rgb.mode == "RGB"

    # Exact foot-anchoring & horizontal centering check at native square side.
    bw, bh = x1 - x0, y1 - y0
    s = max(bw, bh)
    exact = np.asarray(build2p5d._frame(l_arr, (x0, y0, x1, y1), s, Image.NEAREST, "L"))
    assert exact.shape == (s, s)
    assert bool(np.any(exact[s - 1, :] > 127)), "cropped union is not foot-anchored to bottom edge"
    fg_xs = np.where(exact > 127)[1]
    left_pad = int(fg_xs.min())
    right_pad = (s - 1) - int(fg_xs.max())
    assert abs(left_pad - right_pad) <= 1, f"horizontal centering off: left={left_pad} right={right_pad}"


def TestOneInput(data: bytes) -> None:
    check_framing(data)


if __name__ == "__main__":
    sys.exit(main(TestOneInput))
