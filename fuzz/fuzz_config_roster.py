#!/usr/bin/env python3
"""Atheris harness: config env-var resolution and resumable roster fast-path.

Targets ``config`` environment overrides and ``pipeline.run_roster`` resumable
skip behavior (plus roster JSON parsing).

Properties:

* reloading ``config`` with arbitrary UTF-8 environment overrides applies each
  override verbatim while keeping the pipeline contract constants
  (``DIRECTIONS``, ``NVS_VIEWS``, ``TILE``, ``SCHEMA_VERSION``, ``LAYERS``)
  strictly intact, and restoring the environment restores defaults;
* roster JSON bytes either fail cleanly with ``json.JSONDecodeError`` or yield
  a valid JSON value whose schema conformance can be checked without crashing;
* when every character in a roster already has all 8 directional PNGs under
  ``out/_nvs/<slug>/`` and ``out/assets/<slug>/manifest.json``,
  ``pipeline.run_roster`` completes cleanly on CPU without invoking ComfyUI or
  loading GPU models.

Run: ``python fuzz/fuzz_config_roster.py -atheris_runs=100000 fuzz/corpus/config_roster``
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import re
import shutil
import sys

from fuzz_common import Provider, instrument, main, patched_environ, scratch_dir

with instrument(__name__ == "__main__"):
    import config
    import pipeline

ENV_KEYS = (
    "TRELLIS2_PY",
    "COMFY_PY",
    "HF_HOME",
    "COMFY_URL",
    "COMFY_OUTPUT_DIR",
    "COMFY_INPUT_DIR",
    "QWEN_EDIT_UNET",
    "QWEN_CLIP",
    "QWEN_VAE",
    "MARIGOLD_NORMALS",
    "MARIGOLD_IID",
    "DEPTH_ANYTHING",
    "BIREFNET",
)

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")


def _assert_contract_invariants() -> None:
    assert len(config.DIRECTIONS) == 8 and len(set(config.DIRECTIONS)) == 8
    assert len(config.NVS_VIEWS) == 7 and len(set(config.NVS_VIEWS)) == 7
    assert "front" not in config.NVS_VIEWS
    assert set(config.NVS_VIEWS) | {"front"} == set(config.DIRECTIONS)
    assert config.TILE == 512
    assert config.SCHEMA_VERSION == "2.0.0"
    assert config.LAYERS == ["albedo", "normal", "mask", "depth"]


def _check_config_env(p: Provider) -> None:
    updates: dict[str, str | None] = {}
    for _ in range(p.int_in_range(1, 5)):
        key = p.pick(ENV_KEYS)
        raw = p.text(48).replace("\x00", "")
        updates[key] = None if p.bool() and not raw else raw

    try:
        with patched_environ(updates):
            importlib.reload(config)
            _assert_contract_invariants()
            for key, val in updates.items():
                if val is not None:
                    assert getattr(config, key) == val, f"config.{key} did not honour env override"
                else:
                    assert isinstance(getattr(config, key), str) and len(getattr(config, key)) > 0
    finally:
        importlib.reload(config)
        _assert_contract_invariants()


def _check_roster_json_and_resume(p: Provider) -> None:
    mode = p.int_in_range(0, 2)
    if mode == 0:
        # Arbitrary bytes decoded as UTF-8 and parsed as JSON.
        raw_text = p.rest().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw_text)
        except (json.JSONDecodeError, RecursionError):
            return
        if isinstance(parsed, list):
            for entry in parsed:
                if isinstance(entry, dict):
                    _ = (entry.get("slug"), entry.get("concept"), entry.get("subject"))
        return

    # Resumable fast-path check: pre-populate NVS dirs + manifests so
    # pipeline.run_roster must skip both Phase 1 (ComfyUI) and Phase 2 (GPU).
    out = scratch_dir() / "roster_resume_out"
    if out.exists():
        shutil.rmtree(out)
    try:
        n_chars = p.int_in_range(0, 4)
        roster = []
        seen: set[str] = set()
        for i in range(n_chars):
            slug_raw = _SLUG_RE.sub("-", p.text(16).lower()).strip("-") or f"char-{i}"
            slug = f"{slug_raw}-{i}"
            if slug in seen:
                continue
            seen.add(slug)
            nvs_dir = out / "_nvs" / slug
            nvs_dir.mkdir(parents=True, exist_ok=True)
            for d in config.DIRECTIONS:
                (nvs_dir / f"{d}.png").write_bytes(b"stub")
            asset_dir = out / "assets" / slug
            asset_dir.mkdir(parents=True, exist_ok=True)
            (asset_dir / "manifest.json").write_text(
                json.dumps({"schema_version": config.SCHEMA_VERSION, "slug": slug}),
                encoding="utf-8",
            )
            roster.append({"slug": slug, "concept": f"{slug}.png", "subject": p.text(24)})

        with contextlib.redirect_stdout(io.StringIO()):
            pipeline.run_roster(roster, out)
        assert out.is_dir()
        for c in roster:
            assert (out / "assets" / c["slug"] / "manifest.json").is_file()
    finally:
        shutil.rmtree(out, ignore_errors=True)


def check_config_roster(data: bytes) -> None:
    p = Provider(data)
    if p.bool():
        _check_config_env(p)
    else:
        _check_roster_json_and_resume(p)


def TestOneInput(data: bytes) -> None:
    check_config_roster(data)


if __name__ == "__main__":
    sys.exit(main(TestOneInput))
