#!/usr/bin/env python3
"""Atheris harness: NVS prompt formatting and ComfyUI graph construction.

Targets ``nvs.view_prompt`` and ``nvs.build_graph`` against arbitrary UTF-8
subjects, filenames, prefixes, view names, and sampler parameters.

Properties:

* every valid view in ``config.NVS_VIEWS`` produces a deterministic, non-empty
  prompt containing the verbatim ``subject`` (even when ``subject`` includes
  format-string braces like ``{subject}`` or ``{0}``) and the identity anchor;
* unknown view names (including ``"front"`` and fuzzed names) raise
  ``KeyError`` rather than silently emitting a wrong-angle prompt;
* ``build_graph`` always returns a complete 12-node ComfyUI graph whose node
  links all point to existing node IDs, whose ``CLIPLoader`` (node ``"38"``)
  stays pinned to ``device == "cpu"`` (the VRAM ceiling guardrail), and which
  round-trips losslessly through strict JSON (``allow_nan=False``) for finite
  CFG values.

Run: ``python fuzz/fuzz_nvs.py -atheris_runs=100000 fuzz/corpus/nvs``
"""

from __future__ import annotations

import json
import math
import sys

from fuzz_common import Provider, instrument, main

with instrument(__name__ == "__main__"):
    import config
    import nvs

EXPECTED_NODES = frozenset({"37", "38", "39", "10", "11", "6", "7", "12", "66", "3", "8", "9"})

SUBJECT_TRICKY = (
    "",
    "royal-blue coat with gold trim",
    "{subject}",
    "{0} {1} {bad_key}",
    "{{escaped}}",
    "coat\nwith\tcontrols\r\n",
    "robe with 日本語 & accents éàü",
    "a" * 200,
)


def _check_graph_links(graph: dict) -> None:
    assert set(graph.keys()) == EXPECTED_NODES, f"unexpected node set: {sorted(graph)}"
    for node_id, spec in graph.items():
        assert isinstance(spec, dict), f"node {node_id} is not a dict"
        assert isinstance(spec.get("class_type"), str) and spec["class_type"]
        inputs = spec.get("inputs")
        assert isinstance(inputs, dict), f"node {node_id} missing inputs dict"
        for field, val in inputs.items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                target_id, slot = val
                assert target_id in graph, f"dangling link {node_id}.{field} -> {target_id}"
                assert isinstance(slot, int) and slot >= 0, f"bad link slot {node_id}.{field}: {val!r}"


def check_nvs(data: bytes) -> None:
    p = Provider(data)

    # 1. Valid view prompt invariants.
    view = p.pick(config.NVS_VIEWS)
    subject = p.pick(SUBJECT_TRICKY) if p.bool() else p.text(80)
    prompt_a = nvs.view_prompt(view, subject)
    prompt_b = nvs.view_prompt(view, subject)
    assert prompt_a == prompt_b, "view_prompt is not deterministic"
    assert isinstance(prompt_a, str) and len(prompt_a) > 0
    assert subject in prompt_a, f"subject missing from prompt for {view!r}"
    assert "IDENTICAL character" in prompt_a
    assert "single figure." in prompt_a

    # 2. Invalid view names must fail loudly with KeyError.
    bad_view = "front" if p.bool() else p.text(24)
    if bad_view not in config.NVS_VIEWS:
        try:
            nvs.view_prompt(bad_view, subject)
        except KeyError:
            pass
        else:
            raise AssertionError(f"view_prompt accepted unknown view {bad_view!r}")

    # 3. ComfyUI graph assembly invariants.
    image_filename = p.text(48) or "nvs_src.png"
    prefix = p.text(48) or "nvs_out"
    seed = p.int_in_range(0, 2**32 - 1)
    steps = p.int_in_range(1, 200)
    cfg = round(p.float_in_range(0.0, 30.0), 4)

    graph = nvs.build_graph(image_filename, prompt_a, seed, steps, cfg, prefix)
    _check_graph_links(graph)

    # Load-bearing VRAM guardrail: text encoder MUST stay pinned to CPU.
    clip_node = graph["38"]
    assert clip_node["class_type"] == "CLIPLoader"
    assert clip_node["inputs"]["device"] == "cpu", f"CLIPLoader device drifted: {clip_node['inputs']!r}"

    assert graph["10"]["inputs"]["image"] == image_filename
    assert graph["6"]["inputs"]["prompt"] == prompt_a
    assert graph["7"]["inputs"]["prompt"] == nvs.NEG
    assert graph["9"]["inputs"]["filename_prefix"] == prefix

    ksampler = graph["3"]["inputs"]
    assert ksampler["seed"] == seed
    assert ksampler["steps"] == steps
    assert ksampler["cfg"] == cfg
    assert ksampler["denoise"] == 1.0

    assert math.isfinite(cfg)
    encoded = json.dumps(graph, allow_nan=False)
    assert json.loads(encoded) == graph


def TestOneInput(data: bytes) -> None:
    check_nvs(data)


if __name__ == "__main__":
    sys.exit(main(TestOneInput))
