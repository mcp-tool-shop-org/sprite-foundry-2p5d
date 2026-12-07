"""CPU tests for the Atheris harnesses in ``fuzz/``.

Atheris ships Linux wheels only, so these tests never import it. Each harness
keeps its property code in a pure-Python ``check_*`` function; here that code is
driven directly with the seed corpus and a fixed-seed stream of random inputs so
CI exercises every property on every platform on every run. The manual workflow
(``.github/workflows/fuzz.yml``) feeds the very same functions to libFuzzer.
"""

from __future__ import annotations

import importlib
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FUZZ_DIR = ROOT / "fuzz"
CORPUS = FUZZ_DIR / "corpus"

if str(FUZZ_DIR) not in sys.path:
    sys.path.insert(0, str(FUZZ_DIR))

TARGETS = {
    "nvs": ("fuzz_nvs", "check_nvs"),
    "framing": ("fuzz_framing", "check_framing"),
    "layers": ("fuzz_layers", "check_layers"),
    "config_roster": ("fuzz_config_roster", "check_config_roster"),
}


def load(target: str):
    """Import a harness module and return ``(module, check_function)``."""
    module_name, check_name = TARGETS[target]
    module = importlib.import_module(module_name)
    return module, getattr(module, check_name)


def corpus_files(target: str) -> list[Path]:
    return sorted(p for p in (CORPUS / target).iterdir() if p.is_file())


CORPUS_PARAMS = [
    pytest.param(target, path, id=f"{target}/{path.name}")
    for target in TARGETS
    for path in corpus_files(target)
]


def random_inputs(seed: int, count: int, max_len: int = 96):
    rng = random.Random(seed)
    for _ in range(count):
        yield bytes(rng.randrange(256) for _ in range(rng.randrange(1, max_len)))


def first_failure(check, inputs) -> AssertionError | None:
    """Run ``check`` over ``inputs``; return the first AssertionError (or None)."""
    for data in inputs:
        try:
            check(data)
        except AssertionError as exc:
            return exc
    return None


def corpus_and_random(target: str, count: int = 200):
    for path in corpus_files(target):
        yield path.read_bytes()
    yield from random_inputs(seed=1234, count=count)


class TestCorpus:
    @pytest.mark.parametrize("target", TARGETS)
    def test_every_target_has_a_seed_corpus(self, target):
        assert len(corpus_files(target)) >= 5

    @pytest.mark.parametrize(("target", "path"), CORPUS_PARAMS)
    def test_seed_passes_every_property(self, target, path):
        _, check = load(target)
        check(path.read_bytes())

    @pytest.mark.parametrize("target", TARGETS)
    def test_random_inputs_pass_every_property(self, target):
        _, check = load(target)
        for data in random_inputs(seed=20261207, count=200):
            check(data)


class TestHarnessesHaveTeeth:
    """Sabotage one guarded invariant per harness and prove the harness catches it."""

    def test_nvs_catches_clip_device_drift_off_cpu(self, monkeypatch):
        module, check = load("nvs")
        real_build = module.nvs.build_graph

        def gpu_clip(*args, **kwargs):
            g = real_build(*args, **kwargs)
            g["38"]["inputs"]["device"] = "cuda"
            return g

        monkeypatch.setattr(module.nvs, "build_graph", gpu_clip)
        assert first_failure(check, corpus_and_random("nvs", 50)) is not None

    def test_nvs_catches_view_prompt_accepting_unknown_view(self, monkeypatch):
        module, check = load("nvs")
        real_vp = module.nvs.view_prompt

        def permissive(view, subject):
            if view not in module.config.NVS_VIEWS:
                return f"fallback {subject} IDENTICAL character single figure."
            return real_vp(view, subject)

        monkeypatch.setattr(module.nvs, "view_prompt", permissive)
        assert first_failure(check, corpus_and_random("nvs", 50)) is not None

    def test_framing_catches_top_anchored_instead_of_foot_anchored(self, monkeypatch):
        module, check = load("framing")

        def top_anchored(arr, bbox, side, resample, mode):
            im = Image.fromarray(arr, mode).crop(bbox)
            w, h = im.size
            s = max(w, h)
            canvas = Image.new(mode, (s, s), 0 if mode == "L" else (0, 0, 0))
            canvas.paste(im, ((s - w) // 2, 0))  # bug: top-anchored instead of s - h
            return canvas.resize((side, side), resample)

        monkeypatch.setattr(module.build2p5d, "_frame", top_anchored)
        assert first_failure(check, corpus_and_random("framing", 100)) is not None

    def test_layers_catches_ao_darkening_background(self, monkeypatch):
        module, check = load("layers")
        monkeypatch.setattr(
            module.build2p5d,
            "ao_from_depth",
            lambda depth, _mask: np.full(depth.shape, 0.5, dtype=np.float32),
        )
        assert first_failure(check, corpus_and_random("layers", 100)) is not None

    def test_layers_catches_alpha_out_of_range(self, monkeypatch):
        module, check = load("layers")
        monkeypatch.setattr(
            module.build2p5d,
            "alpha_of",
            lambda rgb, _m: np.full((rgb.height, rgb.width), 1.5, dtype=np.float32),
        )
        assert first_failure(check, corpus_and_random("layers", 100)) is not None

    def test_config_roster_catches_contract_tile_drift(self, monkeypatch):
        module, check = load("config_roster")
        real_reload = module.importlib.reload

        def drifted_reload(mod):
            res = real_reload(mod)
            if mod is module.config:
                res.TILE = 256
            return res

        monkeypatch.setattr(module.importlib, "reload", drifted_reload)
        try:
            assert first_failure(check, corpus_and_random("config_roster", 50)) is not None
        finally:
            real_reload(module.config)


class TestPlumbing:
    def test_harnesses_import_without_atheris(self):
        for target in TARGETS:
            load(target)

    def test_main_explains_itself_when_atheris_is_missing(self, monkeypatch, capsys):
        common = importlib.import_module("fuzz_common")
        monkeypatch.setattr(common, "atheris", None)
        assert common.main(lambda _data: None) == 2
        assert "requirements/fuzz.txt" in capsys.readouterr().err

    def test_provider_is_deterministic_and_total(self):
        common = importlib.import_module("fuzz_common")
        a, b = common.Provider(b"\x05abc\xff"), common.Provider(b"\x05abc\xff")
        assert [a.int_in_range(0, 9), a.text(4), a.bool()] == [
            b.int_in_range(0, 9),
            b.text(4),
            b.bool(),
        ]
        empty = common.Provider(b"")
        assert empty.int_in_range(3, 9) == 3
        assert empty.text() == "" and empty.bytes(5) == b"" and empty.pick("xyz") == "x"
        assert common.Provider(b"\xff").int_in_range(0, 4) in range(5)

    def test_instrumentation_is_off_unless_fuzzing(self):
        common = importlib.import_module("fuzz_common")
        with common.instrument(False):
            pass

    def test_patched_environ_restores_on_exception(self):
        common = importlib.import_module("fuzz_common")
        before = dict(os.environ)
        with pytest.raises(RuntimeError), common.patched_environ({"SF_FUZZ_TEST": "1"}):
            assert os.environ["SF_FUZZ_TEST"] == "1"
            raise RuntimeError("boom")
        assert dict(os.environ) == before

    def test_all_workflows_pin_actions_by_sha_and_lock_top_level_permissions(self):
        wf_dir = ROOT / ".github" / "workflows"
        workflows = sorted(wf_dir.glob("*.yml"))
        assert len(workflows) >= 3
        for wf in workflows:
            text = wf.read_text(encoding="utf-8")
            assert re.search(r"^permissions:\s*\{\}\s*$", text, re.MULTILINE), (
                f"{wf.name} missing top-level `permissions: {{}}`"
            )
            uses = re.findall(r"^\s*(?:-\s*)?uses:\s*(\S+)", text, re.MULTILINE)
            assert uses, f"{wf.name} uses no actions"
            for ref in uses:
                assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", ref), (
                    f"{wf.name} action not SHA-pinned: {ref}"
                )

    def test_fuzz_workflow_is_manual_dispatch_only(self):
        text = (ROOT / ".github" / "workflows" / "fuzz.yml").read_text(encoding="utf-8")
        on_block = re.search(r"^on:\n((?:[ \t]+.*\n|\n)+)", text, re.MULTILINE)
        assert on_block, "no top-level 'on:' block in fuzz.yml"
        triggers = set(re.findall(r"^  ([a-z_]+):", on_block.group(1), re.MULTILINE))
        assert triggers == {"workflow_dispatch"}, triggers
        assert "pip install --require-hashes -r requirements/fuzz.txt" in text

    @pytest.mark.parametrize(
        ("rel", "expected"),
        [
            ("requirements/ci.txt", {"pytest", "numpy", "pillow"}),
            ("requirements/fuzz.txt", {"atheris", "numpy", "pillow"}),
        ],
    )
    def test_lockfiles_are_hash_pinned(self, rel, expected):
        text = (ROOT / rel).read_text(encoding="utf-8")
        entries = re.findall(
            r"^([A-Za-z0-9_.\-]+)==[^\n]*\\\n((?:\s+--hash=sha256:[0-9a-f]{64}[^\n]*\n)+)",
            text,
            re.MULTILINE,
        )
        names = {name.lower() for name, _ in entries}
        assert expected <= names, f"{rel} missing {expected - names}"
        pinned_lines = [ln for ln in text.splitlines() if re.match(r"^[A-Za-z0-9_.\-]+==", ln)]
        assert len(pinned_lines) == len(entries), f"{rel} has requirement without --hash"
