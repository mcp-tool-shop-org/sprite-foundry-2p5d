"""CPU-only unit and integration tests for sprite-foundry-2p5d.

Exercises config contracts, NVS prompt/graph assembly, 2.5D layer math,
foot-anchored framing, engine relight QA, roster schema, resumable skip logic,
end-to-end CPU pack assembly, and CLI ``--help`` entrypoints without requiring
a GPU, ComfyUI, or downloaded model weights.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build2p5d
import config
import nvs
import pipeline


class TestAssetSlugs:
    @pytest.mark.parametrize("name", ["noble", "stable-hand", "Guard_02", "char-3"])
    def test_preserves_portable_names(self, name):
        assert config.validate_slug(name) == name

    @pytest.mark.parametrize("name", [
        None, 3, "", "two words", ".", "..", "a/b", r"a\b", "a:b", "a.", "NUL", "Com1", "lpt4",
    ])
    def test_rejects_nonportable_names(self, name):
        with pytest.raises(ValueError, match="slug"):
            config.validate_slug(name)

    def test_invalid_late_entry_stops_roster_before_work(self, tmp_path, monkeypatch):
        out = tmp_path / "packs"
        monkeypatch.setattr(pipeline, "nvs_one", lambda *_a, **_kw: pytest.fail("unexpected NVS"))
        roster = [{"slug": "guard", "subject": "coat", "concept": "unused.png"}, {"slug": "bad name"}]
        with pytest.raises(ValueError, match="entry 1: slug"):
            pipeline.run_roster(roster, out)
        assert not out.exists()

    def test_assembly_rejects_invalid_name_before_loading_models(self, tmp_path, monkeypatch):
        out = tmp_path / "packs"
        monkeypatch.setattr(build2p5d, "load_models", lambda: pytest.fail("unexpected model load"))
        with pytest.raises(ValueError, match="slug"):
            build2p5d.process_and_assemble(tmp_path, "bad name", out)
        with pytest.raises(ValueError, match="slug"):
            pipeline._build_with_models(build2p5d, {}, tmp_path, "bad name", out)
        assert not out.exists()

    @pytest.mark.parametrize(("entry", "args"), [
        (pipeline.main, ["--concept", "unused.png", "--subject", "coat"]),
        (build2p5d.main, ["--views", "views"]),
    ])
    def test_cli_rejects_invalid_name(self, entry, args, monkeypatch, tmp_path):
        out = tmp_path / "packs"
        monkeypatch.setattr(sys, "argv", ["sprite", *args, "--slug", "bad name", "--out", str(out)])
        with pytest.raises(SystemExit) as exc:
            entry()
        assert exc.value.code == 2
        assert not out.exists()


class TestConfig:
    def test_contract_constants(self):
        assert len(config.DIRECTIONS) == 8
        assert len(set(config.DIRECTIONS)) == 8
        assert config.DIRECTIONS[0] == "front"
        assert len(config.NVS_VIEWS) == 7
        assert "front" not in config.NVS_VIEWS
        assert set(config.NVS_VIEWS) | {"front"} == set(config.DIRECTIONS)
        assert config.TILE == 512
        assert config.SCHEMA_VERSION == "2.0.0"
        assert config.LAYERS == ["albedo", "normal", "mask", "depth"]

    def test_commercial_model_guard(self):
        # Depth-Anything-V2-Base is Apache-2.0; Large is CC-BY-NC and barred.
        assert "Base" in config.DEPTH_ANYTHING
        assert "Large" not in config.DEPTH_ANYTHING

    def test_env_override_and_restore(self, monkeypatch):
        monkeypatch.setenv("COMFY_URL", "http://127.0.0.1:9999")
        monkeypatch.setenv("QWEN_CLIP", "custom_clip.safetensors")
        try:
            importlib.reload(config)
            assert config.COMFY_URL == "http://127.0.0.1:9999"
            assert config.QWEN_CLIP == "custom_clip.safetensors"
        finally:
            monkeypatch.delenv("COMFY_URL", raising=False)
            monkeypatch.delenv("QWEN_CLIP", raising=False)
            importlib.reload(config)


class TestNvs:
    @pytest.mark.parametrize("view", config.NVS_VIEWS)
    def test_view_prompt_all_directions(self, view):
        subject = "royal-blue coat with gold trim"
        prompt = nvs.view_prompt(view, subject)
        assert subject in prompt
        assert "IDENTICAL character" in prompt
        assert "single figure." in prompt

    def test_view_prompt_back_interpolates_braces_safely(self):
        subject = "cloak {with} {0} runes"
        prompt = nvs.view_prompt("back", subject)
        assert prompt.count(subject) == 2

    @pytest.mark.parametrize("bad_view", ["front", "", "top", "diagonal"])
    def test_view_prompt_rejects_unknown_view(self, bad_view):
        with pytest.raises(KeyError):
            nvs.view_prompt(bad_view, "blue coat")

    def test_build_graph_cpu_clip_guard_and_links(self):
        prompt = nvs.view_prompt("right", "leather apron")
        graph = nvs.build_graph("src.png", prompt, seed=42, steps=20, cfg=3.0, prefix="nvs_test")
        assert graph["38"]["class_type"] == "CLIPLoader"
        assert graph["38"]["inputs"]["device"] == "cpu"
        assert graph["10"]["inputs"]["image"] == "src.png"
        assert graph["6"]["inputs"]["prompt"] == prompt
        assert graph["7"]["inputs"]["prompt"] == nvs.NEG
        assert graph["3"]["inputs"]["seed"] == 42
        assert graph["3"]["inputs"]["steps"] == 20
        assert graph["3"]["inputs"]["cfg"] == 3.0
        assert graph["9"]["inputs"]["filename_prefix"] == "nvs_test"
        for node in graph.values():
            for val in node["inputs"].values():
                if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                    assert val[0] in graph
        assert json.loads(json.dumps(graph, allow_nan=False)) == graph


class TestBuild2p5d:
    def test_alpha_of_fallback_cuts_pale_grey_bg(self):
        bg = np.broadcast_to(np.array([200, 200, 195], dtype=np.uint8), (32, 32, 3)).copy()
        bg[8:24, 10:22] = np.array([30, 60, 140], dtype=np.uint8)
        alpha = build2p5d.alpha_of(Image.fromarray(bg, "RGB"), {})
        assert alpha.shape == (32, 32)
        assert alpha.dtype == np.float32
        assert alpha[0, 0] == 0.0
        assert alpha[16, 16] == 1.0

    def test_ao_from_depth_flat_and_valley(self):
        mask = np.ones((32, 32), dtype=np.float32)
        flat = np.full((32, 32), 5.0, dtype=np.float32)
        ao_flat = build2p5d.ao_from_depth(flat, mask)
        assert np.allclose(ao_flat, 1.0, atol=1e-5)

        valley = np.ones((32, 32), dtype=np.float32)
        valley[14:18, 14:18] = 0.0
        half_mask = np.zeros((32, 32), dtype=np.float32)
        half_mask[:, 12:] = 1.0
        ao = build2p5d.ao_from_depth(valley, half_mask)
        assert float(ao.min()) >= 0.35 - 1e-5
        assert float(ao.max()) <= 1.0 + 1e-5
        assert float(ao[16, 16]) < 0.95
        assert np.allclose(ao[:, :12], 1.0, atol=1e-5)

    def test_union_bbox_and_foot_anchored_framing(self):
        m1 = np.zeros((40, 30), dtype=np.float32)
        m1[5:30, 8:16] = 1.0
        m2 = np.zeros((40, 30), dtype=np.float32)
        m2[10:35, 12:22] = 0.9
        assert build2p5d._union_bbox([]) is None
        assert build2p5d._union_bbox([np.full((10, 10), 0.5, dtype=np.float32)]) is None

        bbox = build2p5d._union_bbox([m1, m2])
        assert bbox == (8, 5, 22, 35)
        assert build2p5d._union_bbox([m2, m1]) == bbox

        union_u8 = (((m1 > 0.5) | (m2 > 0.5)).astype(np.uint8)) * 255
        framed = build2p5d._frame(union_u8, bbox, 30, Image.NEAREST, "L")
        arr = np.asarray(framed)
        assert arr.shape == (30, 30)
        # Foot-anchored: bottom row has foreground pixels.
        assert bool(np.any(arr[-1, :] > 127))
        # Centered horizontally inside 30px square from 14px-wide crop -> pad 8px each side.
        fg_xs = np.where(arr > 127)[1]
        assert int(fg_xs.min()) == 8 and int(fg_xs.max()) == 21

    def test_sha_matches_hashlib(self, tmp_path):
        f = tmp_path / "sample.bin"
        payload = b"sprite-foundry-2p5d-sha-test"
        f.write_bytes(payload)
        assert build2p5d._sha(f) == hashlib.sha256(payload).hexdigest()

    def test_relight_qa_writes_expected_dimensions(self, tmp_path):
        asset = tmp_path / "assets" / "noble"
        for layer in ("albedo", "normal", "mask"):
            (asset / layer).mkdir(parents=True)
        for d in config.DIRECTIONS:
            Image.new("RGBA", (16, 16), (120, 140, 190, 255)).save(asset / "albedo" / f"{d}.png")
            Image.new("RGBA", (16, 16), (128, 128, 255, 255)).save(asset / "normal" / f"{d}.png")
            Image.new("RGBA", (16, 16), (220, 160, 0, 255)).save(asset / "mask" / f"{d}.png")
        out_png = tmp_path / "_relit_noble.png"
        build2p5d.relight_qa(asset, out_png)
        assert out_png.is_file()
        with Image.open(out_png) as img:
            assert img.mode == "RGB"
            assert img.size == (4 * 320, 2 * 340 + 28)


class TestPipeline:
    def test_roster_townsfolk_schema(self):
        roster_path = ROOT / "roster_townsfolk.json"
        roster = json.loads(roster_path.read_text(encoding="utf-8"))
        assert isinstance(roster, list) and len(roster) == 16
        slugs = [entry["slug"] for entry in roster]
        assert len(set(slugs)) == len(slugs)
        for entry in roster:
            assert set(entry.keys()) == {"slug", "concept", "subject"}
            assert all(isinstance(v, str) and v.strip() for v in entry.values())

    def test_roster_reuses_nvs_models_between_pending_characters(self, tmp_path, monkeypatch):
        out = tmp_path / "out"
        staged = tmp_path / "inputs"
        staged.mkdir()
        concept = tmp_path / "concept.png"
        Image.new("RGB", (2, 2)).save(concept)
        roster = [{"slug": slug, "concept": str(concept), "subject": "coat"}
                  for slug in ("ready", "first", "second", "third")]
        ready = out / "_nvs" / "ready"
        ready.mkdir(parents=True)
        for direction in config.DIRECTIONS:
            (ready / f"{direction}.png").touch()
        events = []

        def run_nvs(args, *, check):
            assert check
            assert args[:2] == [pipeline.COMFY_PY, str(pipeline.HERE / "nvs.py")]
            with monkeypatch.context() as cli:
                cli.setattr(sys, "argv", args[1:])
                nvs.main()

        def submit(_graph, dst):
            if dst.stem == config.NVS_VIEWS[0]:
                events.append(dst.parent.name)

        monkeypatch.setattr(pipeline.subprocess, "run", run_nvs)
        monkeypatch.setattr(nvs, "COMFY_INPUT_DIR", staged)
        monkeypatch.setattr(nvs, "_free", lambda: events.append("initial cleanup"))
        monkeypatch.setattr(nvs, "_submit", submit)
        monkeypatch.setattr(pipeline, "_free", lambda: events.append("phase 2 cleanup"))
        monkeypatch.setattr(build2p5d, "load_models", lambda: events.append("load estimators"))
        monkeypatch.setattr(pipeline, "_build_with_models", lambda *_args: None)
        pipeline.run_roster(roster, out)
        assert events == ["initial cleanup", "first", "second", "third", "phase 2 cleanup", "load estimators"]

    def test_run_roster_resumable_skips_complete_entries(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pipeline, "_free", lambda: pytest.fail("unexpected cleanup on resume"))
        monkeypatch.setattr(pipeline, "nvs_one", lambda *_args, **_kwargs: pytest.fail("unexpected NVS"))
        monkeypatch.setattr(build2p5d, "load_models", lambda: pytest.fail("unexpected estimator load"))
        out = tmp_path / "out"
        slug = "noble"
        nvs_dir = out / "_nvs" / slug
        nvs_dir.mkdir(parents=True)
        for d in config.DIRECTIONS:
            (nvs_dir / f"{d}.png").write_bytes(b"done")
        manifest_path = out / "assets" / slug / "manifest.json"
        manifest_path.parent.mkdir(parents=True)
        manifest_path.write_text('{"schema_version": "2.0.0"}', encoding="utf-8")

        pipeline.run_roster([{"slug": slug, "concept": "unused.png", "subject": "coat"}], out)
        assert manifest_path.is_file()

    def test_build_with_models_assembles_4layer_pack_and_manifest(self, tmp_path):
        views_dir = tmp_path / "_nvs" / "test-hero"
        views_dir.mkdir(parents=True)
        for idx, d in enumerate(config.DIRECTIONS):
            bg = np.broadcast_to(np.array([200, 200, 195], dtype=np.uint8), (64, 64, 3)).copy()
            bg[10:58, 20:44] = np.array([40 + idx * 10, 90, 160], dtype=np.uint8)
            Image.fromarray(bg, "RGB").save(views_dir / f"{d}.png")

        class _FakeIID:
            target_properties = ("albedo", "roughness")

            class image_processor:
                @staticmethod
                def visualize_intrinsics(prediction, _props):
                    return [{"albedo": prediction["albedo"], "roughness": prediction["roughness"]}]

            def __call__(self, rgb):
                w, h = rgb.size
                return SimpleNamespace(
                    prediction={
                        "albedo": rgb.copy(),
                        "roughness": Image.new("L", (w, h), 140),
                    }
                )

        def _fake_depth(rgb):
            w, h = rgb.size
            arr = np.linspace(0.0, 255.0, h * w, dtype=np.float32).reshape(h, w)
            return {"depth": Image.fromarray(arr.astype(np.uint8), "L")}

        def _fake_normals(rgb):
            w, h = rgb.size
            nrm = np.zeros((1, h, w, 3), dtype=np.float32)
            nrm[..., 2] = 1.0
            return SimpleNamespace(prediction=nrm)

        models = {
            "birefnet": None,
            "depth": _fake_depth,
            "normals": _fake_normals,
            "iid": _FakeIID(),
        }

        out = tmp_path / "pack_out"
        pipeline._build_with_models(build2p5d, models, views_dir, "test-hero", out)

        asset = out / "assets" / "test-hero"
        manifest = json.loads((asset / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["schema_version"] == config.SCHEMA_VERSION
        assert manifest["slug"] == "test-hero"
        assert manifest["name"] == "Test Hero"
        assert manifest["tileSize"] == config.TILE
        assert manifest["directions"] == config.DIRECTIONS
        assert manifest["layers"] == config.LAYERS
        assert len(manifest["files"]) == len(config.LAYERS) * len(config.DIRECTIONS)

        for rel, digest in manifest["files"].items():
            fp = asset / rel
            assert fp.is_file(), f"missing output file {rel}"
            assert build2p5d._sha(fp) == digest
            with Image.open(fp) as im:
                assert im.mode == "RGBA"
                assert im.size == (config.TILE, config.TILE)

        qa = out / "_relit_test-hero.png"
        assert qa.is_file()
        with Image.open(qa) as im:
            assert im.mode == "RGB"
            assert im.size == (4 * 320, 2 * 340 + 28)

    @pytest.mark.parametrize("script", ["nvs.py", "build2p5d.py", "pipeline.py"])
    def test_cli_help_entrypoints(self, script):
        proc = subprocess.run(
            [sys.executable, str(ROOT / script), "--help"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "usage:" in proc.stdout.lower()
