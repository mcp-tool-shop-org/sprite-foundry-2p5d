# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- No-mesh 2.5D sprite pipeline: front concept to 8-direction NVS (`nvs.py`) to
  foot-anchored 4-layer 512px pack (`build2p5d.py`) with engine relight;
  replaces the retired `trellis-sprite-pipeline`.
- Resumable roster runs in `pipeline.py` — skip already-complete NVS
  directories and already-built packs so interrupted long runs can continue.
- CPU-only unit test suite (`tests/test_pipeline_unit.py`), Python Atheris fuzz
  harnesses (`fuzz/`) with seed corpora and cross-platform property tests
  (`tests/test_fuzz_harnesses.py`), hash-pinned CI/fuzz lockfiles
  (`requirements/ci.txt`, `requirements/fuzz.txt`), and least-privilege
  SHA-pinned `.github/workflows/ci.yml` and `.github/workflows/fuzz.yml`.
- `.github/dependabot.yml` (weekly `github-actions` and `pip` updates) and
  `.github/CODEOWNERS`.

### Fixed

- Bootstrap the script directory onto `sys.path` in `build2p5d.py`, `nvs.py`,
  and `pipeline.py`, since ComfyUI's embedded Python `._pth` omits it.

### Security

- Upgraded `requirements.txt` dependency floors (`Pillow>=13.0.0`,
  `transformers>=5.10.0`, `diffusers>=0.43.0`, `numpy>=2.2.0`, `kornia>=0.9.0`,
  `timm>=1.0.0`) to clear all 55 OpenSSF Scorecard / OSV advisories.
- Pinned all GitHub Actions in `.github/workflows/atlas.yml` to verified 40-char
  commit SHAs with top-level `permissions: {}` and `persist-credentials: false`.
