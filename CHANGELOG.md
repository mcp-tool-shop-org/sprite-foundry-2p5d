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

### Fixed

- Bootstrap the script directory onto `sys.path` in `build2p5d.py`, `nvs.py`,
  and `pipeline.py`, since ComfyUI's embedded Python `._pth` omits it.
