---
name: phase-5
description: Plan and implement changes in Phase 5 (Visualization, Video Rendering & Live Web Viewers: video_recorder.py, render_*_videos.py, plot_progress.py, serve_charts.py, spider_viewer.py).
---

# `/phase-5 <task>` — Visualization, Video Rendering & Live Web Viewers

- **Phase**: Phase 5
- **Owned Paths**: `experiments/video_recorder.py`, `experiments/render_ant_videos.py`, `experiments/render_dog_videos.py`, `experiments/render_humanoid_videos.py`, `experiments/render_validation_videos.py`, `experiments/plot_progress.py`, `serve_charts.py`, `spider_viewer.py`, `tests/test_video_rendering.py`, `tests/test_plot_progress.py`, `tests/test_spider_viewer.py`
- **Living Docs**: `docs/working/overview.md`, `docs/working/phase5.md`
- **Fast Verification (Windows PowerShell 5.1)**:
  ```powershell
  .\.venv\Scripts\pytest.exe tests/test_video_rendering.py tests/test_plot_progress.py tests/test_spider_viewer.py
  ```
  (Faster subset: `.\.venv\Scripts\pytest.exe tests/test_video_rendering.py -k "not real_ant_checkpoint_render_smoke"`)

## Parallel-Safety Guardrails
- **Shell & Env**: Windows PowerShell 5.1 with `.venv\Scripts\python.exe` and `.venv\Scripts\pytest.exe`. Do not assume bash `&&`/`||`.
- **Single-Integrator Rule**: Parallel workers may update `docs/working/phase5.md`, but must **never** edit shared hotspots (`docs/working/overview.md`, `docs/working/phase-overview.md`, `pyproject.toml`, `requirements.txt`, `config/default_config.yaml`, `config/__init__.py`).
- **Test Serialization**: Run only Phase 5 targeted `pytest` files inside swarm workers; defer full-suite runs to the coordinator.
- **Living Docs Only**: Keep `docs/working/` strictly as current architectural truth. Format/lint only modified files.

## Mandatory 6-Step Workflow

1. **Read Current Architecture**: Read `docs/working/overview.md` and `docs/working/phase5.md`. Check dependencies and read affected sibling `docs/working/phaseY.md` files (upstream: Phases 0, 2, 3, 4).
2. **Plan & Wait for Approval (Mandatory Planning Mode)**:
   - Do **not** edit project files or run modifying commands yet.
   - Output a structured **Implementation Plan** covering: scope, sibling `phaseY.md` files read (and why), exact files/CLI flags/HTTP routes/rendering contracts to change, verification commands, doc updates, and open decisions with **(Recommended)** options clearly marked.
   - Stop and wait for explicit approval before implementing (ask the user to reply in CLI/editor mode; pause for parent worker auto-approval inside `/swarm-brl`).
3. **Implement Approved Changes**: Apply only approved changes strictly within scope, obeying all invariants in `docs/working/overview.md` (12D canonical vs 18D `harsh` zero-perception-distortion scenarios, safe path validation for served files, lazy checkpoint imports from Phase 4).
4. **Verify**: Run the Phase 5 verification command(s) above (plus full suite if standalone and shared contracts changed).
5. **Update Living Docs**: Update `docs/working/phase5.md` (defer `overview.md` / `phase-overview.md` inside `/swarm-brl`). Update `overview.md` whenever cross-phase contracts, invariants, or dependencies change when standalone.
6. **Summarize**: Concise summary with clickable `file://` links, verification results, updated living docs, and any manual follow-ups.
