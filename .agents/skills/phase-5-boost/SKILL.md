---
name: phase-5-boost
description: High-rigor deep analysis, planning, implementation, and independent review for Phase 5 (Visualization, Video Rendering & Live Web Viewers).
---

# `/phase-5-boost <task>` — High-Rigor Phase 5 Workflow

Same scope, parallel-safety guardrails, and approval gate as `/phase-5` (`experiments/video_recorder.py`, `experiments/render_*.py`, `experiments/plot_progress.py`, `serve_charts.py`, `spider_viewer.py`, `tests/test_video_rendering.py`, `tests/test_plot_progress.py`, `tests/test_spider_viewer.py`), plus deep multi-angle analysis and independent review.

- **Living Docs**: `docs/working/overview.md`, `docs/working/phase5.md`
- **Fast Verification (Windows PowerShell 5.1)**:
  ```powershell
  .\.venv\Scripts\pytest.exe tests/test_video_rendering.py tests/test_plot_progress.py tests/test_spider_viewer.py
  ```

## Parallel-Safety Guardrails
- Windows PowerShell 5.1 with `.venv\Scripts\python.exe` / `.venv\Scripts\pytest.exe` (no bash `&&`/`||`).
- **Single-Integrator Rule**: Inside `/swarm-brl`, update only `docs/working/phase5.md`; defer shared hotspots (`docs/working/overview.md`, `docs/working/phase-overview.md`, `pyproject.toml`, `requirements.txt`, `config/default_config.yaml`, `config/__init__.py`).
- Avoid concurrent full-suite `pytest` runs; format/lint only modified files; keep `docs/working/` strictly as current architectural truth.

## High-Rigor 5-Step Workflow

1. **Deep Multi-Angle Analysis** (before planning): Read `docs/working/overview.md`, `docs/working/phase5.md`, **all** upstream sibling docs (`phase0.md`, `phase2.md`, `phase3.md`, `phase4.md`), and full call paths/tests touching the target code. Explicitly inspect: 12D canonical vs 18D `harsh` zero-perception-distortion scenario contracts, lazy checkpoint loader compatibility across Ant/Dog/Humanoid, CLI default consistency (`--deterministic` vs `--stochastic`), HTTP path-traversal safety (`serve_charts.py` / `spider_viewer.py`), lock contention during subprocess plotting, Windows offscreen rendering / black-screen handling, backward compatibility, and performance.
2. **Plan & Wait for Approval**: Output the standard Implementation Plan **plus** an **Alternatives Considered & Risks** section, with **(Recommended)** options clearly marked. Do not edit files until explicitly approved (ask user in CLI/editor mode; pause for parent worker auto-approval inside `/swarm-brl`).
3. **Implement with Defensive Coverage**: Apply only approved changes and add focused unit/regression tests covering happy paths and discovered edge/failure cases.
4. **Independent Self-Review & Verification Pass**: Spawn a read-only `research` subagent via `invoke_subagent` (or critically review the full `git diff`) to check for missed edge cases, contract drift, scope creep, and broken invariants. Run Phase 5 verification commands (plus full `.venv\Scripts\pytest.exe` if standalone and shared contracts changed).
5. **Update Living Docs & Summarize**: Update `docs/working/phase5.md` (defer shared hotspots inside `/swarm-brl`), documenting verified edge cases and residual risks, with clickable `file://` links.
