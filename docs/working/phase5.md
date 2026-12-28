# Phase 5 — Visualization, Video Rendering & Live Viewers

## 1. Scope & Owned Files / Packages

| File | Role |
| :--- | :--- |
| [video_recorder.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/video_recorder.py) | Core offscreen MP4 rendering engine, canonical validation scenario definitions, checkpoint discovery, HUD overlay, and batch renderer (`run_batch_video_rendering`) |
| [render_ant_videos.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/render_ant_videos.py) | CLI wrapper for `env_type="ant"` (default `--output-dir outputs/validation`) |
| [render_dog_videos.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/render_dog_videos.py) | CLI wrapper for `env_type="dog"` (default `--output-dir outputs/dog_validation`) |
| [render_humanoid_videos.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/render_humanoid_videos.py) | CLI wrapper for `env_type="humanoid"` (default `--output-dir outputs/humanoid_validation`) |
| [render_validation_videos.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/render_validation_videos.py) | Unified CLI entrypoint supporting `--env {ant,humanoid,dog,unitree_go1}` (required `--output-dir`) |
| [plot_progress.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/experiments/plot_progress.py) | Non-interactive Matplotlib 9-panel dashboard generator and JSON stats exporter from `*progress.jsonl` and accompanying `.log` files |
| [serve_charts.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/serve_charts.py) | Threaded HTTP server (default `0.0.0.0:8080`) that periodically invokes `plot_progress.py` in a background thread and serves cached PNG dashboards |
| [spider_viewer.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/spider_viewer.py) | Multi-seed live checkpoint watcher and web video viewer HTTP server (default `0.0.0.0:8081`) with persistent versioned MP4 history and HTTP 206 byte-range streaming |
| [test_video_rendering.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/tests/test_video_rendering.py) | Unit and smoke tests for scenarios, checkpoint discovery, HUD overlay, offscreen rendering, camera tracking/orbit, and harsh scenario perception |
| [test_plot_progress.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/tests/test_plot_progress.py) | Unit tests for rolling mean, JSONL/log parsing, 9-panel PNG generation, and JSON stats export |
| [test_spider_viewer.py](file:///C:/source/repos/Balanced-Reinforcement-Learning-GMCTS/tests/test_spider_viewer.py) | Unit tests for multi-seed discovery, CLI parsing, `ViewerState` isolation/path traversal protection, watcher loop, and HTTP 200/206 endpoints |

> Note: `spider_viewer.py` is a **web-based live checkpoint watcher and HTML5 MP4 video dashboard**, not a native interactive GLFW/MuJoCo window.

---

## 2. Core Types, Interfaces & Contracts

### 2.1 `experiments/video_recorder.py`

- `get_validation_scenarios(env_type: str) -> Dict[str, Dict[str, Any]]`
  - Returns 5 canonical scenarios per creature (`ant`, `humanoid`, `dog`/`unitree_go1`/`go1`).
  - Each scenario dict contains `display_name: str`, `tweak: np.ndarray` of shape `(12,)` (`float32`), plus creature-specific keys (`num_legs: int` for `ant`; `disabled_leg: Optional[int]` for `dog`).
  - **Ant**: `standard_ant` (4 legs), `tripod_3leg` (3 legs, `w[3]=1000`), `spider_longleg` (4 legs, `w[0]=800, w[2]=300`), `heavy_ice` (4 legs, `w[4]=600, w[5]=700, w[9]=300`), `hexapod_6leg` (6 legs, `w[0]=300, w[11]=400`).
  - **Humanoid**: `standard_humanoid`, `weak_knee` (`w[4]=800, w[7]=600`), `heavy_torso` (`w[0]=800, w[6]=300`), `ice_floor` (`w[5]=800`), `windy_gale` (`w[9]=800`).
  - **Dog (Unitree Go1)**: `standard_dog`, `tripod_3leg` (`disabled_leg=0`), `heavy_payload` (`w[0]=800, w[6]=300`), `ice_surface` (`w[5]=800`), `windy_gale` (`w[8]=700, w[9]=600`).
- `build_harsh_scenario(env_type: str, rng: Optional[np.random.Generator] = None) -> Dict[str, Any]`
  - Returns a dict with an **18-dim** `tweak` (`float32`).
  - Samples 3–5 active physical dimensions from `[100.0, 250.0]` excluding `w[3]` (amputation) and sensor noise (`w[9]` for `ant`, `w[10]` for `humanoid`/`dog`).
  - Strictly zeroes perception distortion controls `tweak[12:18] = 0.0`.
  - For `ant`: samples `num_legs` uniformly from `[3, 4, 5, 6]`, partitions 360° into equal sectors with an 8% margin, samples one angle per sector, and permutes them into `leg_angles`.
  - For `dog`: sets `disabled_leg = None`.
- `filter_validation_scenarios(scenarios, scenario_query=None, env_type=None) -> Dict[str, Dict[str, Any]]`
  - Special keyword `harsh`, `harsh_random`, or `random_harsh` returns `{"harsh_random": build_harsh_scenario(inferred_env)}`.
  - Alias map: `ice`/`icy`→`ice`, `standard`, `tripod`, `spider`, `hexapod`, `payload`, `stiff`, `wind`, `ankles`, `mass`, `heavy`.
  - Matches exact key or substring against key/display name (case-insensitive). Raises `ValueError` if nothing matches.
- `create_rendering_env(env_type: str, cfg: SystemConfig) -> gym.Env`
  - Instantiates creature env with `render_mode="rgb_array"` wrapped in `MorphologicalAntBRLWrapper`, `MorphologicalHumanoidBRLWrapper`, or `MorphologicalDogBRLWrapper`.
- `discover_checkpoints(output_dir, seeds=None, ckpt_filter=None) -> List[Dict[str, Any]]`
  - Searches `output_dir/checkpoints/seed_*/*.pt` (falls back to `output_dir/seed_*/*.pt` if `checkpoints/` absent) and `output_dir/*.pt`, ignoring `*.tmp`.
  - Loads each checkpoint via `torch.load(cp, map_location="cpu", weights_only=False)` to extract `seed` (fallback regex `seed_?(\d+)` on path), `episode`, and `total_env_steps`.
  - Sorts deterministically by `(seed, total_env_steps, episode, stem)`.
- `add_hud_overlay(frame: np.ndarray, line1: str, line2: str) -> np.ndarray`
  - Draws a 42px dark banner `RGB(20, 24, 30)` at the top using `PIL.ImageDraw` default bitmap font: `line1` white at `(12, 4)`, `line2` light blue `(130, 210, 255)` at `(12, 22)`.
- `render_scenario_video(...) -> Dict[str, Any]`
  - Resets env with `options={"tweak_vector", "eval_mode": True, "seed", ...}` (+ `num_legs`/`leg_angles`/`disabled_leg` when present).
  - Calls `agent.set_episode_context(...)` with `TypeError` fallback omitting `joint_ranges_rad`.
  - Calls `agent.select_action(...)` with `TypeError` fallback omitting `limb_kinematics`.
  - Writes H.264 MP4 via `imageio.get_writer(..., codec="libx264", quality=8, macro_block_size=16, ffmpeg_params=["-movflags", "+faststart"])`.
  - Holds terminal frame for 15 frames (~0.5s at 30 fps) on `terminated` or `truncated`.
  - Returns `{video_path, scenario, display_name, steps, return, total_distance, x_velocity, wall_sec}`.
- `run_batch_video_rendering(...) -> Dict[str, Any]`
  - Loads first checkpoint to extract `cfg`, instantiates one `env` reused across all checkpoints/scenarios.
  - Skips existing files `> 1024` bytes unless `overwrite=True`.
  - Output filename: `{output_dir}/videos/seed_{seed:02d}_step_{steps:08d}_{stem}_{scen_key}.mp4`.
  - Writes `{output_dir}/videos/manifest.json`.

### 2.2 Video Rendering CLIs

| Flag | `render_ant/dog/humanoid_videos.py` | `render_validation_videos.py` |
| :--- | :--- | :--- |
| `--env` | Fixed by script | `ant` (default), `humanoid`, `dog`, `unitree_go1` |
| `--output-dir` | `outputs/{validation,dog_validation,humanoid_validation}` | Required |
| `--seeds` | `int nargs="+"`, default `None` | Same |
| `--checkpoints` | `str nargs="+"`, default `None` | Same |
| `--scenario`, `-s` | Optional substring/alias/`harsh` | Same |
| `--max-steps` | `500` | `500` |
| `--fps` | `30` | `30` |
| `--overwrite` | `False` | `False` |
| `--no-hud` | `False` | `False` |
| `--stochastic` / `--deterministic` | **Default stochastic** (`--stochastic` `default=True`; `--deterministic` overrides) | **Default deterministic** (`--stochastic` `default=False`; no `--deterministic` flag) |
| `--orbit-camera` | `False` (`+0.6°` azimuth/frame) | `False` |
| `--no-track-camera` | `False` (tracking enabled by default) | `False` |
| `--device` | `"cpu"` | `"cpu"` |

### 2.3 `experiments/plot_progress.py`

- CLI flags: `--input`/`-i` (single `*progress.jsonl`), `--dir`/`-d` (directory globbing `*progress.jsonl`), `--output`/`-o` (`.png` path), `--rolling`/`-r` (default `20`).
- `parse_progress_jsonl(jsonl_path) -> Dict[str, Any]`: extracts NumPy arrays for `episodes`, `total_env_steps`, `returns`, optional `agent_returns`, `steps`, `losses`, `win_rates`, `r_refs`, `budgets`, `durations`, `wins`, optional `distances`, optional `velocities`. Automatically locates sibling `seed_{seed}.log` or `{stem without _progress}.log`.
- `parse_accompanying_log(log_path) -> Dict[str, Any]`: parses scenario lines (`* <name> : Return = ... | Steps = X/Y | Dist = ...m | Vel = ... m/s`) buffered until the subsequent `Eval @ Ep <N> (<steps> steps)] Score: ...` header (with optional `Std-Ant:`, `OOD:`, and `NEW BEST` markers).
- `plot_single_progress(data, output_path, title_suffix="", rolling_window=20) -> Path`: 3×3 (9-panel) 20×14 in, 200 DPI PNG:
  1. Cumulative Episode Return (Raw vs Shaped + `R_ref`)
  2. Locomotion Distance (m, Train + Eval)
  3. Locomotion Velocity (`v_x`, m/s, Train + Eval)
  4. Survival (Steps per Episode, 1000-step cap line)
  5. Latent Model & Representation Loss (`L_total`)
  6. BRL Adversarial Triad Balance (EMA Win Rate % & Budget `B_e` twin axis)
  7. Validation & OOD Benchmark Returns (Per-Scenario)
  8. Aggregate Validation Score & Milestones (Composite, Std-Ant, OOD, ★ New Best)
  9. Compute Efficiency (Wall-Clock `EpTime` seconds)
- `plot_multi_seed_progress(datasets, output_path, rolling_window=20) -> Path`: 3×3 multi-seed comparison PNG (`multi_seed_overview.png`).
- `export_stats_json(data, output_path) -> Path`: writes companion `.json` summary alongside each single-seed PNG.

### 2.4 `serve_charts.py`

- CLI flags: `--port`/`-p` (`8080`), `--host` (`0.0.0.0`), `--dir`/`-d` (`outputs/fast_validation/logs`), `--interval`/`-i` (`300` seconds).
- Background daemon thread (`periodic_generator_worker`) runs `python experiments/plot_progress.py --dir <logs_dir>` via `subprocess.run` immediately on startup and every `--interval` seconds under `chart_lock`.
- HTTP routes (`DashboardRequestHandler` on `ThreadingHTTPServer`):
  - `GET /` (or `/?...`): responsive dark-mode HTML dashboard displaying `multi_seed_overview.png` first, followed by sorted `seed_*_progress_chart.png` cards with `localStorage`-persisted 30s auto-refresh checkbox.
  - `GET /image/<filename>`: serves PNG from `logs_dir` with `Cache-Control: no-cache, no-store, must-revalidate`. Returns `404` otherwise.

### 2.5 `spider_viewer.py`

- Core classes:
  - `SeedState`: per-seed checkpoint path, scenario registry, version counter, persisted MP4 history, and snapshot serializer.
  - `ViewerState`: thread-safe multi-seed container managing dynamic seed registration (`ensure_seed`), safe video path lookup (`get_video_path` with path-traversal guard), and JSON snapshot generation.
  - `SpiderViewerHandler`: HTTP request handler serving dashboard HTML, JSON status API, and Range-enabled MP4 stream.
- CLI flags:
  - `--input-dir`/`-d` (required), `--seed`/`-s` (optional; omitting enables all-seeds auto-discovery mode), `--checkpoint`/`-c` (`latest` | `best` | `final` | filename/stem; default `latest`).
  - `--scenarios` (default `["standard", "spider", "hexapod", "harsh"]`), `--scenario` (single-scenario override).
  - `--env-type` (`auto` | `ant` | `humanoid` | `dog`; default `auto`), `--videos-dir` (`./videos`).
  - `--host` (`0.0.0.0`), `--port`/`-p` (`8081`), `--poll-interval` (`5.0`s).
  - `--max-steps` (`1000`), `--fps` (`30`), `--device` (`cpu`).
  - `--stochastic` (`default=True`), `--deterministic`, `--no-hud`, `--orbit-camera`, `--no-track-camera`.
- HTTP routes:
  - `GET /` or `/index.html`: dark-mode HTML5 dashboard polling `/api/status` every 4s. No custom keyboard shortcuts; controls are clickable seed tabs, scenario tabs, saved-video history `<select>`, Play/Pause, Reload, Download MP4, auto-update toggle, and native `<video controls>`.
  - `GET /api/status`: JSON snapshot containing `run_name`, `status`, `active_rendering_seed`, `watch_all_seeds`, `seed_order`, `seeds`, and top-level fields mirroring the default seed for backwards compatibility.
  - `GET /video?seed=<>&scenario=<>&file=<>&download=1`: streams MP4 in 256 KB chunks supporting HTTP `206 Partial Content` (`Accept-Ranges: bytes`, suffix ranges `bytes=-N`, `416` on out-of-bounds), optional `Content-Disposition: attachment` when `download=1`.
  - `GET /favicon.ico`: `204 No Content`.
- Persisted output layout: `videos/<run_name>/<seed_name>/<ckpt_key>/<scenario_key>_ep_{episode:05d}_step_{total_env_steps:08d}_{YYYYMMDD_HHMMSS}[_N].mp4` with matching `.json` metadata.
- Atomic publish: checks no `.pt.tmp` exists, confirms `(st_mtime_ns, st_size)` stability over `0.5s`, renders to `.tmp.mp4`/`.tmp.json`, then replaces via `os.replace` with up to 10 retries (`0.25s` delay) for Windows sharing locks.

---

## 3. Current Architecture & Data Flow

```mermaid
flowchart LR
    CKPT["Training Outputs\n(checkpoints/seed_*/ *.pt,\nprogress.json)"]
    LOGS["Training Logs\n(*progress.jsonl, seed_*.log)"]
    VR["experiments/video_recorder.py\n(render_scenario_video /\nrun_batch_video_rendering)"]
    CLIS["render_{ant,dog,humanoid,\nvalidation}_videos.py"]
    SV["spider_viewer.py\n(Watcher Thread + HTTP 8081)"]
    PP["experiments/plot_progress.py\n(Agg Matplotlib + JSON)"]
    SC["serve_charts.py\n(Timer Thread + HTTP 8080)"]
    MP4["H.264 MP4 + manifest.json\nor versioned .json"]
    PNG["9-Panel PNG Charts\n+ Stats JSON"]

    CLIS --> VR
    SV --> VR
    CKPT --> VR
    CKPT --> SV
    VR --> MP4
    MP4 --> SV
    LOGS --> PP
    PP --> PNG
    SC -->|subprocess.run| PP
    PNG --> SC
```

---

## 4. Configuration & Asset Dependencies

- **Rendering backends**:
  - MuJoCo offscreen `rgb_array` viewer via `gymnasium` (`mujoco_renderer._get_viewer("rgb_array")`).
  - Video encoding via `imageio` + `imageio-ffmpeg` (`libx264`, `-movflags +faststart`).
  - HUD drawing via `PIL` (`Pillow`).
  - Plotting via `matplotlib` with non-interactive `Agg` backend (`matplotlib.use("Agg")`).
- **Config attributes read by `create_rendering_env()`** (via `getattr` with defaults):
  - `cfg.ant_morph`: `env_id` (`"Ant-v5"`), `use_contact_forces` (`False`), `healthy_z_range` (`(0.2, 1.0)`), `max_action_capacity` (`12`), `action_ema_alpha` (`0.8`), `action_smoothness_coef` (`0.04`), `action_smoothness_end_step` (`500000`), `torque_return_ref` (`1000.0`), `exploration_return_ref` (`3000.0`), `forward_reward_weight` (`4.0`), `pure_velocity_reward_mode` (`False`), `pure_raw_reward_mode` (`False`), `pure_vel_min_threshold` (`0.0`), `pure_vel_start_return_ref` (`1000.0`), `pure_vel_end_return_ref` (`3000.0`), `variable_leg_positions` (`False`), `leg_pos_max_shift_x_deg` (`2.0`), `leg_pos_max_shift_y_deg` (`2.0`).
  - `cfg.humanoid_morph`: `healthy_z_range` (`(1.0, 2.0)`), `max_action_capacity` (`17`).
  - `cfg.dog_morph`: `healthy_z_range` (`(0.18, 0.60)`).
- **Checkpoint payload keys expected**: `seed`, `episode`, `total_env_steps`, `config` (used by `infer_env_type` in `spider_viewer.py`), plus optional `composite_score`, `benchmark_metrics`, `win_evaluator`, `vel_curriculum`.
- **Optional sibling files**: `progress.json` beside checkpoints (read by `spider_viewer.py`); `seed_{seed}.log` or `{stem}.log` beside `*progress.jsonl` (read by `plot_progress.py`).

---

## 5. Cross-Phase Dependencies

### Upstream (Phase 5 depends on)
- **Phase 0 (`config/`)**: `SystemConfig` dataclass passed into `create_rendering_env()`.
- **Phase 2 (`la_mcts/`)**: Loaded agent interface (`cfg.max_action_dim`, `set_episode_context(...)`, `select_action(...)` with `TypeError` fallbacks for older checkpoints/agents).
- **Phase 3 (`ant_morph_env/`, `dog_morph_env/`, `humanoid_morph_env/`)**:
  - `MorphologicalAntBRLWrapper`
  - `MorphologicalHumanoidBRLWrapper`
  - `MorphologicalDogBRLWrapper`
- **Phase 4 (`experiments/train_*.py`)**: Lazy imports of `load_training_checkpoint(ckpt_path, device=device)` from `experiments.train_ant_brl`, `experiments.train_humanoid_brl`, and `experiments.train_dog_brl`. Also consumes Phase 4 output schemas (`*progress.jsonl`, `seed_*.log`, `progress.json`, `checkpoints/seed_*/*.pt`).

### Downstream
- None (Phase 5 is the terminal visualization/serving layer).

---

## 6. Invariants, Edge Cases & Gotchas

- **Duplicate test definition in `tests/test_video_rendering.py`**: `test_sequential_seed_rendering_no_black_screen` is defined twice; pytest silently shadows the first definition and runs only the second.
- **Flaky/stale assertion in `tests/test_video_rendering.py`**: `test_harsh_scenario_full_perception` asserts `spec["num_legs"] == 4` for `ant`, but `build_harsh_scenario("ant")` now randomly samples `num_legs` from `[3, 4, 5, 6]`.
- **Inconsistent `deterministic` CLI defaults**: `render_ant_videos.py`, `render_dog_videos.py`, `render_humanoid_videos.py`, and `spider_viewer.py` default to **stochastic** (`--stochastic` has `default=True` so it cannot toggle off without `--deterministic`). Conversely, `render_validation_videos.py` defaults to **deterministic** and uses `--stochastic` to opt in.
- **`serve_charts.py` path-traversal gap**: `/image/<name>` joins `self.logs_dir / img_name` without verifying `Path(img_name).name == img_name` (unlike `spider_viewer.py`, which strictly rejects path traversal).
- **`serve_charts.py` lock contention & hardcoded labels**: `run_chart_generation()` holds `chart_lock` for the entire `plot_progress.py` subprocess execution, blocking HTTP `/` and `/image/` reads during regeneration. The HTML pill and startup banner hardcode `"every 5m"` / `"(5 minutes)"` regardless of `--interval`.
- **`spider_viewer.py` default scenarios with `--env-type auto`**: Defaults `--scenarios` to `["standard", "spider", "hexapod", "harsh"]`. For Dog or Humanoid checkpoints under `auto`, `render_once` re-resolves those aliases against the inferred env, which raises `ValueError` for `spider`/`hexapod` unless overridden via `--scenarios`.
- **Single-env reuse & camera invalidation**: `run_batch_video_rendering()` reuses a single MuJoCo env across checkpoints and seeds; `render_scenario_video()` explicitly resets `v.cam.type`, `v.cam.trackbodyid`, and `v.cam.lookat` (checking `np.all(np.isfinite(...))`) every step to avoid stale/black-screen frames.
- **Scenario alias help-text mismatch**: `render_humanoid_videos.py` help text lists `'high_mass'` and `'ankles'`, neither of which matches the canonical humanoid scenario keys/display names (`standard_humanoid`, `weak_knee`, `heavy_torso`, `ice_floor`, `windy_gale`).
- **HUD banner comment mismatch**: `add_hud_overlay()` comment describes a "semi-translucent dark banner", but the implementation draws an opaque RGB `(20, 24, 30)` rectangle.
- **Ant-centric plotting defaults**: `plot_progress.py` hardcodes `SCENARIO_COLORS` for Ant scenarios, labels Panel 8 legend `Std-Ant`, and draws `1000`-step reference lines in Panels 4 and 9.
- **Windows atomic replace**: `spider_viewer.py` uses `replace_file_with_retry()` (10 attempts, 0.25s backoff) to handle transient `PermissionError` locks while browsers read MP4 files.
- **`torch.load(..., weights_only=False)`**: Used in both `video_recorder.py` and `spider_viewer.py` to read checkpoint payloads; only run against trusted local checkpoints.

---

## 7. Verification Commands

Run in **Windows PowerShell 5.1** (use `;` instead of bash `&&`/`||`):

```powershell
# All Phase 5 tests
.venv\Scripts\pytest.exe tests/test_video_rendering.py tests/test_plot_progress.py tests/test_spider_viewer.py

# Fast subsets
.venv\Scripts\pytest.exe tests/test_plot_progress.py
.venv\Scripts\pytest.exe tests/test_spider_viewer.py
.venv\Scripts\pytest.exe tests/test_video_rendering.py -k "not real_ant_checkpoint_render_smoke"
```

---

## 8. Current Limitations / Manual Steps

- **No automated tests for `serve_charts.py`**: Neither its HTTP routes nor background subprocess worker have unit tests.
- **Real-checkpoint smoke test is conditional**: `test_real_ant_checkpoint_render_smoke` skips automatically if `outputs/validation/checkpoints/seed_42/checkpoint_ep_0500.pt` is absent.
- **Manual launcher verification for viewers/servers**: Starting `serve_charts.py` (port 8080) or `spider_viewer.py` (port 8081) and checking live browser playback/firewall accessibility on LAN IP (`0.0.0.0`) is manual.
- **System dependency**: Offscreen MP4 encoding requires `ffmpeg` bundled via `imageio-ffmpeg` (and working OpenGL/EGL/OSMesa backend for MuJoCo offscreen rendering).
- **Optional `matplotlib`**: `tests/test_plot_progress.py` uses `pytest.importorskip("matplotlib")`.
