"""Watch a live train_ant_brl run, stop it after all seeds finish target_episode, and restart with --resume."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _norm_path_token(p: str) -> str:
    s = p.replace("\\", "/").strip().lower()
    while s.startswith("./"):
        s = s[2:]
    s = re.sub(r"/+", "/", s).rstrip("/")
    return s


def _parse_expected_seeds(output_dir: Path, expected_seeds_arg: Optional[str]) -> List[str]:
    if expected_seeds_arg:
        seeds = []
        for tok in expected_seeds_arg.split(","):
            tok = tok.strip()
            if not tok:
                continue
            seeds.append(tok if tok.startswith("seed_") else f"seed_{tok}")
        return sorted(set(seeds))
    ckpt_root = output_dir / "checkpoints"
    if not ckpt_root.exists():
        return []
    return sorted(
        d.name
        for d in ckpt_root.iterdir()
        if d.is_dir() and re.fullmatch(r"seed_\d+", d.name)
    )


def _read_seed_status(
    seed_dir: Path,
    target_episode: int,
    require_best: bool = True,
) -> Tuple[bool, Optional[int], str]:
    """Returns (is_ready, completed_episodes, reason)."""
    prog_path = seed_dir / "progress.json"
    if not prog_path.exists():
        return False, None, "missing progress.json"
    try:
        data = json.loads(prog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, None, f"transient read error: {exc}"

    ep = int(data.get("completed_episodes", 0))
    if ep < target_episode:
        return False, ep, f"ep {ep}/{target_episode}"

    latest_pt = seed_dir / "latest_checkpoint.pt"
    if not latest_pt.exists() or latest_pt.stat().st_size <= 0:
        return False, ep, "latest_checkpoint.pt missing or empty"

    if require_best:
        best_pt = seed_dir / "best_model.pt"
        if not best_pt.exists() or best_pt.stat().st_size <= 0:
            return False, ep, "best_model.pt missing or empty"

    tmp_files = list(seed_dir.glob("*.tmp"))
    if tmp_files:
        names = ", ".join(p.name for p in tmp_files)
        return False, ep, f"leftover tmp file(s): {names}"

    return True, ep, "ready"


def _check_all_seeds(
    output_dir: Path,
    seeds: List[str],
    target_episode: int,
    require_best: bool = True,
) -> Tuple[bool, Dict[str, Optional[int]], Dict[str, str]]:
    if not seeds:
        return False, {}, {"_global": "no seed directories found"}
    ckpt_root = output_dir / "checkpoints"
    eps: Dict[str, Optional[int]] = {}
    reasons: Dict[str, str] = {}
    all_ready = True
    for s in seeds:
        ready, ep, reason = _read_seed_status(ckpt_root / s, target_episode, require_best=require_best)
        eps[s] = ep
        reasons[s] = reason
        if not ready:
            all_ready = False
    return all_ready, eps, reasons


def _list_python_processes() -> List[Dict[str, object]]:
    ps_cmd = (
        "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
        "Select-Object ProcessId, ParentProcessId, CommandLine | "
        "ConvertTo-Json -Compress"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    out = (res.stdout or "").strip()
    if not out:
        return []
    parsed = json.loads(out)
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list):
        return parsed
    return []


def _find_matching_pids(
    output_dir: Path,
    explicit_pids: Optional[List[int]] = None,
) -> Tuple[List[int], List[int], List[Dict[str, object]]]:
    """Returns (all_matching_pids, root_pids, process_records)."""
    procs = _list_python_processes()
    if explicit_pids:
        exp = set(explicit_pids)
        matched = [p for p in procs if int(p.get("ProcessId", -1)) in exp]
        matched_pids = {int(p["ProcessId"]) for p in matched}
        roots = [
            int(p["ProcessId"])
            for p in matched
            if int(p.get("ParentProcessId", -1)) not in matched_pids
        ]
        return sorted(matched_pids), sorted(roots), matched

    norm_out = _norm_path_token(str(output_dir))
    norm_out_rel = _norm_path_token(os.path.relpath(str(output_dir), os.getcwd()))
    norm_self = os.getpid()

    matched = []
    for p in procs:
        pid = int(p.get("ProcessId", -1))
        if pid <= 0 or pid == norm_self:
            continue
        cmd = str(p.get("CommandLine") or "")
        if not cmd:
            continue
        cmd_norm = _norm_path_token(cmd)
        if "spider_viewer" in cmd_norm or "watch_and_restart_after_ep" in cmd_norm:
            continue
        if "experiments.train_ant_brl" not in cmd_norm:
            continue
        if norm_out in cmd_norm or (norm_out_rel and norm_out_rel in cmd_norm):
            matched.append(p)

    matched_pids = {int(p["ProcessId"]) for p in matched}
    roots = [
        int(p["ProcessId"])
        for p in matched
        if int(p.get("ParentProcessId", -1)) not in matched_pids
    ]
    return sorted(matched_pids), sorted(roots), matched


def _kill_process_trees(root_pids: List[int], all_pids: List[int], timeout_sec: float = 20.0) -> None:
    for pid in root_pids:
        _log(f"Stopping process tree rooted at PID {pid}...")
        res = subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(pid)],
            capture_output=True,
            text=True,
            check=False,
        )
        msg = ((res.stdout or "") + " " + (res.stderr or "")).strip()
        if msg:
            _log(f"taskkill PID {pid} (rc={res.returncode}): {msg}")

    deadline = time.time() + timeout_sec
    target_set = set(all_pids)
    while time.time() < deadline:
        remaining = {
            int(p.get("ProcessId", -1))
            for p in _list_python_processes()
            if int(p.get("ProcessId", -1)) in target_set
        }
        if not remaining:
            _log("All targeted train_ant_brl processes have exited.")
            return
        time.sleep(0.5)

    # Best-effort fallback if any PID remained
    remaining = {
        int(p.get("ProcessId", -1))
        for p in _list_python_processes()
        if int(p.get("ProcessId", -1)) in target_set
    }
    if remaining:
        raise RuntimeError(f"Processes still alive after stop timeout: {sorted(remaining)}")


def _restart_training(
    repo_root: Path,
    config_path: str,
    output_dir_arg: str,
) -> int:
    python_exe = repo_root / ".venv" / "Scripts" / "python.exe"
    if not python_exe.exists():
        raise FileNotFoundError(f"Expected venv python not found: {python_exe}")

    cmd = [
        str(python_exe),
        "-m",
        "experiments.train_ant_brl",
        "--config",
        config_path,
        "--output-dir",
        output_dir_arg,
        "--resume",
    ]
    _log(f"Restarting training: {' '.join(cmd)}")

    creationflags = 0
    if sys.platform == "win32":
        creationflags = (
            getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )

    proc = subprocess.Popen(
        cmd,
        cwd=str(repo_root),
        close_fds=True,
        creationflags=creationflags,
    )
    time.sleep(4.0)
    rc = proc.poll()
    if rc is not None:
        raise RuntimeError(f"Restarted process PID {proc.pid} exited prematurely with code {rc}")
    _log(f"Restarted train_ant_brl is alive with PID {proc.pid}.")
    return proc.pid


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Watch train_ant_brl until all seeds finish target_episode, then stop & restart with --resume."
    )
    parser.add_argument("--output-dir", default=".\\outputs\\25_12_12\\", help="Run output directory.")
    parser.add_argument("--config", default=".\\config\\default_config.yaml", help="Config YAML path.")
    parser.add_argument("--target-episode", type=int, default=50, help="Wait until all seeds reach this episode.")
    parser.add_argument("--poll-seconds", type=float, default=5.0, help="Polling interval in seconds.")
    parser.add_argument("--settle-seconds", type=float, default=10.0, help="Wait after all checkpoints are ready.")
    parser.add_argument(
        "--expected-seeds",
        default=None,
        help="Optional comma-separated seed names/numbers (default: auto-discover checkpoints/seed_*).",
    )
    parser.add_argument(
        "--pids",
        default=None,
        help="Optional comma-separated PIDs to stop instead of auto-discovery.",
    )
    parser.add_argument(
        "--no-require-best",
        action="store_true",
        help="Only require latest_checkpoint.pt (do not require best_model.pt).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect seeds and matching PIDs without waiting, killing, or restarting.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path.cwd().resolve()
    output_dir = Path(args.output_dir).resolve()
    require_best = not args.no_require_best
    explicit_pids = (
        [int(tok.strip()) for tok in args.pids.split(",") if tok.strip()]
        if args.pids
        else None
    )

    seeds = _parse_expected_seeds(output_dir, args.expected_seeds)
    _log(
        f"Listener started | repo={repo_root} | output_dir={output_dir} | "
        f"config={args.config} | target_ep={args.target_episode} | "
        f"poll={args.poll_seconds}s | settle={args.settle_seconds}s | "
        f"require_best={require_best} | seeds={seeds}"
    )

    all_pids, root_pids, procs = _find_matching_pids(output_dir, explicit_pids=explicit_pids)
    _log(f"Matching train_ant_brl PIDs: all={all_pids}, roots={root_pids}")
    for p in procs:
        _log(f"  PID {p.get('ProcessId')} (parent {p.get('ParentProcessId')}): {p.get('CommandLine')}")

    if args.dry_run:
        ready, eps, reasons = _check_all_seeds(output_dir, seeds, args.target_episode, require_best=require_best)
        _log(f"[DRY-RUN] ready={ready} | eps={eps}")
        for s, r in reasons.items():
            _log(f"  {s}: {r}")
        _log("[DRY-RUN] Would wait for all seeds ready -> settle -> stop roots -> restart with --resume.")
        return 0

    last_eps: Optional[Dict[str, Optional[int]]] = None
    while True:
        if not args.expected_seeds:
            discovered = _parse_expected_seeds(output_dir, None)
            if discovered:
                seeds = discovered
        ready, eps, reasons = _check_all_seeds(output_dir, seeds, args.target_episode, require_best=require_best)
        if eps != last_eps:
            summary = ", ".join(f"{s}={eps.get(s)}" for s in seeds)
            not_ready = [f"{s}({r})" for s, r in reasons.items() if r != "ready"]
            extra = f" | waiting: {', '.join(not_ready)}" if not_ready else " | ALL READY"
            _log(f"Progress: {summary}{extra}")
            last_eps = dict(eps)

        if ready:
            _log(
                f"All {len(seeds)} seeds reached ep >= {args.target_episode} with checkpoints saved. "
                f"Settling for {args.settle_seconds:.1f}s..."
            )
            time.sleep(max(0.0, args.settle_seconds))
            ready2, eps2, reasons2 = _check_all_seeds(output_dir, seeds, args.target_episode, require_best=require_best)
            if ready2:
                _log(f"Re-verified after settle: {eps2}")
                break
            _log(f"Re-verify failed after settle, continuing watch: {reasons2}")

        time.sleep(max(0.5, args.poll_seconds))

    all_pids, root_pids, procs = _find_matching_pids(output_dir, explicit_pids=explicit_pids)
    if not all_pids:
        _log("No matching running train_ant_brl processes found to stop (may already have exited).")
    else:
        _log(f"Stopping matching train_ant_brl PIDs: all={all_pids}, roots={root_pids}")
        _kill_process_trees(root_pids, all_pids)

    time.sleep(1.0)
    new_pid = _restart_training(repo_root, args.config, args.output_dir)
    _log(f"Done. Restarted run PID={new_pid}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
