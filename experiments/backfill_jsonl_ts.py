"""Backfill `"ts"` timestamps into existing `*_progress.jsonl` files from accompanying `.log` files.

Usage:
    python experiments/backfill_jsonl_ts.py --input-dir outputs/06_12_16 --output-dir outputs/06_12_16_ts
    python experiments/backfill_jsonl_ts.py -i outputs/06_12_16/logs -o updated_logs
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import re
from typing import Deque, Dict, List, Optional, Tuple


# Matches episode log lines from standard, parallel, and arena training modes:
#   [2026-12-06 16:21:41] [Arena P1R1 | Seed 42 (1/6) [ACTOR->Disc 47] | Ep    1/10000 | ...]
#   [2026-12-06 16:21:41] [Seed 42 (1/6) | Ep    1/10000 | ...]
#   [2026-12-06 16:21:41] [Seed 1/6 | Ep   1/10000] Steps: ...
EPISODE_LOG_RE = re.compile(
    r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]\s+"
    r"\[(?:Arena\s+[^|]+\|\s*)?Seed\s+[^|]+\|\s*Ep\s+(\d+)/\d+"
)


def parse_episode_timestamps(log_path: Path) -> Tuple[Dict[int, Deque[str]], Dict[int, str]]:
    """Extracts episode -> timestamp mappings from a seed `.log` file.

    Returns:
        - queues: per-episode FIFO queue of timestamps (handles resumed/repeated episodes in order)
        - latest: per-episode latest timestamp (fallback if JSONL has more entries than log)
    """
    queues: Dict[int, Deque[str]] = defaultdict(deque)
    latest: Dict[int, str] = {}

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = EPISODE_LOG_RE.match(line)
            if m:
                ts_str = m.group(1)
                ep_num = int(m.group(2))
                queues[ep_num].append(ts_str)
                latest[ep_num] = ts_str

    return queues, latest


def find_accompanying_log(jsonl_path: Path) -> Optional[Path]:
    """Finds the matching `.log` file for a `*_progress.jsonl` file."""
    stem = jsonl_path.stem
    if stem.endswith("_progress"):
        cand = jsonl_path.with_name(stem[: -len("_progress")] + ".log")
        if cand.exists():
            return cand
    return None


def backfill_jsonl_file(
    jsonl_path: Path,
    log_path: Optional[Path],
    out_path: Path,
    overwrite_ts: bool = False,
) -> Tuple[int, int, int]:
    """Updates one JSONL file with `"ts"` from its log file and writes to `out_path`.

    Returns:
        (total_records, updated_records, missing_ts_records)
    """
    queues: Dict[int, Deque[str]] = {}
    latest: Dict[int, str] = {}
    if log_path is not None and log_path.exists():
        queues, latest = parse_episode_timestamps(log_path)

    raw_lines = jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
    out_lines: List[str] = []

    total = 0
    updated = 0
    missing = 0

    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        rec = json.loads(stripped)
        total += 1

        has_ts = isinstance(rec.get("ts"), str) and bool(rec["ts"])
        if has_ts and not overwrite_ts:
            out_lines.append(json.dumps(rec))
            continue

        ep = rec.get("episode")
        ts_val: Optional[str] = None
        if isinstance(ep, int):
            q = queues.get(ep)
            if q:
                ts_val = q.popleft()
            elif ep in latest:
                ts_val = latest[ep]

        if ts_val is not None:
            # Place "ts" first to match the training logger's JSONL schema
            new_rec = {"ts": ts_val}
            for k, v in rec.items():
                if k != "ts":
                    new_rec[k] = v
            out_lines.append(json.dumps(new_rec))
            updated += 1
        else:
            out_lines.append(json.dumps(rec))
            if not has_ts:
                missing += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(out_lines) + ("\n" if out_lines else "")
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        try:
            tmp_path.replace(out_path)
        except PermissionError:
            # On Windows, os.replace fails if another process holds a read handle;
            # fall back to writing directly into the existing file.
            out_path.write_text(payload, encoding="utf-8")
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return total, updated, missing


def resolve_logs_dir(input_dir: Path) -> Path:
    """Accepts either a run directory (containing `logs/`) or the `logs/` directory itself."""
    if list(input_dir.glob("*_progress.jsonl")):
        return input_dir
    logs_sub = input_dir / "logs"
    if logs_sub.is_dir() and list(logs_sub.glob("*_progress.jsonl")):
        return logs_sub
    return input_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Backfill `"ts"` timestamps into training `*_progress.jsonl` files from `.log` files.'
    )
    parser.add_argument(
        "--input-dir",
        "-i",
        type=str,
        required=True,
        help="Run directory or logs directory containing `*_progress.jsonl` and `.log` files.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        required=True,
        help="Output directory where updated `*_progress.jsonl` files will be written.",
    )
    parser.add_argument(
        "--overwrite-ts",
        action="store_true",
        help='Overwrite existing `"ts"` values if already present in a record.',
    )
    args = parser.parse_args()

    in_dir = resolve_logs_dir(Path(args.input_dir))
    out_dir = Path(args.output_dir)

    jsonl_files = sorted(in_dir.glob("*_progress.jsonl"))
    if not jsonl_files:
        raise SystemExit(f"No *_progress.jsonl files found in {in_dir}")

    print(f"Input directory : {in_dir}")
    print(f"Output directory: {out_dir}")
    print(f"Found {len(jsonl_files)} JSONL file(s).\n")

    for jp in jsonl_files:
        log_path = find_accompanying_log(jp)
        out_path = out_dir / jp.name
        total, updated, missing = backfill_jsonl_file(
            jsonl_path=jp,
            log_path=log_path,
            out_path=out_path,
            overwrite_ts=args.overwrite_ts,
        )
        log_label = log_path.name if log_path is not None else "NO MATCHING LOG"
        print(
            f"  {jp.name} ({log_label}) -> {out_path} | "
            f"total={total}, updated={updated}, missing_ts={missing}"
        )


if __name__ == "__main__":
    main()
