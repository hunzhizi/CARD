#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute latency percentiles (P50/P95/P99/max) from benchmark JSONL outputs."
    )
    parser.add_argument(
        "--exp-name",
        type=str,
        default="",
        help="Experiment name under exp/<exp_name> or benchmark/exp/<exp_name>.",
    )
    parser.add_argument(
        "--exp-dir",
        type=str,
        default="",
        help="Explicit experiment directory containing <mode>_*.jsonl files.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="two_model",
        choices=["two_model", "single_model"],
        help="Result filename prefix to load.",
    )
    parser.add_argument(
        "--mt-bench-unit",
        type=str,
        default="turn",
        choices=["turn", "question"],
        help="For mt_bench: percentile unit by turn or by full question(sum of turns).",
    )
    parser.add_argument(
        "--skip-first",
        type=int,
        default=3,
        help="Skip first N samples for each task before percentile calculation (warmup).",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="",
        help="Output CSV path. Default: <exp_dir>/<mode>_latency_percentiles.csv",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="",
        help="Output JSON path. Default: <exp_dir>/<mode>_latency_percentiles.json",
    )
    return parser.parse_args()


def resolve_exp_dir(args: argparse.Namespace) -> Path:
    if args.exp_dir:
        exp_dir = Path(args.exp_dir).expanduser().resolve()
        if not exp_dir.exists():
            raise FileNotFoundError(f"exp dir not found: {exp_dir}")
        return exp_dir

    if not args.exp_name:
        raise ValueError("You must provide either --exp-dir or --exp-name.")

    candidates = [
        (Path.cwd() / "exp" / args.exp_name).resolve(),
        (Path.cwd() / "benchmark" / "exp" / args.exp_name).resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Cannot find experiment directory. Tried:\n"
        + "\n".join(str(c) for c in candidates)
    )


def _safe_percentile(values_ms: np.ndarray, q: float) -> float:
    return float(np.percentile(values_ms, q))


def summarize(
    task: str,
    latencies_sec: List[float],
    tokens: List[float],
) -> Dict[str, object]:
    lat_ms = np.asarray(latencies_sec, dtype=np.float64) * 1000.0
    row: Dict[str, object] = {
        "task": task,
        "count": int(lat_ms.size),
        "mean_ms": float(np.mean(lat_ms)),
        "p50_ms": _safe_percentile(lat_ms, 50),
        "p95_ms": _safe_percentile(lat_ms, 95),
        "p99_ms": _safe_percentile(lat_ms, 99),
        "max_ms": float(np.max(lat_ms)),
    }

    ms_per_token = []
    for latency_sec, token_count in zip(latencies_sec, tokens):
        if token_count is None:
            continue
        if token_count <= 0:
            continue
        ms_per_token.append((latency_sec * 1000.0) / float(token_count))

    if ms_per_token:
        arr = np.asarray(ms_per_token, dtype=np.float64)
        row.update(
            {
                "count_ms_per_token": int(arr.size),
                "p50_ms_per_token": _safe_percentile(arr, 50),
                "p95_ms_per_token": _safe_percentile(arr, 95),
                "p99_ms_per_token": _safe_percentile(arr, 99),
                "max_ms_per_token": float(np.max(arr)),
            }
        )
    else:
        row.update(
            {
                "count_ms_per_token": 0,
                "p50_ms_per_token": None,
                "p95_ms_per_token": None,
                "p99_ms_per_token": None,
                "max_ms_per_token": None,
            }
        )
    return row


def load_regular_file(path: Path) -> Tuple[List[float], List[float]]:
    latencies: List[float] = []
    tokens: List[float] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            latency = obj.get("time")
            if latency is None:
                continue
            latencies.append(float(latency))
            token_count = obj.get("new_tokens", obj.get("num_new_tokens"))
            tokens.append(float(token_count) if token_count is not None else None)
    return latencies, tokens


def load_mt_bench_file(path: Path, unit: str) -> Tuple[List[float], List[float]]:
    latencies: List[float] = []
    tokens: List[float] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            choices = obj.get("choices", [])
            for choice in choices:
                wall_time = choice.get("wall_time", [])
                num_token = choice.get("num_token", [])
                if unit == "turn":
                    for idx, latency in enumerate(wall_time):
                        latencies.append(float(latency))
                        tok = num_token[idx] if idx < len(num_token) else None
                        tokens.append(float(tok) if tok is not None else None)
                else:
                    if not wall_time:
                        continue
                    latencies.append(float(sum(wall_time)))
                    if num_token:
                        tokens.append(float(sum(num_token)))
                    else:
                        tokens.append(None)
    return latencies, tokens


def apply_skip(
    latencies: List[float], tokens: List[float], skip_first: int
) -> Tuple[List[float], List[float]]:
    if skip_first <= 0:
        return latencies, tokens
    if skip_first >= len(latencies):
        return [], []
    return latencies[skip_first:], tokens[skip_first:]


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    fieldnames = [
        "task",
        "count",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "max_ms",
        "count_ms_per_token",
        "p50_ms_per_token",
        "p95_ms_per_token",
        "p99_ms_per_token",
        "max_ms_per_token",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def print_summary(rows: List[Dict[str, object]]) -> None:
    for row in rows:
        print(
            "[latency] "
            f"{row['task']}: "
            f"count={row['count']} | "
            f"p50={row['p50_ms']:.3f}ms | "
            f"p95={row['p95_ms']:.3f}ms | "
            f"p99={row['p99_ms']:.3f}ms | "
            f"max={row['max_ms']:.3f}ms"
        )


def main() -> None:
    args = parse_args()
    exp_dir = resolve_exp_dir(args)

    files = sorted(exp_dir.glob(f"{args.mode}_*.jsonl"))
    if not files:
        raise FileNotFoundError(
            f"No files matched {args.mode}_*.jsonl under {exp_dir}"
        )

    rows: List[Dict[str, object]] = []
    all_latencies: List[float] = []
    all_tokens: List[float] = []

    for path in files:
        stem = path.stem
        task = stem[len(args.mode) + 1 :] if stem.startswith(args.mode + "_") else stem
        if task == "mt_bench":
            latencies, tokens = load_mt_bench_file(path, args.mt_bench_unit)
            task_name = f"mt_bench_{args.mt_bench_unit}"
        else:
            latencies, tokens = load_regular_file(path)
            task_name = task

        latencies, tokens = apply_skip(latencies, tokens, args.skip_first)
        if not latencies:
            continue

        rows.append(summarize(task_name, latencies, tokens))
        all_latencies.extend(latencies)
        all_tokens.extend(tokens)

    if not rows:
        raise RuntimeError("No latency samples found after parsing and skip-first filtering.")

    rows.append(summarize("overall", all_latencies, all_tokens))

    output_csv = (
        Path(args.output_csv).expanduser().resolve()
        if args.output_csv
        else exp_dir / f"{args.mode}_latency_percentiles.csv"
    )
    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else exp_dir / f"{args.mode}_latency_percentiles.json"
    )

    write_csv(output_csv, rows)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print_summary(rows)
    print(f"[saved] csv: {output_csv}")
    print(f"[saved] json: {output_json}")


if __name__ == "__main__":
    main()
