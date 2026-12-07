"""Aggregates app/metrics.py's "turn" JSON log lines into latency
percentile tables, grouped by pipeline/provider/scenario - the
benchmarking step on top of what session.py/live_session.py (and
run_scenarios.py's eval turns) already log, no new instrumentation
needed. Standalone - no project imports, works on any log file
containing these JSON lines mixed in with other output.

Percentiles, not averages: a clean mean can hide a bad tail (see
ARCHITECTURE.md/the eval research this was built from) - P95/P99 catch
the calls that actually feel slow.

Usage:
    python evals/report_latency.py path/to/uvicorn.log
    python evals/report_latency.py --group-by pipeline,scenario logs/*.log
    python evals/report_latency.py --json logs/*.log > report.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

DEFAULT_GROUP_BY = ["pipeline"]


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * (p / 100)
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def parse_turn_lines(lines: Iterable[str]) -> list[dict]:
    """Filters raw log lines down to the "turn" JSON events app/metrics.py
    emits, skipping any non-JSON/unrelated log output mixed in alongside
    them."""
    turns = []
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if obj.get("event") == "turn":
            turns.append(obj)
    return turns


def load_turns(paths: list[str]) -> list[dict]:
    turns = []
    for pattern in paths:
        for path in sorted(Path().glob(pattern)) if any(c in pattern for c in "*?[") else [Path(pattern)]:
            with open(path) as f:
                turns.extend(parse_turn_lines(f))
    return turns


def group_key(turn: dict, group_by: list[str]) -> tuple:
    return tuple(turn.get(field, "?") for field in group_by)


def summarize(turns: list[dict], group_by: list[str]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for t in turns:
        groups[group_key(t, group_by)].append(t)

    rows = []
    for key, group_turns in sorted(groups.items(), key=lambda kv: [str(x) for x in kv[0]]):
        response_ttfa = [t["response_ttfa_s"] for t in group_turns if t.get("response_ttfa_s") is not None]
        llm_ttft = [t["llm_ttft_s"] for t in group_turns if t.get("llm_ttft_s") is not None]
        turn_total = [t["turn_total_s"] for t in group_turns if t.get("turn_total_s") is not None]
        all_tool_calls = [tc for t in group_turns for tc in t.get("tool_calls", [])]
        # evals/live_driver.py's target=live tool calls carry
        # duration_ms=None (no timing data available there - see its
        # docstring) - excluded here, not just skipped by percentile(),
        # since sorted() on a list mixing None with real floats raises
        # TypeError rather than quietly ignoring them.
        tool_durations = [tc["duration_ms"] for tc in all_tool_calls if tc.get("duration_ms") is not None]
        n = len(group_turns)
        barge_ins = sum(1 for t in group_turns if t.get("barged_in"))
        errors = sum(1 for t in group_turns if t.get("error"))
        # A turn that neither barged in nor produced any audio at all -
        # exactly the "dead air" failure mode found earlier this session.
        no_response = sum(
            1 for t in group_turns if t.get("response_ttfa_s") is None and not t.get("barged_in")
        )

        rows.append(
            {
                "group": dict(zip(group_by, key)),
                "n_turns": n,
                "response_ttfa_p50": percentile(response_ttfa, 50),
                "response_ttfa_p90": percentile(response_ttfa, 90),
                "response_ttfa_p95": percentile(response_ttfa, 95),
                "llm_ttft_p50": percentile(llm_ttft, 50),
                "turn_total_p50": percentile(turn_total, 50),
                "turn_total_p95": percentile(turn_total, 95),
                "tool_call_count": len(all_tool_calls),
                "tool_duration_ms_p50": percentile(tool_durations, 50),
                "tool_duration_ms_p95": percentile(tool_durations, 95),
                "barge_in_rate": round(barge_ins / n, 3) if n else None,
                "error_rate": round(errors / n, 3) if n else None,
                "no_response_rate": round(no_response / n, 3) if n else None,
            }
        )
    return rows


def print_table(rows: list[dict]) -> None:
    if not rows:
        print("No turn events found.")
        return
    group_fields = list(rows[0]["group"].keys())
    headers = group_fields + [
        "n", "ttfa_p50", "ttfa_p90", "ttfa_p95", "ttft_p50",
        "total_p50", "total_p95", "tool_n", "tool_p50ms", "tool_p95ms",
        "barge%", "err%", "noresp%",
    ]

    def fmt(v: object) -> str:
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v)

    widths = [max(len(h), 8) for h in headers]
    print(" | ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        values = [row["group"][f] for f in group_fields] + [
            row["n_turns"], row["response_ttfa_p50"], row["response_ttfa_p90"], row["response_ttfa_p95"],
            row["llm_ttft_p50"], row["turn_total_p50"], row["turn_total_p95"],
            row["tool_call_count"], row["tool_duration_ms_p50"], row["tool_duration_ms_p95"],
            row["barge_in_rate"], row["error_rate"], row["no_response_rate"],
        ]
        print(" | ".join(fmt(v).ljust(w) for v, w in zip(values, widths)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", help="Log file path(s) or glob pattern(s)")
    parser.add_argument(
        "--group-by",
        default=",".join(DEFAULT_GROUP_BY),
        help="Comma-separated turn fields to group by, e.g. pipeline,scenario,stt_provider",
    )
    parser.add_argument("--json", action="store_true", help="Print raw JSON instead of a table")
    args = parser.parse_args()

    group_by = [f.strip() for f in args.group_by.split(",") if f.strip()]
    turns = load_turns(args.logs)
    rows = summarize(turns, group_by)

    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print_table(rows)


if __name__ == "__main__":
    main()
