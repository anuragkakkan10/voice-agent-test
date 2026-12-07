"""Combines evals/run_scenarios.py's scenario verdicts and
evals/report_latency.py's latency percentiles into one Excel workbook -
the shareable "final report" artifact for a benchmarking pass.

Two ways to get scenario results in:
  - Pass scenario YAML glob(s) to run them fresh (same as run_scenarios.py)
    - this also captures every "turn" metrics line emitted during the run
    (via a temporary logging handler on app.metrics's "voice_metrics"
    logger), so the report's latency tables always match the exact
    scenarios that were actually run - no separate log file needed.
  - Pass --from-results <dir> to read an already-completed run's saved
    JSON files instead (free - no new LLM/audio calls). Pair with --logs
    if you saved that run's server log and want its latency data too.

Either way, --logs <file>... adds MORE turn data from other sources (a
real call's server log, a different eval run) into the same latency
tables - report_latency.py's loader is reused directly.

Usage (from server/):
    python -m evals.generate_report evals/scenarios/*.yaml --target both -o report.xlsx
    python -m evals.generate_report --from-results evals/results/20260911-140002 -o report.xlsx
    python -m evals.generate_report evals/scenarios/*.yaml --logs ../uvicorn.log -o report.xlsx
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from . import report_latency
from .run_scenarios import RESULTS_DIR, _passed, load_scenarios, run_scenario

HEADER_FILL = PatternFill(start_color="FF2F5496", end_color="FF2F5496", fill_type="solid")
HEADER_FONT = Font(color="FFFFFFFF", bold=True)
PASS_FILL = PatternFill(start_color="FFC6EFCE", end_color="FFC6EFCE", fill_type="solid")
FAIL_FILL = PatternFill(start_color="FFFFC7CE", end_color="FFFFC7CE", fill_type="solid")
TITLE_FONT = Font(bold=True, size=16)
SECTION_FONT = Font(bold=True)


class _CaptureMetricsHandler(logging.Handler):
    """Captures every raw JSON line app/metrics.py emits, for as long as
    this handler stays attached - lets a fresh eval run's latency data
    feed straight into the report without needing a separate log file."""

    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


async def _run_fresh(patterns: list[str], targets: list[str]) -> tuple[list[dict], list[dict]]:
    scenarios = load_scenarios(patterns)
    if not scenarios:
        raise SystemExit("No scenario files matched.")

    # Same results/<timestamp>/ layout as run_scenarios.py, so a failure
    # surfaced in the report can always be traced back to its full
    # transcript afterward - a fresh run here used to only ever produce
    # the xlsx, with no way to see what the caller actually said.
    run_dir = RESULTS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    handler = _CaptureMetricsHandler()
    metrics_logger = logging.getLogger("voice_metrics")
    metrics_logger.addHandler(handler)
    try:
        results = []
        for scenario in scenarios:
            for target in targets:
                print(f"Running {scenario['name']} [{target}] ...")
                result = await run_scenario(scenario, target)
                results.append(result)
                (run_dir / f"{scenario['name']}__{target}.json").write_text(json.dumps(result, indent=2))
                v = result["verdict"]
                print(f"  -> {'PASS' if _passed(v) else 'FAIL'}")
        print(f"Transcripts + verdicts saved to {run_dir}")
        return results, report_latency.parse_turn_lines(handler.lines)
    finally:
        metrics_logger.removeHandler(handler)


def _load_from_results_dir(results_dir: Path) -> list[dict]:
    results = [json.loads(path.read_text()) for path in sorted(results_dir.glob("*.json"))]
    if not results:
        raise SystemExit(f"No result JSON files found in {results_dir}")
    return results


def _write_header(ws: Worksheet, headers: list[str]) -> None:
    for col, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"


def _autosize(ws: Worksheet, headers: list[str], rows: list[list]) -> None:
    widths = [len(str(h)) for h in headers]
    for row in rows:
        for i, value in enumerate(row):
            widths[i] = min(60, max(widths[i], len(str(value)) if value is not None else 0))
    for i, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = width + 2


def _scenario_table(results: list[dict]) -> tuple[list[str], list[list]]:
    headers = [
        "Scenario", "Category", "Target", "Overall",
        "Task Success", "Upsell Compliant", "Hallucination Free",
        "Task Success Reason", "Upsell Compliant Reason", "Hallucination Details",
        "Turns",
    ]
    rows = []
    for r in results:
        v = r["verdict"]
        rows.append(
            [
                r["scenario"],
                r.get("category", ""),
                r.get("target", ""),
                "PASS" if _passed(v) else "FAIL",
                v["task_success"],
                v["upsell_compliant"],
                v["hallucination_free"],
                v.get("task_success_reason", ""),
                v.get("upsell_compliant_reason", ""),
                v.get("hallucination_details", ""),
                len(r.get("tool_calls_by_turn", [])),
            ]
        )
    return headers, rows


def _latency_table(turns: list[dict], group_by: list[str]) -> tuple[list[str], list[list]]:
    summary = report_latency.summarize(turns, group_by)
    headers = [f.replace("_", " ").title() for f in group_by] + [
        "Turns", "TTFA P50 (s)", "TTFA P90 (s)", "TTFA P95 (s)", "LLM TTFT P50 (s)",
        "Turn Total P50 (s)", "Turn Total P95 (s)", "Tool Calls",
        "Tool Dur P50 (ms)", "Tool Dur P95 (ms)", "Barge-in Rate", "Error Rate",
        "No-Response Rate",
    ]
    rows = [
        [row["group"].get(f, "-") for f in group_by]
        + [
            row["n_turns"], row["response_ttfa_p50"], row["response_ttfa_p90"],
            row["response_ttfa_p95"], row["llm_ttft_p50"], row["turn_total_p50"],
            row["turn_total_p95"], row["tool_call_count"], row["tool_duration_ms_p50"],
            row["tool_duration_ms_p95"], row["barge_in_rate"], row["error_rate"],
            row["no_response_rate"],
        ]
        for row in summary
    ]
    return headers, rows


def _write_table(wb: Workbook, sheet_name: str, headers: list[str], rows: list[list],
                  pass_fail_col: int | None = None) -> None:
    ws = wb.create_sheet(sheet_name)
    _write_header(ws, headers)
    for r, row in enumerate(rows, start=2):
        for c, value in enumerate(row, start=1):
            cell = ws.cell(row=r, column=c, value=value)
            if pass_fail_col is not None and c == pass_fail_col:
                cell.fill = PASS_FILL if value in ("PASS", True) else FAIL_FILL
    _autosize(ws, headers, rows)


def _write_summary(wb: Workbook, results: list[dict], turns: list[dict]) -> None:
    ws = wb.create_sheet("Summary", 0)
    ws.column_dimensions["A"].width = 32
    ws.column_dimensions["B"].width = 22

    def row(label: str, value: object = "", *, bold: bool = False) -> None:
        ws.append([label, value])
        if bold:
            ws.cell(row=ws.max_row, column=1).font = SECTION_FONT
            ws.cell(row=ws.max_row, column=2).font = SECTION_FONT

    ws.append(["Wings Agent Eval Report"])
    ws.cell(row=1, column=1).font = TITLE_FONT
    ws.append([f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"])
    ws.append([])

    total = len(results)
    passed = sum(1 for r in results if _passed(r["verdict"]))
    row("Total scenario runs", total, bold=True)
    row("Passed", passed, bold=True)
    row("Failed", total - passed, bold=True)
    row("Pass rate", f"{passed / total:.0%}" if total else "-", bold=True)
    ws.append([])

    row("By target", bold=True)
    for t in sorted({r.get("target", "?") for r in results}):
        subset = [r for r in results if r.get("target") == t]
        p = sum(1 for r in subset if _passed(r["verdict"]))
        row(f"  {t}", f"{p}/{len(subset)} passed")
    ws.append([])

    row("By category", bold=True)
    for c in sorted({r.get("category", "?") for r in results}):
        subset = [r for r in results if r.get("category") == c]
        p = sum(1 for r in subset if _passed(r["verdict"]))
        row(f"  {c}", f"{p}/{len(subset)} passed")

    if turns:
        ws.append([])
        row("Latency headline, by pipeline (Time-To-First-Audio, seconds)", bold=True)
        for r_ in report_latency.summarize(turns, ["pipeline"]):
            pipeline = r_["group"]["pipeline"]
            p50, p95 = r_["response_ttfa_p50"], r_["response_ttfa_p95"]
            value = f"P50={p50:.3f}  P95={p95:.3f}" if p50 is not None else "no data"
            row(f"  {pipeline}", value)
        if any(t.get("pipeline") == "eval-text" for t in turns):
            ws.append([])
            row(
                "Note",
                "eval-text (the text-only 'root' target) never produces audio, "
                "so its TTFA is always 'no data' and its No-Response Rate is "
                "always 100% on the Latency sheets - neither is a failure, "
                "just a metric that doesn't apply to that target.",
            )
    else:
        ws.append([])
        row("Latency", "no turn data available (pass scenario files to run fresh, or --logs)")


def build_report(
    *,
    results: list[dict],
    turns: list[dict],
    output_path: Path,
) -> None:
    wb = Workbook()
    wb.remove(wb.active)  # placeholder default sheet

    _write_summary(wb, results, turns)

    headers, rows = _scenario_table(results)
    _write_table(wb, "Scenario Verdicts", headers, rows, pass_fail_col=4)

    if turns:
        headers, rows = _latency_table(turns, ["pipeline"])
        _write_table(wb, "Latency by Pipeline", headers, rows)

        headers, rows = _latency_table(turns, ["scenario", "pipeline"])
        _write_table(wb, "Latency by Scenario", headers, rows)

    wb.save(output_path)
    print(f"\nReport written to {output_path}")


async def main_async(args: argparse.Namespace) -> None:
    extra_turns = report_latency.load_turns(args.logs) if args.logs else []

    if args.from_results:
        results = _load_from_results_dir(Path(args.from_results))
        turns = extra_turns
    else:
        if not args.scenarios:
            raise SystemExit("Pass scenario file(s)/glob(s), or --from-results <dir>.")
        targets = ["root", "live"] if args.target == "both" else [args.target]
        results, fresh_turns = await _run_fresh(args.scenarios, targets)
        turns = fresh_turns + extra_turns

    build_report(results=results, turns=turns, output_path=Path(args.output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenarios", nargs="*", help="Glob pattern(s) for scenario YAML files (omit if using --from-results)")
    parser.add_argument("--target", choices=["root", "live", "both"], default="root")
    parser.add_argument("--from-results", help="Read an existing evals/results/<timestamp> directory instead of running fresh")
    parser.add_argument("--logs", nargs="*", default=[], help="Extra log file(s)/glob(s) to fold into the latency tables")
    parser.add_argument("-o", "--output", default="eval_report.xlsx", help="Output .xlsx path")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
