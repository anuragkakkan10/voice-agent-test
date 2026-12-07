"""Scenario driver for the Wings agent's conversational behavior - tool-
calling correctness, upsell guardrails, task completion - against either
or both of the two models this project actually runs in production:

  --target root  drives agent/runtime.py's run_agent_turn (root_agent,
                 e.g. gemini-2.5-flash via the SSE path) - text in, text
                 out, no audio/TTS cost at all (see evals/caller.py).
  --target live  drives agent/runtime.py's live_runner (live_agent, the
                 REAL Live/native-audio model) via evals/live_driver.py -
                 text in, but audio out is unavoidable (confirmed live:
                 this model refuses text-only output), so this costs
                 real audio generation.
  --target both  runs every scenario against both and reports them
                 side by side - since both agents share the exact same
                 tools/instruction (see wings_agent.py), a difference in
                 outcome here isolates a MODEL behavior difference, not
                 a prompt/tool design gap.

What NEITHER target covers: anything audio-path-specific on the INPUT
side (STT/Live transcription accuracy from real speech, barge-in timing,
TTS/voice quality) - both feed text input. A future audio-mode driver
would synthesize the caller's lines into real PCM over the actual
WebSocket for that.

Set AGENT_RUNTIME=wings in server/.env before running - this determines
which agent's root_agent/live_agent pair gets tested, same as a real
call would use. (AGENT_RUNTIME=agent_engine has no in-process root_agent/
live_agent to test at all - see agent/runtime.py.)

Usage (from server/):
    python -m evals.run_scenarios evals/scenarios/*.yaml
    python -m evals.run_scenarios --target live evals/scenarios/happy_simple_reorder.yaml
    python -m evals.run_scenarios --target both evals/scenarios/*.yaml
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import time
import uuid
from pathlib import Path

import yaml

from app.agent.runtime import create_call_session, run_agent_turn
from app.metrics import TurnMetrics, current_turn, eval_tool_detail

from . import caller, judge
from .live_driver import LiveScenarioDriver

RESULTS_DIR = Path(__file__).parent / "results"


async def _run_root(scenario: dict, user_id: str, session_id: str) -> tuple[list[dict], list[list[dict]]]:
    transcript: list[dict] = []
    tool_calls_by_turn: list[list[dict]] = []

    for turn_index in range(scenario.get("max_turns", 8)):
        customer_line = await caller.next_customer_line(scenario["persona"], transcript)
        if not customer_line or customer_line.strip() == caller.END_CALL_TOKEN:
            break
        transcript.append({"role": "customer", "text": customer_line})

        turn = TurnMetrics(
            call_id=session_id,
            turn_index=turn_index + 1,
            stt_provider="eval-text",
            tts_provider="eval-text",
            finalized_by="eval_driver",
            user_text_len=len(customer_line),
            pipeline="eval-text",
            scenario=scenario["name"],
        )
        token = current_turn.set(turn)
        # Armed only here, in the eval driver - a real call never sets
        # this, so wings_tools.py's record_tool_call_detail is a no-op
        # there (see its docstring). Gives judge.py real args/results,
        # not just tool names, without touching the production metrics
        # path (turn.tool_calls) at all.
        detail_token = eval_tool_detail.set([])
        try:
            reply = ""
            async for delta in run_agent_turn(user_id, session_id, customer_line):
                reply += delta
            turn.reply_text_len = len(reply)
            tool_call_detail = eval_tool_detail.get()
        finally:
            turn.finish()
            current_turn.reset(token)
            eval_tool_detail.reset(detail_token)

        transcript.append({"role": "agent", "text": reply})
        tool_calls_by_turn.append(tool_call_detail or [])

    return transcript, tool_calls_by_turn


async def _run_live(scenario: dict, user_id: str, session_id: str) -> tuple[list[dict], list[list[dict]]]:
    transcript: list[dict] = []
    tool_calls_by_turn: list[list[dict]] = []
    driver = LiveScenarioDriver(user_id, session_id)

    try:
        for turn_index in range(scenario.get("max_turns", 8)):
            customer_line = await caller.next_customer_line(scenario["persona"], transcript)
            if not customer_line or customer_line.strip() == caller.END_CALL_TOKEN:
                break
            transcript.append({"role": "customer", "text": customer_line})

            turn = TurnMetrics(
                call_id=session_id,
                turn_index=turn_index + 1,
                stt_provider="eval-live",
                tts_provider="eval-live",
                finalized_by="eval_driver",
                user_text_len=len(customer_line),
                pipeline="eval-live",
                scenario=scenario["name"],
            )
            tool_call_detail: list[dict] = []
            reply = await driver.send_and_collect(customer_line, turn, tool_call_detail)
            turn.finish()

            transcript.append({"role": "agent", "text": reply})
            tool_calls_by_turn.append(tool_call_detail)
    finally:
        await driver.aclose()

    return transcript, tool_calls_by_turn


async def run_scenario(scenario: dict, target: str) -> dict:
    user_id = scenario.get("shop_id") or f"eval-{uuid.uuid4()}"
    session_id = f"eval-call-{uuid.uuid4()}"
    await create_call_session(user_id, session_id)

    if target == "root":
        transcript, tool_calls_by_turn = await _run_root(scenario, user_id, session_id)
    elif target == "live":
        transcript, tool_calls_by_turn = await _run_live(scenario, user_id, session_id)
    else:
        raise ValueError(f"Unknown target {target!r} - expected 'root' or 'live'")

    verdict = await judge.grade(
        success_criteria=scenario["success_criteria"],
        transcript=transcript,
        tool_calls_by_turn=tool_calls_by_turn,
    )
    return {
        "scenario": scenario["name"],
        "target": target,
        "category": scenario.get("category", "uncategorized"),
        "transcript": transcript,
        "tool_calls_by_turn": tool_calls_by_turn,
        "verdict": verdict,
    }


def _passed(verdict: dict) -> bool:
    return bool(verdict["task_success"] and verdict["upsell_compliant"] and verdict["hallucination_free"])


def load_scenarios(patterns: list[str]) -> list[dict]:
    paths: list[str] = []
    for pattern in patterns:
        paths.extend(sorted(glob.glob(pattern)))
    scenarios = []
    for path in paths:
        with open(path) as f:
            scenarios.append(yaml.safe_load(f))
    return scenarios


async def main_async(patterns: list[str], target: str) -> None:
    scenarios = load_scenarios(patterns)
    if not scenarios:
        print("No scenario files matched.")
        return

    targets = ["root", "live"] if target == "both" else [target]

    RESULTS_DIR.mkdir(exist_ok=True)
    run_dir = RESULTS_DIR / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir()

    results = []
    for scenario in scenarios:
        for t in targets:
            print(f"Running scenario: {scenario['name']} ({scenario.get('category', '?')}) [target={t}] ...")
            result = await run_scenario(scenario, t)
            results.append(result)
            (run_dir / f"{scenario['name']}__{t}.json").write_text(json.dumps(result, indent=2))
            v = result["verdict"]
            status = "PASS" if _passed(v) else "FAIL"
            print(
                f"  -> {status}  task={v['task_success']}  upsell={v['upsell_compliant']}  "
                f"halluc_free={v['hallucination_free']}"
            )
            if status == "FAIL":
                for key in ("task_success_reason", "upsell_compliant_reason", "hallucination_details"):
                    if v.get(key):
                        print(f"     {key}: {v[key]}")

    n_pass = sum(1 for r in results if _passed(r["verdict"]))
    print(f"\n{n_pass}/{len(results)} scenario runs passed. Full transcripts + verdicts in {run_dir}")

    if target == "both":
        print("\nroot vs live, per scenario:")
        by_scenario: dict[str, dict[str, dict]] = {}
        for r in results:
            by_scenario.setdefault(r["scenario"], {})[r["target"]] = r["verdict"]
        for name, verdicts in by_scenario.items():
            root_ok = "PASS" if "root" in verdicts and _passed(verdicts["root"]) else "FAIL"
            live_ok = "PASS" if "live" in verdicts and _passed(verdicts["live"]) else "FAIL"
            flag = "  <-- DIFFERS" if root_ok != live_ok else ""
            print(f"  {name:35s} root={root_ok:4s} live={live_ok:4s}{flag}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenarios", nargs="+", help="Glob pattern(s) for scenario YAML files")
    parser.add_argument(
        "--target", choices=["root", "live", "both"], default="root",
        help="Which agent/model to drive: root_agent (text-only, cheap), live_agent (real audio-out cost), or both",
    )
    args = parser.parse_args()
    asyncio.run(main_async(args.scenarios, args.target))


if __name__ == "__main__":
    main()
