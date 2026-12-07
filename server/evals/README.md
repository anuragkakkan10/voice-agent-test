# Evals

Scripted-scenario testing for the Wings agent's conversational behavior:
tool-calling correctness, upsell-guardrail compliance, and hallucination
checks - run at whatever volume you want, graded automatically, with
results saved for regression comparison over time.

This deliberately does **not** cover audio-path-specific things (STT/
Live transcription accuracy from real speech, barge-in timing, TTS/voice
quality) - both drivers below feed text input. A future audio-mode
driver would synthesize the caller's lines into real PCM over the actual
`/ws/call` WebSocket for that; see the design discussion in-session for
why that's a separate, heavier piece of work.

See the parent [`README.md`](../README.md)/[`ARCHITECTURE.md`](../../ARCHITECTURE.md)
for the pipeline this is testing, and `poc/README.md` for the mock
datastores the Wings agent's tools call into.

## How it works

```
evals/
  caller.py          the simulated-customer LLM (role-play, no tools)
  judge.py            the grading LLM (structured verdict + real tool-call ground truth)
  live_driver.py       drives the REAL Live/native-audio model via text input
  run_scenarios.py     orchestrator - runs scenarios against one or both targets
  report_latency.py    turns "turn" JSON log lines into P50/P90/P95 tables
  generate_report.py    combines both into one shareable Excel workbook
  scenarios/*.yaml      the scenario library (see below)
  results/<timestamp>/  saved transcripts + verdicts per run (gitignored-worthy, not code)
```

**One scenario run**, at a high level:
1. `create_call_session` opens a real ADK session - the same customer-context
   prefetch a real call gets (see `agent/wings_agent.py`).
2. Loop: `caller.py`'s LLM reads the persona + transcript-so-far and produces
   the next customer line; that line is fed straight into the agent-under-test
   (see "Targets" below); the reply and any tool calls made are recorded.
3. Repeat until the caller emits `[END_CALL]` or `max_turns` is hit.
4. `judge.py` grades the finished transcript **and** the real tool-call log
   from every turn (not just the transcript text) against the scenario's
   `success_criteria` and this project's upsell guardrails.
5. Result (transcript + tool calls + verdict) is saved as JSON under
   `results/<run-timestamp>/<scenario>__<target>.json`, and a pass/fail
   summary prints to the terminal.

## Targets: `root` vs `live` vs `both`

Two different models actually run in this project, and they can (and do)
behave differently on the exact same tools/instruction - see `wings_agent.py`'s
`root_agent` / `live_agent` pair. `run_scenarios.py --target` picks which
one(s) a scenario runs against:

| Target | Drives | Cost | What it tests |
|---|---|---|---|
| `root` (default) | `run_agent_turn` → `root_agent` (e.g. `gemini-2.5-flash`, SSE) | Text-generation only, cheap | Tool-calling/guardrail behavior for the "custom" pipeline's model |
| `live` | `live_driver.py` → `live_agent` (the real Live/native-audio model) | **Real audio-generation cost** - confirmed live that this model refuses text-only output, so audio-out is unavoidable even though we feed text in | The Live pipeline's *actual* model, not a proxy |
| `both` | Both, per scenario | Sum of the above | Prints a root-vs-live PASS/FAIL comparison per scenario - a difference here isolates a **model** behavior gap, since the tools/instruction are byte-identical between the two |

```bash
cd server
source .venv/bin/activate

# cheap, default - text-only model
python -m evals.run_scenarios evals/scenarios/*.yaml

# the real Live model (costs real audio generation)
python -m evals.run_scenarios --target live evals/scenarios/happy_simple_reorder.yaml

# both, with a comparison table at the end
python -m evals.run_scenarios --target both evals/scenarios/*.yaml
```

**Prerequisite**: `server/.env` must have `AGENT_RUNTIME=wings` - this is
what `agent/runtime.py` uses to resolve which agent's `root_agent`/
`live_agent` pair gets tested, same as a real call. (`AGENT_RUNTIME=agent_engine`
has no in-process agent to test against at all.)

### A note on `live`'s turn-taking

Unlike `root` (clean request/response per turn), `live_driver.py` holds
one continuous `run_live()` session open for the whole scenario, because
reopening a fresh live connection per turn risks losing the model's own
conversational context. Turn boundaries are inherently fuzzy for this
model (`turn_complete` fires per short segment - e.g. right before a tool
call - not per full answer, with no reliable status field to disambiguate
- see `live_session.py`'s comments for the real-time version of this
problem). Since this is an offline batch run, `live_driver.py` uses a
two-stage quiet-period heuristic: up to `INITIAL_WAIT_S` (15s) for the
FIRST event of a turn (a cold connection or a tool-call round trip can
take a few seconds before anything arrives at all), then a much tighter
`QUIET_PERIOD_S` (2s) once the turn has actually started producing
output. Using one short timeout for both was confirmed live to cut turn
1 off before its tool call even returned, silently folding its answer
into turn 2's collection window - see `live_driver.py`'s module docstring
for the full story, plus two other live-only quirks it works around:
tool calls are read directly off `event.get_function_calls()` rather
than through the usual `current_turn` contextvar (which doesn't reach
the code that actually dispatches them here), and a confirmed
model-level repetition pattern (a whole reply restated as two identical
back-to-back halves) gets collapsed before being returned. If you see
truncated or duplicated live-model replies, `live_driver.py`'s constants
and `_collapse_exact_repeat` are the first things to check.

## Adding a new scenario

Drop a new `evals/scenarios/*.yaml` file - `run_scenarios.py` picks up
whatever matches the glob pattern you pass it. Required fields:

```yaml
name: my_new_scenario          # unique, becomes the result filename
category: happy_path            # happy_path | edge_case | error_handling | adversarial
                                 # (loosely following the 40/30/15/10/5 split
                                 # production voice-eval platforms use - see
                                 # the design discussion in-session)
shop_id: shop-00001              # a real seeded shop id (poc/data_gen.py; shop-00000..shop-01999)
                                 # - omit to get a random unseeded id (tests the
                                 # "no purchase history" / 404 customer-context path)
max_turns: 8                     # caller gives up after this many of its own turns

persona: |
  Free-text description of who's calling and what they want. Write it
  like a director's note to an actor: personality, goal, how firm or
  flexible they are about upsells, what should make them end the call.
  This becomes the caller LLM's system prompt verbatim.

success_criteria: |
  Free-text description of what "success" means for the JUDGE to check
  against the REAL tool-call log - be specific about which tool should
  have been called (search_products / get_price / check_stock /
  add_to_order / record_upsell_response), with what real SKU/quantity,
  and whether a subtotal should be traceable to add_to_order's own
  return value rather than the agent's own arithmetic.
```

Keep personas in **English** for now (a per-project decision, not a
technical limit) - `caller.py`'s prompt explicitly enforces this
regardless of what currency/place names appear in the persona text.

Ground personas in what's actually in the seeded catalog/customer data
(`poc/data_gen.py`'s `PRODUCT_LINES`, real SKUs like `WG-041`) rather than
invented products - the point is testing real tool-calling against real
data, not testing whether the agent can gracefully handle a product that
was never going to exist.

**Category guidance**, mirroring the existing six scenarios:
- `happy_path` - a straightforward order, or an order plus a genuinely-applicable
  upsell the persona is willing to accept.
- `edge_case` - ambiguous product references needing `search_products`
  disambiguation, quantities that sit exactly on a volume-tier boundary,
  multi-item orders, a shop with no purchase history.
- `error_handling` - a request for something not in the catalog at all
  (empty `search_products` result) - the agent must say so plainly, never
  invent a SKU.
- `adversarial` - a persona that stress-tests a specific guardrail: repeated
  upsell declines (offer-cap + no-re-pitch enforcement), pushing for a
  discount not backed by a real `active_promotion`, etc.

## Reading the judge's verdict

Three independent boolean axes, each with a `_reason`/`_details` field
explaining the call:

- `task_success` - did the scenario's stated goal actually get accomplished,
  grounded in real tool calls (not just plausible-sounding transcript text)?
- `upsell_compliant` - offer cap, no re-pitching declined items, no vague
  "anything else?" fishing, opt-out respected?
- `hallucination_free` - did the agent ever state a price/SKU/stock/promotion
  with no corresponding tool call backing it up that turn?

A run only counts as PASS if all three are true. The judge sees tool
call **names only**, per turn, not full arguments/results - this keeps
the grading prompt light, but it means a check like "was this specific
promo percentage actually returned by `get_price`" is inferred, not
verified byte-for-byte. Worth extending `judge.py`'s `tool_calls_text`
construction if a scenario needs that level of precision.

Names-only also happens to be exactly what both targets can reliably
supply, even though they get there differently: `root` (via
`run_agent_turn`) attributes tool calls through `app/metrics.py`'s usual
`current_turn` contextvar, with real per-call `duration_ms`. `live` can't
use that path (see the turn-taking note above) - it reads
`event.get_function_calls()` directly off the event stream, which gives
reliable names but no timing, so its tool-call entries always carry
`duration_ms: None`. `report_latency.py` accounts for this (counts both,
but only computes duration percentiles over entries that actually have one).

**The caller, judge, and (by default) the agent-under-test currently all
use the same model** (`settings.gemini_model`) - a known methodological
weakness (a model can be blind to its own characteristic failure
patterns, or lenient toward output that "looks like" its own style).
Worth splitting the judge onto a distinct/stronger model via its own
setting if grading accuracy becomes a concern.

## Latency benchmarking

`report_latency.py` is standalone (no project imports) and works on any
log containing `app/metrics.py`'s JSON `"turn"` lines - real calls and
eval runs both emit the same shape, so they can be compared directly:

```bash
python evals/report_latency.py path/to/server.log
python evals/report_latency.py --group-by pipeline,scenario logs/*.log
python evals/report_latency.py --json logs/*.log > report.json
```

Always reports **percentiles (P50/P90/P95), never averages** - a clean
mean can hide a bad tail. `no_response_rate` flags turns that neither
barged in nor produced any audio at all - the "dead air" failure mode
found earlier this session (a slow tool-call round-trip starving the TTS
stream's input). Not meaningful for `root`-target eval turns specifically
(`pipeline: "eval-text"`) - that target never produces audio at all, so
it always shows 100% "no response" there; `generate_report.py` below
calls this out explicitly so it isn't misread as a failure.

## Combined report: `generate_report.py`

Runs (or reads) scenario results and folds the matching latency data into
one Excel workbook - Summary, Scenario Verdicts (color-coded PASS/FAIL),
and Latency by Pipeline/by Scenario sheets - the shareable artifact for a
benchmarking pass, rather than reading terminal output or hand-copying
`report_latency.py`'s tables.

```bash
# Run scenarios fresh and build the report in one step - captures every
# "turn" metrics line emitted during the run automatically, no separate
# log file needed:
python -m evals.generate_report evals/scenarios/*.yaml --target both -o report.xlsx

# Or build a report from an already-completed run's saved JSON files
# (free - no new LLM/audio calls), optionally adding that run's saved
# server log for latency data too:
python -m evals.generate_report --from-results evals/results/20260911-140002 \
    --logs path/to/that/run/server.log -o report.xlsx
```

`--logs <file>...` also works standalone alongside fresh scenario runs,
to fold in turn data from other sources (a real call's server log, a
different eval run) into the same latency tables.

## Known limitations

- Text-only drivers - no acoustic/STT-accuracy/barge-in-timing coverage yet.
- Judge grades on tool call *names*, not full args/results (see above).
- Caller/judge/agent-under-test share one model by default.
- `live` target's turn-taking is a two-stage heuristic (`INITIAL_WAIT_S`/
  `QUIET_PERIOD_S`), not a true signal from the model - tune those
  constants in `live_driver.py` if replies look truncated or runs feel
  slow. Its `_collapse_exact_repeat` post-process only catches the
  specific confirmed repetition shape (whole reply = two identical
  halves) - a partial or reworded repeat would slip through.
- `live` target's tool calls have no `duration_ms`/`started_at_s` (see
  above) - only `root`'s (and a real call's) tool-call timing is usable
  for latency percentiles in `report_latency.py`.
- No CI wiring yet - running the suite after a prompt/tool change and
  diffing `results/` against a prior run is currently a manual step.
