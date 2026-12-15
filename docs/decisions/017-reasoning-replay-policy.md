# ADR-017: Reasoning replay is a bounded policy, default `none`

**Status:** accepted; Proxy response contract revised for 0.12.0

## Context

Reasoning-capable backends can return reasoning alongside tool calls. Before the replay policy, Forge captured that reasoning for observability and re-serialized it into backend-facing history on every later turn, with no way to turn it off.

Two problems motivated bounding this:

- **Convergence.** A proxy non-convergence investigation traced runaway context growth to captured reasoning being replayed back to the backend each turn. Frontier labs practice *scoped* reasoning retention, not replay-everything.
- **Cost.** Replayed reasoning grows the prompt every turn. On long multi-step workflows it competes with real history for the context budget and inflates per-turn token cost.

A serializer reality check sharpened the question: even the legacy behavior was not a faithful 1:1 re-send — `fold_and_serialize` collapses consecutive reasoning blocks (only the one preceding a tool call survives), so only ~29% of generated reasoning reached the wire on real transcripts. "Replay everything" was already an approximation, not a ground truth worth preserving by default.

## Decision

One knob, `reasoning_replay ∈ {"full", "keep-last", "none"}`, shared by `WorkflowRunner` and the proxy (`--reasoning-replay`), **default `"none"`**.

- **`none` (default)** — omit reasoning from backend history and Proxy replies.
- **`keep-last`** — replay every reasoning part in the last reasoning-bearing assistant message.
- **`full`** — replay all eligible reasoning in history.

The policy controls rendering, not capture: canonical history and Runner callbacks retain
`ReasoningPart` values. The Proxy can only replay history supplied by its caller
and the current request's internal attempts.

Under both enabled policies, expose current reasoning separately from visible text
for tool calls, plain chat and `respond()`, buffered or streamed. Chat Completions
callers receive readable reasoning in `reasoning_content`, without signatures.
Messages callers receive native `thinking` blocks in order with their original
fields and signatures, even when the text is empty. Omit OpenAI-origin reasoning
on Anthropic output rather than fabricate thinking blocks. The exhausted-retry
text fallback is unchanged.

## Evidence

The default was chosen from a dedicated re-sweep (the v0.7.5 grid): 14 models × {none, keep-last, full} × {bare, reforged} × {native, prompt}, 50 runs × 26 scenarios per cell, 170k runs total. Scoring treats the **scenario** as the sampling unit (runs cluster hard within scenarios), paired against the v0.7.0 legacy/`full` baseline.

- **`full` reproduces the pre-knob baseline** on all reasoning models (n.s. everywhere) — the knob is a clean superset of legacy behavior; the message-processing refactor did not regress the legacy path.
- **`none` is statistically indistinguishable from legacy overall** (+0.49pp, p=0.17), and in the reforged-only read (−0.35pp, p=0.45). Bounding replay is a free token saving on this suite.
- **`none` edges out `keep-last` overall** (+0.86pp, p=0.007); the two are indistinguishable reforged-only.
- **No robust per-config downside survives multiple-comparison correction.** The closest is the Ministral-14B-Reasoning-Q4 family (reforged-only raw drop ~1.5pp, p≈0.04–0.06, with `none` ≈ `keep-last`) — a family/quantization caveat, not a blocker.
- **Wire-level validation:** `none` → exactly 0 reasoning on the wire across every row; `keep-last` ∈ {0, 1}; per-transcript ordering full ≥ keep-last ≥ none holds by construction.

Full per-config tables: [results/raw/reasoning-replay.md](../results/raw/reasoning-replay.md).

## Consequences

- **Breaking Proxy response change.** Previously `full` folded reasoning into visible text. A caller replaying that text could no longer distinguish it from the answer or remove it independently. The new shape retains that distinction. No mode restores the folded format.
- **Token savings by default.** Backend-facing history stops accumulating reasoning; `full` remains the cost wildcard (context grows with run length).
- **Eval surface.** `reasoning_replay` is part of the eval resume key and a first-class report/dashboard dimension; rows predating the knob count as `full` (that is what they ran).
- **Protocol limitations.** `redacted_thinking` remains unsupported. A backend may reject a signed block if the caller cannot reproduce its preceding history (for example after an internal retry). Surface the error; do not silently change the replay policy.

## Alternatives considered

- **Default `keep-last`** (the knob's initial default while evidence was pending). A reasonable middle ground — but it measured slightly *below* `none` overall, still pays a replay cost, and busts rolling prompt-cache prefixes (earlier messages re-serialize differently each turn). Rejected once the grid showed `none` is quality-free.
- **Default `full` (legacy).** Preserves bug-for-bug continuity, but it is the most expensive policy, delivers no measured score benefit, and is the very accumulation pathology that motivated the knob.
- **Drop replay entirely (no knob).** Simplest, but unfalsifiable — `full`/`keep-last` exist precisely so the policy stays a measured variable and per-model exceptions (e.g. the Ministral-Q4 caveat) remain one flag away.
