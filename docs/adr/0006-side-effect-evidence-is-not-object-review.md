---
status: accepted
---

# Side-Effect Evidence Carries Execution State, Not Object Review Proofs

The retired “unknown write” review workflow relied on the Runtime to classify object changes as verified (`ToolEvidence.verified_refs` / `CallFact.verified_refs` and the derived `RunFacts.verified` counter) and to carry a free-form `unknown_scope` string describing an uncovered write region. The daemon no longer opens review cases, stores review tables, or renders those proofs; keeping the fields would leave dead per-call and checkpoint metadata computed on every settlement. However, the same evidence struct still carries load-bearing background, approval, and statistics metadata that multiple hosts consume.

## Decision

- **Remove object-review-only fields.** `ToolEvidence` and `CallFact` drop `verified_refs` and `unknown_scope`; `ToolEvidence::verified` and `ToolEvidence::with_unknown_scope` are removed. `RunFacts` drops the `verified` counter, and `RunFacts::record_call_fact` derives only `terminated`, `unknown`, and `not_executed` from the first settled fact.
- **Keep the side-effect metadata carrier.** `ToolEvidence` retains `source`, `remote_id`, `consumed_background_job_id`, `remaining_effect`, and `uncertainty_reason`, with `unverified`, `unknown`, and the `with_*` builders. `CallFact` retains its call/operation references, `CallDisposition`, source, remote/background identifiers, `remaining_effect`, and `uncertainty_reason`. These drive background job bridge consumption, authorization release, `execution_details`, and the safe aggregate `execution.stats` buckets.
- **Keep `SideEffectStatus`.** It remains on `OperationError` as general tool error and recovery side-effect semantics.
- **Make `remaining_effect` explicit.** The implicit promotion from `None` to `Unknown` based on an `unknown_scope` string is gone; adapters that cannot prove settlement set `RemainingEffect::Unknown` directly.
- **Preserve checkpoint and event compatibility.** `CoreCheckpointV3` stays schema version 3. Removed JSON keys are unknown optional fields for the retained structs and decode as ignored; 0.8.0 checkpoints, events, and evidence fixtures are retained as compatibility tests.

## Considered Options

- **Keep `verified_refs`/`RunFacts.verified` as generic metadata (rejected)**: no product consumer remains after the review workflow removal, and it would require every adapter and checkpoint to keep synthesizing object proof strings for dead counters.
- **Remove `ToolEvidence`/`RunFacts` entirely (rejected)**: `CallFact` is load-bearing for authorization release, background job consumption, and execution detail persistence; `remaining_effect` and `uncertainty_reason` feed host statistics and recovery diagnostics.
- **Bump the checkpoint schema (rejected)**: removing optional fields is backward-compatible at the serde boundary and bumping the envelope would strand existing v3 stores for no safety gain.

## Consequences

- Wire golden fixtures and struct literals no longer mention `verified_refs`, `unknown_scope`, or `RunFacts.verified`.
- 0.8.0 persisted checkpoints and journaled `RunSettled` events continue to decode and recover; newly written JSON omits the removed keys.
- Hosts that need object-change verification or review decisions must model them outside the pure loop, not as Runtime evidence.
