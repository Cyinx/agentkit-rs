# AgentKit

A deterministic, single-writer coding-agent runtime domain that models conversations, tool execution, human approvals, multi-agent collaboration, and crash recovery independently of network transport or concrete I/O.

## Language

### Core Entities

**Runtime**:
The deterministic, single-writer state machine that governs thread lifecycles, agent execution, and recovery without performing external I/O.
_Avoid_: Agent, Executor, Engine

**Host**:
The outer owner that drives a Runtime's step loop, commits each state transition before dispatching external work or releasing events, and delivers completion receipts.
_Avoid_: Runner, Supervisor, SessionDriver

**Session**:
The service-level ownership, authorization, and persistence boundary containing one root agent thread graph.
_Avoid_: Thread, Conversation

**Thread**:
One conversation lineage inside a Runtime—either a root thread or a spawned child—with its own transcript log and lifecycle status.
_Avoid_: Session, Agent, Sub-session

**Run**:
One logical execution lifecycle on a Thread from an admitted prompt to a terminal outcome, potentially spanning multiple model calls, tool batches, waits, or approval pauses.
_Avoid_: Turn, Task, Job

**ControlTarget**:
The specific Run, standalone Compaction, or standalone wait a user chose to control within a Session, Thread and RuntimeIncarnation.
_Avoid_: Current Thread, Latest Run

**Step**:
One model-and-tool cycle within a Run.
_Avoid_: Turn, Iteration

### Four-Way Data Flow

**RuntimeCommand**:
An external intent submitted to a Runtime to change state, resolve an approval, or steer execution.
_Avoid_: Action, Request

**Operation**:
A pure-data request emitted by a Runtime asking the Host to perform external work; it represents an intent to act, not proof that work occurred.
_Avoid_: Effect, Job, Task

**OperationResult**:
The authoritative completion receipt returned by the Host to the Runtime for a previously emitted Operation.
_Avoid_: Callback, EffectResult

**RuntimeEvent**:
An authoritative state fact confirmed and emitted by the Runtime during a step.
_Avoid_: Notification, StreamDelta

### Transcript Content

**Thinking**:
A model's reasoning, recorded in a transcript as a block of its own beside the text a person reads. The Runtime carries it and never reads it: it is not the text of a message, and whether a model is shown its earlier Thinking again is decided outside the Runtime.
_Avoid_: Reasoning (as the name of the block), ReasoningContent, ChainOfThought, HiddenText

### Mid-Run Control & Lifecycle

**WaitingApproval**:
The paused Thread status when a Run is blocked awaiting a human approval decision before a tool executes, with zero external side effects started for that tool.
_Avoid_: WaitingInput, Paused, Running

**WaitingInput**:
The Thread status after a Run settles with an input-required terminal outcome—triggered when a RunInterruptingTool completes cleanly—awaiting a new user Prompt.
_Avoid_: WaitingApproval, Idle

**RunInterruptingTool**:
A tool whose clean completion intentionally settles the active Run into WaitingInput rather than continuing to another model step; tool errors still return to the model.
_Avoid_: InterruptibleTool, BlockingTool

**Prompt**:
A user input that starts a new Run on an idle, errored, or input-waiting Thread, or queues behind an active Compaction.
_Avoid_: Steer, FollowUp, Turn

**ContinueRun**:
An explicit request to start a new Run immediately as the successor of the latest Run on the same Thread, without queuing a Prompt.
_Avoid_: Resume, Retry, Replay

**Steer**:
A mid-run user redirection that skips unstarted tools in the current batch and injects guidance before the next model step.
_Avoid_: FollowUp, Prompt, Interrupt

**FollowUp**:
A user input queued during an active Run that waits without interrupting in-flight work and continues the same Run once the model has no further tool calls.
_Avoid_: Steer, Prompt, NextRun

**ToolAuthorization**:
The pre-execution policy evaluation step for a tool call that decides allow, deny, or require approval and freezes canonical arguments before approval or execution.
_Avoid_: ToolGate, BeforeToolHook

**Compaction**:
A logical context barrier that summarizes prior conversation history while preserving pinned prompts and complete trailing assistant-tool groups.
_Avoid_: Truncation, Summarization

**Context Pressure Compaction**:
In-run Compaction with reason `Threshold` triggered at a `Step` dispatch boundary before `RunModel` when the estimated input of the next model call reaches `CompactionPolicy.pressure_trigger_tokens`, suspending the active Run and resuming it after the compaction barrier.
_Avoid_: Turn compaction, Truncation

**Fitted Output Limit**:
Provider-side per-request `max_tokens` cap applied before an HTTP model call when `compaction.pressure_compact` is enabled and the model's `context_window` is known, computed from `room = context_window - estimate_input_tokens(request)`: it only lowers `max_tokens` below the unfitted wire baseline (fitting Anthropic thinking `budget_tokens` down alongside it so `max_tokens >= budget_tokens + 1024` holds), and when `room` falls below the floor (`pressure_min_output_tokens` for business calls, `max(8_192, pressure_min_output_tokens)` for summary calls) it sends no HTTP request and returns a `ContextOverflow` model error for overflow recovery.
_Avoid_: Output budget pool, Token quota, Truncation

### Step Handoff & Recovery

**StepOutput**:
The complete delta of one Runtime step—command outcomes, new threads, new transcript entries, Operations, RuntimeEvents, the next wakeup, and whether durable state changed—returned to the Host as the unit it commits.
_Avoid_: StepResult, Diff, CommitBatch

**CommandOutcome**:
The Admitted or Rejected result a Runtime reports for exactly one RuntimeCommand evaluated in a step.
_Avoid_: Admission, Verdict

**ToolEvidence**:
Trusted pure-data side-effect metadata supplied by the Host adapter on a tool receipt: source, optional remote/background job identity, `remaining_effect`, and optional `uncertainty_reason`. It carries no verified object references or unknown-scope descriptions; hosts persist it as execution detail and aggregate it behind fixed safe buckets.
_Avoid_: ReviewProof, VerifiedChangeList, UnknownScope

**CallFact**:
The first-settled per-call record emitted in `StepOutput.call_facts`, carrying call and operation references, `CallDisposition`, source and background identifiers, `remaining_effect`, and `uncertainty_reason`. Hosts use it for authorization release, background job consumption, and execution detail records.
_Avoid_: CallFacts, ReviewDecision

**RunFacts**:
A bounded fixed-width summary of a Run's first-settled calls: `terminated`, `unknown`, `not_executed`, `overflowed`, and `coverage`. It carries no verified-change counter.
_Avoid_: RunReviewFacts, VerifiedSummary

**CoreCheckpoint**:
The O(1) serialized state of every durable Runtime field, carrying per-thread window bounds instead of transcript bodies, from which a Runtime is recovered together with the active transcript windows.
_Avoid_: Snapshot, CommitBatch, CommitFrame

**Recovery**:
The act of rebuilding a Runtime from a CoreCheckpoint and the active transcript windows without replaying external work.
_Avoid_: Restore, Replay, Resume

### Fencing

**RuntimeIncarnation**:
The monotonic logical generation incremented on every Runtime recovery to fence all in-flight operations from prior process lives.
_Avoid_: OwnerEpoch, OperationGeneration, RunGeneration

> Service-layer persistence terms (`SessionStore`, `CommitFrame`, `OwnerEpoch`) live outside this pure-loop crate in `daemon-coding-agent/GLOSSARY.md`.
