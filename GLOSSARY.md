# AgentKit

A deterministic, single-writer coding-agent runtime domain that models conversations, tool execution, human approvals, multi-agent collaboration, and crash recovery independently of network transport or concrete I/O.

## Language

### Core Entities

**Runtime**:
The deterministic, single-writer state machine that governs thread lifecycles, agent execution, and recovery without performing external I/O.
_Avoid_: Agent, Executor, Engine

**Host**:
The owner that drives a Runtime's step loop, executes external work off-loop, and delivers completion receipts and events.
_Avoid_: Runner, Supervisor

**Session**:
The service-level ownership, authorization, and persistence boundary containing one root agent thread graph.
_Avoid_: Thread, Conversation

**Thread**:
One conversation lineage inside a Runtime—either a root thread or a spawned child—with its own transcript log, persistence mode, and lifecycle status.
_Avoid_: Session, Agent, Sub-session

**Run**:
One logical execution lifecycle on a Thread from an admitted prompt to a terminal outcome, potentially spanning multiple model calls, tool batches, waits, or approval pauses.
_Avoid_: Turn, Task, Job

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
A user input that starts a new Run on an idle, errored, or input-waiting Thread, or queues behind a pending creation or Compaction.
_Avoid_: Steer, FollowUp, Turn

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

**OrphanCleanupPending**:
The closing state of a Durable child Thread whose parent closed while durable creation was in flight, retained until creation either fails or succeeds and triggers durable deletion.
_Avoid_: Closed, Canceling

### Persistence & Fencing

**DirtyCut**:
An immutable contiguous slice of unpersisted log entries for a Durable Thread, bounded by its persisted watermark and leaf pointer.
_Avoid_: Diff, FlushChunk, Patch

**CommitBatch**:
The atomic persistence unit committed to the Store, binding one or more DirtyCuts with Runtime checkpoint state in a single transaction.
_Avoid_: Flush, SaveSnapshot

**OwnerEpoch**:
The monotonic service-layer lease generation identifying the sole writer authorized to commit changes to a durable Session's Store.
_Avoid_: LogicalGeneration, RuntimeIncarnation, SessionGeneration

**RuntimeIncarnation**:
The monotonic logical generation incremented on every Runtime restore to fence all in-flight operations from prior process lives.
_Avoid_: OwnerEpoch, OperationGeneration, RunGeneration
