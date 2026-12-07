//! Minimal loop: attach a Thread, run one Prompt to completion, take a checkpoint.
//!
//! The "model" here is a stub that answers inline; a real caller dispatches
//! `Operation::RunModel` to an LLM SDK off-loop and feeds the receipt back.

use agentkit_runtime_core::{
    AttachThreadSpec, CanonicalMessage, CommandId, LogicalTime, MessageRole, ModelResponse,
    Operation, OperationResult, PromptCommand, Runtime, RuntimeCommand, RuntimeConfig, SessionId,
    ThreadId,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = RuntimeConfig::new(SessionId::new("demo-session"));
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0))?;

    // A Thread attached by the caller never shows up in `StepOutput::new_threads`:
    // the caller persists `spec.initial_entries` itself.
    let thread = ThreadId::new("main");
    rt.attach_thread(AttachThreadSpec::new(thread.clone()))?;

    // `ingest_*` only validates and buffers; `step` is the only per-tick
    // state-advancing call. (`attach_thread` above already mutated state: a
    // real caller persists the checkpoint and `spec.initial_entries`.)
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("cmd-1"),
        thread.clone(),
        "Say hello",
    )))?;

    let mut now = LogicalTime::from_millis(10);
    loop {
        // One step returns the whole delta of that tick. A durable caller commits it
        // (when `state_changed`) before dispatching `operations` or releasing `events`.
        let out = rt.step(now)?;
        for operation in &out.operations {
            match operation {
                Operation::RunModel(op) => {
                    rt.ingest_result(OperationResult::model_ok(
                        op.runtime_incarnation,
                        op.operation_id,
                        op.thread_id.clone(),
                        op.run_id,
                        op.step_id,
                        op.attempt,
                        false,
                        ModelResponse::from_message(CanonicalMessage::text(
                            MessageRole::Assistant,
                            "Hello from agentkit-runtime-core!",
                        )),
                    ))?;
                }
                other => return Err(format!("unexpected operation: {other:?}").into()),
            }
        }
        // Nothing in flight and no timer armed: the Run has settled.
        if out.operations.is_empty() && out.next_wakeup.is_none() {
            break;
        }
        now = now.saturating_add_millis(10);
    }

    let view = rt.inspect_thread(&thread).expect("thread is attached");
    println!("status: {:?}", view.status);
    println!("transcript entries: {}", view.transcript.len());
    println!(
        "checkpoint bytes: {}",
        serde_json::to_string(&rt.checkpoint())?.len()
    );
    Ok(())
}
