use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::CoreError;
use crate::hash::jcs_sha256_hex;
use crate::ids::{EntryId, ToolCallId};
use crate::protocol::RunModelOperation;
use crate::types::{
    CanonicalMessage, ContentBlock, MessageRole, SystemPrompt, TokenUsage, ToolSpec,
    TranscriptEntry, TranscriptEntryKind,
};

pub const DEFAULT_COMPACTION_KEEP_RECENT_MESSAGES: usize = 2;

/// Fixed per-image placeholder for a `ContentBlock::BlobRef` during input estimation: the
/// loop never loads blob bytes (ADR-0004) and exact image tiling is provider-defined, so
/// pixel/base64 size is intentionally never serialized into the estimate.
pub const BLOB_REF_ESTIMATED_TOKENS: u64 = 1_024;

const MESSAGE_OVERHEAD_TOKENS: u64 = 8;
const TOOL_CALL_BLOCK_OVERHEAD_TOKENS: u64 = 8;
const TOOL_RESULT_BLOCK_OVERHEAD_TOKENS: u64 = 8;
const TOOL_SPEC_OVERHEAD_TOKENS: u64 = 16;

const fn default_keep_recent_messages() -> usize {
    DEFAULT_COMPACTION_KEEP_RECENT_MESSAGES
}

/// Cause that initiated a single-path `Operation::CompactContext`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CompactionReason {
    Manual,
    Threshold,
    Overflow,
}

/// Pure-data compaction policy configured on `RuntimeConfig` (zero callbacks per ADR-0002).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub struct CompactionPolicy {
    /// When `true`, `ModelFailureKind::ContextOverflow` (with `emitted_partial_output == false`)
    /// automatically suspends the active `Run` into `ThreadStatus::Compacting` (at most once per
    /// run to prevent infinite overflow loops).
    #[serde(default)]
    pub auto_compact_on_overflow: bool,
    /// Optional token usage threshold (`input_tokens + output_tokens`) that triggers
    /// `CompactionReason::Threshold` automatically after a `Run` settles cleanly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_compact_threshold_tokens: Option<u64>,
    /// Optional estimated input-token threshold that triggers Context Pressure Compaction
    /// (`CompactionReason::Threshold`) *inside* an active `Run` at a `Step` dispatch boundary,
    /// suspending the Run before the next `RunModel` is issued and resuming it afterwards.
    /// `None` (default) disables in-run pressure compaction; orthogonal to
    /// `auto_compact_on_overflow` and `auto_compact_threshold_tokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure_trigger_tokens: Option<u64>,
    /// Minimum trailing conversation messages to preserve intact after the compaction barrier,
    /// rounded up to the start of any enclosing atomic assistant-tool group so tool calls are
    /// never split from their paired tool results.
    #[serde(default = "default_keep_recent_messages")]
    pub keep_recent_messages: usize,
    /// Optional wall-clock logical deadline for an in-flight `Operation::CompactContext`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction_timeout_ms: Option<u64>,
}

impl Default for CompactionPolicy {
    fn default() -> Self {
        Self {
            auto_compact_on_overflow: false,
            auto_compact_threshold_tokens: None,
            pressure_trigger_tokens: None,
            keep_recent_messages: DEFAULT_COMPACTION_KEEP_RECENT_MESSAGES,
            compaction_timeout_ms: None,
        }
    }
}

impl CompactionPolicy {
    pub fn with_auto_compact_on_overflow(mut self, enabled: bool) -> Self {
        self.auto_compact_on_overflow = enabled;
        self
    }

    pub fn with_auto_compact_threshold_tokens(mut self, threshold_tokens: u64) -> Self {
        self.auto_compact_threshold_tokens = Some(threshold_tokens);
        self
    }

    pub fn with_pressure_trigger_tokens(mut self, trigger_tokens: u64) -> Self {
        self.pressure_trigger_tokens = Some(trigger_tokens);
        self
    }

    pub fn with_keep_recent_messages(mut self, keep_recent_messages: usize) -> Self {
        self.keep_recent_messages = keep_recent_messages;
        self
    }

    pub fn with_compaction_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.compaction_timeout_ms = Some(timeout_ms);
        self
    }
}

/// Canonical summary payload returned by a `Compactor` (either standard model-backed
/// summarization or a dedicated remote compaction endpoint such as `/responses/compact`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CompactionSummary {
    pub summary_messages: Vec<CanonicalMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider_metadata: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, Value>,
}

impl CompactionSummary {
    /// Builds a single-message text summary suitable for standard model-backed summarization.
    pub fn from_text(text: impl Into<String>) -> Self {
        let mut extra = BTreeMap::new();
        extra.insert("compaction_summary".to_string(), json!(true));
        Self {
            summary_messages: vec![CanonicalMessage {
                role: MessageRole::User,
                content: vec![ContentBlock::text(text)],
                provider_metadata: BTreeMap::new(),
                extra,
            }],
            usage: None,
            provider_metadata: BTreeMap::new(),
            extra: BTreeMap::new(),
        }
    }

    /// Builds a summary from one or more canonical messages (e.g., opaque provider compaction
    /// items returned by `/responses/compact` via `ContentBlock::Unknown`).
    pub fn from_messages(summary_messages: Vec<CanonicalMessage>) -> Self {
        Self {
            summary_messages,
            usage: None,
            provider_metadata: BTreeMap::new(),
            extra: BTreeMap::new(),
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
struct ContextHashInput<'a> {
    source_leaf_id: EntryId,
    #[serde(skip_serializing_if = "Option::is_none")]
    first_kept_entry_id: Option<EntryId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_prompt: Option<&'a SystemPrompt>,
    messages: &'a [CanonicalMessage],
}

/// Computes the deterministic RFC 8785 (JCS) SHA-256 `context_hash` fencing a
/// `CompactContextOperation` and its `OperationResult::Compaction` receipt.
pub fn compute_compaction_context_hash(
    source_leaf_id: EntryId,
    first_kept_entry_id: Option<EntryId>,
    system_prompt: Option<&SystemPrompt>,
    messages: &[CanonicalMessage],
) -> Result<String, CoreError> {
    let input = ContextHashInput {
        source_leaf_id,
        first_kept_entry_id,
        system_prompt,
        messages,
    };
    jcs_sha256_hex(&input)
}

#[derive(Debug, Clone)]
pub(crate) struct CompactionPlan {
    pub(crate) source_leaf_id: EntryId,
    pub(crate) first_kept_entry_id: Option<EntryId>,
    pub(crate) pinned_system_prompt: Option<SystemPrompt>,
    pub(crate) messages: Vec<CanonicalMessage>,
    pub(crate) context_hash: String,
}

/// Pure, deterministic estimate of the input tokens carried by the given `RunModelOperation`
/// (`system_prompt`, `messages`, `tools`; IDs and deadlines are ignored).
///
/// Shared verbatim by the runtime's in-run pressure compaction check and host-side providers
/// so both layers compute the same `I_est` for the same request without a tokenizer, clock,
/// randomness or I/O. ASCII text is estimated at `ceil(bytes / 4)` tokens and non-ASCII
/// characters conservatively at 1 token each (CJK-friendly, never undercounting Chinese).
pub fn estimate_input_tokens(operation: &RunModelOperation) -> u64 {
    estimate_input_parts_tokens(
        operation.system_prompt.as_ref(),
        &operation.messages,
        &operation.tools,
    )
}

/// Shared pure estimator for the request parts used by [`estimate_input_tokens`] and the
/// runtime's read-only context estimate. Keeping one implementation here guarantees that
/// pressure checks, provider fitting, read-only queries and UI projections use the same
/// deterministic token rule.
pub(crate) fn estimate_input_parts_tokens(
    system_prompt: Option<&SystemPrompt>,
    messages: &[CanonicalMessage],
    tools: &[ToolSpec],
) -> u64 {
    let mut total = 0u64;
    if let Some(sp) = system_prompt {
        total = total.saturating_add(
            estimate_text_tokens(&sp.content).saturating_add(MESSAGE_OVERHEAD_TOKENS),
        );
    }
    for (idx, message) in messages.iter().enumerate() {
        if idx == 0
            && let Some(sp) = system_prompt
            && is_duplicate_leading_system_message(sp, message)
        {
            continue;
        }
        total = total.saturating_add(MESSAGE_OVERHEAD_TOKENS);
        for block in &message.content {
            total = total.saturating_add(estimate_block_tokens(block));
        }
    }
    for tool in tools {
        let serialized = serde_json::to_string(tool).unwrap_or_default();
        total = total.saturating_add(
            estimate_text_tokens(&serialized).saturating_add(TOOL_SPEC_OVERHEAD_TOKENS),
        );
    }
    total
}

fn estimate_text_tokens(text: &str) -> u64 {
    let ascii_bytes = text.bytes().filter(|b| b.is_ascii()).count() as u64;
    let non_ascii_chars = text.chars().filter(|c| !c.is_ascii()).count() as u64;
    ascii_bytes.div_ceil(4).saturating_add(non_ascii_chars)
}

fn estimate_block_tokens(block: &ContentBlock) -> u64 {
    match block {
        ContentBlock::Text { text, .. } => estimate_text_tokens(text),
        ContentBlock::Thinking { thinking, .. } => estimate_text_tokens(thinking),
        ContentBlock::ToolUse {
            call_id,
            name,
            arguments,
            ..
        } => estimate_text_tokens(name)
            .saturating_add(estimate_text_tokens(&arguments.to_string()))
            .saturating_add(estimate_text_tokens(call_id.as_str()))
            .saturating_add(TOOL_CALL_BLOCK_OVERHEAD_TOKENS),
        ContentBlock::ToolResult { content, .. } => estimate_text_tokens(&content.to_string())
            .saturating_add(TOOL_RESULT_BLOCK_OVERHEAD_TOKENS),
        ContentBlock::BlobRef { .. } => BLOB_REF_ESTIMATED_TOKENS,
        ContentBlock::Unknown { raw } => estimate_text_tokens(&raw.to_string()),
    }
}

/// Mirrors host providers' leading-system deduplication for the standard single-text-block
/// system message produced by `project_model_messages` (conservatively keeps multi-part or
/// non-text-leading system messages counted rather than risking an underestimate).
fn is_duplicate_leading_system_message(sp: &SystemPrompt, message: &CanonicalMessage) -> bool {
    if message.role != MessageRole::System {
        return false;
    }
    let mut non_empty_texts = message.content.iter().filter_map(|block| match block {
        ContentBlock::Text { text, .. } if !text.is_empty() => Some(text.as_str()),
        _ => None,
    });
    let first = non_empty_texts.next();
    let second = non_empty_texts.next();
    match (first, second) {
        (Some(only), None) => only == sp.content,
        _ => false,
    }
}

/// Whether at least one conversation `Message` entry was appended after the latest
/// `TranscriptEntryKind::Compaction` barrier on `transcript`. Prevents back-to-back pressure
/// compactions when the freshly written summary itself still exceeds the pressure threshold.
pub(crate) fn has_new_entries_since_last_compaction(transcript: &[TranscriptEntry]) -> bool {
    let Some(barrier_idx) = transcript
        .iter()
        .rposition(|entry| matches!(entry.kind, TranscriptEntryKind::Compaction { .. }))
    else {
        return true;
    };
    transcript[(barrier_idx + 1)..]
        .iter()
        .any(|entry| matches!(entry.kind, TranscriptEntryKind::Message { .. }))
}

/// Projects the active model context for a `Thread`, strictly pinning the latest versioned
/// `SystemPrompt`, honoring the latest `TranscriptEntryKind::Compaction` barrier (if any),
/// and preserving its complete trailing atomic assistant-tool groups plus all post-barrier messages.
pub(crate) fn project_model_messages(
    transcript: &[TranscriptEntry],
    system_prompt: Option<&SystemPrompt>,
) -> Vec<CanonicalMessage> {
    let mut messages = Vec::new();
    if let Some(sp) = system_prompt {
        messages.push(CanonicalMessage::text(MessageRole::System, &sp.content));
    }

    let (prior_summary, active_entries) = extract_active_branch(transcript);
    messages.extend(prior_summary.into_iter().map(strip_internal_refs));
    messages.extend(
        active_entries
            .into_iter()
            .map(|(_, msg)| strip_internal_refs(msg.clone())),
    );

    messages
}

/// Removes runtime-internal call references before a history message is shown to a model.
fn strip_internal_refs(mut message: CanonicalMessage) -> CanonicalMessage {
    for block in &mut message.content {
        match block {
            ContentBlock::ToolUse { extra, .. } | ContentBlock::ToolResult { extra, .. } => {
                extra.remove("call_ref");
            }
            _ => {}
        }
    }
    message
}

/// Plans a deterministic single-path compaction over the active branch of `transcript`.
///
/// Guarantees:
/// - Only `Message` entries reach `messages`; the pinned `SystemPrompt` and metadata
///   entries are kept out of it, and `System`-role messages are dropped.
/// - Splits strictly on complete atomic assistant-tool group boundaries so no `ToolUse` call
///   is ever separated from its paired `ToolResult` messages.
/// - Returns `Ok(None)` when the branch has no `leaf_id` or no compactable messages.
pub(crate) fn plan_compaction(
    transcript: &[TranscriptEntry],
    leaf_id: Option<EntryId>,
    system_prompt: Option<&SystemPrompt>,
    keep_recent_messages: usize,
) -> Result<Option<CompactionPlan>, CoreError> {
    let Some(source_leaf_id) = leaf_id else {
        return Ok(None);
    };

    let (prior_summary, active_entries) = extract_active_branch(transcript);
    let units = partition_atomic_units(&active_entries);

    if prior_summary.is_empty() && units.is_empty() {
        return Ok(None);
    }

    let split_unit_idx =
        choose_split_unit_idx(&units, !prior_summary.is_empty(), keep_recent_messages);

    let mut sanitized_messages: Vec<CanonicalMessage> = Vec::new();
    for msg in prior_summary {
        if msg.role != MessageRole::System {
            sanitized_messages.push(strip_internal_refs(msg));
        }
    }
    for unit in &units[..split_unit_idx] {
        for (_, msg) in unit {
            if msg.role != MessageRole::System {
                sanitized_messages.push(strip_internal_refs((*msg).clone()));
            }
        }
    }

    if sanitized_messages.is_empty() {
        return Ok(None);
    }

    let first_kept_entry_id = units
        .get(split_unit_idx)
        .and_then(|unit| unit.first())
        .map(|(entry_id, _)| *entry_id);

    let context_hash = compute_compaction_context_hash(
        source_leaf_id,
        first_kept_entry_id,
        system_prompt,
        &sanitized_messages,
    )?;

    Ok(Some(CompactionPlan {
        source_leaf_id,
        first_kept_entry_id,
        pinned_system_prompt: system_prompt.cloned(),
        messages: sanitized_messages,
        context_hash,
    }))
}

fn extract_active_branch(
    transcript: &[TranscriptEntry],
) -> (Vec<CanonicalMessage>, Vec<(EntryId, &CanonicalMessage)>) {
    let last_barrier = transcript
        .iter()
        .enumerate()
        .rev()
        .find_map(|(idx, entry)| match &entry.kind {
            TranscriptEntryKind::Compaction {
                summary_messages,
                first_kept_entry_id,
                ..
            } => Some((idx, summary_messages.as_slice(), *first_kept_entry_id)),
            _ => None,
        });

    let mut prior_summary = Vec::new();
    let mut active_entries = Vec::new();

    match last_barrier {
        Some((barrier_idx, summary_messages, first_kept_entry_id)) => {
            prior_summary.extend(summary_messages.iter().cloned());
            if let Some(kept_id) = first_kept_entry_id {
                for entry in &transcript[..barrier_idx] {
                    if entry.entry_id >= kept_id
                        && let TranscriptEntryKind::Message { message } = &entry.kind
                    {
                        active_entries.push((entry.entry_id, message));
                    }
                }
            }
            for entry in &transcript[(barrier_idx + 1)..] {
                if let TranscriptEntryKind::Message { message } = &entry.kind {
                    active_entries.push((entry.entry_id, message));
                }
            }
        }
        None => {
            for entry in transcript {
                if let TranscriptEntryKind::Message { message } = &entry.kind {
                    active_entries.push((entry.entry_id, message));
                }
            }
        }
    }

    (prior_summary, active_entries)
}

/// Groups conversation message entries into indivisible atomic units:
/// an `Assistant` message containing `ToolUse` block(s) is bound together with all of its
/// paired `Tool` `ToolResult` messages so compaction cuts never sever tool call pairs.
fn partition_atomic_units<'a>(
    entries: &[(EntryId, &'a CanonicalMessage)],
) -> Vec<Vec<(EntryId, &'a CanonicalMessage)>> {
    let mut units: Vec<Vec<(EntryId, &'a CanonicalMessage)>> = Vec::new();
    let mut current: Vec<(EntryId, &'a CanonicalMessage)> = Vec::new();
    let mut open_call_ids: Vec<ToolCallId> = Vec::new();

    for &(entry_id, message) in entries {
        if !open_call_ids.is_empty() {
            match message.role {
                MessageRole::Tool => {
                    current.push((entry_id, message));
                    for block in &message.content {
                        if let ContentBlock::ToolResult { call_id, .. } = block
                            && let Some(pos) = open_call_ids.iter().position(|id| id == call_id)
                        {
                            open_call_ids.remove(pos);
                        }
                    }
                    if open_call_ids.is_empty() {
                        units.push(std::mem::take(&mut current));
                    }
                    continue;
                }
                _ => {
                    // Defensive close if a synthetic transcript had unclosed ToolUse blocks.
                    open_call_ids.clear();
                    if !current.is_empty() {
                        units.push(std::mem::take(&mut current));
                    }
                }
            }
        }

        match message.role {
            MessageRole::Assistant => {
                let mut calls = Vec::new();
                for block in &message.content {
                    if let ContentBlock::ToolUse { call_id, .. } = block {
                        calls.push(call_id.clone());
                    }
                }
                if calls.is_empty() {
                    units.push(vec![(entry_id, message)]);
                } else {
                    current.push((entry_id, message));
                    open_call_ids.extend(calls);
                }
            }
            MessageRole::Tool => {
                // Defensive: attach any orphan Tool message to the preceding unit so a
                // preserved tail never starts with an unpaired ToolResult.
                if let Some(prev) = units.last_mut() {
                    prev.push((entry_id, message));
                } else {
                    units.push(vec![(entry_id, message)]);
                }
            }
            MessageRole::User | MessageRole::System => {
                units.push(vec![(entry_id, message)]);
            }
        }
    }

    if !current.is_empty() {
        units.push(current);
    }

    units
}

fn choose_split_unit_idx(
    units: &[Vec<(EntryId, &CanonicalMessage)>],
    has_prior_summary: bool,
    keep_recent_messages: usize,
) -> usize {
    if units.is_empty() || keep_recent_messages == 0 {
        return units.len();
    }

    // Leave at least one unit to compact when there is no prior summary and more than one unit.
    let min_keep_idx = if has_prior_summary { 0 } else { 1 };
    if units.len() <= min_keep_idx {
        return units.len();
    }

    let mut kept_messages = 0usize;
    let mut split_idx = units.len();
    for idx in (min_keep_idx..units.len()).rev() {
        split_idx = idx;
        kept_messages = kept_messages.saturating_add(units[idx].len());
        if kept_messages >= keep_recent_messages {
            break;
        }
    }
    split_idx
}
