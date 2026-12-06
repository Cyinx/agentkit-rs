use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::collab::{ChildNotice, DEFAULT_MAX_CHILDREN_PER_PARENT, DEFAULT_MAX_DEPTH, WaitView};
use crate::compaction::{CompactionPolicy, CompactionReason};
use crate::error::CoreError;
use crate::hash::sha256_hex;
use crate::ids::{
    CheckpointId, EntryId, LogicalTime, OperationId, RunId, RuntimeIncarnation, SessionId, StepId,
    ThreadId, ToolCallId,
};
use crate::protocol::{ApprovalRejectionAction, ApprovalResolutionOutcome, RunOutcome};
use crate::snapshot::RuntimeSnapshot;

pub const DEFAULT_APPROVAL_TIMEOUT_MS: u64 = 300_000;
pub const DEFAULT_PERSIST_RETRY_INITIAL_BACKOFF_MS: u64 = 100;
pub const DEFAULT_PERSIST_RETRY_MAX_BACKOFF_MS: u64 = 5_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PersistenceMode {
    Durable,
    Ephemeral,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolAuthorizationMode {
    #[default]
    Always,
    SkipInTests,
}

/// Twelve explicit `Thread` lifecycle states defined by the runtime contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ThreadStatus {
    PendingCreate,
    Loading,
    Idle,
    Running,
    WaitingApproval,
    WaitingAgents,
    WaitingInput,
    Compacting,
    Closing,
    OrphanCleanupPending,
    Closed,
    Errored,
}

/// Internal sub-phase when `ThreadStatus::Running`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RunPhase {
    AwaitModel,
    AwaitAuthorize,
    AwaitTools,
    AwaitingWal,
    AwaitingSlot,
    RetryWait,
}

/// Durability classification carried on every `RuntimeEvent`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DurabilityClass {
    Durable,
    Transient,
    Diagnostic,
}

/// Content-addressed blob reference reserved from Phase 0 so large binary/tool payloads stay
/// outside `DirtyCut`s and snapshots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct BlobRef {
    pub id: String,
    pub media_type: String,
    pub byte_size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ContentBlock {
    Text {
        text: String,
        extra: BTreeMap<String, Value>,
    },
    ToolUse {
        call_id: ToolCallId,
        name: String,
        arguments: Value,
        extra: BTreeMap<String, Value>,
    },
    ToolResult {
        call_id: ToolCallId,
        content: Value,
        is_error: bool,
        extra: BTreeMap<String, Value>,
    },
    BlobRef {
        blob: BlobRef,
        extra: BTreeMap<String, Value>,
    },
    Unknown {
        raw: Value,
    },
}

const KNOWN_CONTENT_BLOCK_TAGS: &[&str] =
    &["text", "tool_use", "tool_result", "blob_ref", "unknown"];

impl Serialize for ContentBlock {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        #[derive(Serialize)]
        #[serde(tag = "type", rename_all = "snake_case")]
        enum ContentBlockWireRef<'a> {
            Text {
                text: &'a str,
                #[serde(skip_serializing_if = "BTreeMap::is_empty")]
                extra: &'a BTreeMap<String, Value>,
            },
            ToolUse {
                call_id: &'a ToolCallId,
                name: &'a str,
                arguments: &'a Value,
                #[serde(skip_serializing_if = "BTreeMap::is_empty")]
                extra: &'a BTreeMap<String, Value>,
            },
            ToolResult {
                call_id: &'a ToolCallId,
                content: &'a Value,
                is_error: bool,
                #[serde(skip_serializing_if = "BTreeMap::is_empty")]
                extra: &'a BTreeMap<String, Value>,
            },
            BlobRef {
                blob: &'a BlobRef,
                #[serde(skip_serializing_if = "BTreeMap::is_empty")]
                extra: &'a BTreeMap<String, Value>,
            },
            Unknown {
                raw: &'a Value,
            },
        }

        match self {
            Self::Text { text, extra } => {
                ContentBlockWireRef::Text { text, extra }.serialize(serializer)
            }
            Self::ToolUse {
                call_id,
                name,
                arguments,
                extra,
            } => ContentBlockWireRef::ToolUse {
                call_id,
                name,
                arguments,
                extra,
            }
            .serialize(serializer),
            Self::ToolResult {
                call_id,
                content,
                is_error,
                extra,
            } => ContentBlockWireRef::ToolResult {
                call_id,
                content,
                is_error: *is_error,
                extra,
            }
            .serialize(serializer),
            Self::BlobRef { blob, extra } => {
                ContentBlockWireRef::BlobRef { blob, extra }.serialize(serializer)
            }
            Self::Unknown { raw } => {
                if let Value::Object(map) = raw
                    && let Some(tag) = map.get("type").and_then(Value::as_str)
                    && !KNOWN_CONTENT_BLOCK_TAGS.contains(&tag)
                {
                    raw.serialize(serializer)
                } else {
                    ContentBlockWireRef::Unknown { raw }.serialize(serializer)
                }
            }
        }
    }
}

impl<'de> Deserialize<'de> for ContentBlock {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::Error as _;

        #[derive(Deserialize)]
        #[serde(rename_all = "snake_case")]
        struct TextBlockWire {
            text: String,
            #[serde(default)]
            extra: BTreeMap<String, Value>,
        }

        #[derive(Deserialize)]
        #[serde(rename_all = "snake_case")]
        struct ToolUseBlockWire {
            call_id: ToolCallId,
            name: String,
            arguments: Value,
            #[serde(default)]
            extra: BTreeMap<String, Value>,
        }

        #[derive(Deserialize)]
        #[serde(rename_all = "snake_case")]
        struct ToolResultBlockWire {
            call_id: ToolCallId,
            content: Value,
            is_error: bool,
            #[serde(default)]
            extra: BTreeMap<String, Value>,
        }

        #[derive(Deserialize)]
        #[serde(rename_all = "snake_case")]
        struct BlobRefBlockWire {
            blob: BlobRef,
            #[serde(default)]
            extra: BTreeMap<String, Value>,
        }

        let value = Value::deserialize(deserializer)?;
        let Some(map) = value.as_object() else {
            return Err(D::Error::custom(
                "content block must be a JSON object with a `type` discriminator",
            ));
        };
        let Some(tag) = map.get("type").and_then(Value::as_str) else {
            return Err(D::Error::missing_field("type"));
        };

        match tag {
            "text" => {
                let wire: TextBlockWire =
                    serde_json::from_value(value).map_err(D::Error::custom)?;
                Ok(Self::Text {
                    text: wire.text,
                    extra: wire.extra,
                })
            }
            "tool_use" => {
                let wire: ToolUseBlockWire =
                    serde_json::from_value(value).map_err(D::Error::custom)?;
                Ok(Self::ToolUse {
                    call_id: wire.call_id,
                    name: wire.name,
                    arguments: wire.arguments,
                    extra: wire.extra,
                })
            }
            "tool_result" => {
                let wire: ToolResultBlockWire =
                    serde_json::from_value(value).map_err(D::Error::custom)?;
                Ok(Self::ToolResult {
                    call_id: wire.call_id,
                    content: wire.content,
                    is_error: wire.is_error,
                    extra: wire.extra,
                })
            }
            "blob_ref" => {
                let wire: BlobRefBlockWire =
                    serde_json::from_value(value).map_err(D::Error::custom)?;
                Ok(Self::BlobRef {
                    blob: wire.blob,
                    extra: wire.extra,
                })
            }
            "unknown" => {
                if let Some(raw) = map.get("raw")
                    && map.len() == 2
                {
                    Ok(Self::Unknown { raw: raw.clone() })
                } else {
                    Ok(Self::Unknown { raw: value })
                }
            }
            _ => Ok(Self::Unknown { raw: value }),
        }
    }
}

impl ContentBlock {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text {
            text: text.into(),
            extra: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CanonicalMessage {
    pub role: MessageRole,
    pub content: Vec<ContentBlock>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider_metadata: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, Value>,
}

impl CanonicalMessage {
    pub fn text(role: MessageRole, text: impl Into<String>) -> Self {
        Self {
            role,
            content: vec![ContentBlock::text(text)],
            provider_metadata: BTreeMap::new(),
            extra: BTreeMap::new(),
        }
    }
}

/// Versioned, content-hashed pure-data `SystemPrompt` pinned in model projections and across
/// `Compaction` (ADR-0002).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct SystemPrompt {
    pub content: String,
    pub version: u64,
    pub content_hash: String,
}

impl SystemPrompt {
    pub fn new(content: impl Into<String>) -> Self {
        Self::with_version(content, 1)
    }

    pub fn with_version(content: impl Into<String>, version: u64) -> Self {
        let content = content.into();
        let content_hash = sha256_hex(content.as_bytes());
        Self {
            content,
            version,
            content_hash,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum TranscriptEntryKind {
    SystemPrompt {
        system_prompt: SystemPrompt,
    },
    Message {
        message: CanonicalMessage,
    },
    ToolStarted {
        call_index: usize,
        call_id: ToolCallId,
        tool_name: String,
        canonical_arguments: Value,
        args_hash: String,
        read_only: bool,
    },
    ApprovalRequested {
        operation_id: OperationId,
        call_index: usize,
        call_id: ToolCallId,
        tool_name: String,
        canonical_arguments: Value,
        args_hash: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        schema_version: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_scope: Option<String>,
        policy_version: String,
        approval_deadline: LogicalTime,
        #[serde(default)]
        on_reject: ApprovalRejectionAction,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        metadata: BTreeMap<String, Value>,
    },
    ApprovalResolved {
        operation_id: OperationId,
        call_index: usize,
        call_id: ToolCallId,
        tool_name: String,
        outcome: ApprovalResolutionOutcome,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    Compaction {
        source_leaf_id: EntryId,
        context_hash: String,
        reason: CompactionReason,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pinned_system_prompt: Option<SystemPrompt>,
        summary_messages: Vec<CanonicalMessage>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        first_kept_entry_id: Option<EntryId>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        metadata: BTreeMap<String, Value>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct TranscriptEntry {
    pub entry_id: EntryId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_entry_id: Option<EntryId>,
    pub logical_time: LogicalTime,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<RunId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_id: Option<StepId>,
    pub kind: TranscriptEntryKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ToolCall {
    pub call_id: ToolCallId,
    pub name: String,
    pub arguments: Value,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ToolSpec {
    pub name: String,
    pub read_only: bool,
    pub sequential: bool,
    pub interrupts_run: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_version: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ModelResponse {
    pub message: CanonicalMessage,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider_metadata: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, Value>,
}

impl ModelResponse {
    pub fn from_message(message: CanonicalMessage) -> Self {
        Self {
            message,
            tool_calls: Vec::new(),
            stop_reason: None,
            usage: None,
            provider_metadata: BTreeMap::new(),
            extra: BTreeMap::new(),
        }
    }
}

/// Pure-data retry & backoff configuration governed exclusively by `Runtime`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub struct ModelRetryPolicy {
    pub max_retries: u32,
    pub initial_backoff_ms: u64,
    pub max_backoff_ms: u64,
    pub backoff_multiplier: u32,
}

impl Default for ModelRetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: 2,
            initial_backoff_ms: 500,
            max_backoff_ms: 10_000,
            backoff_multiplier: 2,
        }
    }
}

impl ModelRetryPolicy {
    pub fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }

    pub fn with_initial_backoff_ms(mut self, initial_backoff_ms: u64) -> Self {
        self.initial_backoff_ms = initial_backoff_ms;
        self
    }

    pub fn with_max_backoff_ms(mut self, max_backoff_ms: u64) -> Self {
        self.max_backoff_ms = max_backoff_ms;
        self
    }

    pub fn with_backoff_multiplier(mut self, backoff_multiplier: u32) -> Self {
        self.backoff_multiplier = backoff_multiplier;
        self
    }

    /// Computes deterministic backoff delay in milliseconds for `failed_attempt` (1-based).
    pub fn compute_backoff_ms(&self, failed_attempt: u32, retry_after_ms: Option<u64>) -> u64 {
        let exponent = failed_attempt.saturating_sub(1);
        let factor = (self.backoff_multiplier.max(1) as u64).saturating_pow(exponent);
        let computed = self
            .initial_backoff_ms
            .saturating_mul(factor)
            .min(self.max_backoff_ms);
        match retry_after_ms {
            Some(hint) => computed.max(hint).min(self.max_backoff_ms),
            None => computed,
        }
    }
}

const fn default_max_depth() -> usize {
    DEFAULT_MAX_DEPTH
}

const fn default_max_children_per_parent() -> usize {
    DEFAULT_MAX_CHILDREN_PER_PARENT
}

/// Pure-data configuration for `Runtime` (zero callbacks / hooks per ADR-0002).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub struct RuntimeConfig {
    pub session_id: SessionId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_system_prompt: Option<SystemPrompt>,
    #[serde(default)]
    pub model_retry_policy: ModelRetryPolicy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_timeout_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_timeout_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_approval_timeout_ms: Option<u64>,
    #[serde(default)]
    pub tool_authorization_mode: ToolAuthorizationMode,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolSpec>,
    pub max_active_main_runs: usize,
    pub max_active_sub_runs: usize,
    pub max_persist_retries: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persist_retry_initial_backoff_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persist_retry_max_backoff_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closing_persist_timeout_ms: Option<u64>,
    #[serde(default)]
    pub enable_collab_tools: bool,
    #[serde(default = "default_max_depth")]
    pub max_depth: usize,
    #[serde(default = "default_max_children_per_parent")]
    pub max_children_per_parent: usize,
    #[serde(default)]
    pub require_approval_for_spawn: bool,
    #[serde(default)]
    pub suppress_parent_notify: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_wait_timeout_ms: Option<u64>,
    #[serde(default)]
    pub compaction_policy: CompactionPolicy,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self::new(SessionId::new("default"))
    }
}

impl RuntimeConfig {
    pub fn new(session_id: SessionId) -> Self {
        Self {
            session_id,
            default_system_prompt: None,
            model_retry_policy: ModelRetryPolicy::default(),
            run_timeout_ms: None,
            model_timeout_ms: None,
            default_approval_timeout_ms: None,
            tool_authorization_mode: ToolAuthorizationMode::Always,
            tools: Vec::new(),
            max_active_main_runs: 4,
            max_active_sub_runs: 4,
            max_persist_retries: 3,
            persist_retry_initial_backoff_ms: None,
            persist_retry_max_backoff_ms: None,
            closing_persist_timeout_ms: None,
            enable_collab_tools: false,
            max_depth: DEFAULT_MAX_DEPTH,
            max_children_per_parent: DEFAULT_MAX_CHILDREN_PER_PARENT,
            require_approval_for_spawn: false,
            suppress_parent_notify: false,
            default_wait_timeout_ms: None,
            compaction_policy: CompactionPolicy::default(),
        }
    }

    pub fn with_session_id(mut self, session_id: SessionId) -> Self {
        self.session_id = session_id;
        self
    }

    pub fn with_default_system_prompt(mut self, prompt: SystemPrompt) -> Self {
        self.default_system_prompt = Some(prompt);
        self
    }

    pub fn with_model_retry_policy(mut self, policy: ModelRetryPolicy) -> Self {
        self.model_retry_policy = policy;
        self
    }

    pub fn with_run_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.run_timeout_ms = Some(timeout_ms);
        self
    }

    pub fn with_model_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.model_timeout_ms = Some(timeout_ms);
        self
    }

    pub fn with_default_approval_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.default_approval_timeout_ms = Some(timeout_ms);
        self
    }

    pub fn with_tool_authorization_mode(mut self, mode: ToolAuthorizationMode) -> Self {
        self.tool_authorization_mode = mode;
        self
    }

    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.tools = tools;
        self
    }

    pub fn with_tool(mut self, tool: ToolSpec) -> Self {
        self.tools.push(tool);
        self
    }

    pub fn with_max_active_main_runs(mut self, max: usize) -> Self {
        self.max_active_main_runs = max;
        self
    }

    pub fn with_max_active_sub_runs(mut self, max: usize) -> Self {
        self.max_active_sub_runs = max;
        self
    }

    pub fn with_max_persist_retries(mut self, retries: u32) -> Self {
        self.max_persist_retries = retries;
        self
    }

    pub fn with_persist_retry_initial_backoff_ms(mut self, backoff_ms: u64) -> Self {
        self.persist_retry_initial_backoff_ms = Some(backoff_ms);
        self
    }

    pub fn with_persist_retry_max_backoff_ms(mut self, backoff_ms: u64) -> Self {
        self.persist_retry_max_backoff_ms = Some(backoff_ms);
        self
    }

    pub fn with_closing_persist_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.closing_persist_timeout_ms = Some(timeout_ms);
        self
    }

    pub fn with_enable_collab_tools(mut self, enabled: bool) -> Self {
        self.enable_collab_tools = enabled;
        self
    }

    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    pub fn with_max_children_per_parent(mut self, max_children: usize) -> Self {
        self.max_children_per_parent = max_children;
        self
    }

    pub fn with_require_approval_for_spawn(mut self, required: bool) -> Self {
        self.require_approval_for_spawn = required;
        self
    }

    pub fn with_suppress_parent_notify(mut self, suppress: bool) -> Self {
        self.suppress_parent_notify = suppress;
        self
    }

    pub fn with_default_wait_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.default_wait_timeout_ms = Some(timeout_ms);
        self
    }

    pub fn with_compaction_policy(mut self, policy: CompactionPolicy) -> Self {
        self.compaction_policy = policy;
        self
    }

    /// Computes deterministic exponential backoff delay in milliseconds for a failed
    /// `PersistCommitBatch` attempt (1-based).
    pub fn compute_persist_backoff_ms(
        &self,
        failed_attempt: u32,
        retry_after_ms: Option<u64>,
    ) -> u64 {
        let initial = self
            .persist_retry_initial_backoff_ms
            .unwrap_or(DEFAULT_PERSIST_RETRY_INITIAL_BACKOFF_MS);
        let max_ms = self
            .persist_retry_max_backoff_ms
            .unwrap_or(DEFAULT_PERSIST_RETRY_MAX_BACKOFF_MS)
            .max(initial);
        let exponent = failed_attempt.saturating_sub(1);
        let factor = 2u64.saturating_pow(exponent);
        let computed = initial.saturating_mul(factor).min(max_ms);
        match retry_after_ms {
            Some(hint) => computed.max(hint).min(max_ms),
            None => computed,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct AttachThreadSpec {
    pub thread_id: ThreadId,
    pub persistence_mode: PersistenceMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_thread_id: Option<ThreadId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<SystemPrompt>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub initial_entries: Vec<TranscriptEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persisted_watermark: Option<EntryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suppress_parent_notify: Option<bool>,
}

impl AttachThreadSpec {
    pub fn new(thread_id: ThreadId, persistence_mode: PersistenceMode) -> Self {
        Self {
            thread_id,
            persistence_mode,
            parent_thread_id: None,
            system_prompt: None,
            initial_entries: Vec::new(),
            persisted_watermark: None,
            suppress_parent_notify: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ColdThreadSpec {
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_thread_id: Option<ThreadId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persisted_watermark: Option<EntryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_id: Option<EntryId>,
}

/// Immutable contiguous slice of unpersisted log entries for a Durable `Thread`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct DirtyCut {
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_watermark: Option<EntryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_watermark: Option<EntryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_id: Option<EntryId>,
    pub entries: Vec<TranscriptEntry>,
}

/// Atomic persistence unit committed to the `Store` in a single transaction (ADR-0001).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CommitBatch {
    pub checkpoint_id: CheckpointId,
    pub dirty_cuts: Vec<DirtyCut>,
    pub snapshot: RuntimeSnapshot,
}

pub(crate) fn validate_thread_id(thread_id: &ThreadId) -> Result<(), CoreError> {
    if thread_id.as_str().trim().is_empty() {
        return Err(CoreError::InvalidThreadId {
            reason: "thread_id must not be empty".to_string(),
        });
    }
    Ok(())
}

/// Immutable read-only projection of a frozen pending approval awaiting `RuntimeCommand::ResolveApproval`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PendingApprovalView {
    pub thread_id: ThreadId,
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub run_id: RunId,
    pub step_id: StepId,
    pub call_index: usize,
    pub call_id: ToolCallId,
    pub tool_name: String,
    pub canonical_arguments: Value,
    pub args_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_scope: Option<String>,
    pub policy_version: String,
    pub approval_deadline: LogicalTime,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

/// Immutable read-only projection of a single `Thread`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ThreadView {
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_thread_id: Option<ThreadId>,
    pub persistence_mode: PersistenceMode,
    pub status: ThreadStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_phase: Option<RunPhase>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_run_id: Option<RunId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_step_id: Option<StepId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<SystemPrompt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_id: Option<EntryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persisted_watermark: Option<EntryId>,
    pub entry_count: usize,
    pub transcript: Vec<TranscriptEntry>,
    pub loaded: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_approvals: Vec<PendingApprovalView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_wait: Option<WaitView>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_child_notices: Vec<ChildNotice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_run_outcome: Option<RunOutcome>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ThreadSummary {
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_thread_id: Option<ThreadId>,
    pub child_thread_ids: Vec<ThreadId>,
    pub persistence_mode: PersistenceMode,
    pub status: ThreadStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_run_id: Option<RunId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_id: Option<EntryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persisted_watermark: Option<EntryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt_version: Option<u64>,
}

/// Immutable read-only projection of the entire `Runtime` thread graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct GraphView {
    pub session_id: SessionId,
    pub runtime_incarnation: RuntimeIncarnation,
    pub last_logical_time: LogicalTime,
    pub owner_fenced: bool,
    pub threads: Vec<ThreadSummary>,
    pub active_main_runs: usize,
    pub active_sub_runs: usize,
}
