---
status: accepted
---

# Thinking Is A Block of Its Own, And The Loop Only Carries It

A model's reasoning reached a transcript as `ContentBlock::Unknown`: `0.2` knew `text`, `tool_use`, `tool_result`, and `blob_ref`, and kept everything else as an opaque value. That kept the block lossless and left every reader to fish the reasoning out of `raw` by its `type`. A `Host` could not say in a pattern what the block was, a provider's signature beside the reasoning had nowhere to go but the object's top level, and whether an embedder printed a message's reasoning was an accident of how it read `Unknown`.

## Decision

- **`ContentBlock::Thinking { thinking, extra }` is a variant beside `Text`.** On the wire it is `{"type": "thinking", "thinking": "…", "extra": {…}}`.
- **The loop carries it and never reads it.** It is not the text of a message: `SubagentCompleted.final_text` leaves it out. It neither opens nor closes an assistant-tool group, and a Fork's seed copies it with its entry.
- **Replay is not decided here.** Whether a model is shown its earlier thinking again is the `Host`'s and its provider adapters' business: one provider requires the signed block back inside a turn, another refuses it. What a provider wants back with a block travels in `extra`, a `signature` for one.
- **A block this crate does not know is still `Unknown`.** `redacted_thinking`, for one, is carried as it was in `0.2`.

## Considered Options

- **Leave it as `Unknown` and let each `Host` recognise the tag (rejected)**: that is what `0.2` did, and it works; but the most common block after text then stays a convention every embedder re-derives, and a signature has only the top level to sit on.
- **A dedicated `signature` field (rejected)**: one provider's artifact on a vocabulary every provider shares. `extra` is where a block keeps what belongs to the provider.
- **A `redacted` flag on `Thinking` (rejected)**: a redacted block has no reasoning to carry, only an opaque payload, and `Unknown` already keeps exactly that.

## Consequences

- A `thinking` object without a `thinking` string is not a `Thinking` block and is refused, as a `text` object without its text is.
- A `thinking` object written by a `0.2` `Host`, with the provider's fields beside `thinking` at the top level, now reads as `Thinking` with an empty `extra`. Those fields are dropped as every unknown field of a known block is; a `Host` that needs one writes it under `extra`.
- An `Unknown` whose raw object carries a known tag — `thinking` now among them — is written wrapped as `{"type": "unknown", "raw": …}`, as one that collides with `text` already was.
- `SCHEMA_VERSION` stays `2`: a checkpoint carries window bounds and not entry bodies, and a window holding a `Thinking` block is recovered by the code that recovers any other.
