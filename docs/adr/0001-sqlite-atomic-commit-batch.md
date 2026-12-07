---
status: superseded by ADR-0004
---

> Superseded by [ADR-0004](./0004-pure-loop-core-persistence-belongs-to-the-host.md): the `CommitBatch` persistence seam, the write-ahead barriers, and the bundled SQLite store were removed from this repository in `0.2` in favor of a pure Sans-I/O agent loop. Durable storage is now owned by the embedding `Host`.

# SQLite (WAL) with Atomic CommitBatch as the First Durable Store

Many lightweight agent runtimes persist sessions in multi-file JSONL stores, splitting per-thread logs, leaf metadata, and runtime snapshots across non-transactional files. We instead make SQLite (WAL mode) the first durable `Store` behind an atomic `CommitBatch` seam (binding one or more `DirtyCut`s, `Runtime` checkpoint state, and optional service-layer outbox/idempotency records in one transaction), keeping `MemoryStore` for fast tests and leaving JSONL as an optional export format.

## Considered Options

- **Per-thread JSONL store + separate `snapshot.json` (rejected)**: Cannot commit multi-thread dirty cuts and runtime checkpoint state atomically, causing torn "old snapshot + newer log" recovery bugs (queue replay, false interrupted-tool synthesis, ID collisions). Also cannot enforce atomic `OwnerEpoch` fencing or idempotency outbox writes in multi-process deployments.
- **SQLite (WAL) + atomic `CommitBatch` (chosen)**: Gives single-file ACID checkpoints out of the box, supports sub-millisecond Write-Ahead persistence barriers before non-`read_only` tools and approvals, and preserves the exact transactional seam needed by service/daemon-layer lease fencing and event replay.

## Consequences

- `agentkit-runtime-store` defines its persistence contract around atomic `CommitBatch` rather than separate flush and snapshot calls.
- SQLite support is gated behind the default `sqlite` feature so embedders supplying custom stores (such as PostgreSQL) or using `MemoryStore` incur zero C dependencies when disabling default features.
- Write-Ahead barriers (`CommitBatch` acknowledgement before emitting non-`read_only` `RunTool` or `RequestApproval`) become practical in production, guaranteeing honest visibility of interrupted side effects and pending approvals after a crash.
