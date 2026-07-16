# Kanban Upstream-Native Single-Writer Implementation Plan

> **For Hermes:** Use subagent-driven-development and test-driven-development task-by-task. Production Tour Platform board remains fenced by the tracked lockkeeper until cutover.

**Goal:** Route every runtime Kanban mutation for an activated board through one authenticated Unix-socket writer process while preserving official direct-write behavior for unactivated boards.

**Architecture:** While the current lockkeeper still holds the exact legacy lock inode, cutover first hard-links that inode to rollback staging, prepares a private `0700` tombstone directory and a symlink to it, then atomically replaces `kanban.db.write.lock` with the staged symlink before scanning `/proc/*/fd`; no new old-runtime process can then open the captured inode because its existing `open(..., "a+b")` follows the symlink to a directory and fails. Any unexpected pre-open holder or later activation failure atomically replaces the symlink with the staged hard link, restoring that same inode/path before the fence is released. Old runtimes therefore remain fail closed even while the writer is down. A per-board writer process refuses readiness unless the permanent requirement and validated private tombstone are present, owns a separate `writer.owner.lock`, and executes requests sequentially on one thread under a context-local writer-owner capability. A durable `writer.required` marker is permanent; ephemeral readiness/socket/token artifacts may rotate. Client-side wrappers are installed at the end of `kanban_db.py`; activated clients RPC or fail closed, while unactivated boards preserve official behavior. Activated read clients use the owner-ready data plane and never perform owner maintenance.

**Tech stack:** Python 3.11, sqlite3, Unix domain sockets, `fcntl.flock`, JSON framing, HMAC-safe token comparison, pytest, multiprocessing/subprocess.

---

### Task 1: Protocol and real writer-process RED tests

**Objective:** Define the smallest observable single-writer contract before production code.

**Files:**
- Create: `tests/hermes_cli/test_kanban_writer_process.py`
- Create: `tests/hermes_cli/test_kanban_writer_hardening.py`

**Steps:**
1. Port only tests for a real `python -m hermes_cli.kanban_writer serve` process, authenticated envelope, one writer PID, sequential 7-client writes, service-loss fail-closed, request-ID replay mismatch rejection, and atomic activation ordering.
2. Add regressions for copied ContextVar/thread bypass, externally-started transaction bypass, path-probe fail-closed, old direct writer blocked by the legacy lock-path tombstone, post-tombstone detection of a pre-open holder, and same-inode rollback.
3. Add graceful-stop and `SIGKILL` regressions proving `writer.required` remains, the socket/token readiness artifacts may disappear, activated connections are query-only locally, and mutations fail closed without fallback.
4. Add strict protocol RED coverage for duplicate/extra/missing keys, exact integer types, non-finite values, oversized/slow frames, unsafe socket/token file types/modes, and replay identity changes across board/actor/source/operation/payload/protocol/DB identity.
5. Run the exact focused nodes and record RED due to missing `hermes_cli.kanban_writer` / missing routing.
6. Commit tests only.

### Task 2: Minimal writer service and protocol

**Objective:** Implement the authenticated sequential Unix-socket service without the old quarantine/generation overlay.

**Files:**
- Create: `hermes_cli/kanban_writer.py`

**Steps:**
1. Add protocol constants, bounded socket/token/activation/owner-lock paths, strict JSON framing, safe value codec, actor/source/request attribution, and token mode `0600`.
2. Add `KanbanWriterService` whose main thread refuses startup unless the permanent requirement and legacy tombstone are valid, acquires `writer.owner.lock`, initializes/opens one DB connection, binds/listens, atomically publishes readiness, and handles one mutation at a time. Graceful shutdown removes only ephemeral readiness/socket/token artifacts; it never removes `writer.required` or the tombstone.
3. Add a durable request ledger committed in the same outer transaction as the mutation; exact replay returns prior result, changed replay envelope fails.
4. Add a client that validates activation inode/schema/protocol and fails closed on service loss/auth mismatch.
5. Run Task 1 focused tests GREEN.
6. Commit.

### Task 3: Route canonical mutations and preserve read data plane

**Objective:** Make all activated-board runtime mutations use RPC while other boards remain unchanged.

**Files:**
- Modify: `hermes_cli/kanban_db.py`
- Test: `tests/hermes_cli/test_kanban_writer.py`
- Test: existing `tests/hermes_cli/test_kanban_db*.py`

**Steps:**
1. Add an explicit RPC-entrypoint registry covering narrow task/run/event/comment/link/attachment/notify mutations. Public composites that perform process-local effects are not routed wholesale.
2. Split dispatcher spawn, timeout signalling/waiting, lifecycle hooks, scratch/worktree cleanup, and notifier delivery from their DML. Caller-local effects remain outside the writer transaction; narrow writer-owned CAS finalizers and their replay row commit atomically. Preserve the existing semantics honestly: successful no-crash calls do not duplicate effects, but arbitrary spawn/hooks/signals/cleanup/notifier delivery are not globally exactly-once across caller crashes unless that effect already has a durable idempotency/reconciliation key. Document each crash window rather than claiming impossible exactly-once delivery.
3. Extract inline dispatcher DML and owner-only nested helpers (`_end_run`, `_append_event`, failure/reclaim helpers) into a classified call graph: every DML function must be a registered RPC entrypoint, an owner-only helper reachable only from registered entrypoints, or explicit bootstrap/maintenance.
4. Install wrappers only after all functions are defined; preserve signatures/docstrings. Writer-owner capability is bound to DB path + thread identity and copied contexts cannot grant another thread/task access.
5. In writer-owner context execute canonical primitives locally without opening the tombstoned legacy lock path; activated non-owner clients RPC; unactivated boards remain official direct-write.
6. For activated boards, `connect()` opens validated owner-ready read data plane without attempting owner maintenance/write lock and is locally query-only.
7. Add AST plus call-graph mutation classification tests; a name-only registry is insufficient.
8. Run focused DB/CLI/tool/gateway tests GREEN.
9. Commit.

### Task 4: Process acceptance and regression gate

**Objective:** Prove one real writer owns all writes across profile-like clients.

**Files:**
- Create or modify: `tests/hermes_cli/test_kanban_writer_process.py`
- Create: `scripts/kanban_writer_acceptance.py` only if a reusable non-test probe is necessary.

**Steps:**
1. Start one real writer subprocess on an official fresh board.
2. Launch seven independent profile-like clients with unique actor/source/request IDs; each create→claim→complete.
3. Assert exact expected/observed/distinct tasks/runs/events and one ledger writer PID.
4. Kill writer and assert new mutation fails closed with no direct fallback.
5. Gracefully stop writer and assert socket/token/readiness cleanup, permanent `writer.required` + tombstone, query-only local access, canonical mutation failure, old-runtime direct-write failure, unchanged rows, WAL checkpoint, and integrity/FK `ok`. Repeat equivalent service-loss assertions after `SIGKILL` and token rotation.
6. Run focused acceptance on a fixed START_SHA/END_SHA.
7. Commit.

### Task 5: Independent reviews and broad focused suite

**Objective:** Close spec and quality gates before touching live checkout.

**Steps:**
1. Run syntax and diff checks.
2. Run serial Kanban suites: writer, DB/init/core, CLI, tools, gateway watchers, dashboard, backup safety.
3. Dispatch independent spec-compliance review against this plan.
4. Fix all P0/P1 findings, rerun review (maximum 2 cycles).
5. Dispatch independent code-quality/security review.
6. Require PASS and commit final reviewed change.

### Task 6: Approval-scoped live cutover excluding Canary restart

**Objective:** Activate the reviewed code and writer while preserving Canary runtime.

**Files:**
- Modify with backup: `/root/.hermes/supervisor/hermes-gateways.supervisord.conf`
- Activate: `/root/.hermes/kanban/boards/tour-platform/kanban.db.writer-required`

**Steps:**
1. Preserve live dirty diff, exact checkout SHA, supervisor config, and complete DB family; verify lockkeeper and no running tasks.
2. Apply only reviewed single-writer commits to live checkout without overwriting existing OAuth dirty changes.
3. Add one supervisor program for the Tour Platform writer; parser-check without starting a second supervisord.
4. Stop only Ava, Anna, Una, Fiora, Pandora, Rita; never stop/restart Canary.
5. With six mutating gateways stopped and lockkeeper still holding the exact old inode, capture its identity, hard-link it to rollback staging, prepare a private tombstone directory and staged symlink, atomically replace the legacy lock pathname with that symlink, and only then scan `/proc/*/fd`; abort and atomically restore the same inode/path if any process other than the expected lockkeeper has it open. While still fenced, publish the permanent requirement and start the writer on its separate owner lock; the writer cannot publish readiness without the completed tombstone transition. On any later activation failure, restore the staged hard link before releasing the fence. Release lockkeeper only after readiness and old-runtime denial are verified.
6. Restart the six approved gateways sequentially; verify fresh PIDs and post-cutoff logs. Canary PID must remain unchanged and its old direct-write path must be blocked by the legacy lock-path tombstone.
7. Run live seven-client process fan-out through RPC, exact persistence checks, cleanup, full integrity/FK, and real Kanban lifecycle E2E.
8. Run timed soak; require no corrupt snapshot, no lost commit, one writer PID, and Canary unchanged.
9. If any gate fails, stop mutations, preserve evidence, and roll back to the latest healthy snapshot/config/commit.
