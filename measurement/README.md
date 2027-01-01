# Experiment evidence · P15

Python 3.13 standard library, local POSIX filesystem. `measurement` records **claims and
receipts**, not commands. It does not issue authority, authenticate a signer, run a
workload, allocate administrative IDs, change a target or publish data. No active
release, verifier, keys, real evidence or production paths are included. Use the
approved route edges, never a plan ID or wave number, for administrative eligibility
(the P44 depth advisory is 21, not 22).

## API and boundaries

Import from the directory containing `measurement/`. The trusted host provisions an
existing, private, nonsymlink base **outside source control and export trees**, on a
local filesystem supporting directory `flock`, atomic rename and file/directory
`fsync`. It controls the path and excludes unrelated writers, mount changes and
renames. Realm is exactly `fixture` or `live`; no automatic fallback or migration.

```python
from measurement import Journal

j = Journal.create(private_base, 'fixture')  # once, exclusive initialization
# Subsequently: j = Journal(private_base, 'fixture')
proof = j.put_raw(private_bytes)             # sha256 of exact bytes
head = j.append(before_event)                # persist before any external change
# Link the next event for this attempt with cause=head. Append each receipt in turn.
assert j.verify(expected_tip=head) == head  # pin here is illustrative, not a signature
sanitized_bytes = j.project()                # no approved points by default
```

`measurement/tests/support.py` constructs complete synthetic events. `append` returns
a **record digest**, not an event ID. An exact retry returns the old digest, not
necessarily today's head. An ID conflict or an invalid transition raises `Invalid`
before prepare. `records()` returns the decoded **private** journal for inspection;
it verifies the chain, not raw availability. Never export it. `verify()` also checks
all referenced private bytes. `project()` returns canonical JSON plus LF; no export
file, side history, cache or network access. A received export is not permission to
release it. Serialization is deterministic; creation assigns a fresh journal nonce,
so two independent histories should *not* have identical private chain hashes.

## Wire contract

`schema.py` is the executable closed schema (`COMMON`, `PAYLOADS`, `validate`),
`replay.py` enforces cross-event constraints. Version `lab/experiment/1.0.0`.
`SCHEMA_DIGEST` commits to the wire grammar, patterns and event size limit; pin the
reviewed implementation separately for transition semantics. Unsupported schema,
digest, field, unit, enum, missing key, implicit coercion or invalid clock fails
closed. Optional values use explicit JSON `null` (not zero). Events are at most
65,536 canonical bytes. Sorted keys, ASCII JSON escapes, compact separators,
integers only, no duplicate keys or noncanonical stored encodings. Numbers on input
are signed/unsigned 64-bit as specified; booleans are not integers. SHA-256 references
are lowercase 64-hex. Opaque private IDs are not paths.

Every event has `schema`, `event_id`, `measurement_id`, `producer`, `cause`, `utc`,
`clock_id`, `monotonic_ns`, `kind`, `data`. `cause` is the last record digest of this
attempt (null only at `before`); interleaving does not break the separate global
predecessor chain. Use a unique clock domain per monotonic epoch, not just a host
name. UTC requires a valid `...T...Z` instant with optional microseconds. Attempt
nanoseconds are `after - before` on one monotonic clock only. UTC adjustments never
affect elapsed time. Cross-epoch interruption has unknown elapsed time, not zero.

| Kind | Meaning / additional constraints |
|---|---|
| `before` | Permanent attempt context: request, logical session, transaction, plan and revision, registry, lane, controller ID and digest, group, seeds, input hashes, environment digest, model route and revision, requested treatment and resource budget. Independent `build_id` hashes the candidate **without** final evidence. `release_id` is the distinct final manifest hash or null for qualification. Never backfill a release into old bytes. |
| `decision`, `next_decision` | Same type: `{choice, reason, inputs}` with digest lineage. The event ID identifies the decision. Initial choices: measure once, abstain or report. Dispositions: hold, stop, reject, next candidate or retain where allowed. None is a grant. |
| `authority`, `lease` | Recorded grant/denial/missing and private proof; then, only for recorded grants, lease ID, target, boot, increasing target fence and proof. |
| `snapshot`, `action` | Durable entry object and recovery-armed receipt, then a distinct job ID, binding and resolved treatment. The action producer must differ from the authority producer. Record dispatch intent before external work. No retry of physical activity is implied. |
| `after` | Outcome, origin, reason, basis, optional result. Preserve actual observed treatment and readback separately from requested and resolved. `reported` is for external/source/estimated information, not local execution. |
| `restoration`, `recovery` | Match the actual entry object, not a repeated control. A mismatch/unknown quarantines. A separate independent clearance and proof can record recovery to **abort only**. |
| `grade` | Rubric digest, verdict, verified-positive and negative-failure counts, uncertainty (samples, method, relative ppm) and private proof. Missing facts remain null. |
| `confirmation` | Explicit status, current grade record digest, separate long-run evidence and proof. The confirmer must differ from controller, actor and grader. A claim alone is not admission. |
| `correction` | Reason, `supersedes` = current grade **record** digest, full replacement grade. Old bytes survive. Revoke the old projection's confirmation and next decision; require new ones. Corrections can be chained, not forked. For incorrect immutable context, revoke and start a fresh attempt. |
| `revoke` | Reason and proof; sticky invalidation of the attempt and any use of that grant proof. No un-revoke via regrading. |

A `revoke` blocks the attempt immediately. A later `authority` records evidence,
not reinstatement. As soon as both records exist, in either order, the non-null
authority proof is revoked across this journal: earlier points using it leave the
frontier and future leases using it are blocked. Missing proofs do not match.
Replay enforces the same checks as append; a stored action by its own authority
producer fails verification without rewriting history.

Local dispatch uses `dry_run` only in fixture and `measured_here` only in live.
Other origins: `estimated` (assumptions basis, never observed settings),
`source_verified` (source basis), `measured_elsewhere` (external evidence basis),
`unknown` (reason, no numbers). A denial or no-run has no action, result, grade or
execution duration. A recorded administrative interval is not occupied time.
Failed and interrupted work can preserve known costs without becoming a success.

Resources distinguish engine, occupied and operator nanoseconds. Occupied includes
preparation, validation, failures, negative controls and cleanup. Other units: peak
bytes, microjoules with domain, millidegrees Celsius, integer tokens. A derived
verified-units/minute ratio is `[numerator, denominator]`, reduced exactly from
`60_000_000_000 * verified_positive / occupied_ns`; lineage is the current grade and
result. It does not imply correctness or confirmation. No short-run comparison,
optimizer or automatic promotion is performed here.

## Recovery and storage

Each realm has one private `events.jsonl`, separate `tip.json`, and `raw/<sha256>`
objects. Directories are 0700 and files 0600 subject to umask. Raw objects are
content-addressed, never supplied paths: store proofs, entry, armed receipt, binding,
basis, readbacks, clearance and long-run evidence **before** referencing them.
Build, registry, plan, model, controller, input, environment and rubric digests are
external commitments the independent verifier must resolve. Do not put credentials,
prompts or sensitive identifiers into exported data or source control.

A raw object can be visible after rename even if the directory sync failed.
Retry `put_raw` with identical bytes before referencing it. For an existing object,
the journal verifies the bytes and syncs the raw directory again under lock;
a sync failure propagates without acknowledging or replacing the object.

Before preparing a new record with raw references, `append` independently checks
all referenced bytes and syncs `raw/` under lock. If that sync fails, the error
propagates without changing the tip or log, even if the caller skipped the
`put_raw` retry.

1. Take the exclusive nonblocking directory lock. Verify the committed prefix,
   canonical bytes, schema, realm, journal nonce, sequence, predecessor, payload and
   whole-record digests and causal transitions. `BlockingIOError` means busy.
2. Atomically replace the checksummed tip with the prior committed head plus **one**
   prepared record. Sync the scratch file before rename and directory after. `.next`
   is disposable under lock, never a history or evidence of a commit.
3. Append the canonical line with `O_APPEND`, handling short writes, and sync it.
   Atomically commit the new sequence, size and digest with no pending record.
4. After an uncertain acknowledgement, reopen and verify. On `Interrupted`, call
   `recover()` to complete only an exact prefix of that prepared line (including
   empty or complete). Sync and advance the tip once. Check the event ID/receipt
   before retrying **the recording only**. Recovery never truncates, adopts an
   unknown tail, replays work, or infers an outcome from an action. On corruption,
   missing tip, unsafe storage or unresolved I/O failure, stop and preserve evidence
   for independent reconciliation. Never initialize over it.

A pre-lease rejection closes through `after` and a disposition. After a lease and
before a snapshot, mutation is prohibited. Require independent `unchanged` proof
with null readback, else quarantine. With a snapshot, record `match` against entry
or quarantine. Missing reconciliation blocks another lease for the same target or
group. A grade correction removes the prior disposition and blocks conflicting leases
until a new disposition is recorded. Only after reconciliation can a new candidate
use a fresh measurement, job, lease and higher fence. The journal checks
**reported** state. The external controller must independently verify signatures,
lease enforcement, restoration, receipts and fences before acting.

The local tip detects log-only rewriting and truncation. A party controlling both
files can roll both back; compare `verify(expected_tip=...)` with a separately
protected, authenticated **current** checkpoint. Checksums are not signatures.
Full replay is intentional (linear scan plus validation per call; suitable for
bounded lab histories, not a throughput or power-loss guarantee).

## Sanitized view and confirmed frontier

`lab/experiment-export/1.0.0` contains only realm, first-intent-ordered summary rows
and frontier ordinals. Only closed enums, flags, counts, durations and ratios are
mapped. No arbitrary strings, UTC, IDs, digests, paths, messages or raw bytes. Records
with missing raw evidence are marked and excluded; corrupt bytes stop rendering.

`Review` is an immutable **trusted host input**, never a model/tool field. It must
come from an independent verifier that checks current scope, signatures, grant,
lease, restoration, raw proof semantics, uncertainty and long-run confirmation.
Its `tip`, active release/build, registry and plan revision must match. `confirmations`
is the allowlist of verified confirmation **record digests**; `revoked` denies
record, proof and context commitments. Supply a fresh snapshot on each read; no
snapshot means no confirmed frontier. This library cannot establish the freshness
or truth of a caller's trust inputs on its own.

Only closed, retained, unrevoked live local completions with a recorded grant,
matching requested/resolved/observed treatment, readback, restoration, complete
required clocks, budget compliance, passing grade, positive count, zero negative
failures, uncertainty and current long-run confirmation can enter. Fixture, report,
pre-release, missing, failed, quarantined and merely claimed points cannot. Within
each comparable scope/lane/group/controller build/environment/model/input/seed/
budget/rubric cohort, maximize exact verified rate and minimize peak bytes; equal
points tie. A frontier is a projection, never permission to act.

## Reproduce offline

Run the suite serially from the repository root.

```sh
python3.13 -B -m unittest discover -s measurement/tests -t . -v
```

Tests create only synthetic data in `measurement/tests/.scratch/` and remove it on
cleanup. The live-format positive control uses synthetic bytes and a mock trust
snapshot, not a real grant, observation or confirmation. Foreground `-I -B` children
exercise cold rebuilds and abrupt process exits. Fault injection tests filesystem
protocol behavior, not real storage power loss, controller restart or device safety.

## Synthetic server resource fixture

`measurement/tests/server_record.py` is an optional, standalone fixture for comparing
operator-supplied server resource limits. It is not part of the inference packet,
journal schema or installed skill. It collects no measurements and supports no
performance conclusion. Call `compare(record, limits)`; a missing optional record is
represented by `None` and produces a hold for missing server evidence. The record is
closed and versioned as `lab/server-record/1.0.0`:

| Field | Closed values / members | Units and meaning |
|---|---|---|
| `schema` | `lab/server-record/1.0.0` | Fixture format version. |
| `fixture_id` | `synthetic-control`, `synthetic-candidate` | Synthetic identifier only. |
| `placement` | `configured`: offload setting `none`, `partial` or `full`; `observed`: `cpu`, `accelerator`, `mixed` or null | Configured offload and independent placement observation are separate. A contradiction is preserved and held. |
| `cold_start` | `duration_ms`, `server_ram_bytes`, `accelerator_memory_bytes`, `available_headroom_bytes`, `storage_read_bytes`, `storage_write_bytes`, `throttling` | Startup duration and resource readings during cold startup. |
| `steady_state` | `server_ram_bytes`, `accelerator_memory_bytes`, `available_headroom_bytes`, `storage_read_bytes`, `storage_write_bytes`, `throttling` | Resource readings during steady state, kept separate from startup. |

Each numeric reading is a bounded nonnegative integer or explicit `null`; `throttling`
is a boolean or `null`. Null means evidence is missing, while zero is an observed zero.
Limits are a closed object with required `max_cold_start_ms`,
`max_cold_server_ram_bytes`, `max_cold_accelerator_memory_bytes`,
`min_cold_headroom_bytes`, `max_cold_storage_read_bytes`,
`max_cold_storage_write_bytes`, `max_steady_server_ram_bytes`,
`max_steady_accelerator_memory_bytes`, `min_steady_headroom_bytes`,
`max_steady_storage_read_bytes`, `max_steady_storage_write_bytes`,
`allow_throttling` (boolean), and `required_placement` (`cpu`, `accelerator`,
`mixed` or null). Resource limits are bytes, the startup duration limit is milliseconds,
and storage limits count bytes read or written during the corresponding phase. A
missing required reading or any supplied limit breach yields a specific hold reason.
Limits and record values are synthetic inputs; no server use is inferred from worker
RSS.

## Staged synthetic evidence reviews

Each comparison below is a separate review of an independent snapshot under the same
operator policy. A recovered value can expose a limit breach; an observed zero is
different from an unknown value. Resolving one hold reason does not clear unrelated
evidence problems.

```pycon
>>> from copy import deepcopy
>>> from measurement.tests.server_record import compare
>>> def retained(summary):
...     return (summary['placement'], summary['cold_start'], summary['steady_state'])
>>> limits = {
...     'max_cold_start_ms': 2000,
...     'max_cold_server_ram_bytes': 10000000000,
...     'max_cold_accelerator_memory_bytes': 8000000000,
...     'min_cold_headroom_bytes': 1000000000,
...     'max_cold_storage_read_bytes': 100000000,
...     'max_cold_storage_write_bytes': 2000000,
...     'max_steady_server_ram_bytes': 9000000000,
...     'max_steady_accelerator_memory_bytes': 7000000000,
...     'min_steady_headroom_bytes': 1000000000,
...     'max_steady_storage_read_bytes': 10000000,
...     'max_steady_storage_write_bytes': 10000000,
...     'allow_throttling': False,
...     'required_placement': 'accelerator',
... }
>>> initial = {
...     'schema': 'lab/server-record/1.0.0',
...     'fixture_id': 'synthetic-candidate',
...     'placement': {'configured': 'full', 'observed': 'cpu'},
...     'cold_start': {
...         'duration_ms': 1500, 'server_ram_bytes': 8000000000,
...         'accelerator_memory_bytes': 6000000000,
...         'available_headroom_bytes': 2000000000,
...         'storage_read_bytes': 90000000, 'storage_write_bytes': None,
...         'throttling': False,
...     },
...     'steady_state': {
...         'server_ram_bytes': 7500000000,
...         'accelerator_memory_bytes': 5500000000,
...         'available_headroom_bytes': 2500000000,
...         'storage_read_bytes': None, 'storage_write_bytes': 0,
...         'throttling': None,
...     },
... }
>>> review_1 = deepcopy(initial)
>>> summary_1 = compare(review_1, limits)
>>> summary_1['hold_reasons'] == [
...     'missing_cold_start_storage_write_bytes', 'missing_steady_state_storage_read_bytes',
...     'missing_steady_state_throttling', 'contradictory_placement',
...     'required_placement_mismatch',
... ]
True
>>> summary_1['cold_start']['storage_write_bytes'] is None and summary_1['steady_state']['storage_write_bytes'] == 0
True
>>> retained(summary_1) == (
...     {'configured': 'full', 'observed': 'cpu'},
...     {'accelerator_memory_bytes': 6000000000, 'available_headroom_bytes': 2000000000, 'duration_ms': 1500, 'server_ram_bytes': 8000000000, 'storage_read_bytes': 90000000, 'storage_write_bytes': None, 'throttling': False},
...     {'accelerator_memory_bytes': 5500000000, 'available_headroom_bytes': 2500000000, 'server_ram_bytes': 7500000000, 'storage_read_bytes': None, 'storage_write_bytes': 0, 'throttling': None},
... )
True
>>> review_2 = deepcopy(initial)
>>> review_2['cold_start']['storage_write_bytes'] = 3000000
>>> summary_2 = compare(review_2, limits)
>>> summary_2['hold_reasons'] == [
...     'insufficient_cold_start_storage_write_bytes', 'missing_steady_state_storage_read_bytes',
...     'missing_steady_state_throttling', 'contradictory_placement',
...     'required_placement_mismatch',
... ]
True
>>> summary_2['cold_start']['storage_write_bytes'] == 3000000 and summary_2['steady_state']['storage_write_bytes'] == 0
True
>>> retained(summary_2) == (
...     {'configured': 'full', 'observed': 'cpu'},
...     {'accelerator_memory_bytes': 6000000000, 'available_headroom_bytes': 2000000000, 'duration_ms': 1500, 'server_ram_bytes': 8000000000, 'storage_read_bytes': 90000000, 'storage_write_bytes': 3000000, 'throttling': False},
...     {'accelerator_memory_bytes': 5500000000, 'available_headroom_bytes': 2500000000, 'server_ram_bytes': 7500000000, 'storage_read_bytes': None, 'storage_write_bytes': 0, 'throttling': None},
... )
True
>>> review_3 = deepcopy(review_2)
>>> review_3['cold_start']['storage_write_bytes'] = 0
>>> summary_3 = compare(review_3, limits)
>>> summary_3['hold_reasons'] == [
...     'missing_steady_state_storage_read_bytes', 'missing_steady_state_throttling',
...     'contradictory_placement', 'required_placement_mismatch',
... ]
True
>>> summary_3['cold_start']['storage_write_bytes'] == 0 and summary_3['steady_state']['storage_write_bytes'] == 0
True
>>> retained(summary_3) == (
...     {'configured': 'full', 'observed': 'cpu'},
...     {'accelerator_memory_bytes': 6000000000, 'available_headroom_bytes': 2000000000, 'duration_ms': 1500, 'server_ram_bytes': 8000000000, 'storage_read_bytes': 90000000, 'storage_write_bytes': 0, 'throttling': False},
...     {'accelerator_memory_bytes': 5500000000, 'available_headroom_bytes': 2500000000, 'server_ram_bytes': 7500000000, 'storage_read_bytes': None, 'storage_write_bytes': 0, 'throttling': None},
... )
True
>>> review_4 = deepcopy(review_3)
>>> review_4['steady_state']['storage_read_bytes'] = 0
>>> review_4['cold_start']['throttling'] = False
>>> review_4['steady_state']['throttling'] = False
>>> review_4['placement']['observed'] = 'accelerator'
>>> summary_4 = compare(review_4, limits)
>>> summary_4['status'] == 'ready' and summary_4['hold_reasons'] == []
True
>>> summary_4['cold_start']['storage_write_bytes'] == 0 and summary_4['steady_state']['storage_read_bytes'] == 0
True
>>> retained(summary_4) == (
...     {'configured': 'full', 'observed': 'accelerator'},
...     {'accelerator_memory_bytes': 6000000000, 'available_headroom_bytes': 2000000000, 'duration_ms': 1500, 'server_ram_bytes': 8000000000, 'storage_read_bytes': 90000000, 'storage_write_bytes': 0, 'throttling': False},
...     {'accelerator_memory_bytes': 5500000000, 'available_headroom_bytes': 2500000000, 'server_ram_bytes': 7500000000, 'storage_read_bytes': 0, 'storage_write_bytes': 0, 'throttling': False},
... )
True
>>> summary_1['hold_reasons'] == [
...     'missing_cold_start_storage_write_bytes', 'missing_steady_state_storage_read_bytes',
...     'missing_steady_state_throttling', 'contradictory_placement',
...     'required_placement_mismatch',
... ]
True
>>> summary_1['cold_start']['storage_write_bytes'] is None and summary_1['steady_state']['storage_write_bytes'] == 0
True

```

## Complete synthetic server record and limits

This closed fixture has distinct cold and steady readings, an unknown cold storage
write, observed zero steady storage, and a configured/observed placement disagreement.

```json
{"record":{"schema":"lab/server-record/1.0.0","fixture_id":"synthetic-candidate","placement":{"configured":"full","observed":"cpu"},"cold_start":{"duration_ms":1500,"server_ram_bytes":8000000000,"accelerator_memory_bytes":6000000000,"available_headroom_bytes":2000000000,"storage_read_bytes":90000000,"storage_write_bytes":null,"throttling":false},"steady_state":{"server_ram_bytes":7500000000,"accelerator_memory_bytes":5500000000,"available_headroom_bytes":2500000000,"storage_read_bytes":0,"storage_write_bytes":0,"throttling":false}},"limits":{"max_cold_start_ms":2000,"max_cold_server_ram_bytes":10000000000,"max_cold_accelerator_memory_bytes":8000000000,"min_cold_headroom_bytes":1000000000,"max_cold_storage_read_bytes":100000000,"max_cold_storage_write_bytes":2000000,"max_steady_server_ram_bytes":9000000000,"max_steady_accelerator_memory_bytes":7000000000,"min_steady_headroom_bytes":1000000000,"max_steady_storage_read_bytes":10000000,"max_steady_storage_write_bytes":10000000,"allow_throttling":false,"required_placement":"accelerator"}}
```

`compare(record, limits)` returns these exact hold reasons, in order:
`missing_cold_start_storage_write_bytes`, `contradictory_placement`,
`required_placement_mismatch`. Set `cold_start.storage_write_bytes` to an observed
value within its limit (for example `0`) and `placement.observed` to `accelerator`;
the result is then `ready` with no reasons. Readiness supplies no benchmark or
dispatch permission.

## Recovery walkthrough (scripted fixture)

The following runnable doctest uses the existing in-memory `ScriptedService` fixture
from `measurement/tests/test_server_recovery.py`. Its observation fields, request
counter and outcomes are fixture conventions for teaching the control flow; they are
not an upstream service API or claims about a real server. A preflight hold means the
fixture never accepted a request. An interruption means it accepted one request but
did not complete it. An operator recheck only reports whether the supplied observation
matches the original instance and expected state. It neither changes the earlier
outcome nor retries the request.

First, preflight rejects a busy instance, an unloaded instance, a different model, and
a changed start generation. All four holds happen before a request is accepted:

```pycon
>>> from measurement.tests.test_server_recovery import ScriptedService
>>> expected = ScriptedService.EXPECTED
>>> busy = dict(expected, idle=False)
>>> unloaded = dict(expected, loaded=False)
>>> wrong_model = dict(expected, model='model-b')
>>> changed_generation = dict(expected, start_generation=2)
>>> cases = [
...     busy, unloaded, wrong_model, changed_generation,
... ]
>>> services = [ScriptedService(preflight_observation=observation)
...             for observation in cases]
>>> [service.request() for service in services] == [
...     {'status': 'hold', 'reason': 'state_mismatch'} for _ in cases]
True
>>> [service.requests for service in services] == [0] * len(cases)
True
>>> [service.history for service in services] == [[] for _ in cases]
True

```

Here the preflight matches, so one request is accepted and then interrupted. A later
still-busy observation and an idle replacement do not match the original instance.
An idle observation matching the original identity, model and generation does match.
That confirmation leaves the original held outcome and request count intact:

```pycon
>>> still_busy = dict(expected, idle=False)
>>> idle_replacement = dict(expected, identity='replacement-service')
>>> service = ScriptedService(operator_observation=still_busy)
>>> attempt = service.request(interrupt=True)
>>> assert attempt == {'status': 'held_interrupted'}
>>> assert service.requests == 1
>>> assert service.operator_recheck() is False  # the original is still busy
>>> service.observations['operator'] = idle_replacement
>>> assert service.operator_recheck() is False  # idle, but a replacement instance
>>> service.observations['operator'] = dict(expected)
>>> assert service.operator_recheck() is True  # matching idle original instance
>>> assert attempt == {'status': 'held_interrupted'}  # confirmation preserves outcome
>>> assert service.requests == 1  # confirmation did not retry

```

Run these examples and the offline recovery suite serially from the repository root:

```sh
python3.13 -B -m doctest measurement/README.md && python3.13 -B -m unittest measurement.tests.test_server_recovery -v
```

The fixture uses only in-memory state and synthetic observations. It starts no service,
measures no recovery time and provides no automatic restart behavior.

## Paired capacity dry run (shared reserve)

The runnable doctest below combines `server_record.compare`, `ScriptedService` and
`choose_baseline_only` with fresh synthetic inputs. All values are invented; the
`lab/server-record/1.0.0` format is unchanged.

For a single shared RAM pool, derive the usable shared RAM budget once from a common
ceiling, unrelated resident bytes, and one shared free-space floor:

```text
usable_shared_ram_budget = common_ceiling - unrelated_resident - shared_floor
```

Do not add two services' `available_headroom_bytes` values: they are two views of the
same free pool, so summing them double-counts free memory. Because
`usable_shared_ram_budget` is already net of `shared_floor` and `unrelated_resident`,
do not subtract `shared_floor` a second time when passing the budget to
`choose_baseline_only`.

```pycon
>>> from measurement.tests.server_record import compare
>>> from measurement.tests.test_server_recovery import (
...     ScriptedService, choose_baseline_only,
... )
>>> common_ceiling = 16_000_000_000
>>> unrelated_resident = 3_000_000_000
>>> shared_floor = 2_000_000_000
>>> usable_budget = common_ceiling - unrelated_resident - shared_floor
>>> usable_budget == 11_000_000_000
True
>>> shared_limits = {
...     'max_cold_start_ms': 2000,
...     'max_cold_server_ram_bytes': 12_000_000_000,
...     'max_cold_accelerator_memory_bytes': 12_000_000_000,
...     'min_cold_headroom_bytes': shared_floor,
...     'max_cold_storage_read_bytes': 10_000_000,
...     'max_cold_storage_write_bytes': 10_000_000,
...     'max_steady_server_ram_bytes': 12_000_000_000,
...     'max_steady_accelerator_memory_bytes': 12_000_000_000,
...     'min_steady_headroom_bytes': shared_floor,
...     'max_steady_storage_read_bytes': 10_000_000,
...     'max_steady_storage_write_bytes': 10_000_000,
...     'allow_throttling': False,
...     'required_placement': 'accelerator',
... }
>>> def make_record(fixture_id, ram_bytes):
...     free = common_ceiling - unrelated_resident - ram_bytes
...     return {
...         'schema': 'lab/server-record/1.0.0',
...         'fixture_id': fixture_id,
...         'placement': {'configured': 'full', 'observed': 'accelerator'},
...         'cold_start': {
...             'duration_ms': 100, 'server_ram_bytes': ram_bytes,
...             'accelerator_memory_bytes': ram_bytes,
...             'available_headroom_bytes': free,
...             'storage_read_bytes': 0, 'storage_write_bytes': 0,
...             'throttling': False,
...         },
...         'steady_state': {
...             'server_ram_bytes': ram_bytes,
...             'accelerator_memory_bytes': ram_bytes,
...             'available_headroom_bytes': free,
...             'storage_read_bytes': 0, 'storage_write_bytes': 0,
...             'throttling': False,
...         },
...     }
>>> def make_service(record, **kwargs):
...     return ScriptedService(record=record, operator_limits=shared_limits, **kwargs)
>>> # Each service separately meets shared_floor, yet together they consume the reserve.
>>> ctrl_rec = make_record('synthetic-control', 6_000_000_000)
>>> cand_rec = make_record('synthetic-candidate', 6_000_000_000)
>>> compare(ctrl_rec, shared_limits)['status'] == 'ready'
True
>>> compare(cand_rec, shared_limits)['status'] == 'ready'
True
>>> ctrl_rec['steady_state']['available_headroom_bytes'] == 7_000_000_000
True
>>> cand_rec['steady_state']['available_headroom_bytes'] == 7_000_000_000
True
>>> ctrl = make_service(ctrl_rec)
>>> cand = make_service(cand_rec)
>>> res = choose_baseline_only(ctrl, cand, usable_budget)
>>> res == {
...     'history': [('control', {'status': 'complete'})],
...     'decision': 'baseline_only',
...     'reason': 'combined_shared_ram_exceeds_budget',
...     'paired_result': None,
... }
True
>>> (ctrl.requests, cand.requests) == (1, 0)
True
>>> # Exact boundary: sum equals usable_budget, leaving exactly shared_floor free.
>>> edge_ctrl = make_service(make_record('synthetic-control', 5_000_000_000))
>>> edge_cand = make_service(make_record('synthetic-candidate', 6_000_000_000))
>>> edge_res = choose_baseline_only(edge_ctrl, edge_cand, usable_budget)
>>> edge_res == {
...     'history': [('control', {'status': 'complete'}),
...                 ('candidate', {'status': 'complete'})],
...     'decision': 'paired',
...     'reason': None,
...     'paired_result': ('complete', 'complete'),
... }
True
>>> (edge_ctrl.requests, edge_cand.requests) == (1, 1)
True
>>> # Subtracting shared_floor again would falsely reject the exact-fit pair.
>>> dbl_ctrl = make_service(make_record('synthetic-control', 5_000_000_000))
>>> dbl_cand = make_service(make_record('synthetic-candidate', 6_000_000_000))
>>> choose_baseline_only(dbl_ctrl, dbl_cand, usable_budget - shared_floor)['decision']
'baseline_only'
>>> # One byte over: both still pass compare separately, yet paired run falls back.
>>> over_ctrl_rec = make_record('synthetic-control', 5_000_000_000)
>>> over_cand_rec = make_record('synthetic-candidate', 6_000_000_001)
>>> compare(over_ctrl_rec, shared_limits)['status'] == 'ready'
True
>>> compare(over_cand_rec, shared_limits)['status'] == 'ready'
True
>>> over_ctrl = make_service(over_ctrl_rec)
>>> over_cand = make_service(over_cand_rec)
>>> over_res = choose_baseline_only(over_ctrl, over_cand, usable_budget)
>>> over_res == {
...     'history': [('control', {'status': 'complete'})],
...     'decision': 'baseline_only',
...     'reason': 'combined_shared_ram_exceeds_budget',
...     'paired_result': None,
... }
True
>>> (over_ctrl.requests, over_cand.requests) == (1, 0)
True
>>> # Control alone threatens the reserve: stop before dispatch.
>>> big_ctrl_rec = make_record('synthetic-control', 11_000_000_001)
>>> compare(big_ctrl_rec, shared_limits)['hold_reasons'] == [
...     'insufficient_cold_start_available_headroom_bytes',
...     'insufficient_steady_state_available_headroom_bytes',
... ]
True
>>> big_ctrl = make_service(big_ctrl_rec)
>>> big_cand = make_service(make_record('synthetic-candidate', 1_000_000_000))
>>> big_res = choose_baseline_only(big_ctrl, big_cand, usable_budget)
>>> big_res == {
...     'history': [],
...     'decision': 'hold',
...     'reason': 'control_not_ready:insufficient_cold_start_available_headroom_bytes',
...     'paired_result': None,
... }
True
>>> (big_ctrl.requests, big_cand.requests) == (0, 0)
True
>>> # Unknown outside use leaves usable budget unknown: stop before dispatch.
>>> unknown_outside = None
>>> unknown_budget = (None if unknown_outside is None
...                   else common_ceiling - unknown_outside - shared_floor)
>>> unk_ctrl = make_service(make_record('synthetic-control', 5_000_000_000))
>>> unk_cand = make_service(make_record('synthetic-candidate', 5_000_000_000))
>>> unk_res = choose_baseline_only(unk_ctrl, unk_cand, unknown_budget)
>>> unk_res == {
...     'history': [],
...     'decision': 'hold',
...     'reason': 'invalid_shared_ram_budget',
...     'paired_result': None,
... }
True
>>> (unk_ctrl.requests, unk_cand.requests) == (0, 0)
True
>>> # Baseline interruption followed by an explicit idle check preserves the hold.
>>> int_ctrl = make_service(ctrl_rec, operator_observation=dict(expected, idle=False))
>>> int_cand = make_service(cand_rec)
>>> int_res = choose_baseline_only(int_ctrl, int_cand, usable_budget,
...                                control_interrupt=True)
>>> int_res == {
...     'history': [('control', {'status': 'held_interrupted'})],
...     'decision': 'hold',
...     'reason': 'control_request_held:held_interrupted',
...     'paired_result': None,
... }
True
>>> int_ctrl.operator_recheck()
False
>>> int_ctrl.observations['operator'] = dict(expected)
>>> int_ctrl.operator_recheck()
True
>>> int_res['decision'] == 'hold' and int_res['paired_result'] is None
True
>>> (int_ctrl.requests, int_cand.requests) == (1, 0)
True

```

Run the README doctest and recovery suite serially from the repository root:

```sh
python3.13 -B -m doctest measurement/README.md && python3.13 -B -m unittest measurement.tests.test_server_recovery -v
```

No live readings, retries or performance claims are produced by this dry run.

## Offline inference comparison

`measurement.inference.verify(packet, *, pins=None)` returns a verdict; malformed input
raises `measurement.Invalid`. The CLI reads **one UTF-8 JSON packet on stdin** and writes
one JSON line: exit 0 for a decision (including `hold`), 2 for an input/usage error.
No extra fields, duplicate keys, floats or packets larger than 512 KiB. From the source
root, this reproducible **dry-run fixture only** needs no installation or worker:

```sh
python3.13 -BEs -c 'import json; from measurement.tests.test_inference import fixture; print(json.dumps(fixture()))' | python3.13 -BEs -m measurement.inference
```

Expected: `prefer_candidate`, `fixture_only`, no action or confirmation. The first
command prints the entire example input. Its times and known answers are invented.

**Wire format** (`lab/inference-pair/1.0.0`): `realm` is `fixture` or `live`; `_sha256`
values are lowercase SHA-256. Object links use `measurement.digest` (canonical JSON,
no LF); external capture links name immutable private evidence, not paths to open.

- `contract` seals common experiment context (release/build, plan/lane, controller
  and group), workload, model revision, rubric, seed, units, ordered input and expected
  answer commitments, positive/negative case kinds and latency/occupancy/memory/batch
  limits. This adapter uses exact answer commitments, not a caller's quality score.
- `capability` binds the machine, environment, contract and origin. Each unique
  `(backend,batch)` profile names the target, runtime, immutable probe capture and
  answer readback for the contract's **first positive case**. A matching readback is
  required at that exact setting. The adapter understands CPU, CUDA, ROCm, Metal and
  Vulkan identifiers; none is support by name. If the requested profile is unknown,
  missing or incompatible, only an independently evidenced CPU profile at the same
  batch can substitute. The candidate must actually have used the selected profile.
  A missing probe is insufficient evidence. A probe capture cannot qualify profiles
  at different `(backend,batch)` settings, even when one is the CPU fallback; reuse
  of that capture is shared evidence and holds the comparison. The verifier also
  holds if either benchmark result claims a capture used as a qualification probe.
- `baseline` and `candidate.run` bind the same contract and complete capability snapshot.
  `candidate` also seals the original baseline and names the requested backend and batch.
  Each completed result names a distinct capture and observed profile. Its serial samples
  must cover *all* inputs in order. Negative controls consume time but earn no useful units.
  Denial/no-run is `unknown` with a null result, never zero cost. Incomplete runs cannot win.
  Both arms may use the same qualified profile setting when their benchmark captures
  are distinct and the qualification evidence is independent. Holds for missing probes
  and holds for shared capture evidence are separate outcomes. These checks expose only
  fixed reason codes; verdicts do not disclose probe or benchmark capture digests.
- The verifier regrades both arms, enforces worst-case latency, occupied time and peak
  bytes, and uses the exact grading rate: verified positive units per **occupied** minute.
  `time_error_ns` is a nonnegative absolute bound on each reported latency and total
  occupancy. A candidate's lower rate must beat the baseline's upper rate. A wrong answer
  or failed limit rejects the candidate; a tie, loss or unresolved gain keeps the incumbent.

**Trust and scope:** fixture comparisons are always simulations. A live-format local
completion (`measured_here`) or imported report (`measured_elsewhere`) needs a fresh,
independently authenticated host `MeasurementPins(origin, baseline_sha256, pair_sha256)`.
The host seals the incumbent *before* the candidate, verifies the private capture and
oracle semantics, device/adapter identity, scope, origin and revocation, then pins the
exact pair. Computing pins from an incoming packet does **not** verify provenance. The
CLI accepts no trust file or embedded approvals: absent independent pins, live claims
are held. Estimates, source checks and unknowns are not benchmarks. No verdict confirms
a frontier point, proves restoration, grants a lease, runs a worker or changes a journal.
