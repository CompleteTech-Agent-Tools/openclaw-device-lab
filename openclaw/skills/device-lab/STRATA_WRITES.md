# CompleteTech LLC · Strata private write destinations

**Innovation at Every Integration**

This worksheet is an **offline companion** to [MODELS.md](MODELS.md#strata-preparation-worksheet). It covers where an offline build or bounded loopback control may write when pinned source trees and model bundles are read-only.

Do not probe the host, create a launcher, run a build, or start a service from this document. There is no host inspection here: every path, mount, alias, permission, and byte count below is synthetic. Actual runtime defaults, cache locations, environment variables, and option names remain for local verification against the exact pinned build's documentation and help output.

An acceptable write layout (`allow_write_layout`) clears only the write-destination boundary checks below. It does not clear hardware inventory, effective memory, pin-comparison, or service-identity holds recorded in [MODELS.md](MODELS.md#strata-preparation-worksheet).

## Role classification and output states

Map every write role that an offline build or control can touch:

- `build_outputs`: compiled artifacts, intermediate objects, and build records.
- `temporary_files`: transient scratch files created during preparation or execution.
- `caches`: runtime, compiler, tokenizer, or lookup caches.
- `logs`: stdout/stderr capture, diagnostic logs, and closeout records.

Record each role in one of three distinct states:

| State | Meaning | Effect on preparation |
| --- | --- | --- |
| `configured` | Operator supplied synthetic/private path components, declared mount permission, and space requirement. | Checked against read-only bundles, shared permissions, collisions/aliases, and free space. |
| `verified_disabled` | Local evidence for the exact pinned build establishes that this output is disabled and writes nothing. | Allowed without a path only when `evidence_ref` names the local verification record; otherwise `hold`. |
| `unknown_default` | The runtime's default destination or the option controlling it has not been verified locally. | `hold` — never treat an unknown default as disabled or safe to write. |

Declared mount permissions:

- `read_only`: read-only input (for example, a pinned source tree or model bundle). Always blocks writes.
- `private_writable`: owner-only writable location dedicated to this operator and run. Permitted only when distinct from every other active role and outside pinned bundles.
- `shared_writable`: shared or multi-writer directory. Always blocks preparation because outputs and logs cannot be isolated or safely cleaned up.
- `unknown`: permission or ownership not established. Holds preparation until verified.

Normalize path components (handling `.` and `..`) and resolve synthetic aliases/symlinks before checking boundaries or collisions. Two active roles that resolve to the same canonical location—or nest one inside the other—block preparation with `destination_collision`.

## Synthetic path map and inventory walkthrough

Both published synthetic hardware inventories from `MODELS.md` (`### Offline synthetic hardware dry run`) are carried forward unchanged with their existing holds (`effective_available_bytes` is `null` and `gpu.backend_status` is `not_checked`). The write-destination cases walk both `x86_64` and `aarch64` through an operator-supplied map of `build_outputs`, `temporary_files`, `caches`, and `logs`.

All paths below are synthetic component lists rooted at `<synthetic-root>`. They do not name real filesystem locations.

```json
{
  "inventories": {
    "x86_64": {
      "architecture": "x86_64",
      "supported": true,
      "cpu_features": ["avx2", "sse4_2"],
      "effective_available_bytes": null,
      "gpu_backend_status": "not_checked",
      "prior_hold": true
    },
    "aarch64": {
      "architecture": "aarch64",
      "supported": true,
      "cpu_features": ["asimd", "neon"],
      "effective_available_bytes": null,
      "gpu_backend_status": "not_checked",
      "prior_hold": true
    }
  },
  "mounts": [
    {
      "id": "source_bundle_ro",
      "components": ["<synthetic-root>", "pinned", "source-bundle"],
      "declared_permission": "read_only",
      "pinned_bundle": true,
      "free_bytes": 10737418240
    },
    {
      "id": "model_bundle_ro",
      "components": ["<synthetic-root>", "pinned", "model-bundle"],
      "declared_permission": "read_only",
      "pinned_bundle": true,
      "free_bytes": 10737418240
    },
    {
      "id": "shared_logs",
      "components": ["<synthetic-root>", "shared", "logs"],
      "declared_permission": "shared_writable",
      "pinned_bundle": false,
      "free_bytes": 10737418240
    },
    {
      "id": "private_run",
      "components": ["<synthetic-root>", "private", "run-a"],
      "declared_permission": "private_writable",
      "pinned_bundle": false,
      "free_bytes": 10737418240
    },
    {
      "id": "private_run_tight",
      "components": ["<synthetic-root>", "private", "run-tight"],
      "declared_permission": "private_writable",
      "pinned_bundle": false,
      "free_bytes": 1048576
    }
  ],
  "aliases": [
    {
      "from_components": ["<synthetic-root>", "private", "run-a", "log-link"],
      "to_components": ["<synthetic-root>", "private", "run-a", "tmp"]
    }
  ],
  "cases": {
    "x86_default_in_bundle": {
      "inventory": "x86_64",
      "prior_models_hold_preserved": true,
      "destinations": {
        "build_outputs": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "build"], "required_bytes": 536870912},
        "temporary_files": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "tmp"], "required_bytes": 67108864},
        "caches": {"state": "verified_disabled", "evidence_ref": "<synthetic-local-help-cache-off>"},
        "logs": {"state": "configured", "components": ["<synthetic-root>", "pinned", "model-bundle", "default-logs"], "required_bytes": 67108864}
      },
      "expected_decision": "block",
      "expected_reasons": ["inside_pinned_bundle", "read_only_target"]
    },
    "aarch64_shared_log": {
      "inventory": "aarch64",
      "prior_models_hold_preserved": true,
      "destinations": {
        "build_outputs": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "build"], "required_bytes": 536870912},
        "temporary_files": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "tmp"], "required_bytes": 67108864},
        "caches": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "cache"], "required_bytes": 134217728},
        "logs": {"state": "configured", "components": ["<synthetic-root>", "shared", "logs", "strata"], "required_bytes": 67108864}
      },
      "expected_decision": "block",
      "expected_reasons": ["shared_destination"]
    },
    "x86_unknown_default": {
      "inventory": "x86_64",
      "prior_models_hold_preserved": true,
      "destinations": {
        "build_outputs": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "build"], "required_bytes": 536870912},
        "temporary_files": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "tmp"], "required_bytes": 67108864},
        "caches": {"state": "unknown_default"},
        "logs": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "logs"], "required_bytes": 67108864}
      },
      "expected_decision": "hold",
      "expected_reasons": ["unknown_default"]
    },
    "aarch64_aliased_collision": {
      "inventory": "aarch64",
      "prior_models_hold_preserved": true,
      "destinations": {
        "build_outputs": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "build"], "required_bytes": 536870912},
        "temporary_files": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "build", "..", "tmp"], "required_bytes": 67108864},
        "caches": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "cache"], "required_bytes": 134217728},
        "logs": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "log-link"], "required_bytes": 67108864}
      },
      "expected_decision": "block",
      "expected_reasons": ["destination_collision"]
    },
    "x86_corrected_private": {
      "inventory": "x86_64",
      "prior_models_hold_preserved": true,
      "destinations": {
        "build_outputs": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "build"], "required_bytes": 536870912},
        "temporary_files": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "tmp"], "required_bytes": 67108864},
        "caches": {"state": "verified_disabled", "evidence_ref": "<synthetic-local-help-cache-off>"},
        "logs": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "logs"], "required_bytes": 67108864}
      },
      "expected_decision": "allow_write_layout",
      "expected_reasons": []
    },
    "aarch64_corrected_private": {
      "inventory": "aarch64",
      "prior_models_hold_preserved": true,
      "destinations": {
        "build_outputs": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "build"], "required_bytes": 536870912},
        "temporary_files": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "tmp"], "required_bytes": 67108864},
        "caches": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "cache"], "required_bytes": 134217728},
        "logs": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "logs"], "required_bytes": 67108864}
      },
      "expected_decision": "allow_write_layout",
      "expected_reasons": []
    },
    "x86_insufficient_space": {
      "inventory": "x86_64",
      "prior_models_hold_preserved": true,
      "destinations": {
        "build_outputs": {"state": "configured", "components": ["<synthetic-root>", "private", "run-tight", "build"], "required_bytes": 536870912},
        "temporary_files": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "tmp"], "required_bytes": 67108864},
        "caches": {"state": "verified_disabled", "evidence_ref": "<synthetic-local-help-cache-off>"},
        "logs": {"state": "configured", "components": ["<synthetic-root>", "private", "run-a", "logs"], "required_bytes": 67108864}
      },
      "expected_decision": "block",
      "expected_reasons": ["insufficient_space"]
    }
  }
}
```

## Decision rules and why ample space does not override boundaries

1. **Block beats hold, and hold beats allow.** Any `inside_pinned_bundle`, `read_only_target`, `shared_destination`, `destination_collision`, or `insufficient_space` finding yields `block`. When no block exists, any `unknown_default`, `unknown_permission`, `unknown_space`, or `missing_disabled_evidence` finding yields `hold`.
2. **Ample free space cannot override a boundary failure.** In `x86_default_in_bundle`, `model_bundle_ro` reports 10 GiB free for a 64 MiB log requirement, yet preparation is blocked because the target is read-only and inside the pinned bundle. In `aarch64_shared_log`, `shared_logs` also reports 10 GiB free, yet preparation is blocked because the destination is shared.
3. **Aliasing and traversal are resolved before comparison.** In `aarch64_aliased_collision`, `temporary_files` uses `build/../tmp` and `logs` uses `log-link`. The two raw component lists differ, but normalization and alias resolution map both to `<synthetic-root>/private/run-a/tmp`, triggering `destination_collision`.
4. **Verified disabled is not the same as unknown default.** `x86_corrected_private` records `caches` as `verified_disabled` with a local `evidence_ref` placeholder. `x86_unknown_default` records `caches` as `unknown_default` and holds preparation because an unverified default might write inside a pinned bundle or shared directory.
5. **Space is still necessary.** `x86_insufficient_space` has a clean, isolated private layout with no collisions, yet fails because `private_run_tight` has 1 MiB free for a 512 MiB build output requirement.

## Corrected private layout

Use this logical separation when preparing a local private workspace for an authorized operator:

- **Read-only pinned inputs** (never written to):
  - `<synthetic-root>/pinned/source-bundle`
  - `<synthetic-root>/pinned/model-bundle`
- **Private writable run root** (distinct subdirectory per active role):
  - `<synthetic-root>/private/run-a/build` for `build_outputs`
  - `<synthetic-root>/private/run-a/tmp` for `temporary_files`
  - `<synthetic-root>/private/run-a/cache` for `caches` (or omit when `verified_disabled` with local evidence)
  - `<synthetic-root>/private/run-a/logs` for `logs`
- **Pre-existing operator data**: keep outside `<synthetic-root>/private/run-a` and leave untouched.

This layout only clears write-destination boundaries. Do not proceed to build or send prompts until the operator also resolves every hardware, memory, pin, and service-identity requirement in [MODELS.md](MODELS.md#strata-preparation-worksheet).

## Closeout preserving pre-existing files and pinned inputs

```json
{
  "cleanup_categories": {
    "disposable_run_files": ["<synthetic-run-build-scratch>", "<synthetic-run-tmp>", "<synthetic-run-cache>", "<synthetic-run-logs>"],
    "pinned_inputs": ["<synthetic-source-bundle>", "<synthetic-model-bundle>", "<synthetic-tokenizer>", "<synthetic-template>"],
    "pre_existing_operator_data": ["<synthetic-pre-existing-operator-files>"],
    "unresolved_evidence": ["<synthetic-unverified-closeout-evidence>"]
  },
  "cases": {
    "verified_closeout": {
      "identity_and_stop_verified": true,
      "shared_destination_involved": false,
      "preserve_pinned_inputs": true,
      "preserve_pre_existing_operator_data": true,
      "expected_action": "remove_disposable_only"
    },
    "unresolved_closeout": {
      "identity_and_stop_verified": false,
      "shared_destination_involved": false,
      "preserve_pinned_inputs": true,
      "preserve_pre_existing_operator_data": true,
      "expected_action": "hold_preserve_all"
    },
    "shared_destination_cleanup_refused": {
      "identity_and_stop_verified": true,
      "shared_destination_involved": true,
      "preserve_pinned_inputs": true,
      "preserve_pre_existing_operator_data": true,
      "expected_action": "hold_operator_reconciliation"
    }
  }
}
```

Remove only `disposable_run_files` confirmed as created for this run, and only after verified closeout under local handling rules. Always preserve `pinned_inputs` and `pre_existing_operator_data`. If identity or stop verification is incomplete, or if any output reached a shared destination, hold and preserve the files privately for operator reconciliation.

## Local verification left to the operator

Before acting on any real machine, the operator must verify locally against the exact pinned build and host environment:

- Actual runtime default write paths for builds, temporary files, caches, and logs.
- Actual CLI options, config keys, or environment variables that redirect or disable each output.
- Real mount permissions, ownership, quotas, and effective free space on the intended filesystem.
- Whether any real path traverses a symlink or bind mount into a pinned bundle, shared directory, or another role's directory.
- That no pre-existing operator files or pinned inputs are located inside the disposable run root.
