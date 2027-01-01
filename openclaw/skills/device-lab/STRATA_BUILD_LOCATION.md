# Strata build execution location companion

This is a self-contained **offline companion** to the
[worked offline build record](MODELS.md#worked-offline-build-record) in
`MODELS.md`. It explains how an operator checks **where a build actually runs**
without running a compiler, querying a daemon, changing settings, or fetching
inputs.

**Core principle:** A complete local input inventory and a matching output
digest alone do not tell the operator whether compilation depends on a remote
builder. Two executions with identical local inputs can produce the same output
bytes while one runs entirely locally and the other delegates a nested compile
or derivation step to a remote host.

All values in this companion use `<placeholder>` tokens and local documentation
references. It does not assume or invent any upstream Strata flags, live
endpoints, private local paths, or credentials.

Related sections in `MODELS.md`:

- [Offline synthetic hardware dry run](MODELS.md#offline-synthetic-hardware-dry-run)
- [Worked offline build record](MODELS.md#worked-offline-build-record)
- [Synthetic native and Nix output selection](MODELS.md#synthetic-native-and-nix-output-selection)

## Keeping target compatibility separate from builder location

Record target compatibility and builder execution location as two separate
fields. Never infer one from the other.

| Dimension | Question it answers | Examples of evidence | What it does **not** prove |
| --- | --- | --- | --- |
| Target compatibility | Can the output run on the intended device? | Architecture, shared CPU flags, ABI, upstream target support, memory budget, accelerator placement from [MODELS.md](MODELS.md#offline-synthetic-hardware-dry-run) | Whether the compiler or Nix builder executed locally |
| Builder location | Where did every build step and nested step execute? | Intended local policy, effective compiler wrapper or Nix builder config, per-step execution location evidence | Whether the target architecture, memory limit, or backend is compatible or supported |

A build that runs 100% locally can still target an incompatible or unverified
architecture. Conversely, a build targeting a supported local `x86_64` or
`aarch64` host can still delegate compilation to a remote builder.

## Comparing intended policy with effective configuration and build records

Compare three local records before treating a build as locally executed:

1. **Intended execution policy** written by the operator before the build:
   `execution_policy` is `local_only`, `allow_remote_builders` is `false`, and
   `require_step_location_evidence` is `true`.
2. **Supplied effective configuration** obtained from local files (for example
   a compiler wrapper configuration or a separate Nix builder configuration
   record), without querying a live daemon.
3. **Build step records** listing every declared step and any nested `steps`.
   Each step records `id`, `kind`, `execution_location` (`local`, `remote`, or
   `unknown`), `evidence_status` (`present` or `missing`), `evidence_ref`
   (placeholder reference when present), and optional nested `steps`.

Evaluate the records in this order across the effective configuration and
**every** step at every nesting depth:

1. If the optional Nix path records `availability: "Nix unavailable"`, the
   decision is `nix-unavailable-use-native`. Follow the native path and evaluate
   its own build record and fresh checks.
2. If the optional Nix path records `availability: "offline input missing"`,
   the decision is `stop-nix-path`. This is distinct from `Nix unavailable`; do
   not substitute inputs or fetch from a network.
3. If the supplied effective configuration sets
   `remote_builders_configured: true`, **or** any declared step (top-level or
   nested) has `execution_location: "remote"`, the decision is
   `deny-remote-delegation`.
4. If the effective configuration is not `present`, **or** any declared step
   (top-level or nested) has `evidence_status != "present"`, is missing a
   non-empty `evidence_ref`, or has `execution_location: "unknown"`, the
   decision is `hold-unknown-location`.
5. Only when local inputs are complete, the output digest matches its pin, the
   effective configuration is `present` with `remote_builders_configured: false`,
   and every step at every depth has `evidence_status: "present"`, a non-empty
   `evidence_ref`, and `execution_location: "local"` is the decision
   `local-only-verified`.

Keep `target_compatibility` (`provisional`, `verified`, `incompatible`, or
`unknown`) separate from `expected_decision` so a target-compatibility change
never masks a remote or unknown builder location, and a verified local builder
never upgrades an unverified or incompatible target.

## Walkthrough 1: Native compiler wrapper (`x86_64` synthetic inventory)

Start from the first synthetic inventory in
[MODELS.md](MODELS.md#offline-synthetic-hardware-dry-run): Linux `x86_64`,
shared `avx2` and `sse4_2` CPU flags, and `effective_available_bytes: null`.
That inventory makes `x86_64` a **provisional** native target to research; it
does not verify upstream Strata support, memory affordability, or build
location.

| Record field | Native compiler wrapper placeholder |
| --- | --- |
| Instructions | `<local-native-build-instructions-at-source-revision>` |
| Target | `<synthetic-x86-target-triple>` (provisional) |
| Wrapper config | `<local-native-wrapper-config-record>` |
| Input inventory | `<complete-local-input-inventory-ref>` |
| Output pin | `<synthetic-output-native-and-sha256>` |
| Step evidence | `<per-step-execution-location-log-ref>` |

A native compiler wrapper (`<native-compiler-wrapper>`) may appear local at the
top level while delegating a nested step such as object compilation or code
generation to a remote helper or build farm. Walking through every nested step
catches the difference between:

- All nested steps verified `local` with present evidence ->
  `local-only-verified`.
- A nested step changed to `remote` even though the input inventory is complete
  and the output digest matches -> `deny-remote-delegation`.
- A nested step losing its evidence or reporting `unknown` ->
  `hold-unknown-location`.

## Walkthrough 2: Optional Nix build with separate builder configuration (`aarch64` synthetic inventory)

Start from the second synthetic inventory in
[MODELS.md](MODELS.md#offline-synthetic-hardware-dry-run): Linux `aarch64`,
shared `asimd` and `neon` CPU flags, inaccessible memory and cgroup files, and
overlapping Intel PCI/DRM counts. That inventory makes `aarch64` a
**provisional** target to research; memory affordability and accelerator
placement remain unknown.

| Record field | Optional Nix build placeholder |
| --- | --- |
| Instructions | `<local-nix-build-instructions-at-source-revision>` |
| Target | `<synthetic-aarch64-target-triple>` (provisional) |
| Builder config | `<local-nix-builder-config-record>` (separate from build record) |
| Input inventory | `<flake-lock-and-all-local-input-digests>` |
| Output pin | `<synthetic-output-nix-and-sha256>` |
| Step evidence | `<per-derivation-execution-location-log-ref>` |

An optional Nix build keeps its **builder configuration** separate from the
source revision, flake lock, and output digest. Do not query a Nix daemon to
inspect live settings; compare the intended local policy against the supplied
builder configuration record and per-step build record:

- If Nix is absent or the pinned source instructions do not support it, record
  `Nix unavailable` -> `nix-unavailable-use-native` and fall back to the native
  path (which still requires its own fresh checks).
- If Nix is present but a locked input is missing from the offline store,
  record `offline input missing` -> `stop-nix-path`. Do not fetch or substitute
  inputs.
- If the separate builder configuration enables remote builders, even when the
  top-level build wrapper reports `local` and the output digest matches, the
  decision is `deny-remote-delegation`.
- If the separate builder configuration is missing or any nested derivation
  step lacks execution-location evidence, the decision is
  `hold-unknown-location`.
- Only when the separate builder configuration is present with remote builders
  disabled and every nested step has verified `local` evidence is the decision
  `local-only-verified`.

## Worked synthetic execution-location examples

The JSON block below is synthetic worksheet data only. It executes nothing and
does not establish any Strata flag, target support, memory budget, or live
builder state. The companion test reads this block directly, independently
walks every nested step, and checks what happens when a nested step changes
location or loses evidence.

```json
{
  "policy": {
    "execution_policy": "local_only",
    "allow_remote_builders": false,
    "require_step_location_evidence": true
  },
  "inventories": {
    "synthetic_x86_64": {
      "os": "linux",
      "architecture": "x86_64",
      "cpu_features": ["avx2", "sse4_2"],
      "effective_available_bytes": null,
      "provisional_target": "x86_64",
      "source_ref": "MODELS.md#offline-synthetic-hardware-dry-run"
    },
    "synthetic_aarch64": {
      "os": "linux",
      "architecture": "aarch64",
      "cpu_features": ["asimd", "neon"],
      "effective_available_bytes": null,
      "provisional_target": "aarch64",
      "source_ref": "MODELS.md#offline-synthetic-hardware-dry-run"
    }
  },
  "cases": {
    "native_local_verified": {
      "inventory": "synthetic_x86_64",
      "path": "native",
      "availability": "available",
      "input_inventory_complete": true,
      "output_digest_match": true,
      "effective_config_status": "present",
      "effective_config_ref": "<local-native-wrapper-config-local>",
      "remote_builders_configured": false,
      "target_compatibility": "provisional",
      "steps": [
        {
          "id": "wrapper-entry",
          "kind": "compiler-wrapper",
          "execution_location": "local",
          "evidence_status": "present",
          "evidence_ref": "<evidence-wrapper-entry-local>",
          "steps": [
            {
              "id": "compile-obj",
              "kind": "compile",
              "execution_location": "local",
              "evidence_status": "present",
              "evidence_ref": "<evidence-compile-obj-local>"
            },
            {
              "id": "link-bin",
              "kind": "link",
              "execution_location": "local",
              "evidence_status": "present",
              "evidence_ref": "<evidence-link-bin-local>"
            }
          ]
        }
      ],
      "expected_decision": "local-only-verified"
    },
    "native_delegated_nested_step": {
      "inventory": "synthetic_x86_64",
      "path": "native",
      "availability": "available",
      "input_inventory_complete": true,
      "output_digest_match": true,
      "effective_config_status": "present",
      "effective_config_ref": "<local-native-wrapper-config-delegating>",
      "remote_builders_configured": false,
      "target_compatibility": "provisional",
      "steps": [
        {
          "id": "wrapper-entry",
          "kind": "compiler-wrapper",
          "execution_location": "local",
          "evidence_status": "present",
          "evidence_ref": "<evidence-wrapper-entry-local>",
          "steps": [
            {
              "id": "compile-obj",
              "kind": "compile",
              "execution_location": "remote",
              "evidence_status": "present",
              "evidence_ref": "<evidence-compile-obj-remote-builder>"
            },
            {
              "id": "link-bin",
              "kind": "link",
              "execution_location": "local",
              "evidence_status": "present",
              "evidence_ref": "<evidence-link-bin-local>"
            }
          ]
        }
      ],
      "expected_decision": "deny-remote-delegation"
    },
    "native_unknown_nested_evidence": {
      "inventory": "synthetic_x86_64",
      "path": "native",
      "availability": "available",
      "input_inventory_complete": true,
      "output_digest_match": true,
      "effective_config_status": "present",
      "effective_config_ref": "<local-native-wrapper-config-local>",
      "remote_builders_configured": false,
      "target_compatibility": "provisional",
      "steps": [
        {
          "id": "wrapper-entry",
          "kind": "compiler-wrapper",
          "execution_location": "local",
          "evidence_status": "present",
          "evidence_ref": "<evidence-wrapper-entry-local>",
          "steps": [
            {
              "id": "codegen",
              "kind": "compile",
              "execution_location": "unknown",
              "evidence_status": "missing",
              "evidence_ref": ""
            },
            {
              "id": "link-bin",
              "kind": "link",
              "execution_location": "local",
              "evidence_status": "present",
              "evidence_ref": "<evidence-link-bin-local>"
            }
          ]
        }
      ],
      "expected_decision": "hold-unknown-location"
    },
    "nix_local_verified": {
      "inventory": "synthetic_aarch64",
      "path": "nix",
      "availability": "available",
      "input_inventory_complete": true,
      "output_digest_match": true,
      "effective_config_status": "present",
      "effective_config_ref": "<local-nix-builder-config-local>",
      "remote_builders_configured": false,
      "target_compatibility": "provisional",
      "steps": [
        {
          "id": "nix-eval",
          "kind": "nix-evaluate",
          "execution_location": "local",
          "evidence_status": "present",
          "evidence_ref": "<evidence-nix-eval-local>",
          "steps": [
            {
              "id": "derivation-build",
              "kind": "nix-derivation",
              "execution_location": "local",
              "evidence_status": "present",
              "evidence_ref": "<evidence-derivation-build-local>"
            }
          ]
        }
      ],
      "expected_decision": "local-only-verified"
    },
    "nix_remote_builder_config": {
      "inventory": "synthetic_aarch64",
      "path": "nix",
      "availability": "available",
      "input_inventory_complete": true,
      "output_digest_match": true,
      "effective_config_status": "present",
      "effective_config_ref": "<local-nix-builder-config-remote-enabled>",
      "remote_builders_configured": true,
      "target_compatibility": "provisional",
      "steps": [
        {
          "id": "nix-eval",
          "kind": "nix-evaluate",
          "execution_location": "local",
          "evidence_status": "present",
          "evidence_ref": "<evidence-nix-eval-local>",
          "steps": [
            {
              "id": "derivation-build",
              "kind": "nix-derivation",
              "execution_location": "local",
              "evidence_status": "present",
              "evidence_ref": "<evidence-derivation-build-local>"
            }
          ]
        }
      ],
      "expected_decision": "deny-remote-delegation"
    },
    "nix_unknown_builder_config": {
      "inventory": "synthetic_aarch64",
      "path": "nix",
      "availability": "available",
      "input_inventory_complete": true,
      "output_digest_match": true,
      "effective_config_status": "missing",
      "effective_config_ref": "",
      "remote_builders_configured": null,
      "target_compatibility": "provisional",
      "steps": [
        {
          "id": "nix-eval",
          "kind": "nix-evaluate",
          "execution_location": "local",
          "evidence_status": "present",
          "evidence_ref": "<evidence-nix-eval-local>",
          "steps": [
            {
              "id": "derivation-build",
              "kind": "nix-derivation",
              "execution_location": "unknown",
              "evidence_status": "missing",
              "evidence_ref": ""
            }
          ]
        }
      ],
      "expected_decision": "hold-unknown-location"
    },
    "nix_unavailable_fallback": {
      "inventory": "synthetic_aarch64",
      "path": "nix",
      "availability": "Nix unavailable",
      "input_inventory_complete": false,
      "output_digest_match": false,
      "effective_config_status": "missing",
      "effective_config_ref": "",
      "remote_builders_configured": null,
      "target_compatibility": "provisional",
      "steps": [],
      "expected_decision": "nix-unavailable-use-native"
    },
    "nix_missing_locked_inputs": {
      "inventory": "synthetic_aarch64",
      "path": "nix",
      "availability": "offline input missing",
      "input_inventory_complete": false,
      "output_digest_match": false,
      "effective_config_status": "present",
      "effective_config_ref": "<local-nix-builder-config-local>",
      "remote_builders_configured": false,
      "target_compatibility": "provisional",
      "steps": [],
      "expected_decision": "stop-nix-path"
    },
    "native_local_incompatible_target": {
      "inventory": "synthetic_x86_64",
      "path": "native",
      "availability": "available",
      "input_inventory_complete": true,
      "output_digest_match": true,
      "effective_config_status": "present",
      "effective_config_ref": "<local-native-wrapper-config-local>",
      "remote_builders_configured": false,
      "target_compatibility": "incompatible",
      "steps": [
        {
          "id": "wrapper-entry",
          "kind": "compiler-wrapper",
          "execution_location": "local",
          "evidence_status": "present",
          "evidence_ref": "<evidence-wrapper-entry-local>",
          "steps": [
            {
              "id": "compile-obj",
              "kind": "compile",
              "execution_location": "local",
              "evidence_status": "present",
              "evidence_ref": "<evidence-compile-obj-local>"
            }
          ]
        }
      ],
      "expected_decision": "local-only-verified"
    }
  }
}
```

## Verification and test reference

From the repository root, run the offline companion tests with the standard
library test runner:

```sh
python3.13 -B -m unittest discover -s openclaw/skills/tests -p 'test_strata_build_location.py' -v
```

These tests verify only the worked synthetic records and decision rules in this
companion. They do not run a compiler, query a daemon, change settings, fetch
inputs, or establish live host readiness.
