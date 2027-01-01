# Strata build-time helper architecture worksheet

This is a companion offline worksheet for the [Strata preparation worksheet](MODELS.md#strata-preparation-worksheet) in `MODELS.md`. It covers moving a prepared source bundle between the two synthetic Linux architectures used in that dry run: `x86_64` and `aarch64`.

It does **not** run any build-time helper, install software, download artifacts, contact a service, or assume that upstream Strata requires a particular generator. Upstream Strata support, build flags, and generator requirements remain `unknown` unless independently established by upstream documentation for the pinned revision.

Keep live endpoints, private local paths, credentials, and machine identifiers out of shared notes. Use placeholders in every record you share.

## Why a native build can still fail offline

Even when the source revision, target triple, model pins, and final target binary plan match the destination machine, a native build can still fail offline if a **bundled build-time generator** (a helper executable or script run during the build) was prepared for the other architecture.

A host architecture mismatch in a build-time helper cannot be fixed by confirming the target binary's architecture or digest. Before using a relocated source bundle, classify every bundled artifact by its role and check execution metadata independently from the final target.

## Distinguish the three artifact roles

| Role identifier | What it is | Where it runs | What must be verified |
| --- | --- | --- | --- |
| `build_time_helper` | An executable or script that runs during the build to produce intermediate output. | Build host (not the target). | Build-host OS and architecture, execution requirements, helper revision, toolchain revision, and independent helper pin. |
| `generated_data` | Inert data emitted by a helper from pinned local inputs. | Never executed. | Input bytes and pin, output bytes and pin, producing helper revision, and producing build-host architecture. |
| `final_target_binary` | The compiled output intended to run on the target machine. | Target machine. | Target OS and architecture, build record, options, help output, and independent target pin. |

## Record template (placeholders)

Replace each placeholder privately from local files and independent records before reviewing a relocated bundle. A matching SHA-256 establishes byte equality only; it does not prove authorship or upstream support.

| Item | Placeholder value | Independent record / pin |
| --- | --- | --- |
| Source bundle | `<source-revision>` | `<independent-source-pin>` |
| Helper revision | `<helper-revision>` | `<independent-helper-pin>` |
| Toolchain | `<toolchain-revision>` | `<independent-toolchain-record>` |
| Execution requirements | `<execution-requirements>` | `<build-host-os-and-arch-record>` |
| Generated output | `<generated-output-id>` | `<independent-generated-pin>` |
| Generator inputs | `<generator-input-revisions>` | `<independent-input-pins>` |
| Target binary | `<target-binary-id>` | `<independent-target-pin>` |
| Upstream support | `unknown` | `<upstream-evidence-at-source-revision-or-unknown>` |

## Decision rules for relocated bundles

Evaluate every case against the destination build host without executing the bundled helper:

1. Keep upstream support explicitly `unknown` unless upstream evidence for the pinned revision establishes it.
2. Keep `build_time_helper`, `generated_data`, and `final_target_binary` roles distinct.
3. Require build-host OS, build-host architecture, and execution requirements for the helper. If any of these are missing, record `hold_missing_execution_metadata`.
4. Verify the inert bytes of the generator inputs, generated output, and target binary against their independent pins, and confirm that the generated output records the helper revision and build-host architecture that produced it.
5. If the helper targets a different OS or architecture than the destination build host, record `hold_foreign_helper` even when the final target binary matches the destination machine. Do not run the foreign helper.
6. When regenerating from pinned local inputs on the destination host, record the rebuilt helper revision and digest separately from the discarded foreign helper, verify the input and output bindings, and keep upstream support `unknown`.

### Worked example 1: x86_64 to aarch64 bundle move

This synthetic example moves a prepared source bundle from `linux`/`x86_64` to `linux`/`aarch64`. All byte strings are inert fixtures; their SHA-256 digests are fixed so checks can be reproduced offline without running any helper or contacting any service.

```json
{
  "direction": "x86_64-to-aarch64",
  "from_arch": "x86_64",
  "to_arch": "aarch64",
  "upstream_support": "unknown",
  "roles": [
    "build_time_helper",
    "generated_data",
    "final_target_binary"
  ],
  "intended_pins": {
    "source_revision": "<source-revision>",
    "toolchain": "<toolchain-revision>",
    "input_sha256": "83024f3b1bcd571ec22442dd2e7ec4686423b6b5e293e0dc588401d400856cfd",
    "native_helper_sha256": "1f6a4e2f25a276b780a57031085d83425cdff68233ed9e11137faa29089f06a9",
    "regenerated_helper_sha256": "d03ae8567f70530780441ca4bedbe6131b8617ec3b7c6cb3dcb6ec70a628d53f",
    "generated_sha256": "b6a800e2b401c31e13aedb7dba9ac4793f0d8ece10b626306ad8da0951f8e418",
    "target_sha256": "da31e4daa03c422ef92fcc09bfc36925c27a5f772025f22d9f92a90f594ae16d"
  },
  "cases": {
    "matching_native_helper": {
      "source_revision": "<source-revision>",
      "toolchain": "<toolchain-revision>",
      "build_host_os": "linux",
      "build_host_arch": "aarch64",
      "target_os": "linux",
      "target_arch": "aarch64",
      "upstream_support": "unknown",
      "execute_bundled_helper": false,
      "regenerated_from_pinned_inputs": false,
      "helper": {
        "role": "build_time_helper",
        "revision": "<helper-revision>",
        "os": "linux",
        "arch": "aarch64",
        "execution_requirements": "<execution-requirements>",
        "bytes_text": "inert-helper-aarch64-r1\n",
        "sha256": "1f6a4e2f25a276b780a57031085d83425cdff68233ed9e11137faa29089f06a9"
      },
      "generated_output": {
        "role": "generated_data",
        "id": "<generated-output-id>",
        "input_bytes_text": "inert-gen-input-x2a-r1\n",
        "input_sha256": "83024f3b1bcd571ec22442dd2e7ec4686423b6b5e293e0dc588401d400856cfd",
        "produced_by_helper_revision": "<helper-revision>",
        "produced_on_arch": "aarch64",
        "bytes_text": "inert-generated-data-x2a-v1\n",
        "sha256": "b6a800e2b401c31e13aedb7dba9ac4793f0d8ece10b626306ad8da0951f8e418"
      },
      "target_binary": {
        "role": "final_target_binary",
        "os": "linux",
        "arch": "aarch64",
        "bytes_text": "inert-target-binary-aarch64-v1\n",
        "sha256": "da31e4daa03c422ef92fcc09bfc36925c27a5f772025f22d9f92a90f594ae16d"
      },
      "decision": "proceed_to_offline_review"
    },
    "foreign_helper_correct_target": {
      "source_revision": "<source-revision>",
      "toolchain": "<toolchain-revision>",
      "build_host_os": "linux",
      "build_host_arch": "aarch64",
      "target_os": "linux",
      "target_arch": "aarch64",
      "upstream_support": "unknown",
      "execute_bundled_helper": false,
      "regenerated_from_pinned_inputs": false,
      "helper": {
        "role": "build_time_helper",
        "revision": "<helper-revision>",
        "os": "linux",
        "arch": "x86_64",
        "execution_requirements": "<execution-requirements>",
        "bytes_text": "inert-helper-x86_64-r1\n",
        "sha256": "452ce30fdafd77ca7ea4a838abd80c225df4f4579c740ccfbcd286dc5381bf67"
      },
      "generated_output": {
        "role": "generated_data",
        "id": "<generated-output-id>",
        "input_bytes_text": "inert-gen-input-x2a-r1\n",
        "input_sha256": "83024f3b1bcd571ec22442dd2e7ec4686423b6b5e293e0dc588401d400856cfd",
        "produced_by_helper_revision": "<helper-revision>",
        "produced_on_arch": "aarch64",
        "bytes_text": "inert-generated-data-x2a-v1\n",
        "sha256": "b6a800e2b401c31e13aedb7dba9ac4793f0d8ece10b626306ad8da0951f8e418"
      },
      "target_binary": {
        "role": "final_target_binary",
        "os": "linux",
        "arch": "aarch64",
        "bytes_text": "inert-target-binary-aarch64-v1\n",
        "sha256": "da31e4daa03c422ef92fcc09bfc36925c27a5f772025f22d9f92a90f594ae16d"
      },
      "decision": "hold_foreign_helper"
    },
    "missing_execution_metadata": {
      "source_revision": "<source-revision>",
      "toolchain": "<toolchain-revision>",
      "build_host_os": "linux",
      "build_host_arch": "aarch64",
      "target_os": "linux",
      "target_arch": "aarch64",
      "upstream_support": "unknown",
      "execute_bundled_helper": false,
      "regenerated_from_pinned_inputs": false,
      "helper": {
        "role": "build_time_helper",
        "revision": "<helper-revision>",
        "os": "linux",
        "arch": "aarch64",
        "execution_requirements": null,
        "bytes_text": "inert-helper-aarch64-r1\n",
        "sha256": "1f6a4e2f25a276b780a57031085d83425cdff68233ed9e11137faa29089f06a9"
      },
      "generated_output": {
        "role": "generated_data",
        "id": "<generated-output-id>",
        "input_bytes_text": "inert-gen-input-x2a-r1\n",
        "input_sha256": "83024f3b1bcd571ec22442dd2e7ec4686423b6b5e293e0dc588401d400856cfd",
        "produced_by_helper_revision": "<helper-revision>",
        "produced_on_arch": "aarch64",
        "bytes_text": "inert-generated-data-x2a-v1\n",
        "sha256": "b6a800e2b401c31e13aedb7dba9ac4793f0d8ece10b626306ad8da0951f8e418"
      },
      "target_binary": {
        "role": "final_target_binary",
        "os": "linux",
        "arch": "aarch64",
        "bytes_text": "inert-target-binary-aarch64-v1\n",
        "sha256": "da31e4daa03c422ef92fcc09bfc36925c27a5f772025f22d9f92a90f594ae16d"
      },
      "decision": "hold_missing_execution_metadata"
    },
    "regeneration_from_pinned_local_inputs": {
      "source_revision": "<source-revision>",
      "toolchain": "<toolchain-revision>",
      "build_host_os": "linux",
      "build_host_arch": "aarch64",
      "target_os": "linux",
      "target_arch": "aarch64",
      "upstream_support": "unknown",
      "execute_bundled_helper": false,
      "regenerated_from_pinned_inputs": true,
      "helper": {
        "role": "build_time_helper",
        "revision": "<helper-revision>",
        "os": "linux",
        "arch": "aarch64",
        "execution_requirements": "<execution-requirements>",
        "bytes_text": "inert-helper-rebuilt-aarch64-r1\n",
        "sha256": "d03ae8567f70530780441ca4bedbe6131b8617ec3b7c6cb3dcb6ec70a628d53f"
      },
      "generated_output": {
        "role": "generated_data",
        "id": "<generated-output-id>",
        "input_bytes_text": "inert-gen-input-x2a-r1\n",
        "input_sha256": "83024f3b1bcd571ec22442dd2e7ec4686423b6b5e293e0dc588401d400856cfd",
        "produced_by_helper_revision": "<helper-revision>",
        "produced_on_arch": "aarch64",
        "bytes_text": "inert-generated-data-x2a-v1\n",
        "sha256": "b6a800e2b401c31e13aedb7dba9ac4793f0d8ece10b626306ad8da0951f8e418"
      },
      "target_binary": {
        "role": "final_target_binary",
        "os": "linux",
        "arch": "aarch64",
        "bytes_text": "inert-target-binary-aarch64-v1\n",
        "sha256": "da31e4daa03c422ef92fcc09bfc36925c27a5f772025f22d9f92a90f594ae16d"
      },
      "decision": "regenerated_binding_consistent"
    }
  }
}
```

In this direction, a foreign `x86_64` helper is held even though the `aarch64` target binary matches its independent pin. Missing execution metadata also holds. Only a matching native helper or a separately rebuilt helper bound to pinned local inputs proceeds to offline review, and upstream support remains `unknown` in every case.

### Worked example 2: aarch64 to x86_64 bundle move

This synthetic example covers the reverse move from `linux`/`aarch64` to `linux`/`x86_64` with its own inert fixtures and independent SHA-256 pins.

```json
{
  "direction": "aarch64-to-x86_64",
  "from_arch": "aarch64",
  "to_arch": "x86_64",
  "upstream_support": "unknown",
  "roles": [
    "build_time_helper",
    "generated_data",
    "final_target_binary"
  ],
  "intended_pins": {
    "source_revision": "<source-revision>",
    "toolchain": "<toolchain-revision>",
    "input_sha256": "df7e816b5d8ddaad8468c369d22f7d0e947a0ad1e79f92ea719e1929557cd32d",
    "native_helper_sha256": "da5c0787acc2bb3dd22931bb47a518222ed6bddf44594088d6daa11f82d11141",
    "regenerated_helper_sha256": "2a8cd5f8ea8751a3577dd0b113d75c04ef827bac8cae65016cbeef59772d5ee7",
    "generated_sha256": "255b5a9ade71d4b6487442e428f92197dd3eb71739ab4db74040ead4bafac0b0",
    "target_sha256": "a3c910d3396d0bb5e6bbfd4d22d94387243b81304906e03aaa50534a723a463a"
  },
  "cases": {
    "matching_native_helper": {
      "source_revision": "<source-revision>",
      "toolchain": "<toolchain-revision>",
      "build_host_os": "linux",
      "build_host_arch": "x86_64",
      "target_os": "linux",
      "target_arch": "x86_64",
      "upstream_support": "unknown",
      "execute_bundled_helper": false,
      "regenerated_from_pinned_inputs": false,
      "helper": {
        "role": "build_time_helper",
        "revision": "<helper-revision>",
        "os": "linux",
        "arch": "x86_64",
        "execution_requirements": "<execution-requirements>",
        "bytes_text": "inert-helper-x86_64-r2\n",
        "sha256": "da5c0787acc2bb3dd22931bb47a518222ed6bddf44594088d6daa11f82d11141"
      },
      "generated_output": {
        "role": "generated_data",
        "id": "<generated-output-id>",
        "input_bytes_text": "inert-gen-input-a2x-r1\n",
        "input_sha256": "df7e816b5d8ddaad8468c369d22f7d0e947a0ad1e79f92ea719e1929557cd32d",
        "produced_by_helper_revision": "<helper-revision>",
        "produced_on_arch": "x86_64",
        "bytes_text": "inert-generated-data-a2x-v1\n",
        "sha256": "255b5a9ade71d4b6487442e428f92197dd3eb71739ab4db74040ead4bafac0b0"
      },
      "target_binary": {
        "role": "final_target_binary",
        "os": "linux",
        "arch": "x86_64",
        "bytes_text": "inert-target-binary-x86_64-v1\n",
        "sha256": "a3c910d3396d0bb5e6bbfd4d22d94387243b81304906e03aaa50534a723a463a"
      },
      "decision": "proceed_to_offline_review"
    },
    "foreign_helper_correct_target": {
      "source_revision": "<source-revision>",
      "toolchain": "<toolchain-revision>",
      "build_host_os": "linux",
      "build_host_arch": "x86_64",
      "target_os": "linux",
      "target_arch": "x86_64",
      "upstream_support": "unknown",
      "execute_bundled_helper": false,
      "regenerated_from_pinned_inputs": false,
      "helper": {
        "role": "build_time_helper",
        "revision": "<helper-revision>",
        "os": "linux",
        "arch": "aarch64",
        "execution_requirements": "<execution-requirements>",
        "bytes_text": "inert-helper-aarch64-r2\n",
        "sha256": "6bb1d98f8cd95d0fd907d534742247c963691e4571701b1d4a454f2085b3948b"
      },
      "generated_output": {
        "role": "generated_data",
        "id": "<generated-output-id>",
        "input_bytes_text": "inert-gen-input-a2x-r1\n",
        "input_sha256": "df7e816b5d8ddaad8468c369d22f7d0e947a0ad1e79f92ea719e1929557cd32d",
        "produced_by_helper_revision": "<helper-revision>",
        "produced_on_arch": "x86_64",
        "bytes_text": "inert-generated-data-a2x-v1\n",
        "sha256": "255b5a9ade71d4b6487442e428f92197dd3eb71739ab4db74040ead4bafac0b0"
      },
      "target_binary": {
        "role": "final_target_binary",
        "os": "linux",
        "arch": "x86_64",
        "bytes_text": "inert-target-binary-x86_64-v1\n",
        "sha256": "a3c910d3396d0bb5e6bbfd4d22d94387243b81304906e03aaa50534a723a463a"
      },
      "decision": "hold_foreign_helper"
    },
    "missing_execution_metadata": {
      "source_revision": "<source-revision>",
      "toolchain": "<toolchain-revision>",
      "build_host_os": "linux",
      "build_host_arch": "x86_64",
      "target_os": "linux",
      "target_arch": "x86_64",
      "upstream_support": "unknown",
      "execute_bundled_helper": false,
      "regenerated_from_pinned_inputs": false,
      "helper": {
        "role": "build_time_helper",
        "revision": "<helper-revision>",
        "os": "linux",
        "arch": "x86_64",
        "execution_requirements": null,
        "bytes_text": "inert-helper-x86_64-r2\n",
        "sha256": "da5c0787acc2bb3dd22931bb47a518222ed6bddf44594088d6daa11f82d11141"
      },
      "generated_output": {
        "role": "generated_data",
        "id": "<generated-output-id>",
        "input_bytes_text": "inert-gen-input-a2x-r1\n",
        "input_sha256": "df7e816b5d8ddaad8468c369d22f7d0e947a0ad1e79f92ea719e1929557cd32d",
        "produced_by_helper_revision": "<helper-revision>",
        "produced_on_arch": "x86_64",
        "bytes_text": "inert-generated-data-a2x-v1\n",
        "sha256": "255b5a9ade71d4b6487442e428f92197dd3eb71739ab4db74040ead4bafac0b0"
      },
      "target_binary": {
        "role": "final_target_binary",
        "os": "linux",
        "arch": "x86_64",
        "bytes_text": "inert-target-binary-x86_64-v1\n",
        "sha256": "a3c910d3396d0bb5e6bbfd4d22d94387243b81304906e03aaa50534a723a463a"
      },
      "decision": "hold_missing_execution_metadata"
    },
    "regeneration_from_pinned_local_inputs": {
      "source_revision": "<source-revision>",
      "toolchain": "<toolchain-revision>",
      "build_host_os": "linux",
      "build_host_arch": "x86_64",
      "target_os": "linux",
      "target_arch": "x86_64",
      "upstream_support": "unknown",
      "execute_bundled_helper": false,
      "regenerated_from_pinned_inputs": true,
      "helper": {
        "role": "build_time_helper",
        "revision": "<helper-revision>",
        "os": "linux",
        "arch": "x86_64",
        "execution_requirements": "<execution-requirements>",
        "bytes_text": "inert-helper-rebuilt-x86_64-r2\n",
        "sha256": "2a8cd5f8ea8751a3577dd0b113d75c04ef827bac8cae65016cbeef59772d5ee7"
      },
      "generated_output": {
        "role": "generated_data",
        "id": "<generated-output-id>",
        "input_bytes_text": "inert-gen-input-a2x-r1\n",
        "input_sha256": "df7e816b5d8ddaad8468c369d22f7d0e947a0ad1e79f92ea719e1929557cd32d",
        "produced_by_helper_revision": "<helper-revision>",
        "produced_on_arch": "x86_64",
        "bytes_text": "inert-generated-data-a2x-v1\n",
        "sha256": "255b5a9ade71d4b6487442e428f92197dd3eb71739ab4db74040ead4bafac0b0"
      },
      "target_binary": {
        "role": "final_target_binary",
        "os": "linux",
        "arch": "x86_64",
        "bytes_text": "inert-target-binary-x86_64-v1\n",
        "sha256": "a3c910d3396d0bb5e6bbfd4d22d94387243b81304906e03aaa50534a723a463a"
      },
      "decision": "regenerated_binding_consistent"
    }
  }
}
```

## Limits

- These checks validate inert fixture bytes and metadata consistency only; they do not prove that any helper runs, that generated data is semantically valid, or that upstream Strata supports either architecture or requires any build-time generator.
- Re-verify the destination host's hardware inventory, effective memory budget, local toolchain, and upstream build instructions independently before any authorized build or service run.
