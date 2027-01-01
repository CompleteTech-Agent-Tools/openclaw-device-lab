# Optional Nix offline rebuild paper check (synthetic)

This walkthrough extends the optional Nix preparation section of
[MODELS.md](MODELS.md#strata-preparation-worksheet) with a paper check for
rebuilding offline from an empty output location. It uses invented labels and
synthetic records only. It does **not** invoke Nix, fetch sources, run a
build, install software, or claim upstream Strata support for Nix, `x86_64`,
or `aarch64`.

## Why an installed runtime is not enough

A complete installed executable can still lack the sources, build-time
generators, and transitive inputs needed to recreate it from an empty output
location. An installed runtime record answers what bytes are present to run;
this paper check asks whether every transitive build input required for a
selected target is available offline and matches its independent pin.

Before recording a pass for this paper check:

1. Start from the selected target output, not from the prior executable.
2. Treat the output location as empty: nodes with `origin: "produced_locally"`
   are expected to be recreated, not already present.
3. Walk every dependency edge transitively and detect cycles before trusting
   any closure.
4. Require every reachable node with `origin: "verified_input"` to be
   available offline with `observed_revision == pinned_revision` and
   `digest_status == "match"`.
5. Ignore nodes that are unreachable from the selected target: an unrelated
   unavailable target does not block rebuilding the selected target.

A pass here only means the paper check of the declared synthetic graph is
complete. Hardware support, memory fit, capability verification, and live
service checks remain separate prerequisites from
[MODELS.md](MODELS.md#strata-preparation-worksheet).

## Synthetic dependency graph

The two target outputs correspond to the two provisional inventories from the
offline synthetic hardware dry run in
[MODELS.md](MODELS.md#offline-synthetic-hardware-dry-run):

- `target-x86_64` maps to the synthetic `x86_64` inventory (target to
  investigate; 8K decision on hold because effective available memory is
  unknown).
- `target-aarch64` maps to the synthetic `aarch64` inventory (target to
  research; 8K decision on hold because memory and accelerator placement
  evidence are missing).

All names, revisions, and statuses below are synthetic placeholders.

```json
{
  "schema": "synthetic-build-input-check/1",
  "targets": {
    "target-x86_64": {
      "architecture": "x86_64",
      "inventory_ref": "<synthetic-x86-inventory>",
      "provisional_status": "investigate",
      "context_8k_status": "hold"
    },
    "target-aarch64": {
      "architecture": "aarch64",
      "inventory_ref": "<synthetic-arm-inventory>",
      "provisional_status": "research",
      "context_8k_status": "hold"
    }
  },
  "nodes": {
    "target-x86_64": {
      "role": "target_output",
      "origin": "produced_locally",
      "pinned_revision": "<synthetic-target-x86_64-r1>",
      "observed_revision": null,
      "digest_status": "not_built",
      "available": false,
      "depends_on": ["source-main", "shared-lib", "generator-tool", "x86_64-profile"]
    },
    "target-aarch64": {
      "role": "target_output",
      "origin": "produced_locally",
      "pinned_revision": "<synthetic-target-aarch64-r1>",
      "observed_revision": null,
      "digest_status": "not_built",
      "available": false,
      "depends_on": ["source-main", "shared-lib", "generator-tool", "aarch64-profile"]
    },
    "source-main": {
      "role": "pinned_source",
      "origin": "verified_input",
      "pinned_revision": "<synthetic-source-r1>",
      "observed_revision": "<synthetic-source-r1>",
      "digest_status": "match",
      "available": true,
      "depends_on": []
    },
    "shared-lib": {
      "role": "shared_dependency",
      "origin": "verified_input",
      "pinned_revision": "<synthetic-shared-r1>",
      "observed_revision": "<synthetic-shared-r1>",
      "digest_status": "match",
      "available": true,
      "depends_on": []
    },
    "generator-tool": {
      "role": "build_time_generator",
      "origin": "produced_locally",
      "pinned_revision": "<synthetic-generator-r1>",
      "observed_revision": null,
      "digest_status": "not_built",
      "available": false,
      "depends_on": ["generator-spec", "shared-lib"]
    },
    "generator-spec": {
      "role": "build_only_input",
      "origin": "verified_input",
      "pinned_revision": "<synthetic-generator-spec-r1>",
      "observed_revision": "<synthetic-generator-spec-r1>",
      "digest_status": "match",
      "available": true,
      "depends_on": []
    },
    "x86_64-profile": {
      "role": "target_input",
      "origin": "verified_input",
      "pinned_revision": "<synthetic-x86-profile-r1>",
      "observed_revision": "<synthetic-x86-profile-r1>",
      "digest_status": "match",
      "available": true,
      "depends_on": []
    },
    "aarch64-profile": {
      "role": "target_input",
      "origin": "verified_input",
      "pinned_revision": "<synthetic-arm-profile-r1>",
      "observed_revision": "<synthetic-arm-profile-r1>",
      "digest_status": "match",
      "available": true,
      "depends_on": []
    },
    "unrelated-target": {
      "role": "unrelated_output",
      "origin": "produced_locally",
      "pinned_revision": "<synthetic-unrelated-target-r1>",
      "observed_revision": null,
      "digest_status": "not_built",
      "available": false,
      "depends_on": ["unrelated-missing-input"]
    },
    "unrelated-missing-input": {
      "role": "unrelated_input",
      "origin": "verified_input",
      "pinned_revision": "<synthetic-unrelated-input-r1>",
      "observed_revision": null,
      "digest_status": "missing",
      "available": false,
      "depends_on": []
    }
  },
  "shared_inputs": ["source-main", "shared-lib", "generator-spec"],
  "expected_closures": {
    "target-x86_64": {
      "verified_inputs": ["generator-spec", "shared-lib", "source-main", "x86_64-profile"],
      "local_outputs": ["generator-tool", "target-x86_64"]
    },
    "target-aarch64": {
      "verified_inputs": ["aarch64-profile", "generator-spec", "shared-lib", "source-main"],
      "local_outputs": ["generator-tool", "target-aarch64"]
    }
  },
  "cases": {
    "empty_output_rebuild_ready": {
      "prior_executable_present": true,
      "overrides": {},
      "expected": {
        "target-x86_64": "paper-check-pass",
        "target-aarch64": "paper-check-pass"
      },
      "reason": "All reachable verified inputs are present and match their pins; local outputs are recreated from the empty output location, and unrelated-missing-input is unreachable."
    },
    "missing_build_only_leaf": {
      "prior_executable_present": true,
      "overrides": {
        "generator-spec": {
          "available": false,
          "observed_revision": null,
          "digest_status": "missing"
        }
      },
      "expected": {
        "target-x86_64": "stop-offline-input-missing",
        "target-aarch64": "stop-offline-input-missing"
      },
      "reason": "The prior executable exists, but the transitive build-only input generator-spec required by generator-tool is unavailable offline."
    },
    "wrong_revision": {
      "prior_executable_present": true,
      "overrides": {
        "shared-lib": {
          "observed_revision": "<synthetic-shared-r2>",
          "digest_status": "mismatch"
        }
      },
      "expected": {
        "target-x86_64": "stop-revision-mismatch",
        "target-aarch64": "stop-revision-mismatch"
      },
      "reason": "The shared dependency is present locally, but its observed revision differs from the pinned revision."
    },
    "cycle_in_generator": {
      "prior_executable_present": true,
      "overrides": {
        "generator-spec": {
          "depends_on": ["generator-tool"]
        }
      },
      "expected": {
        "target-x86_64": "stop-dependency-cycle",
        "target-aarch64": "stop-dependency-cycle"
      },
      "reason": "The build graph contains a cycle between generator-tool and generator-spec, so no valid offline rebuild order exists."
    },
    "unrelated_target_unavailable": {
      "prior_executable_present": false,
      "overrides": {
        "unrelated-target": {
          "available": false,
          "digest_status": "missing"
        },
        "unrelated-missing-input": {
          "available": false,
          "observed_revision": null,
          "digest_status": "missing"
        }
      },
      "expected": {
        "target-x86_64": "paper-check-pass",
        "target-aarch64": "paper-check-pass"
      },
      "reason": "Neither selected target depends on unrelated-target or unrelated-missing-input."
    }
  }
}
```

## Reading the outcomes

- **Already available verified inputs vs. local outputs.** `source-main`,
  `shared-lib`, `generator-spec`, `x86_64-profile`, and `aarch64-profile` are
  already-available verified inputs (`origin: "verified_input"`).
  `generator-tool`, `target-x86_64`, and `target-aarch64` are local outputs
  (`origin: "produced_locally"`). Starting from an empty output location does
  not fail just because a local output has `available: false` and
  `digest_status: "not_built"`.
- **Shared inputs.** `shared-lib` is reached both directly from each target
  output and indirectly through `generator-tool`. `source-main`, `shared-lib`,
  and `generator-spec` are shared across both `target-x86_64` and
  `target-aarch64`. Any missing or mismatched shared input blocks both targets.
- **Prior executable present, rebuild still blocked.** In
  `missing_build_only_leaf`, `wrong_revision`, and `cycle_in_generator`,
  `prior_executable_present` is `true`, yet both targets stop. Do not treat
  an existing executable as evidence that an offline rebuild can succeed.
- **Unrelated unavailable target.** In `unrelated_target_unavailable`,
  `unrelated-target` and its input `unrelated-missing-input` are unavailable,
  yet neither is reachable from `target-x86_64` or `target-aarch64`, so both
  selected targets still pass this paper check.
- **Scope reminder.** Keep private store paths, local source locations, and
  real revisions outside the repository. Do not replace a missing or
  mismatched input with a network fetch or a different revision.
