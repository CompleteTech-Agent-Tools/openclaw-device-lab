# CompleteTech LLC · Strata build-time reproducibility companion

**Innovation at Every Integration**

This standalone companion extends the
[Strata preparation worksheet](MODELS.md#strata-preparation-worksheet) and its
offline build record. It covers a reproducibility gap that remains even when
every declared source input matches its byte digest: identical source bytes can
arrive with different file timestamps, and builds can read wall-clock time
while producing outputs.

This guide is an **offline worksheet for an external operator**. It performs no
builds, changes no clocks, starts no services, and makes no claim that Strata
is installed, supported by this skill, or honors any particular environment
variable, build flag, or deterministic timestamp input.

## Scope and existing synthetic inventories

Use the same two synthetic hardware inventories from `MODELS.md` to keep build
checks anchored to a declared target. Neither inventory establishes upstream
Strata support, effective memory availability, or accelerator readiness.

First synthetic inventory (`x86_64`, provisional native target to investigate;
8K context decision on hold because `effective_available_bytes` is `null`):

```json
{
  "platform": {"os": "linux", "architecture": "x86_64", "supported": true},
  "cpu": {
    "logical_count": 8,
    "affinity_count": 4,
    "features": ["avx2", "sse4_2"],
    "visible_quota_cores": [3, 2],
    "quota_cores": null,
    "cgroup_status": "visible_only"
  },
  "memory": {
    "total_bytes": 8388608,
    "available_bytes": 4194304,
    "visible_cgroup_limit_bytes": 2500000,
    "visible_cgroup_headroom_bytes": 1000000,
    "effective_available_bytes": null,
    "address_limit_bytes": 6000000,
    "cgroup_status": "visible_only"
  },
  "gpu": {
    "pci": {"status": "unknown", "counts": null},
    "drm": {"status": "unknown", "counts": null},
    "backend_status": "not_checked"
  }
}
```

Second synthetic inventory (`aarch64`, provisional native target to research;
8K context decision on hold because memory and accelerator placement evidence
are missing; the Intel PCI and DRM entries are overlapping views):

```json
{
  "platform": {"os": "linux", "architecture": "aarch64", "supported": true},
  "cpu": {"affinity_count": 4, "features": ["asimd", "neon"]},
  "memory": {
    "total_bytes": null,
    "available_bytes": null,
    "visible_cgroup_limit_bytes": null,
    "visible_cgroup_headroom_bytes": null,
    "effective_available_bytes": null,
    "cgroup_status": "unknown"
  },
  "gpu": {
    "pci": {"status": "observed", "counts": {"nvidia": 0, "amd": 0, "intel": 1, "other": 0}},
    "drm": {"status": "observed", "counts": {"nvidia": 0, "amd": 0, "intel": 1, "other": 0}},
    "backend_status": "not_checked"
  }
}
```

## Placeholder build records

Reuse the placeholder build-record structure from `MODELS.md`. Keep each target
and build path paired with its own revision-specific instructions, toolchain,
dependency closure, options, and output pin.

| Record field | `x86_64` / `native-a` placeholder | `aarch64` / `nix-a` placeholder |
| --- | --- | --- |
| Source revision | `<synthetic-source-r1>` | `<synthetic-source-r1>` |
| Version | `<synthetic-version-1>` | `<synthetic-version-1>` |
| Instructions | `<local-native-build-instructions-at-source-revision>` | `<local-nix-build-instructions-at-source-revision>` |
| Target | `x86_64` | `aarch64` |
| Toolchain | `<compiler-linker-and-toolchain-revisions>` | `<nixpkgs-and-toolchain-input-revisions>` |
| Dependency closure | `<dependency-locks-and-local-input-digests>` | `<flake-lock-and-all-local-input-digests>` |
| Options | `["<synthetic-option-native>", "<synthetic-option-common>"]` | `["<synthetic-option-nix>", "<synthetic-option-common>"]` |
| Deterministic timestamp input | `<deterministic-timestamp-input-or-unknown>` | `<deterministic-timestamp-input-or-unknown>` |
| Output pin | `<output-path-private-and-sha256>` | `<output-path-private-and-sha256>` |

## Timestamp reproducibility gaps

### Worked incremental stale generated input after copy

When an archive extraction or file copy preserves bytes but alters file
modification times, a timestamp-based incremental build compares
`source_mtime` against `generated_mtime` without checking whether the
generated file actually came from the current source bytes. A naive rule that
treats `generated_mtime >= source_mtime` as current can skip regeneration
after a copy in three common cases:

- **Equal timestamps:** the copied source and the stale generated output carry
  the exact same timestamp (`generated_mtime == source_mtime`).
- **Reversed timestamps:** a copy restores an older modification time onto
  updated source bytes (`source_mtime < generated_mtime`).
- **Rounded timestamps:** a filesystem or archive tool rounds sub-second
  timestamps down or up to whole-second granularity, collapsing a strictly
  newer source into an equal or earlier recorded time.

By contrast, content-based verification compares the digest of the current
source bytes against the source digest recorded when the generated input was
produced. If those digests differ, the generated input is stale regardless of
the timestamps.

The synthetic example below uses nanosecond integer timestamps (`_ns`) and
invented UTF-8 byte strings. It runs no build tool and modifies no clock.

```json
{
  "sources": {
    "v1": {
      "bytes": "synthetic-source-input-v1\n",
      "sha256": "8c587f80b0fc4ae96d911f76ddf0d04136c4c5c1e9f6bc2c1a4536f2f2e13854"
    },
    "v2": {
      "bytes": "synthetic-source-input-v2\n",
      "sha256": "fd7fd12f2fdd7831ea44557ded6e67ebc41e18bb4ddc48710b377c8d553adf01"
    }
  },
  "generated_artifacts": {
    "from_v1": {
      "bytes": "generated-header:derived-from=v1\n",
      "sha256": "baf5ceef7bad22b3cc10858b89266daefc4b9219728b5ee6e2145ed3fb8bbd2d",
      "derived_from_source_sha256": "8c587f80b0fc4ae96d911f76ddf0d04136c4c5c1e9f6bc2c1a4536f2f2e13854"
    },
    "from_v2": {
      "bytes": "generated-header:derived-from=v2\n",
      "sha256": "bebfe300a16c3ae24882960116adab5935f1009d429184223001ca6822c582aa",
      "derived_from_source_sha256": "fd7fd12f2fdd7831ea44557ded6e67ebc41e18bb4ddc48710b377c8d553adf01"
    }
  },
  "cases": {
    "equal_timestamps_stale": {
      "source_version": "v2",
      "generated_version": "from_v1",
      "source_mtime_ns": 1767225600000000000,
      "generated_mtime_ns": 1767225600000000000,
      "granularity_ns": 1,
      "timestamp_decision": "current",
      "content_decision": "stale",
      "gap": "equal-timestamp-copy-hides-stale-generated-input"
    },
    "reversed_timestamps_stale": {
      "source_version": "v2",
      "generated_version": "from_v1",
      "source_mtime_ns": 1767225595000000000,
      "generated_mtime_ns": 1767225600000000000,
      "granularity_ns": 1,
      "timestamp_decision": "current",
      "content_decision": "stale",
      "gap": "reversed-timestamp-copy-hides-stale-generated-input"
    },
    "rounded_timestamps_stale": {
      "source_version": "v2",
      "generated_version": "from_v1",
      "source_mtime_ns": 1767225600900000000,
      "generated_mtime_ns": 1767225600100000000,
      "granularity_ns": 1000000000,
      "timestamp_decision": "current",
      "content_decision": "stale",
      "gap": "whole-second-rounding-hides-stale-generated-input"
    },
    "strictly_newer_source_stale": {
      "source_version": "v2",
      "generated_version": "from_v1",
      "source_mtime_ns": 1767225601000000000,
      "generated_mtime_ns": 1767225600000000000,
      "granularity_ns": 1,
      "timestamp_decision": "stale",
      "content_decision": "stale",
      "gap": "none"
    },
    "current_matching_content": {
      "source_version": "v2",
      "generated_version": "from_v2",
      "source_mtime_ns": 1767225600000000000,
      "generated_mtime_ns": 1767225601000000000,
      "granularity_ns": 1,
      "timestamp_decision": "current",
      "content_decision": "current",
      "gap": "none"
    }
  }
}
```

In `equal_timestamps_stale`, `reversed_timestamps_stale`, and
`rounded_timestamps_stale`, the generated artifact was derived from `v1` even
though the current source is `v2`. In `rounded_timestamps_stale`, the raw
source time is strictly later (`...0.9s` vs `...0.1s`), but truncating both to
`1000000000` ns (one second) makes them equal and hides the stale generated
file. Prefer a clean rebuild from verified inputs rather than trusting an
incremental timestamp check after copying or relocating a source tree.

### Worked clean rebuild output comparison

Even a clean rebuild eliminates only stale incremental artifacts. If the build
embeds a variable date or wall-clock time into an output, two independent clean
rebuilds of the exact same source revision, target, toolchain, and options can
produce different byte digests.

Compare independently rebuilt outputs **only within the same target and build
path**. Never compare an `x86_64` / `native-a` output against an `aarch64` /
`nix-a` output as a reproducibility check; they are distinct targets.

```json
{
  "comparisons": {
    "x86_native_matching": {
      "target": "x86_64",
      "build_id": "native-a",
      "source_revision": "<synthetic-source-r1>",
      "timestamp_input": {
        "name": "<deterministic-timestamp-input>",
        "units": "<documented-unit-from-pinned-instructions>",
        "provenance": "<independent-source-release-record>",
        "tool_support": "documented"
      },
      "rebuild_a": {
        "bytes": "target=x86_64;path=native-a;rev=r1;built_at=fixed\n",
        "sha256": "9dab4ea9d5d2bc8cde07c12736d7499789b4854db7b208455b4922ba1e095b87"
      },
      "rebuild_b": {
        "bytes": "target=x86_64;path=native-a;rev=r1;built_at=fixed\n",
        "sha256": "9dab4ea9d5d2bc8cde07c12736d7499789b4854db7b208455b4922ba1e095b87"
      },
      "outcome": "match",
      "explanation_status": "reproducible-within-target"
    },
    "x86_native_embedded_date_divergent": {
      "target": "x86_64",
      "build_id": "native-a",
      "source_revision": "<synthetic-source-r1>",
      "timestamp_input": {
        "name": "<none-or-unconfigured>",
        "units": null,
        "provenance": null,
        "tool_support": "unknown"
      },
      "rebuild_a": {
        "bytes": "target=x86_64;path=native-a;rev=r1;built_at=2026-01-01T00:00:00Z\n",
        "sha256": "3154d2e6b0bdd5292b3ceaae6ed630df8b5d6e67dd7ec3deb2b820c12fe31abd"
      },
      "rebuild_b": {
        "bytes": "target=x86_64;path=native-a;rev=r1;built_at=2026-01-02T00:00:00Z\n",
        "sha256": "61777dcebb4a8e096c31cd2234e317c0b8fabcea888a322dd48b77f59a2183ae"
      },
      "outcome": "mismatch",
      "explanation_status": "unresolved"
    },
    "arm_nix_matching": {
      "target": "aarch64",
      "build_id": "nix-a",
      "source_revision": "<synthetic-source-r1>",
      "timestamp_input": {
        "name": "<deterministic-timestamp-input>",
        "units": "<documented-unit-from-pinned-instructions>",
        "provenance": "<independent-source-release-record>",
        "tool_support": "documented"
      },
      "rebuild_a": {
        "bytes": "target=aarch64;path=nix-a;rev=r1;built_at=fixed\n",
        "sha256": "01c92674daf4f4b786eb31e7a78a03898e68cd6fd73a2d81719d0a448f3e5088"
      },
      "rebuild_b": {
        "bytes": "target=aarch64;path=nix-a;rev=r1;built_at=fixed\n",
        "sha256": "01c92674daf4f4b786eb31e7a78a03898e68cd6fd73a2d81719d0a448f3e5088"
      },
      "outcome": "match",
      "explanation_status": "reproducible-within-target"
    },
    "arm_nix_embedded_date_divergent": {
      "target": "aarch64",
      "build_id": "nix-a",
      "source_revision": "<synthetic-source-r1>",
      "timestamp_input": {
        "name": "<none-or-unconfigured>",
        "units": null,
        "provenance": null,
        "tool_support": "unknown"
      },
      "rebuild_a": {
        "bytes": "target=aarch64;path=nix-a;rev=r1;built_at=2026-01-01T00:00:00Z\n",
        "sha256": "4a938dd6e0abb918ccef53a7cb54909e218fe38c5a5b82556443c23d897fafec"
      },
      "rebuild_b": {
        "bytes": "target=aarch64;path=nix-a;rev=r1;built_at=2026-01-02T00:00:00Z\n",
        "sha256": "f44feacc75d00a6f032ea8291ac0165ee35a826f3225d8dee74f29b317800bf5"
      },
      "outcome": "mismatch",
      "explanation_status": "unresolved"
    }
  }
}
```

## Operator walkthrough

Follow these steps offline for each pinned target before treating two builds
as byte-identical:

1. **Inspect pinned build instructions.** Read the local build instructions
   that belong to `<source-revision>`. Look for any explicitly documented
   deterministic timestamp input or option. Do not assume that Strata or any
   bundled tool honors a particular variable or flag unless those pinned
   instructions establish it. If support is not documented, record
   `tool_support` as `unknown` and hold.
2. **Record units and provenance.** When a deterministic timestamp input is
   documented, record its exact name placeholder, its documented units (for
   example seconds, milliseconds, nanoseconds, or a fixed UTC format), and the
   provenance of the value (the independent source release record or pin it
   came from). Never guess units or substitute an unrecorded local clock value.
3. **Avoid stale incremental state after copies.** When identical source bytes
   arrive with copied, preserved, equal, reversed, or rounded timestamps, do
   not rely on timestamp-only incremental freshness. Verify content digests or
   perform a clean rebuild in a fresh directory before recording an output pin.
4. **Rebuild independently within each target.** Perform two independent clean
   rebuilds for the same target and build path (`x86_64` with `native-a`, and
   separately `aarch64` with `nix-a`) using the exact same pinned source,
   toolchain, dependency closure, options, and documented timestamp input.
5. **Compare output byte digests.** Record each output's SHA-256 digest beside
   the build record and mark the within-target comparison `match`, `mismatch`,
   or `unknown`. A matching digest establishes byte equality only, not
   authorship or runtime readiness.
6. **Leave unexplained differences unresolved.** When two clean rebuilds for
   the same target differ, or when tool support for deterministic timestamps is
   unknown, record the result as `unresolved` and hold. Do not dismiss an
   embedded date difference as benign without independent evidence from the
   pinned build instructions and output inspection.

## Verification

Run the companion offline test from the repository root:

```sh
python3.13 -B -m unittest discover -s openclaw/skills/tests -p 'test_strata_build_time.py' -v
```

The test parses the JSON blocks in this guide, verifies the two synthetic
inventories against `hardware.probe`, independently checks equal, reversed,
and rounded timestamp decisions against content digests, and recomputes the
within-target output digests without running builds, changing clocks, or
starting services.
