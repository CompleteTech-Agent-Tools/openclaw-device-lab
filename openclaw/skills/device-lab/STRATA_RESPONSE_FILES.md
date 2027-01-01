# Strata indirect build inputs (response files)

This standalone companion extends the
[Strata preparation worksheet](MODELS.md#strata-preparation-worksheet),
specifically the
[worked offline build record](MODELS.md#worked-offline-build-record) and the
[sanitized preparation summary](MODELS.md#sanitized-preparation-summary), in
[MODELS.md](MODELS.md).

A recorded compiler invocation can stay byte-for-byte identical while a
referenced argument file (sometimes called a response file) changes the
selected target, instruction-set options, or libraries. Checking only the
top-level invocation string therefore cannot establish that two builds saw the
same inputs.

> [!NOTE]
> This is an **offline documentation worksheet** for an external operator. It
> uses placeholder file labels, independent SHA-256 byte pins, and an
> explicitly synthetic ordered expansion supplied by the build record. It does
> **not** implement a compiler parser, invoke a build, assert that Strata uses
> any particular toolchain option or response-file syntax, or lift any support
> or memory hold from [MODELS.md](MODELS.md#offline-synthetic-hardware-dry-run).

## What belongs in the private build record

Keep absolute paths, raw command-line arguments, private pin records, and
observed file contents in the operator's private record. In shared summaries,
report only placeholder labels, verification outcomes, category statuses, and
holds.

| Field | Private build record | Public sanitized summary |
| --- | --- | --- |
| Recorded invocation | `<private-compiler-invocation>` | Omitted |
| Referenced file labels | Placeholder label mapped to local path | Placeholder label or category only |
| File bytes / contents | Exact local bytes and observed SHA-256 | Omitted |
| Independent pin | Separate source record and expected SHA-256 | Outcome (`match`, `mismatch`, `missing`, `cycle`, `unknown`) |
| Ordered expansion | Explicitly synthetic or toolchain-verified ordered list of entries | Order outcome (`match`, `mismatch`, `unknown`) |
| Effective arguments | Verified arguments actually passed to the tool, or `unknown` | Omitted; status only |
| Toolchain expansion rules | Revision-specific documented rules, or `unknown` | Status only (`verified` or `unknown`) |

## Hold when expansion rules or effective arguments are unknown

Response-file behavior depends on the exact toolchain and revision. Rules that
can change the effective arguments include:

- whether nested argument references are expanded recursively,
- quoting, escaping, whitespace, and comment handling,
- which directory relative file references resolve against,
- character encoding and line-ending normalization,
- whether duplicate entries are kept or deduplicated, and
- option precedence (for example, first-wins versus last-wins when target or
  library options repeat).

If the build record does not establish **both** the toolchain's actual
expansion rules for the pinned revision **and** the effective ordered arguments
received by the tool, mark them `unknown` and **hold**. Do not substitute a
generic parser, infer precedence from raw file order, or treat matching file
digests as proof of what the compiler actually consumed.

## Verification rules for indirect inputs

For each case in the synthetic walkthroughs below, an offline reviewer checks:

1. **Recorded invocation equality** — confirm the recorded invocation matches
   the build record, noting that equality alone does not prove input equality.
2. **Reachability and cycle check** — walk only the explicitly declared
   `references` graph starting from the root label. If any reference points to
   a label already on the active stack, stop with `stop-reference-cycle`.
3. **Missing file check** — if any reachable label is absent (`null` bytes),
   stop with `stop-missing-input`. Report missing separately from a byte
   mismatch.
4. **Independent byte pin check** — compute SHA-256 of each reachable file's
   exact bytes (`content_hex`) and compare against `independent_pins`. Any
   difference stops with `stop-digest-mismatch` (or `stop-order-mismatch` when
   the reordered target file case is also compared on expansion order).
5. **Ordered expansion check** — compare `supplied_expansion_order` as an
   **ordered sequence** (never a set) against `expected_expansion_order`. The
   same entries in a different order stop with `stop-order-mismatch`.
6. **Expansion-rules and effective-arguments gate** — if either
   `expansion_rules_status` or `effective_arguments_status` is not `verified`,
   hold with `hold-unknown-expansion-rules`, even if every file digest matches.
7. **Inventory holds preserved** — in every outcome, including
   `verified-record-only`, keep both inventories' existing support and 8K
   memory holds from
   [MODELS.md](MODELS.md#offline-synthetic-hardware-dry-run).

## Worked x86_64 indirect input verification

This walkthrough reuses the first synthetic inventory from
[MODELS.md](MODELS.md#offline-synthetic-hardware-dry-run): Linux `x86_64`, four
of eight logical CPUs allowed with shared `avx2` and `sse4_2`, visible quota
`[3, 2]` cores with `effective` quota unknown, 8 MiB total and 4 MiB available
in the synthetic inventory with `effective_available_bytes: null`, and unknown
PCI/DRM GPU views (`backend_status: not_checked`). `x86_64` remains only a
provisional native target to investigate; the 8K memory decision and upstream
support/build-flag claims remain on hold in every case.

All file labels, option tokens, references, and expansions below are invented
placeholders. The `supplied_expansion_order` array in each case is explicitly
synthetic and supplied by the build record; it is not generated by parsing a
compiler's response-file syntax.

```json
{
  "inventory": {
    "name": "x86_64",
    "source_doc": "MODELS.md#offline-synthetic-hardware-dry-run",
    "provisional_target": "x86_64",
    "provisional_status": "investigate",
    "memory_8k_hold": true,
    "effective_available_bytes": null,
    "support_status": "unknown",
    "build_flags_status": "unknown",
    "backend_status": "not_checked"
  },
  "recorded_invocation": "<synthetic-compiler> @<synthetic-x86-rsp-root>",
  "root_label": "<synthetic-x86-rsp-root>",
  "expansion_source": "synthetic-build-record-supplied",
  "independent_pins": {
    "<synthetic-x86-rsp-root>": "de750d9e1857e2907c9d4dbc7e2d91b3ec0dd37138443ef6ee981b5c74dc2631",
    "<synthetic-x86-rsp-target>": "91c2e6bb3462209ce7162d18485044b9de96c1e0d0c3f314284656056fd37132",
    "<synthetic-x86-rsp-libs>": "78fe1923c3c172a80ba0783e8a540689fa01fa07a0dc29bc983c20083f780257"
  },
  "expected_expansion_order": [
    {"source_file": "<synthetic-x86-rsp-target>", "argument_label": "<synthetic-opt-target-x86>"},
    {"source_file": "<synthetic-x86-rsp-target>", "argument_label": "<synthetic-opt-isa-x86>"},
    {"source_file": "<synthetic-x86-rsp-libs>", "argument_label": "<synthetic-opt-lib-a>"},
    {"source_file": "<synthetic-x86-rsp-libs>", "argument_label": "<synthetic-opt-lib-b>"}
  ],
  "cases": {
    "reproducible_expansion": {
      "recorded_invocation": "<synthetic-compiler> @<synthetic-x86-rsp-root>",
      "expansion_rules_status": "verified",
      "effective_arguments_status": "verified",
      "files": {
        "<synthetic-x86-rsp-root>": {
          "content_hex": "403c73796e7468657469632d7838362d7273702d7461726765743e0a403c73796e7468657469632d7838362d7273702d6c6962733e0a",
          "references": ["<synthetic-x86-rsp-target>", "<synthetic-x86-rsp-libs>"]
        },
        "<synthetic-x86-rsp-target>": {
          "content_hex": "3c73796e7468657469632d6f70742d7461726765742d7838363e0a3c73796e7468657469632d6f70742d6973612d7838363e0a",
          "references": []
        },
        "<synthetic-x86-rsp-libs>": {
          "content_hex": "3c73796e7468657469632d6f70742d6c69622d613e0a3c73796e7468657469632d6f70742d6c69622d623e0a",
          "references": []
        }
      },
      "supplied_expansion_order": [
        {"source_file": "<synthetic-x86-rsp-target>", "argument_label": "<synthetic-opt-target-x86>"},
        {"source_file": "<synthetic-x86-rsp-target>", "argument_label": "<synthetic-opt-isa-x86>"},
        {"source_file": "<synthetic-x86-rsp-libs>", "argument_label": "<synthetic-opt-lib-a>"},
        {"source_file": "<synthetic-x86-rsp-libs>", "argument_label": "<synthetic-opt-lib-b>"}
      ],
      "decision": "verified-record-only",
      "holds_preserved": {
        "memory_8k_hold": true,
        "support_status": "unknown",
        "build_flags_status": "unknown"
      }
    },
    "changed_nested_input": {
      "recorded_invocation": "<synthetic-compiler> @<synthetic-x86-rsp-root>",
      "expansion_rules_status": "verified",
      "effective_arguments_status": "verified",
      "files": {
        "<synthetic-x86-rsp-root>": {
          "content_hex": "403c73796e7468657469632d7838362d7273702d7461726765743e0a403c73796e7468657469632d7838362d7273702d6c6962733e0a",
          "references": ["<synthetic-x86-rsp-target>", "<synthetic-x86-rsp-libs>"]
        },
        "<synthetic-x86-rsp-target>": {
          "content_hex": "3c73796e7468657469632d6f70742d7461726765742d7838363e0a3c73796e7468657469632d6f70742d6973612d7838363e0a",
          "references": []
        },
        "<synthetic-x86-rsp-libs>": {
          "content_hex": "3c73796e7468657469632d6f70742d6c69622d613e0a3c73796e7468657469632d6f70742d6c69622d616c743e0a",
          "references": []
        }
      },
      "supplied_expansion_order": [
        {"source_file": "<synthetic-x86-rsp-target>", "argument_label": "<synthetic-opt-target-x86>"},
        {"source_file": "<synthetic-x86-rsp-target>", "argument_label": "<synthetic-opt-isa-x86>"},
        {"source_file": "<synthetic-x86-rsp-libs>", "argument_label": "<synthetic-opt-lib-a>"},
        {"source_file": "<synthetic-x86-rsp-libs>", "argument_label": "<synthetic-opt-lib-alt>"}
      ],
      "decision": "stop-digest-mismatch",
      "holds_preserved": {
        "memory_8k_hold": true,
        "support_status": "unknown",
        "build_flags_status": "unknown"
      }
    },
    "missing_file": {
      "recorded_invocation": "<synthetic-compiler> @<synthetic-x86-rsp-root>",
      "expansion_rules_status": "verified",
      "effective_arguments_status": "verified",
      "files": {
        "<synthetic-x86-rsp-root>": {
          "content_hex": "403c73796e7468657469632d7838362d7273702d7461726765743e0a403c73796e7468657469632d7838362d7273702d6c6962733e0a",
          "references": ["<synthetic-x86-rsp-target>", "<synthetic-x86-rsp-libs>"]
        },
        "<synthetic-x86-rsp-target>": null,
        "<synthetic-x86-rsp-libs>": {
          "content_hex": "3c73796e7468657469632d6f70742d6c69622d613e0a3c73796e7468657469632d6f70742d6c69622d623e0a",
          "references": []
        }
      },
      "supplied_expansion_order": null,
      "decision": "stop-missing-input",
      "holds_preserved": {
        "memory_8k_hold": true,
        "support_status": "unknown",
        "build_flags_status": "unknown"
      }
    },
    "reference_cycle": {
      "recorded_invocation": "<synthetic-compiler> @<synthetic-x86-rsp-root>",
      "expansion_rules_status": "verified",
      "effective_arguments_status": "verified",
      "files": {
        "<synthetic-x86-rsp-root>": {
          "content_hex": "403c73796e7468657469632d7838362d7273702d7461726765743e0a",
          "references": ["<synthetic-x86-rsp-target>"]
        },
        "<synthetic-x86-rsp-target>": {
          "content_hex": "403c73796e7468657469632d7838362d7273702d726f6f743e0a",
          "references": ["<synthetic-x86-rsp-root>"]
        }
      },
      "supplied_expansion_order": null,
      "decision": "stop-reference-cycle",
      "holds_preserved": {
        "memory_8k_hold": true,
        "support_status": "unknown",
        "build_flags_status": "unknown"
      }
    },
    "reordered_target_options": {
      "recorded_invocation": "<synthetic-compiler> @<synthetic-x86-rsp-root>",
      "expansion_rules_status": "verified",
      "effective_arguments_status": "verified",
      "files": {
        "<synthetic-x86-rsp-root>": {
          "content_hex": "403c73796e7468657469632d7838362d7273702d7461726765743e0a403c73796e7468657469632d7838362d7273702d6c6962733e0a",
          "references": ["<synthetic-x86-rsp-target>", "<synthetic-x86-rsp-libs>"]
        },
        "<synthetic-x86-rsp-target>": {
          "content_hex": "3c73796e7468657469632d6f70742d6973612d7838363e0a3c73796e7468657469632d6f70742d7461726765742d7838363e0a",
          "references": []
        },
        "<synthetic-x86-rsp-libs>": {
          "content_hex": "3c73796e7468657469632d6f70742d6c69622d613e0a3c73796e7468657469632d6f70742d6c69622d623e0a",
          "references": []
        }
      },
      "supplied_expansion_order": [
        {"source_file": "<synthetic-x86-rsp-target>", "argument_label": "<synthetic-opt-isa-x86>"},
        {"source_file": "<synthetic-x86-rsp-target>", "argument_label": "<synthetic-opt-target-x86>"},
        {"source_file": "<synthetic-x86-rsp-libs>", "argument_label": "<synthetic-opt-lib-a>"},
        {"source_file": "<synthetic-x86-rsp-libs>", "argument_label": "<synthetic-opt-lib-b>"}
      ],
      "decision": "stop-order-mismatch",
      "holds_preserved": {
        "memory_8k_hold": true,
        "support_status": "unknown",
        "build_flags_status": "unknown"
      }
    },
    "unknown_expansion_rules": {
      "recorded_invocation": "<synthetic-compiler> @<synthetic-x86-rsp-root>",
      "expansion_rules_status": "unknown",
      "effective_arguments_status": "unknown",
      "files": {
        "<synthetic-x86-rsp-root>": {
          "content_hex": "403c73796e7468657469632d7838362d7273702d7461726765743e0a403c73796e7468657469632d7838362d7273702d6c6962733e0a",
          "references": ["<synthetic-x86-rsp-target>", "<synthetic-x86-rsp-libs>"]
        },
        "<synthetic-x86-rsp-target>": {
          "content_hex": "3c73796e7468657469632d6f70742d7461726765742d7838363e0a3c73796e7468657469632d6f70742d6973612d7838363e0a",
          "references": []
        },
        "<synthetic-x86-rsp-libs>": {
          "content_hex": "3c73796e7468657469632d6f70742d6c69622d613e0a3c73796e7468657469632d6f70742d6c69622d623e0a",
          "references": []
        }
      },
      "supplied_expansion_order": [
        {"source_file": "<synthetic-x86-rsp-target>", "argument_label": "<synthetic-opt-target-x86>"},
        {"source_file": "<synthetic-x86-rsp-target>", "argument_label": "<synthetic-opt-isa-x86>"},
        {"source_file": "<synthetic-x86-rsp-libs>", "argument_label": "<synthetic-opt-lib-a>"},
        {"source_file": "<synthetic-x86-rsp-libs>", "argument_label": "<synthetic-opt-lib-b>"}
      ],
      "decision": "hold-unknown-expansion-rules",
      "holds_preserved": {
        "memory_8k_hold": true,
        "support_status": "unknown",
        "build_flags_status": "unknown"
      }
    }
  }
}
```

## Worked aarch64 indirect input verification

This walkthrough reuses the second synthetic inventory from
[MODELS.md](MODELS.md#offline-synthetic-hardware-dry-run): Linux `aarch64`,
four allowed CPUs with shared `asimd` and `neon`, unknown memory and cgroup
limits (`effective_available_bytes: null`), and overlapping Intel PCI and DRM
observations (`backend_status: not_checked`). `aarch64` remains only a
provisional native target to research; the 8K memory hold, accelerator
placement hold, upstream support status, and service-control checks remain on
hold in every case.

```json
{
  "inventory": {
    "name": "aarch64",
    "source_doc": "MODELS.md#offline-synthetic-hardware-dry-run",
    "provisional_target": "aarch64",
    "provisional_status": "research",
    "memory_8k_hold": true,
    "effective_available_bytes": null,
    "accelerator_placement_status": "unknown",
    "support_status": "unknown",
    "service_controls_status": "unknown",
    "backend_status": "not_checked"
  },
  "recorded_invocation": "<synthetic-compiler> @<synthetic-arm-rsp-root>",
  "root_label": "<synthetic-arm-rsp-root>",
  "expansion_source": "synthetic-build-record-supplied",
  "independent_pins": {
    "<synthetic-arm-rsp-root>": "2cc664f9035735996d61388bdc1fc6d5fe29a794beebbaf16b90b890391680dd",
    "<synthetic-arm-rsp-target>": "0fddd398e79f8b675f2d3da9694b89cac5c164d9a158181a3077e13025b6087a",
    "<synthetic-arm-rsp-libs>": "f04aa4f79486252a7c3484260d4c70ddaffbcbf033fef586d0ff16e9feb905ad"
  },
  "expected_expansion_order": [
    {"source_file": "<synthetic-arm-rsp-target>", "argument_label": "<synthetic-opt-target-arm>"},
    {"source_file": "<synthetic-arm-rsp-target>", "argument_label": "<synthetic-opt-isa-arm>"},
    {"source_file": "<synthetic-arm-rsp-libs>", "argument_label": "<synthetic-opt-lib-a>"},
    {"source_file": "<synthetic-arm-rsp-libs>", "argument_label": "<synthetic-opt-lib-c>"}
  ],
  "cases": {
    "reproducible_expansion": {
      "recorded_invocation": "<synthetic-compiler> @<synthetic-arm-rsp-root>",
      "expansion_rules_status": "verified",
      "effective_arguments_status": "verified",
      "files": {
        "<synthetic-arm-rsp-root>": {
          "content_hex": "403c73796e7468657469632d61726d2d7273702d7461726765743e0a403c73796e7468657469632d61726d2d7273702d6c6962733e0a",
          "references": ["<synthetic-arm-rsp-target>", "<synthetic-arm-rsp-libs>"]
        },
        "<synthetic-arm-rsp-target>": {
          "content_hex": "3c73796e7468657469632d6f70742d7461726765742d61726d3e0a3c73796e7468657469632d6f70742d6973612d61726d3e0a",
          "references": []
        },
        "<synthetic-arm-rsp-libs>": {
          "content_hex": "3c73796e7468657469632d6f70742d6c69622d613e0a3c73796e7468657469632d6f70742d6c69622d633e0a",
          "references": []
        }
      },
      "supplied_expansion_order": [
        {"source_file": "<synthetic-arm-rsp-target>", "argument_label": "<synthetic-opt-target-arm>"},
        {"source_file": "<synthetic-arm-rsp-target>", "argument_label": "<synthetic-opt-isa-arm>"},
        {"source_file": "<synthetic-arm-rsp-libs>", "argument_label": "<synthetic-opt-lib-a>"},
        {"source_file": "<synthetic-arm-rsp-libs>", "argument_label": "<synthetic-opt-lib-c>"}
      ],
      "decision": "verified-record-only",
      "holds_preserved": {
        "memory_8k_hold": true,
        "accelerator_placement_status": "unknown",
        "support_status": "unknown",
        "service_controls_status": "unknown"
      }
    },
    "changed_nested_input": {
      "recorded_invocation": "<synthetic-compiler> @<synthetic-arm-rsp-root>",
      "expansion_rules_status": "verified",
      "effective_arguments_status": "verified",
      "files": {
        "<synthetic-arm-rsp-root>": {
          "content_hex": "403c73796e7468657469632d61726d2d7273702d7461726765743e0a403c73796e7468657469632d61726d2d7273702d6c6962733e0a",
          "references": ["<synthetic-arm-rsp-target>", "<synthetic-arm-rsp-libs>"]
        },
        "<synthetic-arm-rsp-target>": {
          "content_hex": "3c73796e7468657469632d6f70742d7461726765742d61726d3e0a3c73796e7468657469632d6f70742d6973612d61726d3e0a",
          "references": []
        },
        "<synthetic-arm-rsp-libs>": {
          "content_hex": "3c73796e7468657469632d6f70742d6c69622d613e0a3c73796e7468657469632d6f70742d6c69622d616c743e0a",
          "references": []
        }
      },
      "supplied_expansion_order": [
        {"source_file": "<synthetic-arm-rsp-target>", "argument_label": "<synthetic-opt-target-arm>"},
        {"source_file": "<synthetic-arm-rsp-target>", "argument_label": "<synthetic-opt-isa-arm>"},
        {"source_file": "<synthetic-arm-rsp-libs>", "argument_label": "<synthetic-opt-lib-a>"},
        {"source_file": "<synthetic-arm-rsp-libs>", "argument_label": "<synthetic-opt-lib-alt>"}
      ],
      "decision": "stop-digest-mismatch",
      "holds_preserved": {
        "memory_8k_hold": true,
        "accelerator_placement_status": "unknown",
        "support_status": "unknown",
        "service_controls_status": "unknown"
      }
    },
    "missing_file": {
      "recorded_invocation": "<synthetic-compiler> @<synthetic-arm-rsp-root>",
      "expansion_rules_status": "verified",
      "effective_arguments_status": "verified",
      "files": {
        "<synthetic-arm-rsp-root>": {
          "content_hex": "403c73796e7468657469632d61726d2d7273702d7461726765743e0a403c73796e7468657469632d61726d2d7273702d6c6962733e0a",
          "references": ["<synthetic-arm-rsp-target>", "<synthetic-arm-rsp-libs>"]
        },
        "<synthetic-arm-rsp-target>": null,
        "<synthetic-arm-rsp-libs>": {
          "content_hex": "3c73796e7468657469632d6f70742d6c69622d613e0a3c73796e7468657469632d6f70742d6c69622d633e0a",
          "references": []
        }
      },
      "supplied_expansion_order": null,
      "decision": "stop-missing-input",
      "holds_preserved": {
        "memory_8k_hold": true,
        "accelerator_placement_status": "unknown",
        "support_status": "unknown",
        "service_controls_status": "unknown"
      }
    },
    "reference_cycle": {
      "recorded_invocation": "<synthetic-compiler> @<synthetic-arm-rsp-root>",
      "expansion_rules_status": "verified",
      "effective_arguments_status": "verified",
      "files": {
        "<synthetic-arm-rsp-root>": {
          "content_hex": "403c73796e7468657469632d61726d2d7273702d7461726765743e0a",
          "references": ["<synthetic-arm-rsp-target>"]
        },
        "<synthetic-arm-rsp-target>": {
          "content_hex": "403c73796e7468657469632d61726d2d7273702d726f6f743e0a",
          "references": ["<synthetic-arm-rsp-root>"]
        }
      },
      "supplied_expansion_order": null,
      "decision": "stop-reference-cycle",
      "holds_preserved": {
        "memory_8k_hold": true,
        "accelerator_placement_status": "unknown",
        "support_status": "unknown",
        "service_controls_status": "unknown"
      }
    },
    "reordered_target_options": {
      "recorded_invocation": "<synthetic-compiler> @<synthetic-arm-rsp-root>",
      "expansion_rules_status": "verified",
      "effective_arguments_status": "verified",
      "files": {
        "<synthetic-arm-rsp-root>": {
          "content_hex": "403c73796e7468657469632d61726d2d7273702d7461726765743e0a403c73796e7468657469632d61726d2d7273702d6c6962733e0a",
          "references": ["<synthetic-arm-rsp-target>", "<synthetic-arm-rsp-libs>"]
        },
        "<synthetic-arm-rsp-target>": {
          "content_hex": "3c73796e7468657469632d6f70742d6973612d61726d3e0a3c73796e7468657469632d6f70742d7461726765742d61726d3e0a",
          "references": []
        },
        "<synthetic-arm-rsp-libs>": {
          "content_hex": "3c73796e7468657469632d6f70742d6c69622d613e0a3c73796e7468657469632d6f70742d6c69622d633e0a",
          "references": []
        }
      },
      "supplied_expansion_order": [
        {"source_file": "<synthetic-arm-rsp-target>", "argument_label": "<synthetic-opt-isa-arm>"},
        {"source_file": "<synthetic-arm-rsp-target>", "argument_label": "<synthetic-opt-target-arm>"},
        {"source_file": "<synthetic-arm-rsp-libs>", "argument_label": "<synthetic-opt-lib-a>"},
        {"source_file": "<synthetic-arm-rsp-libs>", "argument_label": "<synthetic-opt-lib-c>"}
      ],
      "decision": "stop-order-mismatch",
      "holds_preserved": {
        "memory_8k_hold": true,
        "accelerator_placement_status": "unknown",
        "support_status": "unknown",
        "service_controls_status": "unknown"
      }
    },
    "unknown_expansion_rules": {
      "recorded_invocation": "<synthetic-compiler> @<synthetic-arm-rsp-root>",
      "expansion_rules_status": "unknown",
      "effective_arguments_status": "unknown",
      "files": {
        "<synthetic-arm-rsp-root>": {
          "content_hex": "403c73796e7468657469632d61726d2d7273702d7461726765743e0a403c73796e7468657469632d61726d2d7273702d6c6962733e0a",
          "references": ["<synthetic-arm-rsp-target>", "<synthetic-arm-rsp-libs>"]
        },
        "<synthetic-arm-rsp-target>": {
          "content_hex": "3c73796e7468657469632d6f70742d7461726765742d61726d3e0a3c73796e7468657469632d6f70742d6973612d61726d3e0a",
          "references": []
        },
        "<synthetic-arm-rsp-libs>": {
          "content_hex": "3c73796e7468657469632d6f70742d6c69622d613e0a3c73796e7468657469632d6f70742d6c69622d633e0a",
          "references": []
        }
      },
      "supplied_expansion_order": [
        {"source_file": "<synthetic-arm-rsp-target>", "argument_label": "<synthetic-opt-target-arm>"},
        {"source_file": "<synthetic-arm-rsp-target>", "argument_label": "<synthetic-opt-isa-arm>"},
        {"source_file": "<synthetic-arm-rsp-libs>", "argument_label": "<synthetic-opt-lib-a>"},
        {"source_file": "<synthetic-arm-rsp-libs>", "argument_label": "<synthetic-opt-lib-c>"}
      ],
      "decision": "hold-unknown-expansion-rules",
      "holds_preserved": {
        "memory_8k_hold": true,
        "accelerator_placement_status": "unknown",
        "support_status": "unknown",
        "service_controls_status": "unknown"
      }
    }
  }
}
```

## Sanitized indirect input summary

Share only the allowlisted summary fields below. Omit private file paths,
recorded invocations, raw arguments, private pin records, and raw file bytes.
Removing private arguments must never clear a digest mismatch, missing input,
reference cycle, order mismatch, unknown expansion-rules hold, or either
inventory's support and 8K memory holds.

```json
{
  "safe_fields": [
    "summary.inventories[].name",
    "summary.inventories[].provisional_target",
    "summary.inventories[].provisional_status",
    "summary.inventories[].memory_8k_hold",
    "summary.inventories[].support_status",
    "summary.inventories[].unresolved_holds[]",
    "summary.inventories[].cases[].case",
    "summary.inventories[].cases[].bytes_status",
    "summary.inventories[].cases[].order_status",
    "summary.inventories[].cases[].expansion_rules_status",
    "summary.inventories[].cases[].effective_arguments_status",
    "summary.inventories[].cases[].decision"
  ],
  "private_record": {
    "private_paths": [
      "/private/example-workspace/rsp-root",
      "/private/example-workspace/rsp-target",
      "/private/example-workspace/rsp-libs"
    ],
    "private_invocation": "<private-compiler> --private-flag=/private/example-workspace/rsp-root",
    "private_arguments": [
      "--private-target-arg=example-only",
      "--private-library-arg=example-only"
    ],
    "private_pin_records": [
      "<private-pin-source-a>",
      "<private-pin-source-b>"
    ]
  },
  "summary": {
    "inventories": [
      {
        "name": "x86_64",
        "provisional_target": "x86_64",
        "provisional_status": "investigate",
        "memory_8k_hold": true,
        "support_status": "unknown",
        "unresolved_holds": [
          "effective available memory unknown; hold 8K decision",
          "upstream target support, build flags, pinned source, and toolchain unknown"
        ],
        "cases": [
          {"case": "reproducible_expansion", "bytes_status": "match", "order_status": "match", "expansion_rules_status": "verified", "effective_arguments_status": "verified", "decision": "verified-record-only"},
          {"case": "changed_nested_input", "bytes_status": "mismatch", "order_status": "mismatch", "expansion_rules_status": "verified", "effective_arguments_status": "verified", "decision": "stop-digest-mismatch"},
          {"case": "missing_file", "bytes_status": "missing", "order_status": "unknown", "expansion_rules_status": "verified", "effective_arguments_status": "verified", "decision": "stop-missing-input"},
          {"case": "reference_cycle", "bytes_status": "cycle", "order_status": "unknown", "expansion_rules_status": "verified", "effective_arguments_status": "verified", "decision": "stop-reference-cycle"},
          {"case": "reordered_target_options", "bytes_status": "mismatch", "order_status": "mismatch", "expansion_rules_status": "verified", "effective_arguments_status": "verified", "decision": "stop-order-mismatch"},
          {"case": "unknown_expansion_rules", "bytes_status": "match", "order_status": "match", "expansion_rules_status": "unknown", "effective_arguments_status": "unknown", "decision": "hold-unknown-expansion-rules"}
        ]
      },
      {
        "name": "aarch64",
        "provisional_target": "aarch64",
        "provisional_status": "research",
        "memory_8k_hold": true,
        "support_status": "unknown",
        "unresolved_holds": [
          "total, available, visible-limit, and effective memory unknown; hold 8K decision",
          "accelerator placement unknown (overlapping Intel PCI and DRM views)",
          "upstream target support, offline operation, strict model matching, and overlong-request behavior unknown"
        ],
        "cases": [
          {"case": "reproducible_expansion", "bytes_status": "match", "order_status": "match", "expansion_rules_status": "verified", "effective_arguments_status": "verified", "decision": "verified-record-only"},
          {"case": "changed_nested_input", "bytes_status": "mismatch", "order_status": "mismatch", "expansion_rules_status": "verified", "effective_arguments_status": "verified", "decision": "stop-digest-mismatch"},
          {"case": "missing_file", "bytes_status": "missing", "order_status": "unknown", "expansion_rules_status": "verified", "effective_arguments_status": "verified", "decision": "stop-missing-input"},
          {"case": "reference_cycle", "bytes_status": "cycle", "order_status": "unknown", "expansion_rules_status": "verified", "effective_arguments_status": "verified", "decision": "stop-reference-cycle"},
          {"case": "reordered_target_options", "bytes_status": "mismatch", "order_status": "mismatch", "expansion_rules_status": "verified", "effective_arguments_status": "verified", "decision": "stop-order-mismatch"},
          {"case": "unknown_expansion_rules", "bytes_status": "match", "order_status": "match", "expansion_rules_status": "unknown", "effective_arguments_status": "unknown", "decision": "hold-unknown-expansion-rules"}
        ]
      }
    ]
  }
}
```
