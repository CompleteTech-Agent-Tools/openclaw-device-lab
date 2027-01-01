# Strata position settings reconciliation (companion worksheet)

This document is an **offline companion** to the
[worked context ceiling reconciliation in MODELS.md](MODELS.md#worked-context-ceiling-reconciliation).
It shows how equal context token counts (such as `8192` allocated or observed
slots) can conceal a different model configuration for a **hypothetical model
using rotary position embeddings (RoPE)**.

> **Scope and non-claims:** Every model, build, metadata record, override
> record, report, and hardware inventory reference below is a synthetic
> placeholder. This worksheet makes **no claim** about actual Strata command
> flags, configuration file formats, supported models, backend behavior, or
> output quality. Do not copy live paths, endpoints, credentials, or local
> artifact values into shared notes.

## Why equal context counts are not enough

The `MODELS.md` context ceiling walkthrough reconciles three token counts:
the advertised model ceiling, the advertised build/backend ceiling, and the
verified affordable per-slot capacity. Two configurations can agree on
`context_tokens: 8192` in every one of those slots while still loading
different rotary position settings—for example, a different `scaling_factor`,
`scaling_method`, `rope_freq_base`, or `native_context_tokens`.

For a hypothetical RoPE model, compare four independent sources for the
**exact intended build** before treating the context configuration as
reconciled:

| Source field | Role | Placeholder record |
| --- | --- | --- |
| `pinned_position_settings` | Independently pinned RoPE settings for the intended model revision | `<synthetic-position-pin-record>` |
| `model_metadata` | Position settings read from the local model artifact metadata | `<synthetic-model-metadata-record>` |
| `local_override` | Any local runtime/launcher override applied to position settings | `<synthetic-override-record>` or `<synthetic-override-absence-record>` |
| `effective_reported` | Effective position settings reported by the intended build instance | `<synthetic-effective-report-record>` |

### Documented absence vs. unknown override status

Treat `local_override.status` strictly:

- **`documented_absent`**: A local record explicitly documents that no
  position-setting override is configured for this run (`settings: null`,
  non-empty `record_ref` placeholder). This allows comparison against the
  pinned settings and metadata.
- **`present`**: A local override is configured (`settings` object present,
  non-empty `record_ref` placeholder). Its settings must be compared against
  `pinned_position_settings` and `effective_reported`; if an override changes
  any position parameter (even with the same `context_tokens`), hold.
- **`unknown`**: Override status was not established (`record_ref: null`,
  `settings: null`). Unknown is **not** absence; hold until documented.

### Why reducing the requested window cannot verify loaded settings

Lowering `requested_context_tokens` (for example, from `8192` to `4096`)
changes the requested slot budget only. It **cannot** establish which RoPE
settings were actually loaded by the build:

- A build that accepts and reports `4096` slots can still run with a changed
  `scaling_factor` (for example `2.0` instead of `1.0`), a different
  `scaling_method`, or a different `rope_freq_base`.
- Lowering the request does not turn an `unknown` override or missing
  `effective_reported` record into verified evidence.
- As in `MODELS.md`, changing the requested context requires a fresh fit check
  and fresh observations; it never substitutes for matching position settings.

## Relationship to the two synthetic inventories

This companion reuses the two synthetic inventories from `MODELS.md`:

- **`<synthetic-x86-inventory>`**: Linux `x86_64`, four allowed CPUs, shared
  `avx2` and `sse4_2`, `effective_available_bytes: null`. The 8K hardware
  budget decision in `MODELS.md` remains **hold** until effective memory and
  upstream support are independently verified.
- **`<synthetic-arm-inventory>`**: Linux `aarch64`, four allowed CPUs, shared
  `asimd` and `neon`, overlapping Intel PCI/DRM views, unknown memory and
  effective limits. The 8K hardware decision in `MODELS.md` remains **hold**
  until memory, placement, and upstream support are independently verified.

A `match` result from the position-settings check below establishes only
internal consistency among the four synthetic position-setting records for the
intended build. It **never** clears the separate hardware, memory budget,
service identity, or upstream support gates in `MODELS.md`.

## Worked synthetic examples

The single JSON block below is parsed and recomputed by
`openclaw/skills/tests/test_strata_position_settings.py`. All artifact
references and values are synthetic placeholders.

```json
{
  "schema": "device-lab/strata-position-settings-worksheet/1",
  "intended_build_id": "<synthetic-intended-build-1>",
  "pinned_position_settings": {
    "record_ref": "<synthetic-position-pin-record>",
    "scheme": "<rope-hypothetical>",
    "native_context_tokens": 8192,
    "rope_freq_base": 10000,
    "scaling_method": "none",
    "scaling_factor": 1.0
  },
  "cases": {
    "x86_matching_native_window": {
      "inventory": "<synthetic-x86-inventory>",
      "requested_context_tokens": 8192,
      "intended_build_id": "<synthetic-intended-build-1>",
      "model_metadata": {
        "record_ref": "<synthetic-model-metadata-x86-native>",
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "none",
        "scaling_factor": 1.0
      },
      "local_override": {
        "status": "documented_absent",
        "record_ref": "<synthetic-override-absence-x86>",
        "settings": null
      },
      "effective_reported": {
        "build_id": "<synthetic-intended-build-1>",
        "record_ref": "<synthetic-effective-report-x86-native>",
        "reported_context_tokens": 8192,
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "none",
        "scaling_factor": 1.0
      },
      "expected_position_decision": "match",
      "expected_reason": "all_sources_match_native_window",
      "hardware_gate_status": "still_subject_to_models_md_hold"
    },
    "arm_matching_native_window": {
      "inventory": "<synthetic-arm-inventory>",
      "requested_context_tokens": 8192,
      "intended_build_id": "<synthetic-intended-build-1>",
      "model_metadata": {
        "record_ref": "<synthetic-model-metadata-arm-native>",
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "none",
        "scaling_factor": 1.0
      },
      "local_override": {
        "status": "documented_absent",
        "record_ref": "<synthetic-override-absence-arm>",
        "settings": null
      },
      "effective_reported": {
        "build_id": "<synthetic-intended-build-1>",
        "record_ref": "<synthetic-effective-report-arm-native>",
        "reported_context_tokens": 8192,
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "none",
        "scaling_factor": 1.0
      },
      "expected_position_decision": "match",
      "expected_reason": "all_sources_match_native_window",
      "hardware_gate_status": "still_subject_to_models_md_hold"
    },
    "x86_changed_scaling_same_8192": {
      "inventory": "<synthetic-x86-inventory>",
      "requested_context_tokens": 8192,
      "intended_build_id": "<synthetic-intended-build-1>",
      "model_metadata": {
        "record_ref": "<synthetic-model-metadata-x86-native>",
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "none",
        "scaling_factor": 1.0
      },
      "local_override": {
        "status": "present",
        "record_ref": "<synthetic-override-x86-scaled>",
        "settings": {
          "scheme": "<rope-hypothetical>",
          "native_context_tokens": 8192,
          "rope_freq_base": 10000,
          "scaling_method": "<synthetic-scaled-method>",
          "scaling_factor": 2.0
        }
      },
      "effective_reported": {
        "build_id": "<synthetic-intended-build-1>",
        "record_ref": "<synthetic-effective-report-x86-scaled>",
        "reported_context_tokens": 8192,
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "<synthetic-scaled-method>",
        "scaling_factor": 2.0
      },
      "expected_position_decision": "hold",
      "expected_reason": "position_setting_mismatch",
      "hardware_gate_status": "still_subject_to_models_md_hold"
    },
    "arm_changed_scaling_same_8192": {
      "inventory": "<synthetic-arm-inventory>",
      "requested_context_tokens": 8192,
      "intended_build_id": "<synthetic-intended-build-1>",
      "model_metadata": {
        "record_ref": "<synthetic-model-metadata-arm-scaled>",
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "<synthetic-scaled-method>",
        "scaling_factor": 2.0
      },
      "local_override": {
        "status": "documented_absent",
        "record_ref": "<synthetic-override-absence-arm>",
        "settings": null
      },
      "effective_reported": {
        "build_id": "<synthetic-intended-build-1>",
        "record_ref": "<synthetic-effective-report-arm-scaled>",
        "reported_context_tokens": 8192,
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "<synthetic-scaled-method>",
        "scaling_factor": 2.0
      },
      "expected_position_decision": "hold",
      "expected_reason": "position_setting_mismatch",
      "hardware_gate_status": "still_subject_to_models_md_hold"
    },
    "x86_missing_effective_evidence": {
      "inventory": "<synthetic-x86-inventory>",
      "requested_context_tokens": 8192,
      "intended_build_id": "<synthetic-intended-build-1>",
      "model_metadata": {
        "record_ref": "<synthetic-model-metadata-x86-native>",
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "none",
        "scaling_factor": 1.0
      },
      "local_override": {
        "status": "documented_absent",
        "record_ref": "<synthetic-override-absence-x86>",
        "settings": null
      },
      "effective_reported": null,
      "expected_position_decision": "hold",
      "expected_reason": "missing_effective_evidence",
      "hardware_gate_status": "still_subject_to_models_md_hold"
    },
    "arm_unknown_override_status": {
      "inventory": "<synthetic-arm-inventory>",
      "requested_context_tokens": 8192,
      "intended_build_id": "<synthetic-intended-build-1>",
      "model_metadata": {
        "record_ref": "<synthetic-model-metadata-arm-native>",
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "none",
        "scaling_factor": 1.0
      },
      "local_override": {
        "status": "unknown",
        "record_ref": null,
        "settings": null
      },
      "effective_reported": {
        "build_id": "<synthetic-intended-build-1>",
        "record_ref": "<synthetic-effective-report-arm-native>",
        "reported_context_tokens": 8192,
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "none",
        "scaling_factor": 1.0
      },
      "expected_position_decision": "hold",
      "expected_reason": "unknown_override_status",
      "hardware_gate_status": "still_subject_to_models_md_hold"
    },
    "x86_reduced_window_cannot_prove_settings": {
      "inventory": "<synthetic-x86-inventory>",
      "requested_context_tokens": 4096,
      "intended_build_id": "<synthetic-intended-build-1>",
      "model_metadata": {
        "record_ref": "<synthetic-model-metadata-x86-native>",
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "none",
        "scaling_factor": 1.0
      },
      "local_override": {
        "status": "present",
        "record_ref": "<synthetic-override-x86-scaled>",
        "settings": {
          "scheme": "<rope-hypothetical>",
          "native_context_tokens": 8192,
          "rope_freq_base": 10000,
          "scaling_method": "<synthetic-scaled-method>",
          "scaling_factor": 2.0
        }
      },
      "effective_reported": {
        "build_id": "<synthetic-intended-build-1>",
        "record_ref": "<synthetic-effective-report-x86-4096>",
        "reported_context_tokens": 4096,
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "<synthetic-scaled-method>",
        "scaling_factor": 2.0
      },
      "expected_position_decision": "hold",
      "expected_reason": "position_setting_mismatch",
      "hardware_gate_status": "still_subject_to_models_md_hold"
    },
    "arm_reduced_window_missing_effective_settings": {
      "inventory": "<synthetic-arm-inventory>",
      "requested_context_tokens": 4096,
      "intended_build_id": "<synthetic-intended-build-1>",
      "model_metadata": {
        "record_ref": "<synthetic-model-metadata-arm-native>",
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "none",
        "scaling_factor": 1.0
      },
      "local_override": {
        "status": "documented_absent",
        "record_ref": "<synthetic-override-absence-arm>",
        "settings": null
      },
      "effective_reported": {
        "build_id": "<synthetic-intended-build-1>",
        "record_ref": "<synthetic-effective-report-arm-4096-window-only>",
        "reported_context_tokens": 4096,
        "scheme": null,
        "native_context_tokens": null,
        "rope_freq_base": null,
        "scaling_method": null,
        "scaling_factor": null
      },
      "expected_position_decision": "hold",
      "expected_reason": "missing_effective_evidence",
      "hardware_gate_status": "still_subject_to_models_md_hold"
    },
    "x86_effective_report_from_other_build": {
      "inventory": "<synthetic-x86-inventory>",
      "requested_context_tokens": 8192,
      "intended_build_id": "<synthetic-intended-build-1>",
      "model_metadata": {
        "record_ref": "<synthetic-model-metadata-x86-native>",
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "none",
        "scaling_factor": 1.0
      },
      "local_override": {
        "status": "documented_absent",
        "record_ref": "<synthetic-override-absence-x86>",
        "settings": null
      },
      "effective_reported": {
        "build_id": "<synthetic-other-build-2>",
        "record_ref": "<synthetic-effective-report-other-build>",
        "reported_context_tokens": 8192,
        "scheme": "<rope-hypothetical>",
        "native_context_tokens": 8192,
        "rope_freq_base": 10000,
        "scaling_method": "none",
        "scaling_factor": 1.0
      },
      "expected_position_decision": "hold",
      "expected_reason": "effective_report_build_mismatch",
      "hardware_gate_status": "still_subject_to_models_md_hold"
    }
  }
}
```

## Reading the outcomes

1. **`x86_matching_native_window` and `arm_matching_native_window`**: Both
   synthetic inventories match the pinned native `8192`-slot RoPE settings
   across metadata, documented override absence, and the effective report for
   the intended build. Both remain subject to the separate `MODELS.md`
   hardware, memory budget, and upstream-support holds.
2. **`x86_changed_scaling_same_8192` and `arm_changed_scaling_same_8192`**:
   Both report the exact same `8192` context slots as the pinned configuration,
   yet `scaling_factor` changed from `1.0` to `2.0` (via a local override in
   the x86 case and via model metadata in the ARM case). Both **hold**.
3. **`x86_missing_effective_evidence` and `arm_unknown_override_status`**:
   Missing effective settings and unknown override status both **hold**.
   Neither is treated as matching the pin or as documented absence.
4. **`x86_reduced_window_cannot_prove_settings` and
   `arm_reduced_window_missing_effective_settings`**: Reducing
   `requested_context_tokens` to `4096` does not clear a scaling mismatch and
   does not supply missing position-setting fields from a window-only report.
   Both **hold**.
5. **`x86_effective_report_from_other_build`**: Even when every reported RoPE
   value matches the pin, a report belonging to a different build ID cannot
   verify the intended build. It **holds**.
