# Strata context cache format allowance companion

This offline companion extends the [MODELS.md](MODELS.md) Strata preparation
worksheet (`### Offline synthetic hardware dry run` and
`### Worked context fit decision`). It shows how an operator checks the
context cache allowance when keys and values use different storage formats.

This document is an arithmetic worksheet only. It contains synthetic
placeholder labels and operator-supplied example numbers. It names no upstream
runtime options, gives no runtime commands, describes no actual build, and
makes no performance claims.

## Synthetic inventory profiles (unknown effective limits intact)

The two inventory profiles below come from the synthetic hardware dry run in
[MODELS.md](MODELS.md). They are observations from synthetic in-memory probe
sources, not real host measurements and not usable memory budgets. Their
unknown effective limits stay intact:

- **`x86_64` synthetic inventory**: Linux `x86_64`, 4 of 8 logical CPUs
  allowed (`avx2`, `sse4_2`), visible CPU quota `[3, 2]`, `quota_cores: null`,
  `cgroup_status: "visible_only"`, `total_bytes: 8388608`,
  `available_bytes: 4194304`, `visible_cgroup_limit_bytes: 2500000`,
  `visible_cgroup_headroom_bytes: 1000000`,
  `effective_available_bytes: null`, `address_limit_bytes: 6000000`, GPU PCI
  and DRM `status: "unknown"`, `backend_status: "not_checked"`.
- **`aarch64` synthetic inventory**: Linux `aarch64`, 4 CPUs allowed
  (`asimd`, `neon`), `total_bytes: null`, `available_bytes: null`,
  `visible_cgroup_limit_bytes: null`, `visible_cgroup_headroom_bytes: null`,
  `effective_available_bytes: null`, `cgroup_status: "unknown"`, one Intel PCI
  view and one Intel DRM view (overlapping views, not two devices),
  `backend_status: "not_checked"`.

Neither synthetic inventory supplies verified effective memory headroom for a
local inference service. Keep both on hold until the operator supplies
separate, trusted capacity evidence.

## Separate hypothetical operator evidence

All layer counts, element counts, storage widths, component bytes, and
available memory values in the worked examples below are **hypothetical
operator-supplied inputs**, separate from the two synthetic inventories above.

For a fixed single slot (`slots = 1`) and `positions = 8192`, using binary
units (`1 GiB = 1,073,741,824 bytes`), compute each side separately from its
own per-layer element count and storage width:

```text
key_bytes            = layers * slots * positions * key_elements_per_layer   * key_width_bytes
value_bytes          = layers * slots * positions * value_elements_per_layer * value_width_bytes
context_cache_bytes  = key_bytes + value_bytes
total_required_bytes = weights_bytes
                     + runtime_bytes
                     + context_cache_bytes
                     + other_allocations_bytes
                     + reserve_bytes
margin_bytes         = available_bytes - total_required_bytes
```

Weight memory (`weights_bytes`), runtime overhead (`runtime_bytes`), other
allocations (`other_allocations_bytes`), and safety reserve (`reserve_bytes`)
remain explicit and separate from `context_cache_bytes`. Do not absorb
overhead or reserve into the cache budget or omit them when checking fit.

When an observed storage format is missing (`null`), the effective
`key_bytes`, `value_bytes`, `context_cache_bytes`, `total_required_bytes`, and
`margin_bytes` are `null` because the operator must not guess an unobserved
format width.

## Gate decision rules

Evaluate every condition below; a single hold blocks proceeding:

1. **Missing effective format evidence** (`observed.key_format` or
   `observed.value_format` is `null`): **hold** with reason
   `missing_effective_format_evidence`, even if `available_bytes` appears
   sufficient.
2. **Pin disagreement** (`observed.key_format != pinned.key_format` or
   `observed.value_format != pinned.value_format`): **hold** with reason
   `format_pin_disagreement`, even if `available_bytes` appears sufficient.
3. **Unknown effective capacity** (`available_bytes` is `null`): **hold** with
   reason `unknown_effective_capacity`.
4. **Capacity shortfall** (`available_bytes < total_required_bytes`, including
   a one-byte shortfall): **hold** with reason `capacity_shortfall`.
5. **Fit**: only when both effective formats are observed, both match their
   pins, effective available capacity is known, and
   `available_bytes >= total_required_bytes`.

A `fit` result in this companion checks only the synthetic cache-format and
capacity arithmetic. It does not authorize starting a service, sending
prompts, or skipping any other gate in [MODELS.md](MODELS.md).

## Worked examples summary

All rows use `slots = 1`, `positions = 8192`, `layers = 32`,
`key_elements_per_layer = 1536`, `value_elements_per_layer = 1024`,
`weights_bytes = 3221225472`, `runtime_bytes = 536870912`,
`other_allocations_bytes = 536870912`, and `reserve_bytes = 1073741824`.

| Case | Pinned K / V | Observed K / V | Context cache bytes | Total required bytes | Available bytes | Margin bytes | Decision | Reasons |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `exact_fit_asymmetric` | `<synthetic-format-2b>` / `<synthetic-format-1b>` | `<synthetic-format-2b>` / `<synthetic-format-1b>` | 1073741824 | 6442450944 | 6442450944 | 0 | `fit` | none |
| `wider_value_breaks_exact_fit` | `<synthetic-format-2b>` / `<synthetic-format-1b>` | `<synthetic-format-2b>` / `<synthetic-format-2b>` | 1342177280 | 6710886400 | 6442450944 | -268435456 | `hold` | `format_pin_disagreement`, `capacity_shortfall` |
| `one_byte_shortfall` | `<synthetic-format-2b>` / `<synthetic-format-1b>` | `<synthetic-format-2b>` / `<synthetic-format-1b>` | 1073741824 | 6442450944 | 6442450943 | -1 | `hold` | `capacity_shortfall` |
| `missing_value_format_sufficient_memory` | `<synthetic-format-2b>` / `<synthetic-format-1b>` | `<synthetic-format-2b>` / `null` | `null` | `null` | 8589934592 | `null` | `hold` | `missing_effective_format_evidence` |
| `missing_key_format_sufficient_memory` | `<synthetic-format-2b>` / `<synthetic-format-1b>` | `null` / `<synthetic-format-1b>` | `null` | `null` | 8589934592 | `null` | `hold` | `missing_effective_format_evidence` |
| `pin_disagreement_sufficient_memory` | `<synthetic-format-2b>` / `<synthetic-format-1b>` | `<synthetic-format-2b>` / `<synthetic-format-2b>` | 1342177280 | 6710886400 | 8589934592 | 1879048192 | `hold` | `format_pin_disagreement` |
| `unknown_effective_capacity` | `<synthetic-format-2b>` / `<synthetic-format-1b>` | `<synthetic-format-2b>` / `<synthetic-format-1b>` | 1073741824 | 6442450944 | `null` | `null` | `hold` | `unknown_effective_capacity` |

In `wider_value_breaks_exact_fit`, weight quantization, runtime overhead,
other allocations, safety reserve, slot count, and context length (`8192`) are
unchanged. Widening only the value storage format from 1 byte per element to
2 bytes per element adds `268,435,456` bytes (`0.25 GiB`) and breaks the exact
`6,442,450,944`-byte (`6.0 GiB`) fit.

## Machine-readable worked worksheet

```json
{
  "evidence_separation": {
    "inventory_profiles_source": "synthetic hardware dry run in MODELS.md",
    "capacity_examples_source": "hypothetical operator-supplied arithmetic only"
  },
  "inventory_profiles": {
    "x86_64": {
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
      },
      "capacity_decision": "hold"
    },
    "aarch64": {
      "platform": {"os": "linux", "architecture": "aarch64", "supported": true},
      "cpu": {
        "affinity_count": 4,
        "features": ["asimd", "neon"]
      },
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
      },
      "capacity_decision": "hold"
    }
  },
  "fixed_parameters": {
    "slots": 1,
    "positions": 8192,
    "gib_bytes": 1073741824
  },
  "format_widths_bytes": {
    "<synthetic-format-1b>": 1,
    "<synthetic-format-2b>": 2,
    "<synthetic-format-4b>": 4
  },
  "cases": {
    "exact_fit_asymmetric": {
      "inventory_profile": "x86_64",
      "layers": 32,
      "key_elements_per_layer": 1536,
      "value_elements_per_layer": 1024,
      "pinned": {
        "key_format": "<synthetic-format-2b>",
        "value_format": "<synthetic-format-1b>"
      },
      "observed": {
        "key_format": "<synthetic-format-2b>",
        "value_format": "<synthetic-format-1b>"
      },
      "components_bytes": {
        "weights_bytes": 3221225472,
        "runtime_bytes": 536870912,
        "other_allocations_bytes": 536870912,
        "reserve_bytes": 1073741824
      },
      "key_bytes": 805306368,
      "value_bytes": 268435456,
      "context_cache_bytes": 1073741824,
      "total_required_bytes": 6442450944,
      "available_bytes": 6442450944,
      "margin_bytes": 0,
      "expected_decision": "fit",
      "expected_reasons": []
    },
    "wider_value_breaks_exact_fit": {
      "inventory_profile": "x86_64",
      "layers": 32,
      "key_elements_per_layer": 1536,
      "value_elements_per_layer": 1024,
      "pinned": {
        "key_format": "<synthetic-format-2b>",
        "value_format": "<synthetic-format-1b>"
      },
      "observed": {
        "key_format": "<synthetic-format-2b>",
        "value_format": "<synthetic-format-2b>"
      },
      "components_bytes": {
        "weights_bytes": 3221225472,
        "runtime_bytes": 536870912,
        "other_allocations_bytes": 536870912,
        "reserve_bytes": 1073741824
      },
      "key_bytes": 805306368,
      "value_bytes": 536870912,
      "context_cache_bytes": 1342177280,
      "total_required_bytes": 6710886400,
      "available_bytes": 6442450944,
      "margin_bytes": -268435456,
      "expected_decision": "hold",
      "expected_reasons": ["format_pin_disagreement", "capacity_shortfall"]
    },
    "one_byte_shortfall": {
      "inventory_profile": "aarch64",
      "layers": 32,
      "key_elements_per_layer": 1536,
      "value_elements_per_layer": 1024,
      "pinned": {
        "key_format": "<synthetic-format-2b>",
        "value_format": "<synthetic-format-1b>"
      },
      "observed": {
        "key_format": "<synthetic-format-2b>",
        "value_format": "<synthetic-format-1b>"
      },
      "components_bytes": {
        "weights_bytes": 3221225472,
        "runtime_bytes": 536870912,
        "other_allocations_bytes": 536870912,
        "reserve_bytes": 1073741824
      },
      "key_bytes": 805306368,
      "value_bytes": 268435456,
      "context_cache_bytes": 1073741824,
      "total_required_bytes": 6442450944,
      "available_bytes": 6442450943,
      "margin_bytes": -1,
      "expected_decision": "hold",
      "expected_reasons": ["capacity_shortfall"]
    },
    "missing_value_format_sufficient_memory": {
      "inventory_profile": "x86_64",
      "layers": 32,
      "key_elements_per_layer": 1536,
      "value_elements_per_layer": 1024,
      "pinned": {
        "key_format": "<synthetic-format-2b>",
        "value_format": "<synthetic-format-1b>"
      },
      "observed": {
        "key_format": "<synthetic-format-2b>",
        "value_format": null
      },
      "components_bytes": {
        "weights_bytes": 3221225472,
        "runtime_bytes": 536870912,
        "other_allocations_bytes": 536870912,
        "reserve_bytes": 1073741824
      },
      "key_bytes": null,
      "value_bytes": null,
      "context_cache_bytes": null,
      "total_required_bytes": null,
      "available_bytes": 8589934592,
      "margin_bytes": null,
      "expected_decision": "hold",
      "expected_reasons": ["missing_effective_format_evidence"]
    },
    "missing_key_format_sufficient_memory": {
      "inventory_profile": "aarch64",
      "layers": 32,
      "key_elements_per_layer": 1536,
      "value_elements_per_layer": 1024,
      "pinned": {
        "key_format": "<synthetic-format-2b>",
        "value_format": "<synthetic-format-1b>"
      },
      "observed": {
        "key_format": null,
        "value_format": "<synthetic-format-1b>"
      },
      "components_bytes": {
        "weights_bytes": 3221225472,
        "runtime_bytes": 536870912,
        "other_allocations_bytes": 536870912,
        "reserve_bytes": 1073741824
      },
      "key_bytes": null,
      "value_bytes": null,
      "context_cache_bytes": null,
      "total_required_bytes": null,
      "available_bytes": 8589934592,
      "margin_bytes": null,
      "expected_decision": "hold",
      "expected_reasons": ["missing_effective_format_evidence"]
    },
    "pin_disagreement_sufficient_memory": {
      "inventory_profile": "aarch64",
      "layers": 32,
      "key_elements_per_layer": 1536,
      "value_elements_per_layer": 1024,
      "pinned": {
        "key_format": "<synthetic-format-2b>",
        "value_format": "<synthetic-format-1b>"
      },
      "observed": {
        "key_format": "<synthetic-format-2b>",
        "value_format": "<synthetic-format-2b>"
      },
      "components_bytes": {
        "weights_bytes": 3221225472,
        "runtime_bytes": 536870912,
        "other_allocations_bytes": 536870912,
        "reserve_bytes": 1073741824
      },
      "key_bytes": 805306368,
      "value_bytes": 536870912,
      "context_cache_bytes": 1342177280,
      "total_required_bytes": 6710886400,
      "available_bytes": 8589934592,
      "margin_bytes": 1879048192,
      "expected_decision": "hold",
      "expected_reasons": ["format_pin_disagreement"]
    },
    "unknown_effective_capacity": {
      "inventory_profile": "aarch64",
      "layers": 32,
      "key_elements_per_layer": 1536,
      "value_elements_per_layer": 1024,
      "pinned": {
        "key_format": "<synthetic-format-2b>",
        "value_format": "<synthetic-format-1b>"
      },
      "observed": {
        "key_format": "<synthetic-format-2b>",
        "value_format": "<synthetic-format-1b>"
      },
      "components_bytes": {
        "weights_bytes": 3221225472,
        "runtime_bytes": 536870912,
        "other_allocations_bytes": 536870912,
        "reserve_bytes": 1073741824
      },
      "key_bytes": 805306368,
      "value_bytes": 268435456,
      "context_cache_bytes": 1073741824,
      "total_required_bytes": 6442450944,
      "available_bytes": null,
      "margin_bytes": null,
      "expected_decision": "hold",
      "expected_reasons": ["unknown_effective_capacity"]
    }
  }
}
```
