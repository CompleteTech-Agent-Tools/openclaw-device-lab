# Strata KV cache geometry companion

This standalone guide is a companion to the
[worked context fit decision](MODELS.md#worked-context-fit-decision) in
`MODELS.md`. It explains how an operator checks the assumed 1.0 GiB
(`1,073,741,824`-byte) context cache component against the pinned model's
declared layer geometry before relying on an 8192-token fit decision.

No model parsing, runtime flags, downloads, or hardware access are part of this
guide. All model metadata below is separate synthetic placeholder data. The two
hardware inventories reuse the existing synthetic dry-run outputs from
`MODELS.md` and remain capacity holds.

## Scope and formula

Hold the control configuration and storage precision fixed:

- One text slot (`text_slots = 1`)
- Target context of `8192` tokens (`context_tokens = 8192`)
- Drafting disabled (`drafting = false`)
- Loopback-only, offline, strict-model, reject-overlong-input control context
- Fixed storage precision (`bytes_per_element = 2`, placeholder label
  `<placeholder-fp16>`)

For a `dense_kv` layout where every layer stores separate key and value caches
for the full context, the stored KV cache payload lower bound in bytes is:

```text
layer_elements_per_token = (key_heads * key_head_width) + (value_heads * value_head_width)
layer_payload_bytes      = text_slots * context_tokens * layer_elements_per_token * bytes_per_element
total_payload_bytes      = sum(group.layer_count * group_layer_payload_bytes for group in layer_groups)
```

Count **stored** `key_heads` and `value_heads` and their respective widths per
layer. Do not substitute `query_heads` for stored KV heads, and do not multiply
one representative layer by every layer when layers differ.

## Lower bound vs. total allocation and measured capacity

The byte total from this formula is only a **lower bound on the KV cache
payload**. It is **not**:

- Total cache allocation (it excludes allocator headers, block or page
  rounding, alignment padding, fragmentation, and backend metadata).
- Total process memory (it excludes weights, runtime overhead, activations,
  scratch buffers, and safety reserve).
- Measured capacity or effective available memory (those must come from the
  host, cgroup, and service budget evidence, never from model metadata).

If the computed payload lower bound already exceeds the assumed context budget
or total available budget, the fit decision is a `shortfall`. If it fits
within the assumed budget, the decision is only a **lower-bound check**; actual
runtime allocation may still be larger.

## Fixed baseline and synthetic inventories

The JSON block below repeats the non-context components from the `MODELS.md`
context fit exercise and binds the two existing synthetic hardware inventories
from `MODELS.md`. Both inventories have `effective_available_bytes: null`, so
both keep a capacity **hold** (`unknown`) regardless of the placeholder model
geometry checked below.

```json
{
  "control": {
    "bind_scope": "loopback",
    "text_slots": 1,
    "context_tokens": 8192,
    "drafting": false,
    "storage_precision": "<placeholder-fp16>",
    "bytes_per_element": 2
  },
  "baseline_budget_bytes": {
    "weights": 3221225472,
    "runtime": 536870912,
    "assumed_context": 1073741824,
    "other_allocations": 536870912,
    "reserve": 1073741824,
    "non_context_bytes": 5368709120,
    "total_requirement_bytes": 6442450944
  },
  "synthetic_inventories": {
    "x86_64": {
      "source": "MODELS.md synthetic x86_64 dry run",
      "platform": {"os": "linux", "architecture": "x86_64", "supported": true},
      "memory": {
        "total_bytes": 8388608,
        "available_bytes": 4194304,
        "visible_cgroup_limit_bytes": 2500000,
        "visible_cgroup_headroom_bytes": 1000000,
        "effective_available_bytes": null,
        "address_limit_bytes": 6000000,
        "cgroup_status": "visible_only"
      },
      "inventory_decision": "hold",
      "fit_decision": "unknown"
    },
    "aarch64": {
      "source": "MODELS.md synthetic aarch64 dry run",
      "platform": {"os": "linux", "architecture": "aarch64", "supported": true},
      "memory": {
        "total_bytes": null,
        "available_bytes": null,
        "visible_cgroup_limit_bytes": null,
        "visible_cgroup_headroom_bytes": null,
        "effective_available_bytes": null,
        "cgroup_status": "unknown"
      },
      "inventory_decision": "hold",
      "fit_decision": "unknown"
    }
  }
}
```

Do not treat the synthetic `x86_64` 8 MiB total or the synthetic `aarch64`
missing memory values as a Strata host budget. Even when a separate
hypothetical `available_bytes` value is supplied below to test arithmetic, the
two hardware inventories themselves stay on `hold`.

## Worked example: uniform layers

In this separate placeholder model (`<synthetic-model-uniform>`), all 32 layers
share the same geometry with 32 query heads and 8 stored key/value heads. The
correct lower bound matches the assumed 1.0 GiB context budget exactly. Using
`query_heads` (32) instead of stored `key_heads` and `value_heads` (8) inflates
the estimate to 4.0 GiB and turns an exact `fit` into a `shortfall`.

```json
{
  "model_id": "<synthetic-model-uniform>",
  "metadata_source": "separate placeholder metadata",
  "layout": "dense_kv",
  "bytes_per_element": 2,
  "total_layers": 32,
  "layer_groups": [
    {
      "group_id": "all_layers",
      "layer_count": 32,
      "query_heads": 32,
      "key_heads": 8,
      "value_heads": 8,
      "key_head_width": 128,
      "value_head_width": 128
    }
  ],
  "expected_payload_bytes": 1073741824,
  "expected_total_requirement_bytes": 6442450944,
  "hypothetical_available_bytes": 6442450944,
  "expected_decision": "fit",
  "matches_assumed_context": true,
  "mistakes": {
    "using_query_heads": {
      "assumed_head_count_per_side": 32,
      "expected_payload_bytes": 4294967296,
      "expected_total_requirement_bytes": 9663676416,
      "hypothetical_available_bytes": 6442450944,
      "expected_decision": "shortfall",
      "changes_fit_decision": true
    }
  }
}
```

## Worked example: distinct layer groups

In this separate placeholder model (`<synthetic-model-grouped>`), the 32 layers
split into two distinct groups, and the heavier group has different key and
value head widths (`128` vs. `256`). Summing each group separately gives
`805,306,368` bytes (768 MiB). Multiplying one representative layer by all 32
layers changes the fit decision in both directions:

- Repeating the 8 heavy layers across all 32 layers estimates `1,610,612,736`
  bytes (1.5 GiB) and flips the 6.0 GiB `fit` into a false `shortfall`.
- Repeating the 24 light layers across all 32 layers estimates `536,870,912`
  bytes (512 MiB) and flips a tighter `6,000,000,000`-byte `shortfall` into a
  false `fit`.

```json
{
  "model_id": "<synthetic-model-grouped>",
  "metadata_source": "separate placeholder metadata",
  "layout": "dense_kv",
  "bytes_per_element": 2,
  "total_layers": 32,
  "layer_groups": [
    {
      "group_id": "light_layers",
      "layer_count": 24,
      "query_heads": 32,
      "key_heads": 4,
      "value_heads": 4,
      "key_head_width": 128,
      "value_head_width": 128
    },
    {
      "group_id": "heavy_asymmetric_layers",
      "layer_count": 8,
      "query_heads": 32,
      "key_heads": 8,
      "value_heads": 8,
      "key_head_width": 128,
      "value_head_width": 256
    }
  ],
  "expected_group_payload_bytes": {
    "light_layers": 402653184,
    "heavy_asymmetric_layers": 402653184
  },
  "expected_payload_bytes": 805306368,
  "expected_total_requirement_bytes": 6174015488,
  "hypothetical_available_bytes": 6442450944,
  "expected_decision": "fit",
  "matches_assumed_context": false,
  "mistakes": {
    "repeat_heavy_group_all_layers": {
      "representative_group_id": "heavy_asymmetric_layers",
      "expected_payload_bytes": 1610612736,
      "expected_total_requirement_bytes": 6979321856,
      "hypothetical_available_bytes": 6442450944,
      "expected_decision": "shortfall",
      "changes_fit_decision": true
    },
    "repeat_light_group_all_layers": {
      "representative_group_id": "light_layers",
      "expected_payload_bytes": 536870912,
      "expected_total_requirement_bytes": 5905580032,
      "hypothetical_available_bytes": 6000000000,
      "true_decision_at_same_budget": "shortfall",
      "expected_decision": "fit",
      "changes_fit_decision": true
    }
  }
}
```

## Unknown geometry and unsupported layouts

Do not guess defaults when any required geometry field is missing, when
`layer_count` values do not sum to `total_layers`, when storage precision is
missing, or when the cache layout is not supported by the simple `dense_kv`
formula (such as sliding-window or compressed latent caches). Record the
decision as `unknown` and hold until the exact architecture and build behavior
are documented.

```json
{
  "cases": {
    "missing_value_width": {
      "layout": "dense_kv",
      "bytes_per_element": 2,
      "total_layers": 32,
      "layer_groups": [
        {
          "group_id": "all_layers",
          "layer_count": 32,
          "query_heads": 32,
          "key_heads": 8,
          "value_heads": 8,
          "key_head_width": 128,
          "value_head_width": null
        }
      ],
      "hypothetical_available_bytes": 6442450944,
      "expected_decision": "unknown"
    },
    "missing_key_heads": {
      "layout": "dense_kv",
      "bytes_per_element": 2,
      "total_layers": 32,
      "layer_groups": [
        {
          "group_id": "all_layers",
          "layer_count": 32,
          "query_heads": 32,
          "key_heads": null,
          "value_heads": 8,
          "key_head_width": 128,
          "value_head_width": 128
        }
      ],
      "hypothetical_available_bytes": 6442450944,
      "expected_decision": "unknown"
    },
    "unsupported_sliding_window": {
      "layout": "sliding_window",
      "bytes_per_element": 2,
      "total_layers": 32,
      "layer_groups": [
        {
          "group_id": "all_layers",
          "layer_count": 32,
          "query_heads": 32,
          "key_heads": 8,
          "value_heads": 8,
          "key_head_width": 128,
          "value_head_width": 128
        }
      ],
      "hypothetical_available_bytes": 6442450944,
      "expected_decision": "unknown"
    },
    "unsupported_latent_cache": {
      "layout": "latent_compressed",
      "bytes_per_element": 2,
      "total_layers": 32,
      "layer_groups": [
        {
          "group_id": "all_layers",
          "layer_count": 32,
          "query_heads": 32,
          "key_heads": 8,
          "value_heads": 8,
          "key_head_width": 128,
          "value_head_width": 128
        }
      ],
      "hypothetical_available_bytes": 6442450944,
      "expected_decision": "unknown"
    },
    "layer_count_mismatch": {
      "layout": "dense_kv",
      "bytes_per_element": 2,
      "total_layers": 32,
      "layer_groups": [
        {
          "group_id": "partial",
          "layer_count": 28,
          "query_heads": 32,
          "key_heads": 8,
          "value_heads": 8,
          "key_head_width": 128,
          "value_head_width": 128
        }
      ],
      "hypothetical_available_bytes": 6442450944,
      "expected_decision": "unknown"
    },
    "missing_precision": {
      "layout": "dense_kv",
      "bytes_per_element": null,
      "total_layers": 32,
      "layer_groups": [
        {
          "group_id": "all_layers",
          "layer_count": 32,
          "query_heads": 32,
          "key_heads": 8,
          "value_heads": 8,
          "key_head_width": 128,
          "value_head_width": 128
        }
      ],
      "hypothetical_available_bytes": 6442450944,
      "expected_decision": "unknown"
    }
  }
}
```

## Verification command

From the repository root, verify all worked examples, negative cases, and
both synthetic inventory holds with:

```sh
python3.13 -B -m unittest discover -s openclaw/skills/tests -p 'test_strata_cache_geometry.py' -v
```
