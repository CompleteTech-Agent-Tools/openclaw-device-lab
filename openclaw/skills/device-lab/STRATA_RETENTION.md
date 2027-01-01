# Strata context retention rehearsal

This document is a **standalone offline companion** to the
[Strata preparation worksheet](MODELS.md#strata-preparation-worksheet). It
rehearses how a declared `8192`-token context window can still leave
uncertainty about whether the earliest input tokens stay retained throughout
generation.

This is a **source-only offline rehearsal**:

- It sends no prompts, starts no service, installs nothing, and downloads
  nothing.
- It invents no Strata flags, config keys, API parameters, or upstream support
  claims.
- It leaves existing archive rules unchanged.
- All records, digests, token counts, and policy names below are synthetic
  placeholders.

## Why a declared 8192-token context is not enough

A service reporting `8192` context tokens establishes only a declared window
size. It does not by itself prove that the earliest rendered input tokens
(including special tokens such as chat delimiters or BOS/EOS markers) stay in
context while the model generates up to its full output allowance.

Retention fails or becomes uncertain when:

1. **Silent prefix discard** accepts an overlong request by dropping the
   oldest input tokens before generation starts.
2. **Sliding window shift** accepts the request and evicts the oldest input
   tokens as generated output pushes the sequence past the effective window.
3. **Missing policy evidence** leaves an otherwise matching `full_history_control`
   unverified, so earliest-input retention is unknown.
4. **Intended/effective disagreement** occurs when the runtime uses a smaller
   context, a different policy, or disables explicit overlong rejection.
5. **Template overhead or incomplete output allowance** is omitted from token
   accounting, hiding an overflow past the boundary.

## Synthetic hardware inventories and capacity holds

The two synthetic inventories below reuse the `x86_64` and `aarch64` dry runs
from [MODELS.md](MODELS.md#offline-synthetic-hardware-dry-run). Each
inventory's capacity hold is kept explicitly **separate** from any hypothetical
operator budget evidence. Neither probe establishes accelerator placement,
upstream Strata support, or effective available memory.

```json
{
  "inventories": {
    "x86_64": {
      "inventory_id": "<synthetic-x86-inventory>",
      "probe": {
        "os": "linux",
        "architecture": "x86_64",
        "supported": true,
        "affinity_count": 4,
        "features": ["avx2", "sse4_2"],
        "effective_available_bytes": null,
        "cgroup_status": "visible_only",
        "gpu_pci_status": "unknown",
        "gpu_drm_status": "unknown",
        "gpu_backend_status": "not_checked"
      },
      "provisional_target": "x86_64",
      "capacity_hold": "hold",
      "capacity_hold_reason": "effective_available_bytes is null; probe cannot satisfy the 6.0 GiB hypothetical 8K budget",
      "hypothetical_operator_evidence": {
        "status": "hypothetical-separate-from-inventory",
        "affordable_per_slot_gib": 6.0,
        "components_gib": {
          "weights": 3.0,
          "runtime": 0.5,
          "context_cache": 1.0,
          "other_allocations": 0.5,
          "safety_reserve": 1.0
        },
        "affordable_per_slot_tokens": 8192
      }
    },
    "aarch64": {
      "inventory_id": "<synthetic-arm-inventory>",
      "probe": {
        "os": "linux",
        "architecture": "aarch64",
        "supported": true,
        "affinity_count": 4,
        "features": ["asimd", "neon"],
        "effective_available_bytes": null,
        "cgroup_status": "unknown",
        "gpu_pci_status": "observed",
        "gpu_pci_intel_count": 1,
        "gpu_drm_status": "observed",
        "gpu_drm_intel_count": 1,
        "gpu_backend_status": "not_checked"
      },
      "provisional_target": "aarch64",
      "capacity_hold": "hold",
      "capacity_hold_reason": "memory and effective limits are missing; overlapping Intel PCI/DRM views do not prove placement",
      "hypothetical_operator_evidence": {
        "status": "hypothetical-separate-from-inventory",
        "affordable_per_slot_gib": 6.0,
        "components_gib": {
          "weights": 3.0,
          "runtime": 0.5,
          "context_cache": 1.0,
          "other_allocations": 0.5,
          "safety_reserve": 1.0
        },
        "affordable_per_slot_tokens": 8192
      }
    }
  }
}
```

Even when a worked retention case below reaches `allow_hypothetical_retention`,
the underlying inventory remains at `capacity_hold: "hold"`. Hypothetical
operator evidence never waives a missing `effective_available_bytes` probe
reading.

## Placeholder pinned records

The records below pin one synthetic build, model, tokenizer, quantization, and
chat template. They follow the same placeholder convention as
[MODELS.md](MODELS.md#worked-model-bundle-comparison). A matching SHA-256
digest establishes byte consistency only; it does not prove authorship,
compatibility, or retention behavior.

```json
{
  "pinned_records": {
    "build": {
      "source_revision": "<synthetic-source-r1>",
      "build_id": "<synthetic-build-r1>",
      "output_ref": "<synthetic-output-r1>",
      "bytes_utf8": "synthetic-strata-build-v1",
      "sha256": "52bda6be542eae55845b7a465073e3538303cd620a5d3b721920d2c0bf530ef0"
    },
    "model": {
      "revision": "<synthetic-model-r1>",
      "bytes_utf8": "synthetic-model-v1",
      "sha256": "bc0cedf681bcc6cd384c7a73c917f7c91b45f705957995b970fd3d90a85d82ab"
    },
    "tokenizer": {
      "revision": "<synthetic-tokenizer-r1>",
      "bytes_utf8": "synthetic-tokenizer-v1",
      "sha256": "5f4f38e5058138b6585fb66935829e29a3b32f59781d0a4a47b82adc1bad9343"
    },
    "quantization": "<q4-synthetic>",
    "template": {
      "revision": "<synthetic-template-r1>",
      "bytes_utf8": "synthetic-template-v1",
      "sha256": "5882de45e042277a18f4e62eb907d4f83a0dc835e27effcf43a24a8e82211019"
    }
  }
}
```

## Retention policies and accounting rules

The three policy labels below are **synthetic rehearsal names**, not Strata
options:

| Synthetic policy | Behavior when `total_required_tokens > effective.context_tokens` | Earliest input retained? |
| --- | --- | --- |
| `full_history_control` | Explicitly rejects overlong requests when `reject_overlong_input` is `true` | `true` only if verified, matching, explicit reject enabled, and within budget |
| `silent_prefix_discard` | Drops earliest input tokens before generation so the suffix fits | `false` when overflowing (`dropped = total_required - effective.context_tokens`) |
| `sliding_window_shift` | Shifts the context window forward as output grows, evicting earliest input tokens | `false` when overflowing (`dropped = total_required - effective.context_tokens`) |

Count both rendered input (including special tokens) and the complete output
allowance:

```text
rendered_input_tokens = body_input_tokens + special_tokens
total_required_tokens = rendered_input_tokens + output_allowance_tokens
headroom_tokens       = effective.context_tokens - total_required_tokens
```

Apply the decision rules in order:

1. If `policy_evidence_status != "verified"`, return `hold`.
2. If `intended` differs from `effective` on any field (`context_tokens`,
   `retention_policy`, or `reject_overlong_input`), return `hold`.
3. If `effective.reject_overlong_input` is not `true`, return `hold`.
4. If `effective.retention_policy != "full_history_control"`, return `hold`.
5. If `total_required_tokens > effective.context_tokens`, return
   `reject_overlong`.
6. Otherwise return `allow_hypothetical_retention` (keeping the inventory's
   `capacity_hold` at `"hold"`).

## Worked retention cases

Each case below is parsed and independently verified by
`openclaw/skills/tests/test_strata_retention.py`.

```json
{
  "cases": {
    "exact_8192_fit_control": {
      "inventory": "x86_64",
      "inventory_capacity_hold": "hold",
      "body_input_tokens": 7100,
      "special_tokens": 68,
      "rendered_input_tokens": 7168,
      "output_allowance_tokens": 1024,
      "total_required_tokens": 8192,
      "intended": {
        "context_tokens": 8192,
        "retention_policy": "full_history_control",
        "reject_overlong_input": true
      },
      "effective": {
        "context_tokens": 8192,
        "retention_policy": "full_history_control",
        "reject_overlong_input": true
      },
      "policy_evidence_status": "verified",
      "headroom_tokens": 0,
      "dropped_earliest_tokens": 0,
      "earliest_input_retained": true,
      "expected_decision": "allow_hypothetical_retention"
    },
    "one_past_boundary_full_history_reject": {
      "inventory": "x86_64",
      "inventory_capacity_hold": "hold",
      "body_input_tokens": 7101,
      "special_tokens": 68,
      "rendered_input_tokens": 7169,
      "output_allowance_tokens": 1024,
      "total_required_tokens": 8193,
      "intended": {
        "context_tokens": 8192,
        "retention_policy": "full_history_control",
        "reject_overlong_input": true
      },
      "effective": {
        "context_tokens": 8192,
        "retention_policy": "full_history_control",
        "reject_overlong_input": true
      },
      "policy_evidence_status": "verified",
      "headroom_tokens": -1,
      "dropped_earliest_tokens": 0,
      "earliest_input_retained": false,
      "expected_decision": "reject_overlong"
    },
    "one_past_boundary_silent_prefix_discard": {
      "inventory": "aarch64",
      "inventory_capacity_hold": "hold",
      "body_input_tokens": 7101,
      "special_tokens": 68,
      "rendered_input_tokens": 7169,
      "output_allowance_tokens": 1024,
      "total_required_tokens": 8193,
      "intended": {
        "context_tokens": 8192,
        "retention_policy": "full_history_control",
        "reject_overlong_input": true
      },
      "effective": {
        "context_tokens": 8192,
        "retention_policy": "silent_prefix_discard",
        "reject_overlong_input": false
      },
      "policy_evidence_status": "verified",
      "headroom_tokens": -1,
      "dropped_earliest_tokens": 1,
      "earliest_input_retained": false,
      "expected_decision": "hold"
    },
    "one_past_boundary_sliding_window_shift": {
      "inventory": "x86_64",
      "inventory_capacity_hold": "hold",
      "body_input_tokens": 7100,
      "special_tokens": 68,
      "rendered_input_tokens": 7168,
      "output_allowance_tokens": 1025,
      "total_required_tokens": 8193,
      "intended": {
        "context_tokens": 8192,
        "retention_policy": "full_history_control",
        "reject_overlong_input": true
      },
      "effective": {
        "context_tokens": 8192,
        "retention_policy": "sliding_window_shift",
        "reject_overlong_input": false
      },
      "policy_evidence_status": "verified",
      "headroom_tokens": -1,
      "dropped_earliest_tokens": 1,
      "earliest_input_retained": false,
      "expected_decision": "hold"
    },
    "unverified_full_history_control": {
      "inventory": "aarch64",
      "inventory_capacity_hold": "hold",
      "body_input_tokens": 7100,
      "special_tokens": 68,
      "rendered_input_tokens": 7168,
      "output_allowance_tokens": 1024,
      "total_required_tokens": 8192,
      "intended": {
        "context_tokens": 8192,
        "retention_policy": "full_history_control",
        "reject_overlong_input": true
      },
      "effective": {
        "context_tokens": 8192,
        "retention_policy": "full_history_control",
        "reject_overlong_input": true
      },
      "policy_evidence_status": "missing",
      "headroom_tokens": 0,
      "dropped_earliest_tokens": null,
      "earliest_input_retained": null,
      "expected_decision": "hold"
    },
    "intended_effective_context_mismatch": {
      "inventory": "x86_64",
      "inventory_capacity_hold": "hold",
      "body_input_tokens": 7100,
      "special_tokens": 68,
      "rendered_input_tokens": 7168,
      "output_allowance_tokens": 1024,
      "total_required_tokens": 8192,
      "intended": {
        "context_tokens": 8192,
        "retention_policy": "full_history_control",
        "reject_overlong_input": true
      },
      "effective": {
        "context_tokens": 4096,
        "retention_policy": "full_history_control",
        "reject_overlong_input": true
      },
      "policy_evidence_status": "verified",
      "headroom_tokens": -4096,
      "dropped_earliest_tokens": 0,
      "earliest_input_retained": false,
      "expected_decision": "hold"
    },
    "missing_overlong_rejection_flag": {
      "inventory": "aarch64",
      "inventory_capacity_hold": "hold",
      "body_input_tokens": 7100,
      "special_tokens": 68,
      "rendered_input_tokens": 7168,
      "output_allowance_tokens": 1024,
      "total_required_tokens": 8192,
      "intended": {
        "context_tokens": 8192,
        "retention_policy": "full_history_control",
        "reject_overlong_input": true
      },
      "effective": {
        "context_tokens": 8192,
        "retention_policy": "full_history_control",
        "reject_overlong_input": false
      },
      "policy_evidence_status": "verified",
      "headroom_tokens": 0,
      "dropped_earliest_tokens": 0,
      "earliest_input_retained": null,
      "expected_decision": "hold"
    },
    "special_tokens_push_over_boundary": {
      "inventory": "x86_64",
      "inventory_capacity_hold": "hold",
      "body_input_tokens": 7168,
      "special_tokens": 68,
      "rendered_input_tokens": 7236,
      "output_allowance_tokens": 1024,
      "total_required_tokens": 8260,
      "intended": {
        "context_tokens": 8192,
        "retention_policy": "full_history_control",
        "reject_overlong_input": true
      },
      "effective": {
        "context_tokens": 8192,
        "retention_policy": "full_history_control",
        "reject_overlong_input": true
      },
      "policy_evidence_status": "verified",
      "headroom_tokens": -68,
      "dropped_earliest_tokens": 0,
      "earliest_input_retained": false,
      "expected_decision": "reject_overlong"
    }
  }
}
```

### Reading the cases

- **`exact_8192_fit_control`**: `7100` body tokens + `68` special tokens =
  `7168` rendered input tokens; plus `1024` output allowance = `8192`. Every
  setting matches and policy evidence is verified, so retention is allowed
  **hypothetically only**. The `x86_64` inventory stays on capacity `hold`.
- **`one_past_boundary_full_history_reject`**: One extra input token (`7169 +
  1024 = 8193`) crosses the boundary. Because `full_history_control` has
  explicit overlong rejection verified, the decision is `reject_overlong` with
  zero tokens silently dropped.
- **`one_past_boundary_silent_prefix_discard`**: The same `8193`-token demand
  under a synthetic silent-prefix policy drops `1` earliest input token.
  Intended and effective settings disagree, explicit rejection is disabled, and
  the policy is not the control, so the decision is `hold`.
- **`one_past_boundary_sliding_window_shift`**: Input (`7168`) fits on its own,
  but increasing the output allowance by `1` to `1025` pushes total demand to
  `8193`, shifting `1` earliest input token out of the window as output grows.
  Decision is `hold`.
- **`unverified_full_history_control`**: Even with exact `8192`-token fit and
  matching intended/effective fields, `policy_evidence_status: "missing"`
  leaves both `dropped_earliest_tokens` and `earliest_input_retained` as `null`
  and holds the run.
- **`intended_effective_context_mismatch`**: The operator intended `8192`,
  while the effective context is `4096`. Headroom becomes `-4096`, earliest
  input cannot be retained, and the decision is `hold`.
- **`missing_overlong_rejection_flag`**: Fits exactly at `8192`, but effective
  `reject_overlong_input` is `false`. Without explicit overlong rejection,
  retention guarantees cannot be relied on and the decision is `hold`.
- **`special_tokens_push_over_boundary`**: Ignoring special tokens makes the
  request look like an exact fit (`7168 + 1024 = 8192`), but adding `68`
  special tokens raises rendered total demand to `8260` (`-68` headroom),
  requiring `reject_overlong`.

## Rehearsal limits and non-claims

- This rehearsal is offline and source-only; it sends no prompts and starts no
  service.
- No Strata CLI flags, API options, or support claims are asserted or invented.
- Archive rules are unchanged.
- Both synthetic inventories remain on `capacity_hold: "hold"`.
- Placeholder digests and hypothetical 6.0 GiB operator budgets do not establish
  real host memory, artifact authorship, or runtime behavior.
- Before authorizing prompts on a real host, an operator must independently
  verify effective memory capacity, exact pinned artifacts, rendered token
  counts (including special tokens), complete output allowance, retention
  policy evidence, and explicit overlong rejection in the pinned build.
