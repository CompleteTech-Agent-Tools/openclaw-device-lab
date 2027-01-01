# Strata optional build inputs companion worksheet

This is an offline companion to the
[Strata preparation worksheet](MODELS.md#strata-preparation-worksheet) in
`MODELS.md`. It shows how an external operator checks whether an offline
rebuild silently discovered or dropped an optional dependency while keeping
source, toolchain, required inputs, and requested settings fixed.

All component identifiers, revisions, byte strings, digests, and settings
below are synthetic placeholders only. This worksheet does not name or invent
Strata dependencies, does not run a build, does not query a package manager,
and does not claim platform or target support.

## Fixed baseline inputs

Hold the following fields constant across every optional-input comparison:

- `source_revision`: pinned upstream source revision placeholder
- `toolchain`: pinned compiler and toolchain revision placeholder
- `required_inputs`: pinned required inputs and their byte digests
- `requested_settings`: offline, strict-model, overlong-request rejection,
  loopback bind scope, single text slot, drafting disabled, and requested
  context token count

If any fixed field changes, stop the optional-input comparison and reconcile
that baseline change separately before reviewing optional components.

## Reused synthetic inventory examples

Reuse the two synthetic `hardware.probe` inventory examples from
[`MODELS.md`](MODELS.md#offline-synthetic-hardware-dry-run). Their unrelated
capacity holds stay in effect regardless of whether optional inputs match.
Matching optional inputs never proves memory fit, accelerator placement,
backend readiness, or upstream target support.

```json
{
  "inventories": {
    "x86_64": {
      "provisional_target": "x86_64",
      "preserved_holds": ["memory_budget_unknown"],
      "inventory": {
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
    },
    "aarch64": {
      "provisional_target": "aarch64",
      "preserved_holds": ["memory_budget_unknown", "accelerator_placement_unknown"],
      "inventory": {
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
    }
  }
}
```

## Component state rules

Record each optional component in the build discovery report with one of three
explicit states:

| State | Meaning | Effect on comparison |
| --- | --- | --- |
| `enabled` | Discovery confirmed this component was included in the build, with resolved `revision`, `bytes`, and `record_sha256`. | Allowed only when the component is intended `enabled` with matching `revision` and digest. |
| `absent` | Discovery confirmed this component was **not** included in the build. | Satisfies an `excluded` intent; fails if the component was intended `enabled`. |
| `unknown` | Discovery was incomplete, unreadable, or silent for this component. | Never treat `unknown` as `absent`. Always hold the comparison as `incomplete`. |

Independent comparison rules:

1. Reject duplicate JSON keys and duplicate component IDs in either
   `intended_optional` or `observed_optional`.
2. Require every case's `fixed_inputs` to match the baseline verbatim.
3. Require `report_complete` to be `true` for a pass; `report_complete: false`
   or any component in state `unknown` holds the outcome as `incomplete`.
4. Compare optional component records by `id` rather than list position, so a
   reordered list still matches when every entry agrees.
5. Every component intended `enabled` must be observed `enabled` with matching
   `revision` and `sha256` (recomputed from UTF-8 `bytes` and matching
   `record_sha256`).
6. Every component intended `excluded` must be observed `absent` (confirmed
   absence, not `unknown` and not `enabled`).
7. Any observed `enabled` component missing from `intended_optional` fails as
   an unexpected local component.
8. Preserve the referenced inventory's `preserved_holds` on every outcome.

## Worked optional-input comparison

Compare the independently pinned `intended_optional` list (including the
deliberate exclusion of `<optional-component-c>`) against each case's
`observed_optional` discovery report. Every `record_sha256` and `sha256` is
the SHA-256 hex digest of its UTF-8 synthetic `bytes` fixture string.

```json
{
  "fixed_inputs": {
    "source_revision": "<synthetic-source-r1>",
    "toolchain": "<synthetic-toolchain-r1>",
    "required_inputs": [
      {
        "id": "<required-input-1>",
        "revision": "<synthetic-required-r1>",
        "bytes": "synthetic-required-r1",
        "sha256": "d104e091121c7d865a79c43adafc32affcc26f2969ed21c415947a670a5e2d6c"
      }
    ],
    "requested_settings": {
      "offline": true,
      "strict_model": true,
      "reject_overlong_input": true,
      "bind_scope": "loopback",
      "text_slots": 1,
      "drafting": false,
      "context_tokens": 8192
    }
  },
  "intended_optional": [
    {
      "id": "<optional-component-a>",
      "intent": "enabled",
      "revision": "<synthetic-opt-a-r1>",
      "sha256": "f3eb4709a499c88b1e3dced271c8b499a6b588cb1ad7c73be6bce1fdd844d293"
    },
    {
      "id": "<optional-component-b>",
      "intent": "enabled",
      "revision": "<synthetic-opt-b-r1>",
      "sha256": "1db9968feb6d87d96b54d563f17589e61920d1002638a97c14199bdced996efc"
    },
    {
      "id": "<optional-component-c>",
      "intent": "excluded",
      "revision": null,
      "sha256": null
    }
  ],
  "cases": {
    "matching": {
      "inventory_ref": "x86_64",
      "preserved_holds": ["memory_budget_unknown"],
      "fixed_inputs": {
        "source_revision": "<synthetic-source-r1>",
        "toolchain": "<synthetic-toolchain-r1>",
        "required_inputs": [
          {
            "id": "<required-input-1>",
            "revision": "<synthetic-required-r1>",
            "bytes": "synthetic-required-r1",
            "sha256": "d104e091121c7d865a79c43adafc32affcc26f2969ed21c415947a670a5e2d6c"
          }
        ],
        "requested_settings": {
          "offline": true,
          "strict_model": true,
          "reject_overlong_input": true,
          "bind_scope": "loopback",
          "text_slots": 1,
          "drafting": false,
          "context_tokens": 8192
        }
      },
      "report_complete": true,
      "observed_optional": [
        {
          "id": "<optional-component-a>",
          "state": "enabled",
          "revision": "<synthetic-opt-a-r1>",
          "bytes": "synthetic-opt-a-r1",
          "record_sha256": "f3eb4709a499c88b1e3dced271c8b499a6b588cb1ad7c73be6bce1fdd844d293"
        },
        {
          "id": "<optional-component-b>",
          "state": "enabled",
          "revision": "<synthetic-opt-b-r1>",
          "bytes": "synthetic-opt-b-r1",
          "record_sha256": "1db9968feb6d87d96b54d563f17589e61920d1002638a97c14199bdced996efc"
        },
        {
          "id": "<optional-component-c>",
          "state": "absent",
          "revision": null,
          "bytes": null,
          "record_sha256": null
        }
      ],
      "expected_outcome": "match",
      "expected_status": "pass",
      "expected_findings": []
    },
    "reordered_match": {
      "inventory_ref": "aarch64",
      "preserved_holds": ["memory_budget_unknown", "accelerator_placement_unknown"],
      "fixed_inputs": {
        "source_revision": "<synthetic-source-r1>",
        "toolchain": "<synthetic-toolchain-r1>",
        "required_inputs": [
          {
            "id": "<required-input-1>",
            "revision": "<synthetic-required-r1>",
            "bytes": "synthetic-required-r1",
            "sha256": "d104e091121c7d865a79c43adafc32affcc26f2969ed21c415947a670a5e2d6c"
          }
        ],
        "requested_settings": {
          "offline": true,
          "strict_model": true,
          "reject_overlong_input": true,
          "bind_scope": "loopback",
          "text_slots": 1,
          "drafting": false,
          "context_tokens": 8192
        }
      },
      "report_complete": true,
      "observed_optional": [
        {
          "id": "<optional-component-c>",
          "state": "absent",
          "revision": null,
          "bytes": null,
          "record_sha256": null
        },
        {
          "id": "<optional-component-b>",
          "state": "enabled",
          "revision": "<synthetic-opt-b-r1>",
          "bytes": "synthetic-opt-b-r1",
          "record_sha256": "1db9968feb6d87d96b54d563f17589e61920d1002638a97c14199bdced996efc"
        },
        {
          "id": "<optional-component-a>",
          "state": "enabled",
          "revision": "<synthetic-opt-a-r1>",
          "bytes": "synthetic-opt-a-r1",
          "record_sha256": "f3eb4709a499c88b1e3dced271c8b499a6b588cb1ad7c73be6bce1fdd844d293"
        }
      ],
      "expected_outcome": "match",
      "expected_status": "pass",
      "expected_findings": []
    },
    "unexpected_local_component": {
      "inventory_ref": "x86_64",
      "preserved_holds": ["memory_budget_unknown"],
      "fixed_inputs": {
        "source_revision": "<synthetic-source-r1>",
        "toolchain": "<synthetic-toolchain-r1>",
        "required_inputs": [
          {
            "id": "<required-input-1>",
            "revision": "<synthetic-required-r1>",
            "bytes": "synthetic-required-r1",
            "sha256": "d104e091121c7d865a79c43adafc32affcc26f2969ed21c415947a670a5e2d6c"
          }
        ],
        "requested_settings": {
          "offline": true,
          "strict_model": true,
          "reject_overlong_input": true,
          "bind_scope": "loopback",
          "text_slots": 1,
          "drafting": false,
          "context_tokens": 8192
        }
      },
      "report_complete": true,
      "observed_optional": [
        {
          "id": "<optional-component-a>",
          "state": "enabled",
          "revision": "<synthetic-opt-a-r1>",
          "bytes": "synthetic-opt-a-r1",
          "record_sha256": "f3eb4709a499c88b1e3dced271c8b499a6b588cb1ad7c73be6bce1fdd844d293"
        },
        {
          "id": "<optional-component-b>",
          "state": "enabled",
          "revision": "<synthetic-opt-b-r1>",
          "bytes": "synthetic-opt-b-r1",
          "record_sha256": "1db9968feb6d87d96b54d563f17589e61920d1002638a97c14199bdced996efc"
        },
        {
          "id": "<optional-component-c>",
          "state": "absent",
          "revision": null,
          "bytes": null,
          "record_sha256": null
        },
        {
          "id": "<optional-component-d>",
          "state": "enabled",
          "revision": "<synthetic-opt-d-r1>",
          "bytes": "synthetic-opt-d-r1",
          "record_sha256": "29dd746a0085e40eeb03fb65dc589efbf75cc207969b3d942d92b96a55fcc7f9"
        }
      ],
      "expected_outcome": "mismatch",
      "expected_status": "stop",
      "expected_findings": [
        {"code": "unexpected_component", "id": "<optional-component-d>"}
      ]
    },
    "missing_intended_component": {
      "inventory_ref": "aarch64",
      "preserved_holds": ["memory_budget_unknown", "accelerator_placement_unknown"],
      "fixed_inputs": {
        "source_revision": "<synthetic-source-r1>",
        "toolchain": "<synthetic-toolchain-r1>",
        "required_inputs": [
          {
            "id": "<required-input-1>",
            "revision": "<synthetic-required-r1>",
            "bytes": "synthetic-required-r1",
            "sha256": "d104e091121c7d865a79c43adafc32affcc26f2969ed21c415947a670a5e2d6c"
          }
        ],
        "requested_settings": {
          "offline": true,
          "strict_model": true,
          "reject_overlong_input": true,
          "bind_scope": "loopback",
          "text_slots": 1,
          "drafting": false,
          "context_tokens": 8192
        }
      },
      "report_complete": true,
      "observed_optional": [
        {
          "id": "<optional-component-a>",
          "state": "enabled",
          "revision": "<synthetic-opt-a-r1>",
          "bytes": "synthetic-opt-a-r1",
          "record_sha256": "f3eb4709a499c88b1e3dced271c8b499a6b588cb1ad7c73be6bce1fdd844d293"
        },
        {
          "id": "<optional-component-b>",
          "state": "absent",
          "revision": null,
          "bytes": null,
          "record_sha256": null
        },
        {
          "id": "<optional-component-c>",
          "state": "absent",
          "revision": null,
          "bytes": null,
          "record_sha256": null
        }
      ],
      "expected_outcome": "mismatch",
      "expected_status": "stop",
      "expected_findings": [
        {"code": "missing_intended", "id": "<optional-component-b>"}
      ]
    },
    "different_revision": {
      "inventory_ref": "x86_64",
      "preserved_holds": ["memory_budget_unknown"],
      "fixed_inputs": {
        "source_revision": "<synthetic-source-r1>",
        "toolchain": "<synthetic-toolchain-r1>",
        "required_inputs": [
          {
            "id": "<required-input-1>",
            "revision": "<synthetic-required-r1>",
            "bytes": "synthetic-required-r1",
            "sha256": "d104e091121c7d865a79c43adafc32affcc26f2969ed21c415947a670a5e2d6c"
          }
        ],
        "requested_settings": {
          "offline": true,
          "strict_model": true,
          "reject_overlong_input": true,
          "bind_scope": "loopback",
          "text_slots": 1,
          "drafting": false,
          "context_tokens": 8192
        }
      },
      "report_complete": true,
      "observed_optional": [
        {
          "id": "<optional-component-a>",
          "state": "enabled",
          "revision": "<synthetic-opt-a-r1>",
          "bytes": "synthetic-opt-a-r1",
          "record_sha256": "f3eb4709a499c88b1e3dced271c8b499a6b588cb1ad7c73be6bce1fdd844d293"
        },
        {
          "id": "<optional-component-b>",
          "state": "enabled",
          "revision": "<synthetic-opt-b-r2>",
          "bytes": "synthetic-opt-b-r2",
          "record_sha256": "27a155482473cee4833eeda3bd80f97464783c068896dce4e6a865cbf8a5bc55"
        },
        {
          "id": "<optional-component-c>",
          "state": "absent",
          "revision": null,
          "bytes": null,
          "record_sha256": null
        }
      ],
      "expected_outcome": "mismatch",
      "expected_status": "stop",
      "expected_findings": [
        {"code": "revision_or_digest_mismatch", "id": "<optional-component-b>"}
      ]
    },
    "incomplete_discovery_report": {
      "inventory_ref": "aarch64",
      "preserved_holds": ["memory_budget_unknown", "accelerator_placement_unknown"],
      "fixed_inputs": {
        "source_revision": "<synthetic-source-r1>",
        "toolchain": "<synthetic-toolchain-r1>",
        "required_inputs": [
          {
            "id": "<required-input-1>",
            "revision": "<synthetic-required-r1>",
            "bytes": "synthetic-required-r1",
            "sha256": "d104e091121c7d865a79c43adafc32affcc26f2969ed21c415947a670a5e2d6c"
          }
        ],
        "requested_settings": {
          "offline": true,
          "strict_model": true,
          "reject_overlong_input": true,
          "bind_scope": "loopback",
          "text_slots": 1,
          "drafting": false,
          "context_tokens": 8192
        }
      },
      "report_complete": false,
      "observed_optional": [
        {
          "id": "<optional-component-a>",
          "state": "enabled",
          "revision": "<synthetic-opt-a-r1>",
          "bytes": "synthetic-opt-a-r1",
          "record_sha256": "f3eb4709a499c88b1e3dced271c8b499a6b588cb1ad7c73be6bce1fdd844d293"
        },
        {
          "id": "<optional-component-b>",
          "state": "enabled",
          "revision": "<synthetic-opt-b-r1>",
          "bytes": "synthetic-opt-b-r1",
          "record_sha256": "1db9968feb6d87d96b54d563f17589e61920d1002638a97c14199bdced996efc"
        },
        {
          "id": "<optional-component-c>",
          "state": "unknown",
          "revision": null,
          "bytes": null,
          "record_sha256": null
        }
      ],
      "expected_outcome": "incomplete",
      "expected_status": "hold",
      "expected_findings": [
        {"code": "incomplete_report", "id": null},
        {"code": "unknown_component_state", "id": "<optional-component-c>"}
      ]
    },
    "duplicate_entry": {
      "inventory_ref": "x86_64",
      "preserved_holds": ["memory_budget_unknown"],
      "fixed_inputs": {
        "source_revision": "<synthetic-source-r1>",
        "toolchain": "<synthetic-toolchain-r1>",
        "required_inputs": [
          {
            "id": "<required-input-1>",
            "revision": "<synthetic-required-r1>",
            "bytes": "synthetic-required-r1",
            "sha256": "d104e091121c7d865a79c43adafc32affcc26f2969ed21c415947a670a5e2d6c"
          }
        ],
        "requested_settings": {
          "offline": true,
          "strict_model": true,
          "reject_overlong_input": true,
          "bind_scope": "loopback",
          "text_slots": 1,
          "drafting": false,
          "context_tokens": 8192
        }
      },
      "report_complete": true,
      "observed_optional": [
        {
          "id": "<optional-component-a>",
          "state": "enabled",
          "revision": "<synthetic-opt-a-r1>",
          "bytes": "synthetic-opt-a-r1",
          "record_sha256": "f3eb4709a499c88b1e3dced271c8b499a6b588cb1ad7c73be6bce1fdd844d293"
        },
        {
          "id": "<optional-component-a>",
          "state": "enabled",
          "revision": "<synthetic-opt-a-r1>",
          "bytes": "synthetic-opt-a-r1",
          "record_sha256": "f3eb4709a499c88b1e3dced271c8b499a6b588cb1ad7c73be6bce1fdd844d293"
        },
        {
          "id": "<optional-component-b>",
          "state": "enabled",
          "revision": "<synthetic-opt-b-r1>",
          "bytes": "synthetic-opt-b-r1",
          "record_sha256": "1db9968feb6d87d96b54d563f17589e61920d1002638a97c14199bdced996efc"
        },
        {
          "id": "<optional-component-c>",
          "state": "absent",
          "revision": null,
          "bytes": null,
          "record_sha256": null
        }
      ],
      "expected_outcome": "invalid",
      "expected_status": "stop",
      "expected_findings": [
        {"code": "duplicate_entry", "id": "<optional-component-a>"}
      ]
    }
  }
}
```

In `different_revision`, `<optional-component-b>` matches its own
`record_sha256` but still stops because both its revision and digest differ
from the independent pin. In `incomplete_discovery_report`,
`<optional-component-c>` cannot be treated as confirmed `absent` just because
it is deliberately excluded; it remains `unknown` and holds the comparison.
In `duplicate_entry`, repeating `<optional-component-a>` makes the report
invalid even when both entries match the pin.

Even when a case produces `expected_outcome: "match"`, every hold in
`preserved_holds` remains open until separately verified with trusted device
evidence.

## Offline verification

Run only the companion worksheet tests from the repository root:

```sh
python3.13 -B -m unittest discover -s openclaw/skills/tests -p 'test_strata_optional_inputs.py' -v
```

## What stays open

- Real upstream Strata dependency names, build options, and discovery output
  formats are not documented here; fill them from the exact pinned local
  source revision.
- No build was executed, no package manager was queried, and no platform or
  target support is established by this worksheet.
- Capacity holds from both synthetic inventories (`memory_budget_unknown` and
  `accelerator_placement_unknown`) remain unresolved.
