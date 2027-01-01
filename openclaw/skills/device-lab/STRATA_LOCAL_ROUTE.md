# CompleteTech LLC · Strata local route check

**Innovation at Every Integration**

This offline check extends the [Strata preparation worksheet](MODELS.md#strata-preparation-worksheet) with a worked comparison of how a client request would reach the pinned local service. It is an operator worksheet only: it includes no network addresses, environment dumps, commands to start or probe services, or assumptions about upstream Strata options.

A declared loopback listener does not by itself establish that the operator's intended client reaches that pinned service directly. Local routing, relays, redirects, or another listener sharing the same label can send requests elsewhere or introduce an intermediary. Keep route evidence separate from listener configuration, and treat an unknown or conflicting route observation as a hold.

## Separate listener scope from effective client route

Record each of the four evidence layers independently using private observations. Do not infer a later layer from an earlier one.

| Layer | Field | What it records | What it does not establish |
| --- | --- | --- | --- |
| Declared listener scope | `declared_listener_scope` | The bind scope declared for the intended service, such as `loopback` | That the intended client uses that listener or avoids relays |
| Effective client route | `effective_client_route` | Independent evidence of the path the intended client would actually take | Absence of a relay or redirect, or the identity of the recipient |
| Relay or redirect | `relay_or_redirect` | Independent evidence of any proxy, forwarder, relay, or redirect in the path | That the request ends at the pinned service instance |
| Final recipient | `final_recipient` | Independent instance and start evidence of the service that would receive requests | That the declared listener was reached directly without an intermediary |

To record `route-matched` for an otherwise matching control:

- `control_checks_matched` must be `true` (all pinned control checks from the [worked offline service comparison](MODELS.md#worked-offline-service-comparison) already match).
- `declared_listener_scope` must be `"loopback"`.
- `effective_client_route` must be `"direct-loopback"`.
- `relay_or_redirect` must be `"none"`.
- `final_recipient` must match the pinned service's `identity`, `instance_evidence`, `start_evidence`, and verified `time_basis`, with `start_precision` sufficient to distinguish candidate starts.

If any layer is missing, unknown, conflicting, or mismatched, record `route_decision: "hold"` and withhold prompts. Label and displayed-minute agreement alone cannot establish the final recipient.

## Independent holds remain active

Passing the route check never clears holds from other parts of the worksheet. Both synthetic inventories from the [offline synthetic hardware dry run](MODELS.md#offline-synthetic-hardware-dry-run) carry independent holds forward:

- **`x86_64` synthetic inventory**: Linux `x86_64` (`platform.supported: true`), provisional native target to investigate. `effective_available_bytes` is `null`, so capacity stays on hold (`capacity`). Upstream target support and build flags are unverified (`upstream-support`).
- **`aarch64` synthetic inventory**: Linux `aarch64` (`platform.supported: true`), provisional native target to research. Memory and effective limits are missing (`capacity`), overlapping Intel PCI and DRM views do not establish accelerator placement (`accelerator-placement`), and upstream target support is unverified (`upstream-support`).
- **Unsupported platform**: An OS with `platform.supported: false` stays on hold (`platform-unsupported`) regardless of route evidence.

All placeholders below are synthetic. Keep real instance records, route observations, and local paths private.

## Worked route comparison

The JSON block below carries both synthetic inventories and a hypothetical verified host through placeholder route comparisons. Every `route_decision`, `overall_decision`, and `hold_reasons` entry follows the rules above.

```json
{
  "pinned_service": {
    "identity": "<synthetic-service-a>",
    "started_at": "<synthetic-minute-a>",
    "instance_evidence": "<synthetic-instance-record-a>",
    "start_evidence": "<synthetic-start-record-a>",
    "time_basis": "<synthetic-verified-time-basis>",
    "start_precision": "<synthetic-sufficient-precision>",
    "declared_listener_scope": "loopback",
    "expected_client_route": "direct-loopback",
    "expected_relay_or_redirect": "none"
  },
  "inventories": {
    "x86_64": {
      "platform_os": "linux",
      "architecture": "x86_64",
      "platform_supported": true,
      "effective_available_bytes": null,
      "capacity_status": "hold",
      "platform_status": "provisional-investigate",
      "accelerator_placement_status": "not_checked",
      "upstream_support_status": "unknown",
      "independent_holds": ["capacity", "upstream-support"]
    },
    "aarch64": {
      "platform_os": "linux",
      "architecture": "aarch64",
      "platform_supported": true,
      "effective_available_bytes": null,
      "capacity_status": "hold",
      "platform_status": "provisional-research",
      "accelerator_placement_status": "unknown",
      "upstream_support_status": "unknown",
      "independent_holds": ["capacity", "accelerator-placement", "upstream-support"]
    },
    "unsupported-os": {
      "platform_os": "darwin",
      "architecture": "unknown",
      "platform_supported": false,
      "effective_available_bytes": null,
      "capacity_status": "hold",
      "platform_status": "unsupported",
      "accelerator_placement_status": "not_checked",
      "upstream_support_status": "unknown",
      "independent_holds": ["platform-unsupported", "capacity", "upstream-support"]
    },
    "hypothetical-verified-host": {
      "platform_os": "linux",
      "architecture": "synthetic-verified",
      "platform_supported": true,
      "effective_available_bytes": 6442450944,
      "capacity_status": "verified-fit",
      "platform_status": "verified",
      "accelerator_placement_status": "verified",
      "upstream_support_status": "verified",
      "independent_holds": []
    }
  },
  "cases": {
    "direct_match_x86_holds_kept": {
      "inventory": "x86_64",
      "control_checks_matched": true,
      "declared_listener_scope": "loopback",
      "effective_client_route": "direct-loopback",
      "relay_or_redirect": "none",
      "final_recipient": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": "<synthetic-instance-record-a>",
        "start_evidence": "<synthetic-start-record-a>",
        "time_basis": "<synthetic-verified-time-basis>",
        "start_precision": "<synthetic-sufficient-precision>"
      },
      "route_decision": "route-matched",
      "overall_decision": "hold",
      "hold_reasons": ["capacity", "upstream-support"]
    },
    "direct_match_aarch64_holds_kept": {
      "inventory": "aarch64",
      "control_checks_matched": true,
      "declared_listener_scope": "loopback",
      "effective_client_route": "direct-loopback",
      "relay_or_redirect": "none",
      "final_recipient": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": "<synthetic-instance-record-a>",
        "start_evidence": "<synthetic-start-record-a>",
        "time_basis": "<synthetic-verified-time-basis>",
        "start_precision": "<synthetic-sufficient-precision>"
      },
      "route_decision": "route-matched",
      "overall_decision": "hold",
      "hold_reasons": ["capacity", "accelerator-placement", "upstream-support"]
    },
    "all_gates_cleared_hypothetical": {
      "inventory": "hypothetical-verified-host",
      "control_checks_matched": true,
      "declared_listener_scope": "loopback",
      "effective_client_route": "direct-loopback",
      "relay_or_redirect": "none",
      "final_recipient": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": "<synthetic-instance-record-a>",
        "start_evidence": "<synthetic-start-record-a>",
        "time_basis": "<synthetic-verified-time-basis>",
        "start_precision": "<synthetic-sufficient-precision>"
      },
      "route_decision": "route-matched",
      "overall_decision": "allow",
      "hold_reasons": []
    },
    "different_recipient": {
      "inventory": "x86_64",
      "control_checks_matched": true,
      "declared_listener_scope": "loopback",
      "effective_client_route": "direct-loopback",
      "relay_or_redirect": "none",
      "final_recipient": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": "<synthetic-distinct-instance-record>",
        "start_evidence": "<synthetic-distinct-start-record>",
        "time_basis": "<synthetic-verified-time-basis>",
        "start_precision": "<synthetic-sufficient-precision>"
      },
      "route_decision": "hold",
      "overall_decision": "hold",
      "hold_reasons": ["recipient-mismatch", "capacity", "upstream-support"]
    },
    "relay_involved": {
      "inventory": "x86_64",
      "control_checks_matched": true,
      "declared_listener_scope": "loopback",
      "effective_client_route": "via-relay",
      "relay_or_redirect": "relay-detected",
      "final_recipient": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": "<synthetic-instance-record-a>",
        "start_evidence": "<synthetic-start-record-a>",
        "time_basis": "<synthetic-verified-time-basis>",
        "start_precision": "<synthetic-sufficient-precision>"
      },
      "route_decision": "hold",
      "overall_decision": "hold",
      "hold_reasons": ["route-not-direct", "relay-or-redirect-detected", "capacity", "upstream-support"]
    },
    "redirect_detected": {
      "inventory": "aarch64",
      "control_checks_matched": true,
      "declared_listener_scope": "loopback",
      "effective_client_route": "direct-loopback",
      "relay_or_redirect": "redirect-detected",
      "final_recipient": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": "<synthetic-instance-record-a>",
        "start_evidence": "<synthetic-start-record-a>",
        "time_basis": "<synthetic-verified-time-basis>",
        "start_precision": "<synthetic-sufficient-precision>"
      },
      "route_decision": "hold",
      "overall_decision": "hold",
      "hold_reasons": ["relay-or-redirect-detected", "capacity", "accelerator-placement", "upstream-support"]
    },
    "route_unknown": {
      "inventory": "aarch64",
      "control_checks_matched": true,
      "declared_listener_scope": "loopback",
      "effective_client_route": null,
      "relay_or_redirect": null,
      "final_recipient": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": "<synthetic-instance-record-a>",
        "start_evidence": "<synthetic-start-record-a>",
        "time_basis": "<synthetic-verified-time-basis>",
        "start_precision": "<synthetic-sufficient-precision>"
      },
      "route_decision": "hold",
      "overall_decision": "hold",
      "hold_reasons": ["route-unknown", "relay-status-unknown", "capacity", "accelerator-placement", "upstream-support"]
    },
    "recipient_unverified": {
      "inventory": "x86_64",
      "control_checks_matched": true,
      "declared_listener_scope": "loopback",
      "effective_client_route": "direct-loopback",
      "relay_or_redirect": "none",
      "final_recipient": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": null,
        "start_evidence": null,
        "time_basis": "<synthetic-unknown-time-basis>",
        "start_precision": "<synthetic-minute-only>"
      },
      "route_decision": "hold",
      "overall_decision": "hold",
      "hold_reasons": ["recipient-unverified", "capacity", "upstream-support"]
    },
    "listener_only_not_loopback": {
      "inventory": "x86_64",
      "control_checks_matched": true,
      "declared_listener_scope": "non-loopback",
      "effective_client_route": "direct-loopback",
      "relay_or_redirect": "none",
      "final_recipient": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": "<synthetic-instance-record-a>",
        "start_evidence": "<synthetic-start-record-a>",
        "time_basis": "<synthetic-verified-time-basis>",
        "start_precision": "<synthetic-sufficient-precision>"
      },
      "route_decision": "hold",
      "overall_decision": "hold",
      "hold_reasons": ["listener-scope-not-loopback", "capacity", "upstream-support"]
    },
    "unsupported_platform_with_direct_route": {
      "inventory": "unsupported-os",
      "control_checks_matched": true,
      "declared_listener_scope": "loopback",
      "effective_client_route": "direct-loopback",
      "relay_or_redirect": "none",
      "final_recipient": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": "<synthetic-instance-record-a>",
        "start_evidence": "<synthetic-start-record-a>",
        "time_basis": "<synthetic-verified-time-basis>",
        "start_precision": "<synthetic-sufficient-precision>"
      },
      "route_decision": "route-matched",
      "overall_decision": "hold",
      "hold_reasons": ["platform-unsupported", "capacity", "upstream-support"]
    }
  }
}
```

## Reading the outcomes

- **`direct_match_x86_holds_kept` and `direct_match_aarch64_holds_kept`**: Even with a matching direct route to the pinned recipient, both synthetic inventories stay held because their independent capacity, accelerator placement (on `aarch64`), and upstream support prerequisites remain unresolved.
- **`all_gates_cleared_hypothetical`**: Shows an `allow` outcome only on a separate hypothetical record where route evidence and all independent prerequisites are verified. It does not apply to either synthetic inventory.
- **`different_recipient`**: A matching declared listener scope and matching label/minute do not catch a different instance receiving requests; independent instance and start evidence force a hold.
- **`relay_involved` and `redirect_detected`**: Any observed proxy, relay, or redirect holds the control even when the pinned service appears to be the final recipient or the client route claims direct loopback.
- **`route_unknown` and `recipient_unverified`**: Missing or ambiguous route, relay, or recipient evidence holds the control rather than defaulting to allowed.
- **`listener_only_not_loopback`**: A non-loopback listener declaration holds the control even if client route evidence reports loopback.
- **`unsupported_platform_with_direct_route`**: A verified direct route cannot override an unsupported platform hold.
