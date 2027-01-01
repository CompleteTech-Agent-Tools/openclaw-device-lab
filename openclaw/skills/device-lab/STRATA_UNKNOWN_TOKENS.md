# Strata offline companion: unknown and out-of-vocabulary tokens

This document is an **offline companion** to the [Strata preparation worksheet](MODELS.md#strata-preparation-worksheet). It explains what can happen when a prompt character has no ordinary vocabulary entry, using a tiny invented tokenizer, two synthetic hardware inventory profiles from `MODELS.md`, and placeholder values only.

No upstream Strata options, tokenizer packages, network services, or model files are used or claimed here. Every identifier, revision, and policy label below is synthetic.

## Scope and boundaries

- Keep runtime provisioning, model files, and tokenizer artifacts outside Device Lab.
- Do not infer tokenizer behavior, build support, or available memory from hardware inventory alone.
- Record missing policy evidence as `unknown` and hold until verified against the exact pinned build and tokenizer artifact.
- Use placeholders (`<synthetic-...>`) in shared notes; keep real paths, service identities, and private pins out of the repository.

## Synthetic inventory profiles

The two profiles below reuse the synthetic `hardware.probe` cases from `MODELS.md`. Neither profile establishes upstream build support, tokenizer out-of-vocabulary policy, or effective service memory for an 8K context.

```json
{
  "inventories": [
    {
      "name": "x86_64",
      "provisional_target": "x86_64",
      "provisional_status": "investigate",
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
      "build_support": "unknown",
      "tokenizer_policy_evidence": "unknown",
      "memory_fit_8k": "hold"
    },
    {
      "name": "aarch64",
      "provisional_target": "aarch64",
      "provisional_status": "research",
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
      "build_support": "unknown",
      "tokenizer_policy_evidence": "unknown",
      "memory_fit_8k": "hold"
    }
  ]
}
```

Both inventories leave `build_support` and `tokenizer_policy_evidence` as `unknown` and keep `memory_fit_8k` on `hold`. On `aarch64`, the single Intel PCI view and single Intel DRM view are overlapping observations, not two devices or placement proof.

## Tiny invented tokenizer

The worked examples use a synthetic character-level tokenizer `<synthetic-tokenizer-u1>` with independently listed expected IDs. Ordinary entries cover only four ASCII characters. Two distinct out-of-vocabulary characters (`é`, U+00E9, and `ö`, U+00F6) share the same leading UTF-8 byte `0xC3`.

```json
{
  "tokenizer_ref": "<synthetic-tokenizer-u1>",
  "ordinary_vocab": {
    "c": 10,
    "a": 11,
    "f": 12,
    "e": 13
  },
  "unknown_id": 99,
  "byte_vocab": {
    "0xC3": 200,
    "0xA9": 201,
    "0xB6": 202
  },
  "samples": [
    {
      "label": "ordinary_ascii",
      "text": "cafe",
      "ascii_only": true,
      "utf8_hex": ["0x63", "0x61", "0x66", "0x65"],
      "oov_chars": []
    },
    {
      "label": "oov_e_acute",
      "text": "café",
      "ascii_only": false,
      "utf8_hex": ["0x63", "0x61", "0x66", "0xC3", "0xA9"],
      "oov_chars": ["é"]
    },
    {
      "label": "oov_o_diaeresis",
      "text": "cafö",
      "ascii_only": false,
      "utf8_hex": ["0x63", "0x61", "0x66", "0xC3", "0xB6"],
      "oov_chars": ["ö"]
    }
  ]
}
```

## Policy comparison

Each policy below is evaluated on the three samples using the tiny invented tokenizer above. IDs are listed explicitly rather than computed by a library.

```json
{
  "policies": {
    "complete_byte_fallback": {
      "description": "Every UTF-8 byte of an out-of-vocabulary character has a vocabulary entry and is emitted in order.",
      "present_bytes": ["0xC3", "0xA9", "0xB6"],
      "results": {
        "ordinary_ascii": {"status": "ok", "ids": [10, 11, 12, 13], "token_count": 4},
        "oov_e_acute": {"status": "ok", "ids": [10, 11, 12, 200, 201], "token_count": 5},
        "oov_o_diaeresis": {"status": "ok", "ids": [10, 11, 12, 200, 202], "token_count": 5}
      },
      "preserves_prompt_identity": true,
      "changes_oov_token_count": true
    },
    "missing_continuation_byte": {
      "description": "The shared leading byte 0xC3 exists, but continuation bytes 0xA9 and 0xB6 are missing from the byte vocabulary.",
      "present_bytes": ["0xC3"],
      "results": {
        "ordinary_ascii": {"status": "ok", "ids": [10, 11, 12, 13], "token_count": 4},
        "oov_e_acute": {"status": "hold_incomplete_byte_fallback", "ids": null, "token_count": null, "missing_bytes": ["0xA9"]},
        "oov_o_diaeresis": {"status": "hold_incomplete_byte_fallback", "ids": null, "token_count": null, "missing_bytes": ["0xB6"]}
      },
      "preserves_prompt_identity": false,
      "changes_oov_token_count": null
    },
    "unknown_id_replacement": {
      "description": "Each out-of-vocabulary character is replaced by the single <unk> ID 99.",
      "present_bytes": [],
      "results": {
        "ordinary_ascii": {"status": "ok", "ids": [10, 11, 12, 13], "token_count": 4},
        "oov_e_acute": {"status": "ok_with_loss", "ids": [10, 11, 12, 99], "token_count": 4},
        "oov_o_diaeresis": {"status": "ok_with_loss", "ids": [10, 11, 12, 99], "token_count": 4}
      },
      "preserves_prompt_identity": false,
      "changes_oov_token_count": false
    },
    "silent_omission": {
      "description": "Each out-of-vocabulary character is dropped with no token emitted and no error reported.",
      "present_bytes": [],
      "results": {
        "ordinary_ascii": {"status": "ok", "ids": [10, 11, 12, 13], "token_count": 4},
        "oov_e_acute": {"status": "ok_with_loss", "ids": [10, 11, 12], "token_count": 3},
        "oov_o_diaeresis": {"status": "ok_with_loss", "ids": [10, 11, 12], "token_count": 3}
      },
      "preserves_prompt_identity": false,
      "changes_oov_token_count": true
    },
    "explicit_rejection": {
      "description": "Any out-of-vocabulary character rejects the request before inference without emitting substitute tokens.",
      "present_bytes": [],
      "results": {
        "ordinary_ascii": {"status": "ok", "ids": [10, 11, 12, 13], "token_count": 4},
        "oov_e_acute": {"status": "rejected", "ids": null, "token_count": null},
        "oov_o_diaeresis": {"status": "rejected", "ids": null, "token_count": null}
      },
      "preserves_prompt_identity": true,
      "changes_oov_token_count": null
    }
  }
}
```

Key observations:

- **`complete_byte_fallback`** keeps `café` and `cafö` distinct (`[10, 11, 12, 200, 201]` vs `[10, 11, 12, 200, 202]`), **but** increases the token count from 4 to 5 (+1 token per two-byte UTF-8 character).
- **`missing_continuation_byte`** cannot emit a complete UTF-8 byte sequence for either OOV character. Truncating to the shared leading byte `[10, 11, 12, 200]` would emit invalid UTF-8 and collide both inputs; hold instead.
- **`unknown_id_replacement`** preserves token count (`4`), **but** collapses `café` and `cafö` to the identical sequence `[10, 11, 12, 99]`.
- **`silent_omission`** reduces token count (`3`) and collapses `café` and `cafö` to `[10, 11, 12]`.
- **`explicit_rejection`** refuses both OOV inputs instead of substituting or dropping bytes.

## Why an ASCII-only check can pass anyway

An ASCII-only smoke check using `"cafe"` produces the exact same output on every policy above:

- `status`: `ok`
- `ids`: `[10, 11, 12, 13]`
- `token_count`: `4`

Because every policy agrees on ordinary ASCII input, passing an ASCII-only check does **not** verify:

1. whether byte fallback is complete or missing a continuation byte,
2. whether two distinct OOV characters collide under `<unk>` replacement or silent omission,
3. whether token counts grow under byte fallback or shrink under omission, or
4. whether non-ASCII input is rejected explicitly.

## Near-limit context fit including output allowance

Even when an ASCII character estimate appears to fit the 8192-token context ceiling with an output allowance, byte fallback changes the actual token count. The worked cases below assume a synthetic 8192-token context limit and compare total prompt tokens plus output allowance against that limit.

```json
{
  "context_limit_tokens": 8192,
  "cases": {
    "ascii_baseline": {
      "policy_evidence": "complete_byte_fallback",
      "baseline_prompt_tokens": 8000,
      "oov_two_byte_chars": 0,
      "extra_tokens_per_oov": 1,
      "actual_prompt_tokens": 8000,
      "output_allowance_tokens": 192,
      "total_required_tokens": 8192,
      "margin_tokens": 0,
      "decision": "fit"
    },
    "oov_byte_fallback_exact_fit": {
      "policy_evidence": "complete_byte_fallback",
      "baseline_prompt_tokens": 8000,
      "oov_two_byte_chars": 1,
      "extra_tokens_per_oov": 1,
      "actual_prompt_tokens": 8001,
      "output_allowance_tokens": 191,
      "total_required_tokens": 8192,
      "margin_tokens": 0,
      "decision": "fit"
    },
    "oov_byte_fallback_overflow": {
      "policy_evidence": "complete_byte_fallback",
      "baseline_prompt_tokens": 8000,
      "oov_two_byte_chars": 2,
      "extra_tokens_per_oov": 1,
      "actual_prompt_tokens": 8002,
      "output_allowance_tokens": 192,
      "total_required_tokens": 8194,
      "margin_tokens": -2,
      "decision": "reject_overlong"
    },
    "policy_unavailable": {
      "policy_evidence": null,
      "baseline_prompt_tokens": 8000,
      "oov_two_byte_chars": 2,
      "extra_tokens_per_oov": null,
      "actual_prompt_tokens": null,
      "output_allowance_tokens": 192,
      "total_required_tokens": null,
      "margin_tokens": null,
      "decision": "hold"
    }
  }
}
```

When `policy_evidence` is `null` (unavailable), do not guess an expansion factor and do not treat the request as fitting or as a safe replacement. Hold until the pinned build and tokenizer artifact establish the policy.

Even if a request fits the token count limit, the two synthetic hardware inventories above still hold the 8K decision because `effective_available_bytes` is `null` and `build_support` is `unknown`.
