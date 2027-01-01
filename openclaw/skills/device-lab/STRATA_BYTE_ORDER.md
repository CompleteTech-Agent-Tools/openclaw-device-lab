# Strata Byte-Order Companion

This short companion extends the offline synthetic hardware dry run in
[MODELS.md](MODELS.md#strata-preparation-worksheet) with byte-order
(endianness) checks for choosing a native executable output and a prepacked
model artifact.

It is an offline worksheet aid only. It does **not** assert upstream Strata
support for any architecture, target, loader, or encoding. It does **not**
convert real weights, run binaries, or probe hardware.

## Why inventory fields are not enough

The two synthetic inventories in `MODELS.md` report:

- `x86_64` with shared CPU flags `["avx2", "sse4_2"]` and
  `effective_available_bytes: null`
- `aarch64` with shared CPU flags `["asimd", "neon"]`, overlapping Intel PCI
  and DRM observations, and unknown memory and effective limits

Displayed architecture and CPU flags alone do not record the independently
declared target byte order, the executable's byte order, the prepacked model's
encoding, or which artifact encodings the selected loader accepts. Do not infer
any of those fields from host byte order, architecture name, CPU flags, or a
filename.

## Required placeholders

Replace placeholders only in a private operator record using evidence from the
exact pinned build and independent artifact records.

| Field | Placeholder | Source required |
| --- | --- | --- |
| Pinned build | `<pinned-build-revision>` | Independent source/build pin |
| Target byte order | `<target-byte-order>` | Independently declared target ABI record |
| Executable byte order | `<executable-byte-order>` | Output header/metadata record for `<pinned-build-revision>` |
| Prepacked model metadata | `<model-byte-order-record>` | Independent model artifact metadata record |
| Loader capabilities | `<loader-accepted-byte-orders>` | Exact selected loader build documentation or help record |

## Synthetic multibyte sentinel

Identical raw bytes decode to different integer values under opposite byte
orders. The tiny synthetic 4-byte unsigned integer sentinel below uses
independently calculated values for big-endian and little-endian decoding. It
is not model data or a real tensor.

```json
{
  "width_bits": 32,
  "signed": false,
  "bytes_hex": "01020304",
  "expected_values": {
    "big": 16909060,
    "little": 67305985
  },
  "expected_hex": {
    "big": "0x01020304",
    "little": "0x04030201"
  }
}
```

- As big-endian (`>I`): `0x01020304` = `16909060`.
- As little-endian (`<I`): `0x04030201` = `67305985`.

Reading big-endian bytes as little-endian (or the reverse) silently changes the
value without raising a decode error on raw integers.

## Worked byte-order decisions

Each case ties to one of the two existing synthetic inventories from
`MODELS.md`. Byte-order evaluation uses explicit, independent declarations:

1. **Hold** when `target_byte_order`, `executable_byte_order`,
   `model_byte_order`, or `loader_accepted_byte_orders` is missing, or when
   `model_metadata_status` or `loader_capability_status` is not `"declared"`.
2. **Stop** when `executable_byte_order` does not equal `target_byte_order`.
3. **Stop** when `model_byte_order` is not listed in
   `loader_accepted_byte_orders`.
4. **Byte-order match** only when all required declarations are present, the
   executable matches the declared target byte order, and the selected loader
   explicitly accepts the prepacked model's byte order.

Even on `byte-order-match`, `overall_decision` stays `"hold"` while any other
worksheet hold remains in force.

```json
{
  "inventories": {
    "synthetic-x86_64": {
      "architecture": "x86_64",
      "cpu_flags": ["avx2", "sse4_2"],
      "worksheet_holds": [
        "effective_available_bytes is null",
        "hypothetical 6.0 GiB 8K budget unverified",
        "pinned build and loader capabilities unverified",
        "offline, strict-model, overlong-request, and service identity checks pending"
      ]
    },
    "synthetic-aarch64": {
      "architecture": "aarch64",
      "cpu_flags": ["asimd", "neon"],
      "worksheet_holds": [
        "memory and effective limits are unknown",
        "overlapping Intel PCI/DRM counts do not establish placement or backend readiness",
        "pinned build and loader capabilities unverified",
        "offline, strict-model, overlong-request, and service identity checks pending"
      ]
    }
  },
  "cases": {
    "matching": {
      "inventory": "synthetic-x86_64",
      "displayed_architecture": "x86_64",
      "displayed_cpu_flags": ["avx2", "sse4_2"],
      "pinned_build": "<synthetic-build-r1>",
      "target_byte_order": "little",
      "executable_byte_order": "little",
      "model_byte_order": "little",
      "model_metadata_status": "declared",
      "loader_accepted_byte_orders": ["little"],
      "loader_capability_status": "declared",
      "other_worksheet_holds": "in_force",
      "byte_order_decision": "byte-order-match",
      "overall_decision": "hold"
    },
    "mismatched_executable": {
      "inventory": "synthetic-x86_64",
      "displayed_architecture": "x86_64",
      "displayed_cpu_flags": ["avx2", "sse4_2"],
      "pinned_build": "<synthetic-build-r1>",
      "target_byte_order": "little",
      "executable_byte_order": "big",
      "model_byte_order": "little",
      "model_metadata_status": "declared",
      "loader_accepted_byte_orders": ["little"],
      "loader_capability_status": "declared",
      "other_worksheet_holds": "in_force",
      "byte_order_decision": "stop",
      "overall_decision": "hold"
    },
    "opposite_order_data_with_loader_support": {
      "inventory": "synthetic-aarch64",
      "displayed_architecture": "aarch64",
      "displayed_cpu_flags": ["asimd", "neon"],
      "pinned_build": "<synthetic-build-r1>",
      "target_byte_order": "little",
      "executable_byte_order": "little",
      "model_byte_order": "big",
      "model_metadata_status": "declared",
      "loader_accepted_byte_orders": ["little", "big"],
      "loader_capability_status": "declared",
      "other_worksheet_holds": "in_force",
      "byte_order_decision": "byte-order-match",
      "overall_decision": "hold"
    },
    "opposite_order_data_without_loader_support": {
      "inventory": "synthetic-aarch64",
      "displayed_architecture": "aarch64",
      "displayed_cpu_flags": ["asimd", "neon"],
      "pinned_build": "<synthetic-build-r1>",
      "target_byte_order": "little",
      "executable_byte_order": "little",
      "model_byte_order": "big",
      "model_metadata_status": "declared",
      "loader_accepted_byte_orders": ["little"],
      "loader_capability_status": "declared",
      "other_worksheet_holds": "in_force",
      "byte_order_decision": "stop",
      "overall_decision": "hold"
    },
    "unavailable_metadata": {
      "inventory": "synthetic-aarch64",
      "displayed_architecture": "aarch64",
      "displayed_cpu_flags": ["asimd", "neon"],
      "pinned_build": "<synthetic-build-r1>",
      "target_byte_order": "little",
      "executable_byte_order": "little",
      "model_byte_order": null,
      "model_metadata_status": "unavailable",
      "loader_accepted_byte_orders": ["little"],
      "loader_capability_status": "declared",
      "other_worksheet_holds": "in_force",
      "byte_order_decision": "hold",
      "overall_decision": "hold"
    }
  }
}
```

## Worksheet holds remain in force

Passing the byte-order check alone never authorizes building, downloading,
converting weights, starting a service, or sending prompts. Keep all existing
`MODELS.md` holds in force:

- Do not treat `x86_64` or `aarch64` inventory observations as proof of
  upstream Strata support.
- On the synthetic `x86_64` inventory, `effective_available_bytes` is `null`
  and the hypothetical 6.0 GiB 8K plan remains unverified.
- On the synthetic `aarch64` inventory, memory and effective limits are unknown
  and the overlapping Intel PCI and DRM counts do not prove placement, a
  driver, or backend readiness.
- Both inventories keep `gpu.backend_status` as `"not_checked"`.
- Verify pinned build, toolchain, model, tokenizer, quantization, template,
  offline behavior, strict-model matching, overlong-request rejection, and
  service identity/start evidence separately before any authorized run.
