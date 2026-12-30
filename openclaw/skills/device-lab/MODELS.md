# CompleteTech LLC · Local model experiments

**Innovation at Every Integration**

Use `scripts/tune.py` from this installed skill with a privately provisioned model, expected answers and trusted runtime. The three profiles use the same search, worker controls and replay. No runtime, weight file or network service is bundled or fetched. Only run models and native libraries you trust. Worker process limits do not provide a security boundary for malicious native code.

Provision a trusted isolated Python interpreter with the required packages and native libraries discoverable by that interpreter. The worker starts the same interpreter in isolated mode with a clean environment. It does not inherit ambient library path settings such as `LD_LIBRARY_PATH` or `PYTHONPATH`. Arrange native library discovery through the trusted runtime installation before starting an experiment.

## Run a pinned workload

1. Keep the approved UTF-8 JSON manifest and model files read-only and outside the skill. Keep the trusted SHA-256 of the **exact manifest bytes**, including the final newline if present, separately. A digest detects changes and does not establish authorship.
2. Set `TUNE`, `MANIFEST` and `PIN` to the absolute script path, absolute manifest path and the trusted digest. Use a fresh private directory. Use short, non-sensitive variant IDs. Replays show IDs, digest commitments, settings, aggregate scores and installed runtime versions. Never put credentials or private names in IDs.
3. Run the requested operation below. For baseline-only requests stop after verification. An autonomous run requires its own explicit request and always measures a new baseline.

```sh
umask 077
set -C
python3 -IB "$TUNE" plan --manifest-sha256 "$PIN" --trials 1 < "$MANIFEST"
python3 -IB "$TUNE" baseline --manifest-sha256 "$PIN" --peak-mib 8192 < "$MANIFEST" > baseline.jsonl
python3 -IB "$TUNE" verify < baseline.jsonl
```

For one approved experiment with a 120-second campaign limit and 8 GiB peak worker RSS ceiling, run the following. Choose a ceiling within the actual available budget and leave headroom. The RSS check is retrospective. A virtual address limit can independently refuse native libraries or a memory map.

```sh
python3 -IB "$TUNE" run --manifest-sha256 "$PIN" --trials 1 --seconds 120 --peak-mib 8192 < "$MANIFEST" > trial.jsonl
python3 -IB "$TUNE" verify < trial.jsonl
```

The input limit is 512 KiB for both the file and its normalized JSON. Duplicate keys and unknown fields are rejected. Supply disjoint `baseline` and `dev` arrays plus a distinct `confirm-N` array for each planned trial number starting at 1. Confirmations are read for scoring only after all development pairs meet the gain gate. `plan` shows missing confirmations and the search space. Supplying a larger budget than the available confirmation groups blocks execution. Reserve fresh groups for new campaigns. The offline tool does not maintain a global holdout registry.

Each arm includes loading, hashing, grading and worker teardown. Different models use different cases and no results should be compared across profiles. The default shortcut without a manifest runs generated classifier inputs only.

The three development seeds repeat the supplied development inputs for timing. Count them as a single quality cohort. GGUF preflight tokenizes all groups before inference and rejects any duplicate model input, including different strings that tokenize identically. Scoring uses only the selected split. Comparisons bind the exact token IDs and expected answers.

## GGUF next-token inference

Use an installed CPU build of `llama-cpp-python` in the isolated interpreter's environment. Each named variant must be one regular local GGUF file of a fixed model revision with a distinct digest and file type. Choose model metadata, tokenizer, numeric file types and expected token IDs from independent artifact records. The example values below illustrate the structure and cannot identify a usable model.

```json
{
  "schema": "device-lab/gguf/1",
  "model": {
    "family": "example",
    "revision": "v1",
    "tokenizer": "example",
    "variants": [
      {"id": "control", "path": "/models/a.gguf", "sha256": "0000000000000000000000000000000000000000000000000000000000000000", "file_type": 1},
      {"id": "candidate", "path": "/models/b.gguf", "sha256": "1111111111111111111111111111111111111111111111111111111111111111", "file_type": 2}
    ]
  },
  "base": {"variant": "control", "n_ctx": 2048, "n_batch": 32, "n_threads": 1, "use_mmap": true},
  "space": {"variant": ["control", "candidate"], "n_ctx": [2048, 4096], "n_threads": [1, 2], "use_mmap": [true, false]},
  "cases": {
    "baseline": [{"prompt": "Sample A", "expected_token": 1}],
    "dev": [{"prompt": "Sample B", "expected_token": 2}],
    "confirm-1": [{"prompt": "Sample C", "expected_token": 3}]
  }
}
```

Limit the experiment with `--axes variant` to compare artifact encodings or `--axes n_ctx` to keep weights fixed. Context size here is allocated capacity. This profile verifies a single greedy next token per prompt, adding BOS with special parsing disabled. It does not establish long-context recall or sustained decode performance. Keep prompts within the smallest tested context with room for an answer. Missing metadata, split files, unsupported options, ambiguous predictions or a wrong token prevent promotion. Use a stable read-only model directory for the entire campaign.

## ONNX text classifiers

For optional NVIDIA acceleration include `onnxruntime-cuda` alongside a CPU baseline in the pinned engine list. Provision a compatible `onnxruntime-gpu` distribution and CUDA-enabled CuPy in the isolated environment. With explicit GPU permission use `--backend auto --axes engine` for a comparison, or `--backend cuda` for a strict pin. CUDA uses runtime ordinal zero after mask selection. The loader disables fallback and checks execution events for every model call. Missing evidence or CPU graph placement rejects the arm. Profiling, graph setup and teardown count toward occupied time. Profile files stay in private worker scratch. Reserve sufficient memory independently for the graph. Free-memory checks cannot prove the high-water mark. OpenVINO and GGUF remain CPU-only.

Provision `onnx`, `numpy` and the selected CPU runtimes (`onnxruntime`, `openvino`). Supply a self-contained graph up to 512 MiB per entry. Use rank-two int64 inputs `input_ids`, `attention_mask` and optionally `token_type_ids` (all zeros). Provide one rank-two output with a single row of class scores. The expected class must be the unique highest score. Use the correct pad token. Real artifact digests and pre-tokenized cases replace all example values.

```json
{
  "schema": "device-lab/onnx-classifier/1",
  "pad_id": 0,
  "models": {
    "full": {"path": "/models/reference.onnx", "sha256": "0000000000000000000000000000000000000000000000000000000000000000", "family": "example", "precision": "fp32"}
  },
  "baseline": {"engine": "onnxruntime", "model": "full", "context": 128, "padding": "context", "memory": "default"},
  "space": {"engine": ["onnxruntime", "openvino"], "model": ["full"], "context": [128, 256], "padding": ["context"], "memory": ["default"]},
  "cases": {
    "baseline": [{"input_ids": [1, 2], "expected": 0}],
    "dev": [{"input_ids": [1, 3], "expected": 1}],
    "confirm-1": [{"input_ids": [1, 4], "expected": 0}]
  }
}
```

Use `--axes engine` to compare CPU engines with identical bytes. For `--axes model` add an independently verified `int8` artifact with the same family and include its ID in the `model` space. Family and precision labels are operator assertions. Optional `bucket` padding uses the next power of two capped at context and requires at least one effective full window per split. Inputs are never truncated. ONNX Runtime also supports the `optimized` memory profile. Unsupported provider or option readback fails the arm.

## Portable integer classifiers

Use `device-lab/linear/1` for an externally trained four-class classifier. Supply `weights` as four different nonzero rows of 1,024 signed integers from −7 to 7 and `cases` with rows of the form `{"tokens":[2,12,17],"label":2}`. Use between 1 and 64 token IDs from 0 to 1023, and a label from 0 to 3. The classifier scores occurrence counts against each weight row and chooses the first highest class. Reordering one bag of tokens does not create a fresh case.

CPU dense and sparse engines run with stock Python. Compare lossless integer packing via `--axes precision`. Context and cache remain fixed for this profile. CUDA and ROCm variants require an explicit GPU request and a matching CuPy runtime. Hardware support and gains remain unknown until those trials succeed.

## Strata preparation worksheet

This is an **offline worksheet for an external operator** preparing a bounded local inference experiment with Strata. It does not establish that Strata or any listed feature is installed or supported by this skill. Fill it from the exact artifacts and documentation available to the operator. Keep paths and service details private; use placeholders in shared notes.

### Record the intended build and artifacts

Use one row per source, build input, model, and tokenizer. Replace every example value with a value obtained from local files and independent records. A digest is a byte comparison aid, not proof of authorship.

| Item | Placeholder value | Independent pin / record |
| --- | --- | --- |
| Source revision | `<source-revision>` | `<release-record-or-source-pin>` |
| Toolchain | `<compiler-and-toolchain-revision>` | `<toolchain-record>` |
| Dependency locks | `<lockfile-names-and-revisions>` | `<lockfile-digests>` |
| Native build target | `<target-triple-or-native-target>` | `<build-record>` |
| Optional Nix inputs | `<not-used-or-flake-and-lock-revisions>` | `<input-and-lock-digests>` |
| Model revision | `<model-revision>` | `<independent-model-revision-and-digest>` |
| Tokenizer revision | `<tokenizer-revision>` | `<independent-tokenizer-revision-and-digest>` |
| Quantization | `<quantization-label>` | `<artifact-record>` |
| Prompt template | `<template-revision-or-none>` | `<template-digest-or-record>` |
| Built artifacts | `<artifact-identifiers>` | `<artifact-byte-digests>` |

Before selecting a target, compare the bytes actually present on the local machine against each independently obtained pin. Record the observed digest beside the pin and mark each item `match`, `mismatch`, or `unknown`. A matching digest permits further review; it does not authenticate the source of the pin. A mismatch means stop and resolve the discrepancy. Do not silently substitute a nearby revision or rebuild input. If a pin or local artifact is missing, leave it unknown and do not claim a verified match.

Select a native target only from capabilities verified for the exact local build and machine. Record the evidence source for each capability. Leave support, build flags, and tested revisions explicitly `unknown` unless local evidence establishes them. Do not infer support from a target name, a successful download, or another machine's result.

### Review local operation before any prompt

Use the help available from the pinned local build to determine whether its documented operation can remain offline, enforce strict model matching, and reject overlong input. Record the relevant help text or local documentation reference and the tested build revision. Do not invent flags or assume that a feature exists. If any requirement cannot be verified, leave it unknown and stop before sending prompts.

For an authorized run, require a dedicated loopback-only service, one text slot, and drafting disabled. Set context to 8192 tokens only when the pinned build supports that setting and the operator has verified it is affordable; otherwise record the supported affordable limit or leave it unknown and do not proceed. Before the first prompt, verify and record the exact service identity, start time, version, loaded model, context size, and idle status. If any value differs from the worksheet or cannot be confirmed, do not send prompts.

Agree on an interruption path before starting. On interruption, stop the workload and have the operator shut down the service. Verify it is idle and stopped, then privately remove temporary prompts, outputs, logs, and other run artifacts according to the operator's local handling rules. Do not publish private paths, endpoints, model data, or outputs in this worksheet.

### Pin comparison walkthrough

For example, if an independently recorded model digest and the digest of the local model bytes are identical, mark the model `match`, retain both values in the private record, and continue checking the other pins. If the tokenizer digest differs, mark it `mismatch`; stop, preserve the discrepancy for the operator, and do not send prompts or call the model matched. If either digest cannot be obtained, mark it `unknown` and leave the preparation incomplete. Apply the same comparison to source, toolchain, dependency locks, optional Nix inputs, template, and built artifacts.
