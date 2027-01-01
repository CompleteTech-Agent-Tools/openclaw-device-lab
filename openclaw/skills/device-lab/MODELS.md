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

### Offline synthetic hardware dry run

The following two cases are repeatable examples of how an operator can read
`hardware.probe` before recording a provisional build target. They call the
probe with in-memory sources derived from the test `Fake`; they do not inspect
the machine running the test. The inventory fields are observations from the
synthetic source. Statements about upstream Strata support, memory budgets,
build flags, and service settings are separate operator inputs and remain
unverified here.

From the repository root, run the inventory assertions:

```sh
python3.13 -B -m unittest discover -s openclaw/skills/tests -p 'test_hardware.py' -v
python3.13 -B -m unittest discover -s openclaw/skills/tests -p 'test_docs.py' -v
```

In the first synthetic source, use Linux `x86_64`, four allowed CPUs out of
eight logical CPUs, and four complete `/proc/cpuinfo` records. Give every
allowed CPU the shared `sse4_2 avx2` flags. Keep the base `Fake` memory and
cgroup contents from `test_hardware.py`. The relevant output is:

```json
{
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
```

Memory values are bytes; `[3, 2]` is the reduced visible CPU quota in cores,
not a count of devices. The probe establishes only the common CPU flags among
the allowed CPUs and the listed visible limits. The 8 MiB synthetic total and
6,000,000-byte address limit are not a plausible Strata host budget. To show
the fit calculation separately, suppose the operator later obtains trusted
capacity evidence for a different intended host and records this hypothetical
8K plan in GiB: weights 3.0 + runtime 0.5 + context cache 1.0 + other
allocations 0.5 + safety reserve 1.0 = 6.0 GiB. An 8K context is conditionally
affordable only if the operator verifies at least 6.0 GiB available to this
service after tighter cgroup or service limits. `effective_available_bytes`
is null here, so this probe cannot satisfy that condition.

Given the inventory alone, `x86_64` is a provisional native target to
investigate because the allowed CPUs share the reported flags. This is not a
claim that upstream Strata supports that target or uses either feature. The
operator still needs a pinned source and toolchain, upstream build
documentation, verified build inputs, and exact artifact pins before choosing
flags or recording a supported build. If that evidence is absent, record
support and build flags as unknown and hold.

For the second source, derive another `Fake`, set architecture to `aarch64`,
use four complete CPU records with shared `neon asimd`, and provide one Intel
PCI display function and one Intel DRM `card0` entry. They are overlapping
views; do not add their counts. Make `/proc/meminfo` inaccessible and make a
required cgroup memory file inaccessible so the memory values stay unknown.
The fields relevant to the decision are:

```json
{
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
```

The provisional native target to research is `aarch64`, based only on the
reported architecture and shared CPU flags. The two Intel counts do not prove
two devices, usable accelerator placement, a driver, or backend readiness.
Hold the 8K decision: memory and effective limits are missing, and the
inventory contains no accelerator placement evidence. The operator must
independently verify placement and budget, then check upstream target support,
offline operation, strict model matching and overlong-request behavior in the
pinned build before any authorized service preparation. No prompts or service
are part of either dry run.

An unsupported OS is a stop condition for this Linux worker recipe. The
synthetic Darwin case in `test_hardware.py` must return `platform.supported`
false, perform no Linux file reads, and leave `gpu.backend_status` as
`not_checked`; do not treat its portable CPU or memory values as Linux worker
support.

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

### Worked model bundle comparison

This small synthetic example checks the model, tokenizer, quantization, and
chat template as one intended bundle. The byte strings and revision labels
below are invented fixtures. Their SHA-256 values are fixed so an operator can
check the comparison logic without obtaining or using artifacts. In a real
record, keep each intended revision and digest from an independent source;
hash the exact local bytes and compare both the revision and digest.

```json
{
  "intended": {
    "model": {"revision": "<synthetic-model-r1>", "sha256": "bc0cedf681bcc6cd384c7a73c917f7c91b45f705957995b970fd3d90a85d82ab"},
    "tokenizer": {"revision": "<synthetic-tokenizer-r1>", "sha256": "5f4f38e5058138b6585fb66935829e29a3b32f59781d0a4a47b82adc1bad9343"},
    "quantization": "<q4-synthetic>",
    "template": {"revision": "<synthetic-template-r1>", "sha256": "5882de45e042277a18f4e62eb907d4f83a0dc835e27effcf43a24a8e82211019"}
  },
  "cases": {
    "matching": {
      "model": {"revision": "<synthetic-model-r1>", "bytes": "synthetic-model-v1", "record_sha256": "bc0cedf681bcc6cd384c7a73c917f7c91b45f705957995b970fd3d90a85d82ab"},
      "tokenizer": {"revision": "<synthetic-tokenizer-r1>", "bytes": "synthetic-tokenizer-v1", "record_sha256": "5f4f38e5058138b6585fb66935829e29a3b32f59781d0a4a47b82adc1bad9343"},
      "quantization": "<q4-synthetic>",
      "template": {"revision": "<synthetic-template-r1>", "bytes": "synthetic-template-v1", "record_sha256": "5882de45e042277a18f4e62eb907d4f83a0dc835e27effcf43a24a8e82211019"},
      "decision": "all four intended pins match; byte consistency only"
    },
    "different_tokenizer_revision": {
      "model": {"revision": "<synthetic-model-r1>", "bytes": "synthetic-model-v1", "record_sha256": "bc0cedf681bcc6cd384c7a73c917f7c91b45f705957995b970fd3d90a85d82ab"},
      "tokenizer": {"revision": "<synthetic-tokenizer-r2>", "bytes": "synthetic-tokenizer-v2", "record_sha256": "3fcb66779f2c22775fb2e0cbf2f7c223cf23e44341e8d6e345220d379ebc987b"},
      "quantization": "<q4-synthetic>",
      "template": {"revision": "<synthetic-template-r1>", "bytes": "synthetic-template-v1", "record_sha256": "5882de45e042277a18f4e62eb907d4f83a0dc835e27effcf43a24a8e82211019"},
      "decision": "stop: tokenizer revision differs even though its bytes match its own record"
    },
    "quantization_disagreement": {
      "model": {"revision": "<synthetic-model-r1>", "bytes": "synthetic-model-v1", "record_sha256": "bc0cedf681bcc6cd384c7a73c917f7c91b45f705957995b970fd3d90a85d82ab"},
      "tokenizer": {"revision": "<synthetic-tokenizer-r1>", "bytes": "synthetic-tokenizer-v1", "record_sha256": "5f4f38e5058138b6585fb66935829e29a3b32f59781d0a4a47b82adc1bad9343"},
      "quantization": "<q5-synthetic>",
      "template": {"revision": "<synthetic-template-r1>", "bytes": "synthetic-template-v1", "record_sha256": "5882de45e042277a18f4e62eb907d4f83a0dc835e27effcf43a24a8e82211019"},
      "decision": "stop: quantization differs from intended quantization"
    },
    "missing_template_pin": {
      "model": {"revision": "<synthetic-model-r1>", "bytes": "synthetic-model-v1", "record_sha256": "bc0cedf681bcc6cd384c7a73c917f7c91b45f705957995b970fd3d90a85d82ab"},
      "tokenizer": {"revision": "<synthetic-tokenizer-r1>", "bytes": "synthetic-tokenizer-v1", "record_sha256": "5f4f38e5058138b6585fb66935829e29a3b32f59781d0a4a47b82adc1bad9343"},
      "quantization": "<q4-synthetic>",
      "template": null,
      "decision": "stop: template pin is missing; no revision or digest to compare"
    }
  }
}
```

Recompute each `record_sha256` from the UTF-8 bytes represented by its
`bytes` string, then compare it with the intended digest as well as checking
the revision label and quantization. In the tokenizer mismatch case, the
observed bytes agree with that artifact's own record, but the artifact still
does not match the intended tokenizer pin. The quantization case stops on the
label comparison; the missing-template case holds because there is no pin to
establish a match. Even when all four comparisons match, this only establishes
consistency with the recorded bytes and labels, not authorship. It does not
prove that the components are compatible, that Strata supports them, or that the
template has the intended behavior.

### Worked offline build record

Carry the selected build path through to the exact binary under review. Use
local, revision-specific instructions for `<source-revision>` and record the
instruction file's digest and source location in the private build record.
Do not infer commands, flags, supported targets, or successful revisions from
this worksheet. The entries below are placeholders for a real local record.

| Record field | Native path | Optional Nix path |
| --- | --- | --- |
| Instructions | `<local-native-build-instructions-at-source-revision>` | `<local-nix-build-instructions-at-source-revision>` |
| Target | `<target-triple-selected-from-this-device>` | `<target-triple-selected-from-this-device>` |
| Toolchain | `<compiler-linker-and-toolchain-revisions>` | `<nixpkgs-and-toolchain-input-revisions>` |
| Dependency closure | `<dependency-locks-and-local-input-digests>` | `<flake-lock-and-all-local-input-digests>` |
| Options | `<options-copied-from-local-instructions>` | `<options-copied-from-local-instructions>` |
| Output pin | `<output-path-private-and-sha256>` | `<output-path-private-and-sha256>` |

For the native path, read the instructions belonging to the pinned local
source revision, choose a target from evidence for the intended device, and
record the compiler, linker, dependency closure, and options those
instructions require. Verify every input against its independent local pin
before building. Record the output's byte digest and the source, target,
toolchain, dependency, and option record together so a reviewer can identify
which binary is being reviewed.

For the optional Nix path, first establish whether the local Nix tooling and
the pinned source's instructions support this build. If Nix is unavailable
or the instructions do not support it, record `Nix unavailable` and follow
the native path. That is different from having supported Nix tooling but
missing a locked source or dependency in the offline store: record `offline
input missing`, identify the missing input privately, and stop that path
until the exact pinned input is available. Do not replace it with a network
fetch or a different revision. When the inputs are present, record the flake
and lock revisions, every dependency input pin, selected target and options,
and the output digest. Nix availability alone does not prove that the build
is supported or reproducible.

### Synthetic native and Nix output selection

This offline example compares two already recorded synthetic outputs for one
source revision. It demonstrates record consistency only; it does not build,
run, or establish any Strata option or support claim. Version strings alone
cannot identify an executable: options, bytes, and help output are all part
of the selected evidence set. The help text and option names below are
synthetic labels, not proposed upstream flags.

Treat a selection as complete only when its source, output reference, output
digest, options, captured help, and capability evidence all belong to the
same build record. Repeat the local identity, version, help, byte digest,
strict-model, and overlong-request checks against the selected output before
any authorized service preparation. A previous check of the other output
does not carry over.

```json
{
  "builds": [
    {
      "id": "native-a",
      "source_revision": "<synthetic-source-r1>",
      "version": "<synthetic-version-1>",
      "options": ["<synthetic-option-native>", "<synthetic-option-common>"],
      "output_ref": "<synthetic-output-native>",
      "output_sha256": "fd87c9c9f792e698c8aa83cbc14a7872645fc227956275306e82a219dc5c51f4",
      "output_bytes_hex": "4e4154495645",
      "help": "<synthetic-help-native: common-help-only>",
      "strict_model": {"result": "unknown", "evidence_build": "native-a"}
    },
    {
      "id": "nix-a",
      "source_revision": "<synthetic-source-r1>",
      "version": "<synthetic-version-1>",
      "options": ["<synthetic-option-nix>", "<synthetic-option-common>"],
      "output_ref": "<synthetic-output-nix>",
      "output_sha256": "4905d3ec7b17cc8d4b26fbf9494179f3a9655522a61bd34e9d63e2ef77759198",
      "output_bytes_hex": "4e49582d4255494c44",
      "help": "<synthetic-help-nix: common-help-and-strict-model-evidence>",
      "strict_model": {"result": "pass", "evidence_build": "nix-a"}
    }
  ],
  "cases": {
    "selected": {
      "build_id": "nix-a",
      "output_ref": "<synthetic-output-nix>",
      "help": "<synthetic-help-nix: common-help-and-strict-model-evidence>",
      "model_evidence_build": "nix-a",
      "fresh_checks": "required-on-selected-output",
      "conclusion": "complete"
    },
    "mixed": {
      "build_id": "nix-a",
      "output_ref": "<synthetic-output-nix>",
      "help": "<synthetic-help-nix: common-help-and-strict-model-evidence>",
      "model_evidence_build": "native-a",
      "conclusion": "inconsistent"
    },
    "native_fallback": {
      "availability": "Nix unavailable",
      "build_id": "native-a",
      "output_ref": "<synthetic-output-native>",
      "help": "<synthetic-help-native: common-help-only>",
      "model_evidence_build": "native-a",
      "fresh_checks": "required-and-pending-on-native-output",
      "conclusion": "incomplete-until-fresh-checks"
    },
    "missing_locked_inputs": {
      "availability": "offline input missing",
      "build_id": "nix-a",
      "output_ref": "<synthetic-output-nix>",
      "help": "<synthetic-help-nix: common-help-and-strict-model-evidence>",
      "model_evidence_build": "nix-a",
      "conclusion": "stop-nix-path"
    }
  }
}
```

In the selected case, all selected evidence points to `nix-a`. The mixed
record is inconsistent because it pairs the Nix output and help with
strict-model evidence from `native-a`; matching versions do not repair that
break. When Nix is unavailable, select the native record as its own build
identity, but leave its strict-model result unknown until fresh checks on
that exact output establish it. If Nix exists but a pinned input is absent
from the offline store, record `offline input missing` and stop the Nix path;
that does not mean Nix is unavailable and does not permit quietly switching
or substituting inputs. Hardware-derived unknowns remain unknown for either
output, including effective memory availability, GPU placement, and backend
readiness; this record comparison supplies none of those observations.

### Synthetic artifact byte comparison

This example checks comparison mechanics only. It is not a Strata binary or
an upstream digest. The expected digest is stated independently from the
artifact bytes:

```json
{
  "bytes_hex": "7374726174612d6275696c642d6578616d706c650a",
  "expected_sha256": "2de9974d1ce0e5b9ff9771b7f1b350a4d29154828c6f9d6a90830b66fe6f2bb2",
  "outcomes": {
    "match": "match",
    "changed_copy": "mismatch",
    "missing_input": "missing"
  }
}
```

Reproduce those outcomes offline with Python's standard library. The example
creates a fresh temporary directory, writes a tiny artifact and a changed
copy there, then compares each to the separately stated expected digest. The
missing path is reported as missing, not as a digest mismatch. The directory
and its files are removed automatically when the example finishes.

```sh
python3 - <<'PY'
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

expected = "2de9974d1ce0e5b9ff9771b7f1b350a4d29154828c6f9d6a90830b66fe6f2bb2"

with TemporaryDirectory() as temporary_directory:
    scratch = Path(temporary_directory)
    artifact = scratch / "synthetic-artifact.bin"
    changed = scratch / "synthetic-artifact-changed.bin"
    missing = scratch / "synthetic-artifact-missing.bin"
    artifact.write_bytes(bytes.fromhex("7374726174612d6275696c642d6578616d706c650a"))
    changed.write_bytes(b"strata-build-example changed\n")

    def compare(path):
        try:
            actual = sha256(path.read_bytes()).hexdigest()
        except FileNotFoundError:
            return "missing"
        return "match" if actual == expected else "mismatch"

    print("match", compare(artifact))
    print("changed_copy", compare(changed))
    print("missing_input", compare(missing))
PY
```

The expected output is `match match`, `changed_copy mismatch`, and
`missing_input missing`. A matching digest establishes byte equality with
the expected value only; the separately obtained pin still needs its own
provenance.

### Worked offline relocation

Use logical names for portable inputs and keep each machine's path and
observations in its private record. The two roots below are unrelated
placeholders; their names and contents are synthetic.

| Logical item | Portable pin or build input | First private tree | Second private tree |
| --- | --- | --- | --- |
| `source-tree` | `<source-revision>` and `<source-pin>` | `/private/alpha workspace/source` | `/private/beta workspace/source` |
| `toolchain` | `<toolchain-revision>` | `/private/alpha workspace/toolchain` | `/private/beta workspace/toolchain` |
| `dependency-locks` | `<lock-names-revisions-digests>` | `/private/alpha workspace/locks` | `/private/beta workspace/locks` |
| `model-main` | `<model-revision-and-sha256>` | `/private/alpha workspace/artifacts/model.bin` | `/private/beta workspace/artifacts/model.bin` |
| `tokenizer-main` | `<tokenizer-revision-and-sha256>` | `/private/alpha workspace/artifacts/tokenizer.bin` | `/private/beta workspace/artifacts/tokenizer.bin` |
| `build-output` | `<build-record-and-output-sha256>` | `/private/alpha workspace/build/runner` | `/private/beta workspace/build/runner` |

Revisions, lock digests, model and tokenizer pins, quantization, template,
target-independent build instructions, and declared build inputs form the
portable record. Absolute paths, observed bytes and digests, hardware
inventory, effective capacity evidence, selected device target, and the
service identity/start-time pair describe a local tree or instance. Collect
and verify those observations again after relocation. A path is not a pin,
and matching portable pins do not establish that local files exist or that
a service instance is ready.

This synthetic exercise uses tiny files to make three states visible. The
stale reference resolves under the first root even though the second root
does not contain that model. A missing dependency keeps the second build
record incomplete. A clean relocation provides its own dependencies and
artifacts and remains identifiable after the original tree is removed.
It creates no model, starts no service, and invokes no binary.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as temporary_directory:
    base = Path(temporary_directory)
    first = base / "alpha workspace"
    second = base / "beta workspace"
    (first / "artifacts").mkdir(parents=True)
    (first / "artifacts" / "model.bin").write_bytes(b"synthetic model")
    (first / "locks").mkdir()
    (first / "locks" / "runtime.lock").write_bytes(b"lock pin")

    stale_reference = first / "artifacts" / "model.bin"
    second_artifacts = second / "artifacts"
    second_artifacts.mkdir(parents=True)
    print("stale_reference", "resolves in first tree" if stale_reference.is_file() else "missing")
    print("missing_dependency", "missing in second tree" if not (second / "locks" / "runtime.lock").is_file() else "present")

    (second / "locks").mkdir()
    (second / "locks" / "runtime.lock").write_bytes(b"lock pin")
    (second_artifacts / "model.bin").write_bytes(b"synthetic model")
    clean_paths = (second / "locks" / "runtime.lock", second_artifacts / "model.bin")
    expected = (b"lock pin", b"synthetic model")

    stale_reference.unlink()
    (first / "locks" / "runtime.lock").unlink()
    (first / "locks").rmdir()
    (first / "artifacts").rmdir()
    first.rmdir()
    complete = all(path.is_file() and path.read_bytes() == pin for path, pin in zip(clean_paths, expected))
    print("clean_relocation", "survives original removal and matches pins" if complete else "incomplete")
```

The printed labels and outcomes omit both roots. The stale absolute
reference can still read the first tree's model, so a successful read or
digest check through it says nothing about the second tree's `model-main`.
If the second tree lacks `dependency-locks`, mark it missing and hold; do
not fetch or substitute a revision. A clean relocation updates local
references to the second root, resolves every logical item there, and
rechecks each present file against its portable pin and build record. It
also repeats inventory, capacity, and intended-instance observations.
Checking only the old copy cannot establish readiness of the new one
because it verifies neither the new tree's bytes and dependencies nor the
new device and instance.

Reuse the earlier synthetic hardware cases to see which questions reopen.
The first case reports Linux `x86_64`, shared `sse4_2 avx2`, four allowed
CPUs, and `effective_available_bytes: null`; its `x86_64` target is only
provisional and its 8K capacity example requires separately verified 6.0
GiB. The second reports Linux `aarch64`, shared `neon asimd`, overlapping
Intel PCI/DRM observations, and unknown memory and effective limits. On a
move to a device like the second case, investigate the target again from
that device and pinned build instructions, do not carry the first target
forward as support, and hold capacity until fresh effective-memory and
service-budget evidence exists. Vendor counts do not establish usable
accelerator placement. These are worksheet prompts, not provisioning or
platform support claims.

Before selecting a target, compare the bytes actually present on the local machine against each independently obtained pin. Record the observed digest beside the pin and mark each item `match`, `mismatch`, or `unknown`. A matching digest permits further review; it does not authenticate the source of the pin. A mismatch means stop and resolve the discrepancy. Do not silently substitute a nearby revision or rebuild input. If a pin or local artifact is missing, leave it unknown and do not claim a verified match.

Select a native target only from capabilities verified for the exact local build and machine. Record the evidence source for each capability. Leave support, build flags, and tested revisions explicitly `unknown` unless local evidence establishes them. Do not infer support from a target name, a successful download, or another machine's result.

### Check local help against the output pin

Start with the output pin from the selected build record. Hash the exact
local binary and compare it with that pin. Stop on a mismatch or missing
pin. For an intended rebuild, independently verify the new build record
and its output before using the new pin. Keep the old help with its original
digest.

In this synthetic example the operator has selected a rebuild of the earlier
Nix output. Both binaries have the same output label, source revision and
displayed version. Decode each `output_bytes_hex` and compare its SHA-256
with the capture's digest and the selected `output_pin`. The old capture
matches its own bytes, but its digest starts with `4905` and the rebuild's
starts with `fcc6`. Compare all 64 digits in the record.

Each `help_ref` identifies a local help capture. Each `local_ref` identifies
a passage the operator reviewed in that capture. A verified finding means
the passage explicitly documents the corresponding behavior for that build.
All identifiers, bytes and findings here are invented. The three cases share
the same reported service booleans to show what those values alone leave
unverified.

```json
{
  "output_pin": {
    "output_ref": "<synthetic-output-nix>",
    "source_revision": "<synthetic-source-r1>",
    "version": "<synthetic-version-1>",
    "output_sha256": "fcc69f3f1a146e76a04f18fbce50c53da7fe7760e70bef0056db9c6c37ce0fad"
  },
  "help_captures": {
    "<synthetic-help-a>": {
      "pin": {
        "output_ref": "<synthetic-output-nix>",
        "source_revision": "<synthetic-source-r1>",
        "version": "<synthetic-version-1>",
        "output_sha256": "4905d3ec7b17cc8d4b26fbf9494179f3a9655522a61bd34e9d63e2ef77759198"
      },
      "output_bytes_hex": "4e49582d4255494c44",
      "findings": {
        "offline": {"local_ref": "<synthetic-a-offline>", "verified": true},
        "strict_model": {"local_ref": "<synthetic-a-strict>", "verified": true},
        "reject_overlong_input": {"local_ref": "<synthetic-a-length>", "verified": true}
      }
    },
    "<synthetic-help-b>": {
      "pin": {
        "output_ref": "<synthetic-output-nix>",
        "source_revision": "<synthetic-source-r1>",
        "version": "<synthetic-version-1>",
        "output_sha256": "fcc69f3f1a146e76a04f18fbce50c53da7fe7760e70bef0056db9c6c37ce0fad"
      },
      "output_bytes_hex": "4e49582d52454255494c44",
      "findings": {
        "offline": {"local_ref": "<synthetic-b-offline>", "verified": true},
        "strict_model": {"local_ref": "<synthetic-b-strict>", "verified": true},
        "reject_overlong_input": {"local_ref": "<synthetic-b-length>", "verified": true}
      }
    }
  },
  "service_observation": {
    "offline": true, "strict_model": true, "reject_overlong_input": true
  },
  "cases": {
    "same_version_rebuild": {
      "help_ref": "<synthetic-help-a>",
      "references": {
        "offline": "<synthetic-a-offline>",
        "strict_model": "<synthetic-a-strict>",
        "reject_overlong_input": "<synthetic-a-length>"
      }
    },
    "missing_reference": {
      "help_ref": "<synthetic-help-b>",
      "references": {
        "offline": "<synthetic-b-offline>",
        "strict_model": null,
        "reject_overlong_input": "<synthetic-b-length>"
      }
    },
    "matching": {
      "help_ref": "<synthetic-help-b>",
      "references": {
        "offline": "<synthetic-b-offline>",
        "strict_model": "<synthetic-b-strict>",
        "reject_overlong_input": "<synthetic-b-length>"
      }
    }
  },
  "outcomes": {
    "same_version_rebuild": "stop-stale-help",
    "missing_reference": "stop-unverified-capability",
    "matching": "continue-service-review"
  }
}
```

1. **Same-version rebuild.** Compare the capture's output reference, source
   revision, version and digest with the selected pin. Any difference makes
   the capture stale. Stop before prompts. Capture fresh local help for the
   selected binary and recheck all three passages for offline operation,
   strict model matching and rejection of overlong requests. Refresh the
   service observations for the selected build as well.
2. **Missing reference.** The capture matches, but the worksheet lacks the
   strict model reference. Leave that check unknown and stop before prompts.
   Recheck and record the passage in the matching capture. Apply the same
   rule to any absent, misplaced or inconclusive reference. A service value
   of `true` cannot supply missing evidence.
3. **Matching record.** Only after all three references match verified
   findings in the selected capture, compare the three service booleans.
   Stop before prompts if any is false or unknown. Three true values let
   the operator continue the remaining service checks below. This comparison
   alone never authorizes prompts.

### Review local operation before any prompt

Use the help available from the pinned local build to determine whether its documented operation can remain offline, enforce strict model matching, and reject overlong input. Record the relevant help text or local documentation reference and the tested build revision. Do not invent flags or assume that a feature exists. If any requirement cannot be verified, leave it unknown and stop before sending prompts.

For an authorized run, require a dedicated loopback-only service, one text slot, and drafting disabled. Set context to 8192 tokens only when the pinned build supports that setting and the operator has verified it is affordable; otherwise record the supported affordable limit or leave it unknown and do not proceed. Before the first prompt, verify and record the exact service identity, start time, version, loaded model, context size, and idle status. When displayed start precision or time basis cannot distinguish candidate starts, also record independent instance evidence and independent start evidence with a known time basis and enough precision. If identity or start cannot be established from this evidence, do not send prompts.

Agree on an interruption path before starting. On interruption, stop the workload. Verify that the original service instance is idle, then have the authorized operator use the locally verified shutdown procedure and independently verify that this same instance is stopped. Idle evidence and stopped evidence are separate observations. For both observations, require the intended instance evidence and start evidence, with a known time basis and enough precision to distinguish candidate starts; matching a label and minute alone does not establish the intended instance. If that evidence is missing or unresolved, hold and do not claim verified shutdown. Only after verified closeout, privately remove disposable run files under the operator's local handling rules. Preserve unresolved evidence privately for operator reconciliation. Do not publish private paths, endpoints, model data, or outputs in this worksheet.

### Worked context ceiling reconciliation

Before selecting a service context, reconcile three independent limits: the
context ceiling advertised by the pinned model's documentation, the ceiling
documented for the exact selected build or backend, and the affordable
per-slot capacity verified for the intended service configuration. The
hardware inventory alone establishes none of these ceilings. Keep advertised,
selected, and service-observed context values distinct. A service accepting a
requested setting does not establish that the model or build supports it.

The examples below reuse the synthetic x86 and ARM inventories above, while
the context and memory evidence is separate synthetic placeholder evidence.
`capacity_components_gib` records the arithmetic for one slot; the explicit
`affordable_per_slot_tokens` comes from an independently verified capacity
record and is not derived from GiB by this worksheet. Select no more than the
minimum of the model, build/backend, and affordable per-slot token ceilings.
Missing or conflicting source evidence means hold before any prompt.

```json
{
  "cases": {
    "exact_8192_fit": {
      "inventory": "<synthetic-x86-inventory>",
      "advertised_model_tokens": 12288,
      "advertised_build_tokens": 16384,
      "affordable_per_slot_tokens": 8192,
      "selected_context_tokens": 8192,
      "observed_context_tokens": 8192,
      "capacity_components_gib": {
        "weights": 3.0,
        "runtime": 0.5,
        "context_cache": 1.0,
        "other_allocations": 0.5,
        "safety_reserve": 1.0
      },
      "affordable_per_slot_gib": 6.0,
      "service_accepts_selected": true,
      "ceiling_evidence_status": "verified",
      "expected_decision": "allow"
    },
    "model_ceiling_below_request": {
      "inventory": "<synthetic-arm-inventory>",
      "advertised_model_tokens": 4096,
      "advertised_build_tokens": 12288,
      "affordable_per_slot_tokens": 12288,
      "selected_context_tokens": 8192,
      "observed_context_tokens": 8192,
      "capacity_components_gib": {
        "weights": 3.0,
        "runtime": 0.5,
        "context_cache": 1.0,
        "other_allocations": 0.5,
        "safety_reserve": 1.0
      },
      "affordable_per_slot_gib": 6.0,
      "service_accepts_selected": true,
      "ceiling_evidence_status": "verified",
      "expected_decision": "hold"
    },
    "missing_or_conflicting_ceiling": {
      "inventory": "<synthetic-x86-or-arm-inventory>",
      "advertised_model_tokens": null,
      "advertised_build_tokens": 8192,
      "affordable_per_slot_tokens": 8192,
      "selected_context_tokens": 8192,
      "observed_context_tokens": 8192,
      "capacity_components_gib": {
        "weights": 3.0,
        "runtime": 0.5,
        "context_cache": 1.0,
        "other_allocations": 0.5,
        "safety_reserve": 1.0
      },
      "affordable_per_slot_gib": 6.0,
      "service_accepts_selected": true,
      "ceiling_evidence_status": "missing-or-conflicting",
      "expected_decision": "hold"
    }
  }
}
```

The first case is an exact 8192-token fit: the verified affordable per-slot
capacity is the binding ceiling, and the five memory components total 6.0
GiB. In the second case, memory capacity and build/backend ceiling exceed
8192, but the model advertises only 4096, so hold even though the service
accepts and reports 8192. In the last case the service also accepts 8192, but
the missing or conflicting model ceiling prevents selection. For each
inventory, independently verify the source records and per-slot budget before
using a case; the synthetic probe output itself contains no model or backend
context limit and does not establish affordability.

### Pin comparison walkthrough

For example, if an independently recorded model digest and the digest of the local model bytes are identical, mark the model `match`, retain both values in the private record, and continue checking the other pins. If the tokenizer digest differs, mark it `mismatch`; stop, preserve the discrepancy for the operator, and do not send prompts or call the model matched. If either digest cannot be obtained, mark it `unknown` and leave the preparation incomplete. Apply the same comparison to source, toolchain, dependency locks, optional Nix inputs, template, and built artifacts.

### Worked offline service comparison

First [check local help against the output pin](#check-local-help-against-the-output-pin)
for the binary under review. Even a matching service observation cannot
override a stale capture or missing capability evidence.

This synthetic worksheet compares a private intended service record with
offline observations. Values are invented placeholders; use actual evidence
only in the private operator record. The 8192-token context is affordable
under the hypothetical budget above only after the operator verifies at
least 6.0 GiB available to the service. This example defines no service
options, client protocol, revision, or live command.

```json
{
  "intended": {
    "offline": true,
    "strict_model": true,
    "reject_overlong_input": true,
    "bind_scope": "loopback",
    "text_slots": 1,
    "drafting": false,
    "context_tokens": 8192,
    "version": "<synthetic-version-a>",
    "model": "<synthetic-model-a>",
    "identity": "<synthetic-service-a>",
    "started_at": "<synthetic-minute-a>",
    "instance_evidence": "<synthetic-instance-record-a>",
    "start_evidence": "<synthetic-start-record-a>"
  },
  "observations": {
    "matching": {
      "offline": true,
      "strict_model": true,
      "reject_overlong_input": true,
      "bind_scope": "loopback",
      "text_slots": 1,
      "drafting": false,
      "context_tokens": 8192,
      "version": "<synthetic-version-a>",
      "model": "<synthetic-model-a>",
      "identity": "<synthetic-service-a>",
      "started_at": "<synthetic-minute-a>",
      "instance_evidence": "<synthetic-instance-record-a>",
      "start_evidence": "<synthetic-start-record-a>",
      "available_service_memory_gib": 6.0,
      "busy": false
    },
    "restarted": {
      "offline": true,
      "strict_model": true,
      "reject_overlong_input": true,
      "bind_scope": "loopback",
      "text_slots": 1,
      "drafting": false,
      "context_tokens": 8192,
      "version": "<synthetic-version-a>",
      "model": "<synthetic-model-a>",
      "identity": "<synthetic-service-a>",
      "started_at": "<synthetic-minute-a>",
      "start_precision": "<synthetic-minute-only>",
      "time_basis": "<synthetic-unknown-time-basis>",
      "instance_evidence": null,
      "start_evidence": null,
      "available_service_memory_gib": 6.0,
      "busy": false
    },
    "unknown_capability": {
      "offline": true,
      "strict_model": true,
      "reject_overlong_input": "unknown",
      "bind_scope": "loopback",
      "text_slots": 1,
      "drafting": false,
      "context_tokens": 8192,
      "version": "<synthetic-version-a>",
      "model": "<synthetic-model-a>",
      "identity": "<synthetic-service-a>",
      "instance_evidence": "<synthetic-instance-record-a>",
      "start_evidence": "<synthetic-start-record-a>",
      "started_at": "<synthetic-minute-a>",
      "available_service_memory_gib": 6.0,
      "busy": false
    },
    "busy": {
      "offline": true,
      "strict_model": true,
      "reject_overlong_input": true,
      "bind_scope": "loopback",
      "text_slots": 1,
      "drafting": false,
      "context_tokens": 8192,
      "version": "<synthetic-version-a>",
      "model": "<synthetic-model-a>",
      "identity": "<synthetic-service-a>",
      "instance_evidence": "<synthetic-instance-record-a>",
      "start_evidence": "<synthetic-start-record-a>",
      "started_at": "<synthetic-minute-a>",
      "available_service_memory_gib": 6.0,
      "busy": true
    },
    "below_budget": {
      "offline": true,
      "strict_model": true,
      "reject_overlong_input": true,
      "bind_scope": "loopback",
      "text_slots": 1,
      "drafting": false,
      "context_tokens": 8192,
      "version": "<synthetic-version-a>",
      "model": "<synthetic-model-a>",
      "identity": "<synthetic-service-a>",
      "instance_evidence": "<synthetic-instance-record-a>",
      "start_evidence": "<synthetic-start-record-a>",
      "started_at": "<synthetic-minute-a>",
      "available_service_memory_gib": 5.9,
      "busy": false
    },
    "unknown_memory": {
      "offline": true,
      "strict_model": true,
      "reject_overlong_input": true,
      "bind_scope": "loopback",
      "text_slots": 1,
      "drafting": false,
      "context_tokens": 8192,
      "version": "<synthetic-version-a>",
      "model": "<synthetic-model-a>",
      "identity": "<synthetic-service-a>",
      "instance_evidence": "<synthetic-instance-record-a>",
      "start_evidence": "<synthetic-start-record-a>",
      "started_at": "<synthetic-minute-a>",
      "available_service_memory_gib": null,
      "busy": false
    }
  },
  "restart_ambiguity": {
    "original_observation": {
      "version": "<synthetic-version-a>",
      "model": "<synthetic-model-a>",
      "identity_label": "<synthetic-service-a>",
      "displayed_start": "<synthetic-minute-a>",
      "available_precision": "<synthetic-minute-only>",
      "time_basis": "<synthetic-unknown-time-basis>"
    },
    "second_observation": {
      "version": "<synthetic-version-a>",
      "model": "<synthetic-model-a>",
      "identity_label": "<synthetic-service-a>",
      "displayed_start": "<synthetic-minute-a>",
      "available_precision": "<synthetic-minute-only>",
      "time_basis": "<synthetic-unknown-time-basis>"
    },
    "independent_instance_evidence": null,
    "independent_start_evidence": null,
    "confirmed_replacement": {
      "identity_evidence": "<synthetic-distinct-instance-record>",
      "start_evidence": "<synthetic-distinct-start-record>",
      "time_basis": "<synthetic-verified-time-basis>"
    },
    "interruption": {
      "pinned_observation": "original_observation",
      "service_busy": true,
      "decision": "hold; do not send prompts, infer shutdown, or transfer evidence to the second observation"
    },
    "closeout": {
      "pinned_observation": "original_observation",
      "identity_resolved": false,
      "idle_evidence": null,
      "stopped_evidence": null,
      "decision": "hold; do not claim verified shutdown or close out until identity is resolved"
    }
  },
  "outcomes": {
    "matching": "allow only after all fields match, idle is verified, and available_service_memory_gib is at least 6.0; otherwise stop or lower the context",
    "restarted": "hold: matching displayed minute, version, and model cannot establish the same start or instance",
    "unknown_capability": "stop: reject_overlong_input is unknown",
    "busy": "stop: service is busy; wait and recheck",
    "below_budget": "stop: 5.9 GiB is below the 6.0 GiB requirement; lower context only after a new fit check",
    "unknown_memory": "stop: available service memory is unknown; establish capacity before proceeding"
  },
  "restart_outcomes": {
    "fully_matched_control": "allow only after the independent instance and start evidence match the pinned observation, all required controls match, idle is verified, and memory is sufficient",
    "unresolved_same_minute": "hold; the displayed minute has insufficient precision and the time basis is unknown",
    "confirmed_replacement": "hold and reconcile the replacement; do not send prompts or treat it as the pinned instance"
  }
}
```

The matching observation carries the intended version, model, service
identity, start time, controls, and affordable context, and records 6.0 GiB
available to the service. It passes this worksheet's pre-prompt gate only
when idle is independently confirmed and the recorded available memory is
at least 6.0 GiB. If less memory is available, stop or lower the context and
recheck affordability before proceeding. The restarted observation displays
the same minute, version, and model as the original. That minute does not
distinguish two starts, and the time basis is unknown; it does not prove either
continuity or replacement. Keep the original observation pinned through
interruption and closeout. Resolve the ambiguity using independent
instance-scoped evidence (for example, a locally recorded instance identifier
tied to the observed service) and independent start evidence with a known
basis and enough precision to distinguish the candidate starts. Preserve the
provenance of both records privately. If that evidence confirms a replacement,
treat it as a different instance even when the label, displayed minute,
version, and model match. Until identity is resolved, hold, withhold prompts,
and make no claim that shutdown was verified. Unknown is not verified true,
so stop at the missing overlong-input check. A busy service also stops at the
gate; wait until it is idle and repeat the comparison. The below-budget
observation changes only available memory and is below the 6.0 GiB requirement;
the unknown-memory observation changes only that reading to unknown. Both stop
before prompts. Do not send prompts for any stopped case.

Lowering context changes the memory requirement, so the prior 6.0 GiB fit
calculation cannot establish affordability for the new setting. Recalculate
the required budget using the new context, verify available service memory
against that requirement, then record a fresh matching observation for the
lowered context with all other intended fields and the verified memory
reading. Proceed only if that new observation passes the same identity,
capability, idle, and affordability checks.

After an authorized exercise, shut down using the operator's locally
verified procedure. Independently confirm the recorded service identity is
stopped and no longer busy. Remove temporary prompts, outputs, logs, and
other run artifacts under local handling rules, then verify the private
scratch area is empty. Record shutdown and cleanup observations privately;
do not put paths or live commands in this worksheet.

### Worked context fit decision

This separate synthetic decision uses the worksheet's hypothetical 6 GiB
requirement. The arithmetic is exact: 1 GiB is 1,073,741,824 bytes. Equal
capacity is an exact fit, one byte less is a shortfall, and missing capacity
is unknown. These values are operator-supplied examples, not probe output or
platform claims.

If the 8192-token budget is short, the example supplies a distinct 4096-token
budget with its own estimates. Its 512 MiB context component is supplied
independently; it is not inferred by scaling the 8192 estimate. Use the
smaller budget only if documentation for the exact pinned build supports
4096 tokens. Prior service approval does not carry forward: record a new
intended context and fresh observation, then repeat all service checks.

```json
{
  "requirement_bytes": 6442450944,
  "cases": {
    "exact_fit": {
      "components_bytes": {"weights": 3221225472, "runtime": 536870912, "context": 1073741824, "other_allocations": 536870912, "reserve": 1073741824},
      "available_bytes": 6442450944,
      "decision": "fit"
    },
    "shortfall": {
      "components_bytes": {"weights": 3221225472, "runtime": 536870912, "context": 1073741824, "other_allocations": 536870912, "reserve": 1073741824},
      "available_bytes": 6442450943,
      "decision": "shortfall"
    },
    "unknown_capacity": {
      "components_bytes": {"weights": 3221225472, "runtime": 536870912, "context": 1073741824, "other_allocations": 536870912, "reserve": 1073741824},
      "available_bytes": null,
      "decision": "unknown"
    }
  },
  "lower_context": {
    "context_budget_bytes": {
      "context_tokens": 4096,
      "components_bytes": {"weights": 3221225472, "runtime": 536870912, "context": 536870912, "other_allocations": 536870912, "reserve": 1073741824},
      "total_bytes": 5905580032,
      "documented_support": true
    },
    "new_intended": {
      "offline": true, "strict_model": true, "reject_overlong_input": true,
      "bind_scope": "loopback", "text_slots": 1, "drafting": false,
      "context_tokens": 4096, "version": "<synthetic-version-a>",
      "model": "<synthetic-model-b>", "identity": "<synthetic-service-b>",
      "started_at": "<synthetic-time-b>"
    },
    "observations": {
      "matching": {
        "offline": true, "strict_model": true, "reject_overlong_input": true,
        "bind_scope": "loopback", "text_slots": 1, "drafting": false,
        "context_tokens": 4096, "version": "<synthetic-version-a>",
        "model": "<synthetic-model-b>", "identity": "<synthetic-service-b>",
        "started_at": "<synthetic-time-b>", "available_service_memory_bytes": 5905580032,
        "idle": true, "documented_support": true
      },
      "stale_8192": {
        "offline": true, "strict_model": true, "reject_overlong_input": true,
        "bind_scope": "loopback", "text_slots": 1, "drafting": false,
        "context_tokens": 8192, "version": "<synthetic-version-a>",
        "model": "<synthetic-model-b>", "identity": "<synthetic-service-b>",
        "started_at": "<synthetic-time-b>", "available_service_memory_bytes": 5905580032,
        "idle": true, "documented_support": true
      },
      "missing_support": {
        "offline": true, "strict_model": true, "reject_overlong_input": true,
        "bind_scope": "loopback", "text_slots": 1, "drafting": false,
        "context_tokens": 4096, "version": "<synthetic-version-a>",
        "model": "<synthetic-model-b>", "identity": "<synthetic-service-b>",
        "started_at": "<synthetic-time-b>", "available_service_memory_bytes": 5905580032,
        "idle": true, "documented_support": null
      }
    },
    "outcomes": {
      "matching": "allow only after all new intended fields match, documented support is established, the service is idle, and available bytes meet the new budget",
      "stale_8192": "stop: observed context is still 8192, not the new intended 4096",
      "missing_support": "stop: support for the smaller context is not documented"
    }
  }
}
```

The lower-context record is a new gate. The matching case must satisfy the
same offline, strict-model, overlong-input, loopback, one-slot, no-drafting,
identity, start-time, version, model, context, idle, and capacity checks as
the original gate. A shortfall at 8192 can lead only to a fresh fit
calculation with the separately supplied budget; it does not authorize a
smaller context. If support is absent or unknown, or the new observation
still reports 8192, stop without prompts.

### Worked context cache block reservation

`### Worked context fit decision` takes the context cache byte count as an
input. When documentation for the exact pinned build declares that it reserves
context cache in whole blocks, derive the cache allowance from those declared
parameters before entering it into the fit calculation. All values below are
synthetic offline placeholders for one text slot with drafting disabled. They
do not represent an upstream Strata allocation rule. Never assume an upstream
allocation rule or infer cache layout, block size, bytes per block, or overhead
from weight quantization.

Keep the requested token ceiling distinct from the reserved capacity:

- `blocks = ceil(requested_tokens / usable_tokens_per_block)`
- `reserved_tokens = blocks * usable_tokens_per_block`
- `reserved_cache_bytes = blocks * bytes_per_block + fixed_overhead_bytes`
- `nominal_cache_bytes = ceil(requested_tokens * bytes_per_block / usable_tokens_per_block) + fixed_overhead_bytes`
- `total_service_bytes = non_cache_bytes + reserved_cache_bytes`

If any layout input (`usable_tokens_per_block`, `bytes_per_block`, or
`fixed_overhead_bytes`) is missing, leave block count, reserved capacity, byte
totals, and decision as `unknown` and hold. Do not guess or infer missing
layout values.

The synthetic declaration below uses `usable_tokens_per_block = 768`,
`bytes_per_block = 100663296` (96 MiB, an exact 131,072 bytes per usable
token), and `fixed_overhead_bytes = 33554432` (32 MiB), with
`non_cache_bytes = 5368709120` (the 5 GiB sum of weights, runtime, other
allocations, and reserve from the fit decision above).

```json
{
  "declaration": {
    "source": "<synthetic-build-declaration>",
    "text_slots": 1,
    "drafting": false,
    "usable_tokens_per_block": 768,
    "bytes_per_block": 100663296,
    "fixed_overhead_bytes": 33554432,
    "non_cache_bytes": 5368709120
  },
  "cases": {
    "requested_8192": {
      "label": "<synthetic-requested-8192>",
      "supported_by_build": true,
      "usable_tokens_per_block": 768,
      "bytes_per_block": 100663296,
      "fixed_overhead_bytes": 33554432,
      "requested_tokens": 8192,
      "cache_budget_bytes": 1073741824,
      "blocks": 11,
      "reserved_tokens": 8448,
      "nominal_cache_bytes": 1107296256,
      "reserved_cache_bytes": 1140850688,
      "total_service_bytes": 6509559808,
      "nominal_fits": false,
      "decision": "exceeds_budget"
    },
    "requested_4096_rounding_exceeds": {
      "label": "<synthetic-smaller-supported-4096>",
      "supported_by_build": true,
      "usable_tokens_per_block": 768,
      "bytes_per_block": 100663296,
      "fixed_overhead_bytes": 33554432,
      "requested_tokens": 4096,
      "cache_budget_bytes": 603979776,
      "blocks": 6,
      "reserved_tokens": 4608,
      "nominal_cache_bytes": 570425344,
      "reserved_cache_bytes": 637534208,
      "total_service_bytes": 6006243328,
      "nominal_fits": true,
      "decision": "exceeds_budget"
    },
    "boundary_3840": {
      "label": "<synthetic-boundary-5-blocks>",
      "supported_by_build": true,
      "usable_tokens_per_block": 768,
      "bytes_per_block": 100663296,
      "fixed_overhead_bytes": 33554432,
      "requested_tokens": 3840,
      "cache_budget_bytes": 603979776,
      "blocks": 5,
      "reserved_tokens": 3840,
      "nominal_cache_bytes": 536870912,
      "reserved_cache_bytes": 536870912,
      "total_service_bytes": 5905580032,
      "nominal_fits": true,
      "decision": "fit"
    },
    "boundary_plus_one_3841": {
      "label": "<synthetic-boundary-plus-one-6-blocks>",
      "supported_by_build": true,
      "usable_tokens_per_block": 768,
      "bytes_per_block": 100663296,
      "fixed_overhead_bytes": 33554432,
      "requested_tokens": 3841,
      "cache_budget_bytes": 603979776,
      "blocks": 6,
      "reserved_tokens": 4608,
      "nominal_cache_bytes": 537001984,
      "reserved_cache_bytes": 637534208,
      "total_service_bytes": 6006243328,
      "nominal_fits": true,
      "decision": "exceeds_budget"
    },
    "boundary_7680": {
      "label": "<synthetic-boundary-10-blocks>",
      "supported_by_build": true,
      "usable_tokens_per_block": 768,
      "bytes_per_block": 100663296,
      "fixed_overhead_bytes": 33554432,
      "requested_tokens": 7680,
      "cache_budget_bytes": 1073741824,
      "blocks": 10,
      "reserved_tokens": 7680,
      "nominal_cache_bytes": 1040187392,
      "reserved_cache_bytes": 1040187392,
      "total_service_bytes": 6408896512,
      "nominal_fits": true,
      "decision": "fit"
    },
    "boundary_plus_one_7681": {
      "label": "<synthetic-boundary-plus-one-11-blocks>",
      "supported_by_build": true,
      "usable_tokens_per_block": 768,
      "bytes_per_block": 100663296,
      "fixed_overhead_bytes": 33554432,
      "requested_tokens": 7681,
      "cache_budget_bytes": 1073741824,
      "blocks": 11,
      "reserved_tokens": 8448,
      "nominal_cache_bytes": 1040318464,
      "reserved_cache_bytes": 1140850688,
      "total_service_bytes": 6509559808,
      "nominal_fits": true,
      "decision": "exceeds_budget"
    },
    "missing_layout_evidence": {
      "label": "<synthetic-missing-layout>",
      "supported_by_build": true,
      "usable_tokens_per_block": null,
      "bytes_per_block": 100663296,
      "fixed_overhead_bytes": 33554432,
      "requested_tokens": 4096,
      "cache_budget_bytes": 603979776,
      "blocks": null,
      "reserved_tokens": null,
      "nominal_cache_bytes": null,
      "reserved_cache_bytes": null,
      "total_service_bytes": null,
      "nominal_fits": null,
      "decision": "unknown"
    }
  },
  "inventory_holds": {
    "x86_64": {
      "status": "hold",
      "existing_hold_reason": "effective_available_bytes is null and upstream target support, build flags, pinned source, and toolchain are unverified",
      "resolving_evidence": [
        "<independent-effective-memory-and-service-budget-record>",
        "<pinned-build-cache-layout-declaration-for-exact-revision>",
        "<verified-target-support-and-build-flags-for-exact-revision>"
      ]
    },
    "aarch64": {
      "status": "hold",
      "existing_hold_reason": "memory and effective limits are unknown, overlapping Intel PCI and DRM views lack accelerator placement evidence, and upstream target and service prerequisites are unverified",
      "resolving_evidence": [
        "<independent-memory-and-effective-service-budget-record>",
        "<independent-accelerator-placement-and-backend-readiness-record>",
        "<pinned-build-cache-layout-declaration-for-exact-revision>",
        "<verified-target-support-offline-strict-model-and-overlong-checks>"
      ]
    }
  }
}
```

At `requested_8192`, rounding up to 11 whole blocks reserves 8448 tokens and
1,140,850,688 cache bytes (6,509,559,808 total service bytes), exceeding the
1 GiB cache allowance. At the smaller supported `4096` size against a 576 MiB
(603,979,776-byte) cache allowance, nominal bytes are 570,425,344 and would
appear to fit, yet whole-block rounding reserves 6 blocks (4608 tokens) and
637,534,208 bytes, exceeding the allowance. Exact block boundaries (`3840` and
`7680`) reserve no extra tokens and fit their respective allowances; adding one
token (`3841` or `7681`) adds a full 768-token block and exceeds the allowance
even though nominal bytes still fit. When layout evidence is absent
(`missing_layout_evidence`), every derived field stays `unknown` and the
decision stays `unknown`.

Both synthetic hardware inventories keep their existing holds. A block-cache
calculation cannot lift either hold: `x86_64` still needs independent effective
memory/budget evidence, a pinned build declaration, and verified target support
and build flags; `aarch64` still needs independent memory/budget evidence,
accelerator placement evidence, a pinned build declaration, and verified target
and service capability checks.

### Worked service closeout

Closeout applies only to the instance admitted by the pre-prompt check. Keep
its identity, instance evidence, and start evidence together in the private
record. The authorized operator first verifies that this exact instance is
idle, then requests shutdown using the locally verified procedure. Both the
idle and stopped observations must match the identity, instance evidence, and
start evidence, with a known time basis and enough precision to distinguish
candidate starts. Matching a label and displayed minute alone is insufficient.
Idle evidence is not stop evidence. After the request, independently observe
whether the same instance is stopped. A missing observation, a still-running
observation, or an observation that lacks or conflicts with the required
evidence leaves closeout unresolved. A delayed confirmation resolves a delay
only when it matches all of the required evidence; it cannot make an
observation about a different generation relevant.

The examples use synthetic placeholders only. A null evidence value means
that observation has not been established. Keep unresolved evidence private
for operator reconciliation. Until the intended instance is confirmed stopped,
disposable prompts, outputs, logs, and scratch files must wait; preserve them
as private evidence under local handling rules. Do not act on a replacement
instance.

```json
{
  "intended": {
    "identity": "<synthetic-service-a>",
    "started_at": "<synthetic-minute-a>",
    "start_precision": "<synthetic-minute-only>",
    "time_basis": "<synthetic-verified-time-basis>",
    "instance_evidence": "<synthetic-instance-record-a>",
    "start_evidence": "<synthetic-start-record-a>"
  },
  "cases": {
    "normal_completion": {
      "workload_complete": true,
      "idle_evidence": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": "<synthetic-instance-record-a>",
        "start_evidence": "<synthetic-start-record-a>",
        "start_precision": "<synthetic-sufficient-precision>",
        "time_basis": "<synthetic-verified-time-basis>",
        "busy": false
      },
      "stopped_evidence": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": "<synthetic-instance-record-a>",
        "start_evidence": "<synthetic-start-record-a>",
        "start_precision": "<synthetic-sufficient-precision>",
        "time_basis": "<synthetic-verified-time-basis>",
        "stopped": true
      }
    },
    "busy_interruption": {
      "workload_complete": false,
      "idle_evidence": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": "<synthetic-instance-record-a>",
        "start_evidence": "<synthetic-start-record-a>",
        "start_precision": "<synthetic-sufficient-precision>",
        "time_basis": "<synthetic-verified-time-basis>",
        "busy": true
      },
      "stopped_evidence": null
    },
    "apparent_replacement": {
      "idle_evidence": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": "<synthetic-instance-record-a>",
        "start_evidence": "<synthetic-start-record-a>",
        "start_precision": "<synthetic-sufficient-precision>",
        "time_basis": "<synthetic-verified-time-basis>",
        "busy": false
      },
      "observed_instance": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-minute-a>",
        "instance_evidence": "<synthetic-distinct-instance-record>",
        "start_evidence": "<synthetic-distinct-start-record>",
        "start_precision": "<synthetic-sufficient-precision>",
        "time_basis": "<synthetic-verified-time-basis>",
        "busy": false
      },
      "stopped_evidence": null
    },
    "missing_stop_evidence": {
      "idle_evidence": {"identity": "<synthetic-service-a>", "started_at": "<synthetic-minute-a>", "instance_evidence": "<synthetic-instance-record-a>", "start_evidence": "<synthetic-start-record-a>", "start_precision": "<synthetic-sufficient-precision>", "time_basis": "<synthetic-verified-time-basis>", "busy": false},
      "stopped_evidence": null
    },
    "still_running": {
      "idle_evidence": {"identity": "<synthetic-service-a>", "started_at": "<synthetic-minute-a>", "instance_evidence": "<synthetic-instance-record-a>", "start_evidence": "<synthetic-start-record-a>", "start_precision": "<synthetic-sufficient-precision>", "time_basis": "<synthetic-verified-time-basis>", "busy": false},
      "stopped_evidence": {"identity": "<synthetic-service-a>", "started_at": "<synthetic-minute-a>", "instance_evidence": "<synthetic-instance-record-a>", "start_evidence": "<synthetic-start-record-a>", "start_precision": "<synthetic-sufficient-precision>", "time_basis": "<synthetic-verified-time-basis>", "stopped": false}
    },
    "different_generation": {
      "idle_evidence": {"identity": "<synthetic-service-a>", "started_at": "<synthetic-minute-a>", "instance_evidence": "<synthetic-instance-record-a>", "start_evidence": "<synthetic-start-record-a>", "start_precision": "<synthetic-sufficient-precision>", "time_basis": "<synthetic-verified-time-basis>", "busy": false},
      "stopped_evidence": {"identity": "<synthetic-service-a>", "started_at": "<synthetic-minute-a>", "instance_evidence": "<synthetic-distinct-instance-record>", "start_evidence": "<synthetic-distinct-start-record>", "start_precision": "<synthetic-sufficient-precision>", "time_basis": "<synthetic-verified-time-basis>", "stopped": true}
    },
    "delayed_confirmation": {
      "idle_evidence": {"identity": "<synthetic-service-a>", "started_at": "<synthetic-minute-a>", "instance_evidence": "<synthetic-instance-record-a>", "start_evidence": "<synthetic-start-record-a>", "start_precision": "<synthetic-sufficient-precision>", "time_basis": "<synthetic-verified-time-basis>", "busy": false},
      "stopped_evidence": {"identity": "<synthetic-service-a>", "started_at": "<synthetic-minute-a>", "instance_evidence": "<synthetic-instance-record-a>", "start_evidence": "<synthetic-start-record-a>", "start_precision": "<synthetic-sufficient-precision>", "time_basis": "<synthetic-verified-time-basis>", "stopped": true}
    }
  },
  "outcomes": {
    "normal_completion": "record idle, then shutdown and verify stopped; close out only when both observations match the intended identity, instance evidence, and start evidence with known time basis and sufficient precision; label and minute alone are insufficient; otherwise hold and do not claim verified shutdown",
    "busy_interruption": "hold; operator reconciles interrupted work and obtains fresh evidence; do not claim shutdown",
    "apparent_replacement": "hold for operator reconciliation; do not act on the apparent replacement or use its idle state as evidence about the intended instance",
    "missing_stop_evidence": "hold: stop is unconfirmed; preserve private evidence and wait before removing disposable run files",
    "still_running": "hold: the intended instance is still running; preserve private evidence and wait before removing disposable run files",
    "different_generation": "hold: a different generation was observed stopped; preserve private evidence and do not act on the replacement",
    "delayed_confirmation": "close out after delayed confirmation: both observations match the intended identity, instance evidence, and start evidence with known time basis and sufficient precision"
  },
  "cleanup_categories": {
    "disposable_run_files": ["<temporary-prompts>", "<run-outputs>", "<run-logs>", "<scratch-files>"],
    "pinned_artifacts": ["<pinned-source>", "<pinned-model>", "<pinned-tokenizer>", "<built-artifacts>"],
    "pre_existing_operator_data": ["<pre-existing-data>"]
  }
}
```

After the authorized operator finishes the workload, verify the intended
instance is idle, then request shutdown and verify it is stopped. If an
interrupted service is busy, hold for operator reconciliation; do not infer
that shutdown succeeded or remove evidence needed to understand the
interruption. The idle and stopped observations must match the intended
identity, instance evidence, and start evidence, with a known time basis and
enough precision to distinguish candidate starts. A different start, or
independent evidence identifying a different start even though the displayed
minute matches, is a different instance even when its identity label matches.
Do not send work to it, shut it down, or count its state toward closeout. The
operator must reconcile the instance change from private evidence before
proceeding.
If stop evidence is missing or says the intended instance is still running,
hold closeout. If the stopped observation has another start time, it belongs
to another generation even if the identity label matches; do not act on that
instance or count its state toward closeout. A delayed stopped confirmation
counts only when it matches the original identity, independent instance
evidence, and independent start evidence with a known time basis and enough
precision to distinguish candidate starts. An interrupted busy service still
requires operator reconciliation and fresh evidence.

After verified closeout, remove only disposable run files confirmed as
created for this run, under local handling rules. Until then, keep those
files private and intact so unresolved closeout evidence remains available.
Keep pinned source, model, tokenizer, and build artifacts intact; they are
inputs or evidence, not run scratch. Preserve pre-existing operator data.
When ownership or disposition is unclear, leave the item untouched and
preserve the unresolved evidence privately for operator reconciliation.

### Sanitized preparation summary

An operator can share a preparation outcome without sharing the completed
worksheet. Keep local artifact locations, the service instance identity and
start marker, and private pin values in the operator's private notes. The
summary below is synthetic. Its allowlist is explicit: copy only the listed
fields, and do not copy values from other worksheet fields. Capability facts
come from the two synthetic inventories above; their provisional targets and
hold decisions retain the worksheet's actual decisions. Pin states and
prerequisites are synthetic examples, not claims about a real build.

`unknown` means evidence is missing or was not established. `mismatch` means
two available values differed. They are distinct outcomes; both can block
preparation. Removing private detail from the summary must not remove a block.

```json
{
  "safe_fields": [
    "summary.capability_categories.inventory_cases[].name",
    "summary.capability_categories.inventory_cases[].provisional_target",
    "summary.capability_categories.inventory_cases[].provisional_status",
    "summary.capability_categories.inventory_cases[].capabilities[]",
    "summary.pin_comparisons[].item",
    "summary.pin_comparisons[].outcome",
    "summary.unresolved_prerequisites[].case",
    "summary.unresolved_prerequisites[].category",
    "summary.unresolved_prerequisites[].status",
    "summary.decision[]"
  ],
  "private_record": {
    "local_artifact_locations": ["<synthetic-private-path-a>", "<synthetic-private-path-b>"],
    "service_identity": "<synthetic-service-a>",
    "service_started_at": "<synthetic-minute-a>",
    "pin_evidence": [
      {"item": "source", "private_pin_record": "<synthetic-record-a>", "private_observed_value": "<synthetic-value-a>", "outcome": "match"},
      {"item": "tokenizer", "private_pin_record": "<synthetic-record-b>", "private_observed_value": "<synthetic-value-c>", "outcome": "mismatch"},
      {"item": "model", "private_pin_record": "<synthetic-record-c>", "private_observed_value": null, "outcome": "unknown"}
    ]
  },
  "summary": {
    "capability_categories": {
      "inventory_cases": [
        {
          "name": "x86_64",
          "provisional_target": "x86_64",
          "provisional_status": "investigate",
          "capabilities": [
            "linux supported",
            "4 of 8 logical CPUs allowed; shared features avx2 and sse4_2",
            "visible quota 3/2 cores; effective CPU quota unknown",
            "8 MiB total and 4 MiB available in synthetic inventory; effective available memory unknown",
            "PCI and DRM GPU views unknown; backend not checked"
          ]
        },
        {
          "name": "aarch64",
          "provisional_target": "aarch64",
          "provisional_status": "research",
          "capabilities": [
            "linux supported",
            "4 CPUs allowed; shared features asimd and neon",
            "total, available, visible-limit, and effective memory unknown",
            "one Intel PCI view and one Intel DRM view; overlapping views, backend not checked"
          ]
        }
      ]
    },
    "pin_comparisons": [
      {"item": "source", "outcome": "match"},
      {"item": "tokenizer", "outcome": "mismatch"},
      {"item": "model", "outcome": "unknown"}
    ],
    "unresolved_prerequisites": [
      {"case": "x86_64", "category": "memory budget", "status": "unknown"},
      {"case": "x86_64", "category": "upstream target support, build flags, pinned source, and toolchain", "status": "unknown"},
      {"case": "aarch64", "category": "memory budget", "status": "unknown"},
      {"case": "aarch64", "category": "accelerator placement", "status": "unknown"},
      {"case": "aarch64", "category": "upstream target support, offline operation, strict model matching, and overlong-request behavior", "status": "unknown"},
      {"case": "both", "category": "tokenizer pin discrepancy", "status": "mismatch"},
      {"case": "both", "category": "model pin evidence", "status": "unknown"}
    ],
    "decision": [
      "x86_64: provisional native target to investigate; hold the 8K decision because effective available memory is unknown, and leave target support and build flags unknown until independently verified.",
      "aarch64: provisional native target to research; hold the 8K decision because memory and accelerator placement evidence are missing, and independently verify the listed upstream and service prerequisites.",
      "Both cases: do not treat unknown as a match; resolve the tokenizer mismatch and obtain missing model pin evidence before preparation."
    ]
  }
}
```

The safe output records capability categories, pin comparison outcomes, and
every unresolved prerequisite while excluding local paths, private pin values,
service identity, and start marker. Changing any private placeholder values
does not change the allowlisted summary. The first inventory's `x86_64` target
is only a target to investigate; the second's `aarch64` target is only a target
to research. Both retain their 8K hold. The mismatch and missing evidence
remain explicit blocks after sanitization.
