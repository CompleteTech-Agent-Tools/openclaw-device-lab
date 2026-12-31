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

### Review local operation before any prompt

Use the help available from the pinned local build to determine whether its documented operation can remain offline, enforce strict model matching, and reject overlong input. Record the relevant help text or local documentation reference and the tested build revision. Do not invent flags or assume that a feature exists. If any requirement cannot be verified, leave it unknown and stop before sending prompts.

For an authorized run, require a dedicated loopback-only service, one text slot, and drafting disabled. Set context to 8192 tokens only when the pinned build supports that setting and the operator has verified it is affordable; otherwise record the supported affordable limit or leave it unknown and do not proceed. Before the first prompt, verify and record the exact service identity, start time, version, loaded model, context size, and idle status. If any value differs from the worksheet or cannot be confirmed, do not send prompts.

Agree on an interruption path before starting. On interruption, stop the workload. Verify that the original service instance is idle, then have the authorized operator use the locally verified shutdown procedure and independently verify that this same instance is stopped. Idle evidence and stopped evidence are separate observations. Only after verified closeout, privately remove disposable run files under the operator's local handling rules. Preserve unresolved evidence privately for operator reconciliation. Do not publish private paths, endpoints, model data, or outputs in this worksheet.

### Pin comparison walkthrough

For example, if an independently recorded model digest and the digest of the local model bytes are identical, mark the model `match`, retain both values in the private record, and continue checking the other pins. If the tokenizer digest differs, mark it `mismatch`; stop, preserve the discrepancy for the operator, and do not send prompts or call the model matched. If either digest cannot be obtained, mark it `unknown` and leave the preparation incomplete. Apply the same comparison to source, toolchain, dependency locks, optional Nix inputs, template, and built artifacts.

### Worked offline service comparison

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
    "started_at": "<synthetic-time-a>"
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
      "started_at": "<synthetic-time-a>",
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
      "started_at": "<synthetic-time-b>",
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
      "started_at": "<synthetic-time-a>",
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
      "started_at": "<synthetic-time-a>",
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
      "started_at": "<synthetic-time-a>",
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
      "started_at": "<synthetic-time-a>",
      "available_service_memory_gib": null,
      "busy": false
    }
  },
  "outcomes": {
    "matching": "allow only after all fields match, idle is verified, and available_service_memory_gib is at least 6.0; otherwise stop or lower the context",
    "restarted": "stop: started_at differs; recheck the new instance",
    "unknown_capability": "stop: reject_overlong_input is unknown",
    "busy": "stop: service is busy; wait and recheck",
    "below_budget": "stop: 5.9 GiB is below the 6.0 GiB requirement; lower context only after a new fit check",
    "unknown_memory": "stop: available service memory is unknown; establish capacity before proceeding"
  }
}
```

The matching observation carries the intended version, model, service
identity, start time, controls, and affordable context, and records 6.0 GiB
available to the service. It passes this worksheet's pre-prompt gate only
when idle is independently confirmed and the recorded available memory is
at least 6.0 GiB. If less memory is available, stop or lower the context and
recheck affordability before proceeding. The restarted observation has
otherwise identical fields but a new start time; stop because it is a
different service instance and compare its evidence again. Unknown is not
verified true, so stop at the missing overlong-input check. A busy service
also stops at the gate; wait until it is idle and repeat the comparison. The
below-budget observation changes only available memory and is below the 6.0
GiB requirement; the unknown-memory observation changes only that reading to
unknown. Both stop before prompts. Do not send prompts for any stopped case.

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

### Worked service closeout

Closeout applies only to the instance admitted by the pre-prompt check. Keep
its identity and start-time pair together in the private record. First
establish that this exact instance is idle; a report that it is no longer
busy is idle evidence only. Then have the authorized operator use the locally
verified shutdown procedure and independently establish that the same
instance has stopped. A stopped observation is separate evidence and does
not follow from an idle observation.

The examples use synthetic placeholders only. A null evidence value means
that observation has not been established. Keep unresolved evidence private
for operator reconciliation.

```json
{
  "intended": {
    "identity": "<synthetic-service-a>",
    "started_at": "<synthetic-time-a>"
  },
  "cases": {
    "normal_completion": {
      "workload_complete": true,
      "idle_evidence": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-time-a>",
        "busy": false
      },
      "stopped_evidence": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-time-a>",
        "stopped": true
      }
    },
    "busy_interruption": {
      "workload_complete": false,
      "idle_evidence": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-time-a>",
        "busy": true
      },
      "stopped_evidence": null
    },
    "apparent_replacement": {
      "idle_evidence": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-time-a>",
        "busy": false
      },
      "observed_instance": {
        "identity": "<synthetic-service-a>",
        "started_at": "<synthetic-time-b>",
        "busy": false
      },
      "stopped_evidence": null
    }
  },
  "outcomes": {
    "normal_completion": "record idle, then shutdown and verify stopped; close out only when both observations match the intended pair",
    "busy_interruption": "hold; operator reconciles interrupted work and obtains fresh evidence; do not claim shutdown",
    "apparent_replacement": "hold for operator reconciliation; do not act on the apparent replacement or use its idle state as evidence about the intended instance"
  },
  "cleanup_categories": {
    "disposable_run_files": ["<temporary-prompts>", "<run-outputs>", "<run-logs>", "<scratch-files>"],
    "pinned_artifacts": ["<pinned-source>", "<pinned-model>", "<pinned-tokenizer>", "<built-artifacts>"],
    "pre_existing_operator_data": ["<pre-existing-data>"]
  }
}
```

For normal completion, finish the workload, verify the intended instance is
idle, then shut it down and verify it is stopped. If an interrupted service
is busy, hold for the operator to reconcile the workload; do not infer that
shutdown succeeded or remove evidence needed to understand the interruption.
If a later observation has a different start time, treat it as a different
instance even when its identity label matches. Do not send work to it, shut
it down, or count its state toward the intended instance's closeout. The
operator must reconcile the instance change from private evidence before
proceeding.

After verified closeout, remove only disposable run files confirmed as
created for this run, under local handling rules. Keep pinned source, model,
tokenizer, and build artifacts intact; they are inputs or evidence, not run
scratch. Preserve pre-existing operator data. When ownership or disposition
is unclear, leave the item untouched and preserve the unresolved evidence
privately for operator reconciliation.
