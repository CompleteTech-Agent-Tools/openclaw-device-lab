# Strata offline build scratch-space worksheet

This is an **offline worksheet for an external operator** planning disk space
for a native build that can store its final binary in `<final-artifact-dir>`
but runs out of temporary disk space during compilation or linking in
`<build-scratch-dir>`.

It does not inspect the host, run a compiler, download inputs, or assert that
any architecture, toolchain, or build option is supported upstream. Replace
every placeholder with locally verified evidence before acting.

## Scope and separate budgets

Keep these three resource budgets separate:

| Budget | Placeholder location | What it measures |
| --- | --- | --- |
| Temporary build scratch | `<build-scratch-dir>` | Simultaneous bytes of retained intermediates, concurrent per-job scratch, temporary link scratch, staged link output, and unremoved cleanup residuals |
| Final artifact storage | `<final-artifact-dir>` | Storage for the finished binary only; enough room here does **not** show that compilation or linking fits |
| Build RAM | Process/cgroup memory limits | Runtime memory of compiler and linker processes (RSS/cgroup limits), distinct from filesystem bytes |

Do not copy real paths, host names, or credentials into shared notes. Use
`<source-dir>`, `<build-dir>`, `<build-scratch-dir>`, `<final-artifact-dir>`,
and `<toolchain-dir>` as placeholders. Do not guess upstream build commands
or flags; consult the pinned source revision's own instructions offline.

## Synthetic architecture inputs

Both architectures below come from the offline synthetic dry runs in
[MODELS.md](MODELS.md#strata-preparation-worksheet). Their actual scratch
disk capacities remain unknown (`null`). The hypothetical operator budgets are
separate planning inputs used only to rehearse the arithmetic.

- **`x86_64` (synthetic):** Linux, `affinity_count = 4`, shared flags
  `["avx2", "sse4_2"]`, actual scratch capacity unknown.
- **`aarch64` (synthetic):** Linux, `affinity_count = 4`, shared flags
  `["asimd", "neon"]`, actual scratch capacity unknown.

Neither synthetic inventory establishes upstream Strata support for that
architecture or verifies available disk space on any real machine.

## Explicit item lifetimes

Each disk-consuming item has an explicit lifetime across the build phases:

| Item | Lifetime | Release condition |
| --- | --- | --- |
| `retained_intermediates_bytes` | `compile` through `cleanup` | Removed only when cleanup succeeds |
| `per_job_scratch_bytes` (× `declared_parallelism`) | `compile` | Released when each compile job ends |
| `link_scratch_bytes` | `link` | Released when the link step ends |
| `link_output_bytes` | `link` through `cleanup` | Removed from `<build-scratch-dir>` after staging to `<final-artifact-dir>` and successful cleanup |

Peak simultaneous scratch bytes are:

```text
compile_bytes = retained_intermediates_bytes + declared_parallelism * per_job_scratch_bytes
link_bytes    = retained_intermediates_bytes + link_scratch_bytes + link_output_bytes
cleanup_bytes = retained_intermediates_bytes + link_output_bytes  (before unlink)
peak_bytes    = max(compile_bytes, link_bytes, cleanup_bytes)
```

If cleanup fails, `residual_bytes` equals `retained_intermediates_bytes +
link_output_bytes` (and any unremoved job scratch if a job crashed), so space
remains occupied even after the build stops.

## Worked offline scratch-space data

All byte values below are hypothetical operator inputs. They do not describe
upstream Strata or any real device.

```json
{
  "placeholders": {
    "source_dir": "<source-dir>",
    "build_dir": "<build-dir>",
    "build_scratch_dir": "<build-scratch-dir>",
    "final_artifact_dir": "<final-artifact-dir>",
    "toolchain_dir": "<toolchain-dir>"
  },
  "scenarios": [
    {
      "id": "x86_64-synthetic",
      "architecture": "x86_64",
      "affinity_count": 4,
      "actual_scratch_capacity_bytes": null,
      "final_artifact_storage_budget_bytes": 200000000,
      "hypothetical_scratch_budget_bytes": 700000000,
      "items": {
        "retained_intermediates_bytes": 300000000,
        "per_job_scratch_bytes": 120000000,
        "link_scratch_bytes": 200000000,
        "link_output_bytes": 100000000
      },
      "lifetimes": {
        "retained_intermediates_bytes": ["compile", "link", "cleanup"],
        "per_job_scratch_bytes": ["compile"],
        "link_scratch_bytes": ["link"],
        "link_output_bytes": ["link", "cleanup"]
      },
      "runs": [
        {
          "declared_parallelism": 4,
          "compile_bytes": 780000000,
          "link_bytes": 600000000,
          "cleanup_before_unlink_bytes": 400000000,
          "peak_bytes": 780000000,
          "decision": "does_not_fit"
        },
        {
          "declared_parallelism": 2,
          "compile_bytes": 540000000,
          "link_bytes": 600000000,
          "cleanup_before_unlink_bytes": 400000000,
          "peak_bytes": 600000000,
          "decision": "fits"
        },
        {
          "declared_parallelism": 1,
          "compile_bytes": 420000000,
          "link_bytes": 600000000,
          "cleanup_before_unlink_bytes": 400000000,
          "peak_bytes": 600000000,
          "decision": "fits"
        }
      ]
    },
    {
      "id": "aarch64-synthetic",
      "architecture": "aarch64",
      "affinity_count": 4,
      "actual_scratch_capacity_bytes": null,
      "final_artifact_storage_budget_bytes": 200000000,
      "hypothetical_scratch_budget_bytes": 550000000,
      "items": {
        "retained_intermediates_bytes": 350000000,
        "per_job_scratch_bytes": 220000000,
        "link_scratch_bytes": 200000000,
        "link_output_bytes": 100000000
      },
      "lifetimes": {
        "retained_intermediates_bytes": ["compile", "link", "cleanup"],
        "per_job_scratch_bytes": ["compile"],
        "link_scratch_bytes": ["link"],
        "link_output_bytes": ["link", "cleanup"]
      },
      "runs": [
        {
          "declared_parallelism": 4,
          "compile_bytes": 1230000000,
          "link_bytes": 650000000,
          "cleanup_before_unlink_bytes": 450000000,
          "peak_bytes": 1230000000,
          "decision": "does_not_fit"
        },
        {
          "declared_parallelism": 1,
          "compile_bytes": 570000000,
          "link_bytes": 650000000,
          "cleanup_before_unlink_bytes": 450000000,
          "peak_bytes": 650000000,
          "decision": "does_not_fit"
        }
      ]
    }
  ],
  "boundary_cases": {
    "equality": {
      "hypothetical_scratch_budget_bytes": 600000000,
      "peak_bytes": 600000000,
      "headroom_bytes": 0,
      "decision": "fits"
    },
    "one_byte_shortfall": {
      "hypothetical_scratch_budget_bytes": 599999999,
      "peak_bytes": 600000000,
      "headroom_bytes": -1,
      "decision": "does_not_fit"
    },
    "unknown_scratch_bounds": {
      "hypothetical_scratch_budget_bytes": 700000000,
      "declared_parallelism": 2,
      "retained_intermediates_bytes": 300000000,
      "per_job_scratch_bytes": null,
      "link_scratch_bytes": 200000000,
      "link_output_bytes": 100000000,
      "peak_bytes": null,
      "decision": "unknown"
    },
    "failed_cleanup": {
      "cleanup_succeeded": false,
      "retained_intermediates_bytes": 300000000,
      "link_output_bytes": 100000000,
      "residual_bytes": 400000000,
      "decision": "residual_space_occupied"
    }
  }
}
```

## Reading the worked examples

- In **`x86_64-synthetic`**, the final binary (`100000000` bytes) fits inside
  the hypothetical `<final-artifact-dir>` budget (`200000000` bytes), yet
  `declared_parallelism = 4` peaks at `780000000` bytes during compilation
  and exceeds the hypothetical `<build-scratch-dir>` budget (`700000000`
  bytes). Lowering declared parallelism to `2` or `1` reduces the compile
  phase below the link phase, bringing the peak to `600000000` bytes so the
  hypothetical budget fits.
- In **`aarch64-synthetic`**, the final binary (`100000000` bytes) again fits
  inside `<final-artifact-dir>` (`200000000` bytes), but even
  `declared_parallelism = 1` exceeds the hypothetical `<build-scratch-dir>`
  budget (`550000000` bytes): compile alone reaches `570000000` bytes and
  link reaches `650000000` bytes. Lowering parallelism cannot fix a build
  whose single-job compile or link phase exceeds the scratch budget.
- **Equality:** `peak_bytes == hypothetical_scratch_budget_bytes` leaves `0`
  bytes of headroom and counts as a boundary fit in this arithmetic model.
- **One-byte shortfall:** being `1` byte under the peak is `does_not_fit`.
- **Unknown scratch bounds:** when `per_job_scratch_bytes` (or any required
  term) is `null`, peak bytes cannot be bounded and the decision stays
  `unknown` (hold).
- **Failed cleanup:** when cleanup fails after a build stops or finishes,
  retained intermediates and any unremoved staged link output remain on disk
  (`residual_bytes = 400000000`) and must be accounted for before any retry.

## Operator checklist before any real build

1. Independently verify actual free disk space on `<build-scratch-dir>` and
   `<final-artifact-dir>` (kept separate from build RAM limits).
2. Read build instructions for the exact pinned source revision; do not infer
   upstream commands or flags from this worksheet.
3. Verify every required intermediate, per-job scratch, link scratch, and
   link output bound. Hold if any term or filesystem capacity is unknown.
4. Record whether cleanup succeeded before retrying; failed cleanup leaves
   residual bytes occupying `<build-scratch-dir>`.
