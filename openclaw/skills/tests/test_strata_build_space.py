"""Offline checks for STRATA_BUILD_SPACE.md worked arithmetic and archive inclusion."""

import json
import pathlib
import re
import subprocess
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
DOC_PATH = SKILL_DIR / "STRATA_BUILD_SPACE.md"
SKILL_PATH = SKILL_DIR / "SKILL.md"


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise AssertionError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _load_worked_data():
    text = DOC_PATH.read_text(encoding="utf-8")
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", text)
    if len(blocks) != 1:
        raise AssertionError(f"expected exactly 1 JSON block, found {len(blocks)}")
    return json.loads(blocks[0], object_pairs_hook=_unique_object), text


def _compute_phases(items, declared_parallelism):
    retained = items["retained_intermediates_bytes"]
    per_job = items["per_job_scratch_bytes"]
    link_scratch = items["link_scratch_bytes"]
    link_output = items["link_output_bytes"]
    if any(v is None for v in (retained, per_job, link_scratch, link_output)):
        return None
    compile_bytes = retained + declared_parallelism * per_job
    link_bytes = retained + link_scratch + link_output
    cleanup_bytes = retained + link_output
    peak_bytes = max(compile_bytes, link_bytes, cleanup_bytes)
    return compile_bytes, link_bytes, cleanup_bytes, peak_bytes


def _classify_fit(peak_bytes, budget_bytes):
    if peak_bytes is None or budget_bytes is None:
        return "unknown"
    return "fits" if peak_bytes <= budget_bytes else "does_not_fit"


class StrataBuildSpaceTests(unittest.TestCase):
    def test_skill_links_to_build_space_worksheet(self):
        skill_text = SKILL_PATH.read_text(encoding="utf-8")
        self.assertIn("](STRATA_BUILD_SPACE.md)", skill_text)
        self.assertTrue(DOC_PATH.is_file())

    def test_worked_scenarios_arithmetic_and_decisions(self):
        data, text = _load_worked_data()
        lower = text.lower()
        self.assertIn("build ram", lower)
        self.assertIn("final artifact storage", lower)

        placeholders = data["placeholders"]
        for key, value in placeholders.items():
            self.assertRegex(value, r"^<[a-z0-9-]+>$", key)

        scenarios = {s["id"]: s for s in data["scenarios"]}
        self.assertEqual(set(scenarios), {"x86_64-synthetic", "aarch64-synthetic"})

        for scenario_id, scenario in scenarios.items():
            with self.subTest(scenario=scenario_id):
                self.assertIsNone(scenario["actual_scratch_capacity_bytes"])
                items = scenario["items"]
                budget = scenario["hypothetical_scratch_budget_bytes"]
                final_budget = scenario["final_artifact_storage_budget_bytes"]
                self.assertLessEqual(items["link_output_bytes"], final_budget)

                lifetimes = scenario["lifetimes"]
                self.assertEqual(set(lifetimes), set(items))
                self.assertIn("compile", lifetimes["per_job_scratch_bytes"])
                self.assertIn("cleanup", lifetimes["retained_intermediates_bytes"])
                self.assertIn("cleanup", lifetimes["link_output_bytes"])

                for run in scenario["runs"]:
                    phases = _compute_phases(items, run["declared_parallelism"])
                    self.assertIsNotNone(phases)
                    compile_b, link_b, cleanup_b, peak_b = phases
                    self.assertEqual(run["compile_bytes"], compile_b)
                    self.assertEqual(run["link_bytes"], link_b)
                    self.assertEqual(run["cleanup_before_unlink_bytes"], cleanup_b)
                    self.assertEqual(run["peak_bytes"], peak_b)
                    self.assertEqual(run["decision"], _classify_fit(peak_b, budget))

        x86_runs = {r["declared_parallelism"]: r for r in scenarios["x86_64-synthetic"]["runs"]}
        self.assertEqual(x86_runs[4]["decision"], "does_not_fit")
        self.assertEqual(x86_runs[2]["decision"], "fits")
        self.assertEqual(x86_runs[1]["decision"], "fits")

        arm_runs = {r["declared_parallelism"]: r for r in scenarios["aarch64-synthetic"]["runs"]}
        self.assertEqual(arm_runs[4]["decision"], "does_not_fit")
        self.assertEqual(arm_runs[1]["decision"], "does_not_fit")

    def test_boundary_cases(self):
        data, _ = _load_worked_data()
        cases = data["boundary_cases"]
        self.assertEqual(
            set(cases),
            {"equality", "one_byte_shortfall", "unknown_scratch_bounds", "failed_cleanup"},
        )

        eq = cases["equality"]
        self.assertEqual(eq["peak_bytes"], eq["hypothetical_scratch_budget_bytes"])
        self.assertEqual(eq["headroom_bytes"], 0)
        self.assertEqual(
            eq["decision"],
            _classify_fit(eq["peak_bytes"], eq["hypothetical_scratch_budget_bytes"]),
        )
        self.assertEqual(eq["decision"], "fits")

        short = cases["one_byte_shortfall"]
        self.assertEqual(
            short["hypothetical_scratch_budget_bytes"] - short["peak_bytes"], -1
        )
        self.assertEqual(short["headroom_bytes"], -1)
        self.assertEqual(
            short["decision"],
            _classify_fit(short["peak_bytes"], short["hypothetical_scratch_budget_bytes"]),
        )
        self.assertEqual(short["decision"], "does_not_fit")

        unknown = cases["unknown_scratch_bounds"]
        self.assertIsNone(unknown["per_job_scratch_bytes"])
        self.assertIsNone(
            _compute_phases(unknown, unknown["declared_parallelism"])
        )
        self.assertIsNone(unknown["peak_bytes"])
        self.assertEqual(unknown["decision"], "unknown")

        failed = cases["failed_cleanup"]
        self.assertFalse(failed["cleanup_succeeded"])
        expected_residual = (
            failed["retained_intermediates_bytes"] + failed["link_output_bytes"]
        )
        self.assertEqual(failed["residual_bytes"], expected_residual)
        self.assertGreater(failed["residual_bytes"], 0)
        self.assertEqual(failed["decision"], "residual_space_occupied")

    def test_new_paths_included_in_source_archives(self):
        repo = SKILL_DIR.parents[2]
        if not (repo / ".git").exists():
            self.skipTest("not a git checkout")

        for path in (
            "openclaw/skills/device-lab/STRATA_BUILD_SPACE.md",
            "openclaw/skills/tests/test_strata_build_space.py",
        ):
            with self.subTest(path=path):
                ignored = subprocess.run(
                    ["git", "check-ignore", "--no-index", path],
                    cwd=repo,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(ignored.returncode, 1, ignored.stdout + ignored.stderr)

                exported = subprocess.run(
                    ["git", "check-attr", "export-ignore", "--", path],
                    cwd=repo,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(exported.stdout.strip(), f"{path}: export-ignore: unset")


if __name__ == "__main__":
    unittest.main()
