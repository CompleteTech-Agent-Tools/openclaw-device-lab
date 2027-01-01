import copy
import json
import pathlib
import re
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
COMPANION_PATH = SKILL_DIR / "STRATA_BUILD_LOCATION.md"
MODELS_PATH = SKILL_DIR / "MODELS.md"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _load_worked_example():
    text = COMPANION_PATH.read_text(encoding="utf-8")
    heading = "## Worked synthetic execution-location examples"
    if heading not in text:
        raise AssertionError(f"missing heading: {heading}")
    section = text.split(heading, 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    if len(blocks) != 1:
        raise AssertionError(f"expected exactly 1 JSON block, found {len(blocks)}")
    return json.loads(blocks[0], object_pairs_hook=_unique_object)


def _iter_steps(steps):
    """Independently traverse every declared step and nested substep."""
    stack = list(reversed(steps))
    while stack:
        step = stack.pop()
        yield step
        nested = step.get("steps", [])
        if nested:
            stack.extend(reversed(nested))


def _evaluate_build_location(policy, case):
    """Independently evaluate builder execution location without consulting target_compatibility."""
    if case["path"] == "nix":
        if case["availability"] == "Nix unavailable":
            return "nix-unavailable-use-native"
        if case["availability"] == "offline input missing":
            return "stop-nix-path"

    all_steps = list(_iter_steps(case["steps"]))

    if not policy["allow_remote_builders"]:
        if case["effective_config_status"] == "present" and case["remote_builders_configured"] is True:
            return "deny-remote-delegation"
        if any(step.get("execution_location") == "remote" for step in all_steps):
            return "deny-remote-delegation"

    if case["effective_config_status"] != "present" or not case.get("effective_config_ref"):
        return "hold-unknown-location"
    if case["remote_builders_configured"] is None:
        return "hold-unknown-location"
    if not all_steps:
        return "hold-unknown-location"

    for step in all_steps:
        location = step.get("execution_location")
        evidence_status = step.get("evidence_status")
        evidence_ref = step.get("evidence_ref", "")
        if location == "unknown" or location not in {"local", "remote"}:
            return "hold-unknown-location"
        if policy["require_step_location_evidence"] and (
            evidence_status != "present" or not evidence_ref
        ):
            return "hold-unknown-location"

    if not case["input_inventory_complete"] or not case["output_digest_match"]:
        return "hold-incomplete-artifacts"

    return "local-only-verified"


class StrataBuildLocationTests(unittest.TestCase):
    def test_companion_links_back_to_models_worked_record(self):
        companion = COMPANION_PATH.read_text(encoding="utf-8")
        models = MODELS_PATH.read_text(encoding="utf-8")

        self.assertIn("MODELS.md#worked-offline-build-record", companion)
        self.assertIn("MODELS.md#offline-synthetic-hardware-dry-run", companion)
        self.assertIn("MODELS.md#synthetic-native-and-nix-output-selection", companion)

        self.assertRegex(models, r"(?m)^### Worked offline build record$")
        self.assertRegex(models, r"(?m)^### Offline synthetic hardware dry run$")
        self.assertRegex(models, r"(?m)^### Synthetic native and Nix output selection$")

    def test_companion_uses_placeholders_without_live_details(self):
        companion = COMPANION_PATH.read_text(encoding="utf-8")
        normalized = " ".join(companion.lower().split())
        self.assertNotRegex(companion, r"https?://")
        self.assertNotRegex(companion, r"/home/[^\s]+")
        self.assertNotRegex(companion, r"\b127\.0\.0\.1\b")
        self.assertIn("complete local input inventory", normalized)
        self.assertIn("matching output digest", normalized)

    def test_all_worked_cases_match_independent_evaluation(self):
        example = _load_worked_example()
        policy = example["policy"]
        self.assertEqual(policy["execution_policy"], "local_only")
        self.assertFalse(policy["allow_remote_builders"])
        self.assertTrue(policy["require_step_location_evidence"])

        inventories = example["inventories"]
        self.assertEqual(set(inventories), {"synthetic_x86_64", "synthetic_aarch64"})
        self.assertEqual(inventories["synthetic_x86_64"]["architecture"], "x86_64")
        self.assertEqual(inventories["synthetic_aarch64"]["architecture"], "aarch64")

        cases = example["cases"]
        self.assertGreaterEqual(len(cases), 8)
        for name, case in cases.items():
            with self.subTest(case=name):
                self.assertIn(case["inventory"], inventories)
                self.assertEqual(
                    _evaluate_build_location(policy, case),
                    case["expected_decision"],
                )

    def test_nested_native_step_changes_decision_when_mutated(self):
        example = _load_worked_example()
        policy = example["policy"]
        baseline = example["cases"]["native_local_verified"]
        self.assertTrue(baseline["input_inventory_complete"])
        self.assertTrue(baseline["output_digest_match"])
        self.assertEqual(_evaluate_build_location(policy, baseline), "local-only-verified")

        delegated = copy.deepcopy(baseline)
        delegated["steps"][0]["steps"][0]["execution_location"] = "remote"
        self.assertEqual(_evaluate_build_location(policy, delegated), "deny-remote-delegation")

        unknown_location = copy.deepcopy(baseline)
        unknown_location["steps"][0]["steps"][1]["execution_location"] = "unknown"
        self.assertEqual(_evaluate_build_location(policy, unknown_location), "hold-unknown-location")

        missing_evidence = copy.deepcopy(baseline)
        missing_evidence["steps"][0]["steps"][0]["evidence_status"] = "missing"
        missing_evidence["steps"][0]["steps"][0]["evidence_ref"] = ""
        self.assertEqual(_evaluate_build_location(policy, missing_evidence), "hold-unknown-location")

        missing_ref_only = copy.deepcopy(baseline)
        missing_ref_only["steps"][0]["steps"][1]["evidence_ref"] = ""
        self.assertEqual(_evaluate_build_location(policy, missing_ref_only), "hold-unknown-location")

    def test_nested_nix_step_and_separate_builder_config_mutations(self):
        example = _load_worked_example()
        policy = example["policy"]
        baseline = example["cases"]["nix_local_verified"]
        self.assertEqual(_evaluate_build_location(policy, baseline), "local-only-verified")

        remote_config = copy.deepcopy(baseline)
        remote_config["remote_builders_configured"] = True
        self.assertEqual(_evaluate_build_location(policy, remote_config), "deny-remote-delegation")

        missing_config = copy.deepcopy(baseline)
        missing_config["effective_config_status"] = "missing"
        missing_config["effective_config_ref"] = ""
        self.assertEqual(_evaluate_build_location(policy, missing_config), "hold-unknown-location")

        remote_nested = copy.deepcopy(baseline)
        remote_nested["steps"][0]["steps"][0]["execution_location"] = "remote"
        self.assertEqual(_evaluate_build_location(policy, remote_nested), "deny-remote-delegation")

        lost_nested_evidence = copy.deepcopy(baseline)
        lost_nested_evidence["steps"][0]["steps"][0]["evidence_status"] = "missing"
        self.assertEqual(
            _evaluate_build_location(policy, lost_nested_evidence),
            "hold-unknown-location",
        )

    def test_nix_unavailable_is_distinct_from_missing_locked_inputs(self):
        example = _load_worked_example()
        policy = example["policy"]
        unavailable = example["cases"]["nix_unavailable_fallback"]
        missing = example["cases"]["nix_missing_locked_inputs"]

        self.assertEqual(unavailable["availability"], "Nix unavailable")
        self.assertEqual(
            _evaluate_build_location(policy, unavailable),
            "nix-unavailable-use-native",
        )
        self.assertEqual(missing["availability"], "offline input missing")
        self.assertEqual(
            _evaluate_build_location(policy, missing),
            "stop-nix-path",
        )

    def test_target_compatibility_stays_separate_from_builder_location(self):
        example = _load_worked_example()
        policy = example["policy"]
        local_incompatible = example["cases"]["native_local_incompatible_target"]
        self.assertEqual(local_incompatible["target_compatibility"], "incompatible")
        self.assertEqual(
            _evaluate_build_location(policy, local_incompatible),
            "local-only-verified",
        )

        # Flipping target_compatibility on a remote-delegated build must not clear the denial.
        remote_verified_target = copy.deepcopy(example["cases"]["native_delegated_nested_step"])
        remote_verified_target["target_compatibility"] = "verified"
        self.assertEqual(
            _evaluate_build_location(policy, remote_verified_target),
            "deny-remote-delegation",
        )


if __name__ == "__main__":
    unittest.main()
