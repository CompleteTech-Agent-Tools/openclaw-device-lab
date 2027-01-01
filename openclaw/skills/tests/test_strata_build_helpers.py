import copy
import hashlib
import json
import pathlib
import re
import subprocess
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SKILL_DIR = REPO_ROOT / "openclaw" / "skills" / "device-lab"
WORKSHEET_PATH = SKILL_DIR / "STRATA_BUILD_HELPERS.md"
TEST_REL_PATH = "openclaw/skills/tests/test_strata_build_helpers.py"
WORKSHEET_REL_PATH = "openclaw/skills/device-lab/STRATA_BUILD_HELPERS.md"

EXPECTED_ROLES = {
    "build_time_helper",
    "generated_data",
    "final_target_binary",
}

EXPECTED_CASES = {
    "matching_native_helper",
    "foreign_helper_correct_target",
    "missing_execution_metadata",
    "regeneration_from_pinned_local_inputs",
}

EXPECTED_PLACEHOLDERS = (
    "<source-revision>",
    "<helper-revision>",
    "<toolchain-revision>",
    "<execution-requirements>",
    "<generated-output-id>",
    "<independent-helper-pin>",
    "<independent-generated-pin>",
    "<independent-target-pin>",
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_example(markdown, heading):
    if heading not in markdown:
        raise AssertionError(f"missing heading: {heading}")
    section = markdown.split(heading, 1)[1].split("\n### ", 1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    if len(blocks) != 1:
        raise AssertionError(f"expected exactly 1 JSON block under {heading}, found {len(blocks)}")
    return json.loads(blocks[0], object_pairs_hook=_unique_object)


def _evaluate_case(intended, case):
    """Independently check helper eligibility, artifact bindings, and decision."""
    if case.get("upstream_support") != "unknown":
        return "hold_unsupported_claim"

    helper = case["helper"]
    generated = case["generated_output"]
    target = case["target_binary"]

    # Roles must remain distinct.
    roles = {helper.get("role"), generated.get("role"), target.get("role")}
    if roles != EXPECTED_ROLES:
        return "hold_role_confusion"

    # Execution metadata must be present before considering a helper.
    exec_req = helper.get("execution_requirements")
    if (
        not helper.get("os")
        or not helper.get("arch")
        or not isinstance(exec_req, str)
        or not exec_req.strip()
    ):
        return "hold_missing_execution_metadata"

    # Generated data must bind to pinned local inputs and helper revision.
    if _sha256_text(generated["input_bytes_text"]) != generated["input_sha256"]:
        return "hold_input_pin_mismatch"
    if generated["input_sha256"] != intended["input_sha256"]:
        return "hold_input_pin_mismatch"
    if _sha256_text(generated["bytes_text"]) != generated["sha256"]:
        return "hold_generated_pin_mismatch"
    if generated["sha256"] != intended["generated_sha256"]:
        return "hold_generated_pin_mismatch"
    if generated["produced_by_helper_revision"] != helper["revision"]:
        return "hold_output_binding_mismatch"
    if generated["produced_on_arch"] != case["build_host_arch"]:
        return "hold_output_binding_mismatch"

    # Target binary must independently match the target architecture and pin.
    if target["os"] != case["target_os"] or target["arch"] != case["target_arch"]:
        return "hold_target_arch_mismatch"
    if _sha256_text(target["bytes_text"]) != target["sha256"]:
        return "hold_target_pin_mismatch"
    if target["sha256"] != intended["target_sha256"]:
        return "hold_target_pin_mismatch"

    # Helper must match the build host OS and architecture.
    if helper["os"] != case["build_host_os"] or helper["arch"] != case["build_host_arch"]:
        return "hold_foreign_helper"

    if _sha256_text(helper["bytes_text"]) != helper["sha256"]:
        return "hold_helper_pin_mismatch"

    if case.get("regenerated_from_pinned_inputs") is True:
        if helper["sha256"] != intended["regenerated_helper_sha256"]:
            return "hold_helper_pin_mismatch"
        return "regenerated_binding_consistent"

    if helper["sha256"] != intended["native_helper_sha256"]:
        return "hold_helper_pin_mismatch"
    return "proceed_to_offline_review"


class TestStrataBuildHelpers(unittest.TestCase):
    def setUp(self):
        self.assertTrue(WORKSHEET_PATH.is_file(), f"missing worksheet: {WORKSHEET_PATH}")
        self.markdown = WORKSHEET_PATH.read_text(encoding="utf-8")

    def _check_example(self, heading, expected_direction, expected_from, expected_to):
        example = _extract_example(self.markdown, heading)
        self.assertEqual(example["direction"], expected_direction)
        self.assertEqual(example["from_arch"], expected_from)
        self.assertEqual(example["to_arch"], expected_to)
        self.assertEqual(example["upstream_support"], "unknown")
        self.assertEqual(set(example["cases"]), EXPECTED_CASES)

        intended = example["intended_pins"]
        for key in (
            "input_sha256",
            "native_helper_sha256",
            "regenerated_helper_sha256",
            "generated_sha256",
            "target_sha256",
        ):
            self.assertRegex(intended[key], r"^[0-9a-f]{64}$")

        # Each role must be distinct and clearly separated.
        self.assertEqual(set(example["roles"]), EXPECTED_ROLES)

        for name, case in example["cases"].items():
            with self.subTest(direction=expected_direction, case=name):
                self.assertEqual(case["upstream_support"], "unknown")
                self.assertIs(case["execute_bundled_helper"], False)
                self.assertEqual(case["build_host_os"], "linux")
                self.assertEqual(case["build_host_arch"], expected_to)
                self.assertEqual(case["target_os"], "linux")
                self.assertEqual(case["target_arch"], expected_to)
                self.assertEqual(
                    _evaluate_case(intended, case),
                    case["decision"],
                )

        # Foreign helper case still has a valid target binary and matching target pin.
        foreign = example["cases"]["foreign_helper_correct_target"]
        self.assertEqual(foreign["decision"], "hold_foreign_helper")
        self.assertEqual(foreign["helper"]["arch"], expected_from)
        self.assertEqual(foreign["target_binary"]["arch"], expected_to)
        self.assertEqual(
            _sha256_text(foreign["target_binary"]["bytes_text"]),
            intended["target_sha256"],
        )

        # Negative mutation checks against the matching native helper case.
        matching = example["cases"]["matching_native_helper"]

        mutated_foreign = copy.deepcopy(matching)
        mutated_foreign["helper"]["arch"] = expected_from
        self.assertEqual(_evaluate_case(intended, mutated_foreign), "hold_foreign_helper")

        mutated_missing_meta = copy.deepcopy(matching)
        mutated_missing_meta["helper"]["execution_requirements"] = None
        self.assertEqual(
            _evaluate_case(intended, mutated_missing_meta),
            "hold_missing_execution_metadata",
        )

        mutated_helper_rev = copy.deepcopy(matching)
        mutated_helper_rev["generated_output"]["produced_by_helper_revision"] = "<other-helper-rev>"
        self.assertEqual(
            _evaluate_case(intended, mutated_helper_rev),
            "hold_output_binding_mismatch",
        )

        mutated_generated = copy.deepcopy(matching)
        mutated_generated["generated_output"]["bytes_text"] += "tampered\n"
        self.assertEqual(
            _evaluate_case(intended, mutated_generated),
            "hold_generated_pin_mismatch",
        )

        mutated_input = copy.deepcopy(matching)
        mutated_input["generated_output"]["input_bytes_text"] += "tampered\n"
        self.assertEqual(
            _evaluate_case(intended, mutated_input),
            "hold_input_pin_mismatch",
        )

        mutated_target = copy.deepcopy(matching)
        mutated_target["target_binary"]["bytes_text"] += "tampered\n"
        self.assertEqual(
            _evaluate_case(intended, mutated_target),
            "hold_target_pin_mismatch",
        )

        mutated_support = copy.deepcopy(matching)
        mutated_support["upstream_support"] = "supported"
        self.assertEqual(
            _evaluate_case(intended, mutated_support),
            "hold_unsupported_claim",
        )

        mutated_role = copy.deepcopy(matching)
        mutated_role["generated_output"]["role"] = "build_time_helper"
        self.assertEqual(
            _evaluate_case(intended, mutated_role),
            "hold_role_confusion",
        )

    def test_placeholders_present(self):
        for placeholder in EXPECTED_PLACEHOLDERS:
            self.assertIn(placeholder, self.markdown)

    def test_x86_to_aarch64_worked_example(self):
        self._check_example(
            "### Worked example 1: x86_64 to aarch64 bundle move",
            "x86_64-to-aarch64",
            "x86_64",
            "aarch64",
        )

    def test_aarch64_to_x86_worked_example(self):
        self._check_example(
            "### Worked example 2: aarch64 to x86_64 bundle move",
            "aarch64-to-x86_64",
            "aarch64",
            "x86_64",
        )

    def test_new_paths_are_in_archive_allowlists(self):
        if not (REPO_ROOT / ".git").exists():
            self.skipTest("not a git checkout")

        for rel_path in (WORKSHEET_REL_PATH, TEST_REL_PATH):
            with self.subTest(path=rel_path):
                ignored = subprocess.run(
                    ["git", "check-ignore", "--no-index", rel_path],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(ignored.returncode, 1, ignored.stdout + ignored.stderr)

                exported = subprocess.run(
                    ["git", "check-attr", "export-ignore", "--", rel_path],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(exported.stdout.strip(), f"{rel_path}: export-ignore: unset")


if __name__ == "__main__":
    unittest.main()
