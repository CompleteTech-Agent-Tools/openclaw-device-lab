import json
import copy
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(SKILL_DIR / "scripts"))
from test_hardware import Fake
import hardware


REQUIRED_X86_STRATA_PATHS = (
        ("platform", "os"), ("platform", "architecture"), ("platform", "supported"),
        ("cpu", "logical_count"), ("cpu", "affinity_count"), ("cpu", "features"),
        ("cpu", "visible_quota_cores"), ("cpu", "quota_cores"), ("cpu", "cgroup_status"),
        ("memory", "total_bytes"), ("memory", "available_bytes"),
        ("memory", "visible_cgroup_limit_bytes"), ("memory", "visible_cgroup_headroom_bytes"),
        ("memory", "effective_available_bytes"), ("memory", "address_limit_bytes"),
        ("memory", "cgroup_status"), ("gpu", "pci", "status"), ("gpu", "pci", "counts"),
        ("gpu", "drm", "status"), ("gpu", "drm", "counts"), ("gpu", "backend_status"),
)
REQUIRED_ARM_STRATA_PATHS = (
        ("platform", "os"), ("platform", "architecture"), ("platform", "supported"),
        ("cpu", "affinity_count"), ("cpu", "features"),
        ("memory", "total_bytes"), ("memory", "available_bytes"),
        ("memory", "visible_cgroup_limit_bytes"), ("memory", "visible_cgroup_headroom_bytes"),
        ("memory", "effective_available_bytes"), ("memory", "cgroup_status"),
        ("gpu", "pci", "status"), ("gpu", "pci", "counts", "nvidia"),
        ("gpu", "pci", "counts", "amd"), ("gpu", "pci", "counts", "intel"),
        ("gpu", "pci", "counts", "other"), ("gpu", "drm", "status"),
        ("gpu", "drm", "counts", "nvidia"), ("gpu", "drm", "counts", "amd"),
        ("gpu", "drm", "counts", "intel"), ("gpu", "drm", "counts", "other"),
        ("gpu", "backend_status"),
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _path_value(document, path):
    value = document
    for part in path:
        if not isinstance(value, dict) or part not in value:
            raise AssertionError(f"missing published field path: {'.'.join(path)}")
        value = value[part]
    return value


def _assert_exact_json(expected, actual, path="inventory"):
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise AssertionError(f"{path}: expected object")
        for key, value in expected.items():
            if key not in actual:
                raise AssertionError(f"{path}.{key}: missing")
            _assert_exact_json(value, actual[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if type(actual) is not list:
            raise AssertionError(f"{path}: expected array")
        if len(expected) != len(actual):
            raise AssertionError(f"{path}: array length differs")
        for index, (left, right) in enumerate(zip(expected, actual)):
            _assert_exact_json(left, right, f"{path}[{index}]")
    elif type(expected) is not type(actual) or expected != actual:
        raise AssertionError(f"{path}: expected {expected!r}, got {actual!r}")


def _assert_published_inventory(expected, actual, required_paths):
    for path in required_paths:
        _path_value(expected, path)
    _assert_exact_json(expected, actual)


class DocumentationLinkTests(unittest.TestCase):
    def test_worked_service_closeout_documents_safe_decisions(self):
        models = (SKILL_DIR / "MODELS.md").read_text()
        heading = "### Worked service closeout"
        self.assertIn(heading, models)
        section = models.split(heading, 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(blocks), 1)
        example = json.loads(blocks[0])
        intended = example["intended"]
        evidence_fields = {
            "identity", "started_at", "start_precision", "time_basis",
            "instance_evidence", "start_evidence",
        }
        self.assertEqual(set(intended), evidence_fields)
        self.assertTrue(intended["identity"].startswith("<synthetic-"))
        self.assertTrue(intended["started_at"].startswith("<synthetic-"))
        self.assertEqual(intended["start_precision"], "<synthetic-minute-only>")
        self.assertTrue(intended["time_basis"].startswith("<synthetic-verified"))
        self.assertTrue(intended["instance_evidence"].startswith("<synthetic-"))
        self.assertTrue(intended["start_evidence"].startswith("<synthetic-"))

        cases = example["cases"]
        expected_cases = {
            "normal_completion", "busy_interruption", "apparent_replacement"
        }
        self.assertEqual(set(cases), expected_cases)
        evidence_matches = (
            "identity", "instance_evidence", "start_evidence", "time_basis"
        )
        for field in evidence_matches:
            self.assertEqual(cases["normal_completion"]["idle_evidence"][field], intended[field])
            self.assertEqual(cases["normal_completion"]["stopped_evidence"][field], intended[field])
            self.assertEqual(cases["busy_interruption"]["idle_evidence"][field], intended[field])
        for observation in (
            cases["normal_completion"]["idle_evidence"],
            cases["normal_completion"]["stopped_evidence"],
        ):
            self.assertTrue(observation["start_precision"].startswith("<synthetic-sufficient"))
            self.assertEqual(observation["started_at"], intended["started_at"])

        replacement = cases["apparent_replacement"]
        self.assertEqual(replacement["idle_evidence"]["identity"], intended["identity"])
        self.assertEqual(replacement["idle_evidence"]["started_at"], intended["started_at"])
        observed_instance = replacement["observed_instance"]
        self.assertEqual(observed_instance["identity"], intended["identity"])
        self.assertEqual(observed_instance["started_at"], intended["started_at"])
        self.assertNotEqual(observed_instance["instance_evidence"], intended["instance_evidence"])
        self.assertNotEqual(observed_instance["start_evidence"], intended["start_evidence"])
        self.assertEqual(observed_instance["time_basis"], intended["time_basis"])
        self.assertTrue(observed_instance["start_precision"].startswith("<synthetic-sufficient"))

        outcomes = example["outcomes"]
        self.assertEqual(set(outcomes), expected_cases)
        self.assertIn("idle", outcomes["normal_completion"])
        self.assertIn("stopped", outcomes["normal_completion"])
        self.assertIn("instance evidence", outcomes["normal_completion"])
        self.assertIn("start evidence", outcomes["normal_completion"])
        self.assertIn("known time basis", outcomes["normal_completion"])
        self.assertIn("sufficient precision", outcomes["normal_completion"])
        self.assertIn("label and minute alone are insufficient", outcomes["normal_completion"])
        self.assertIn("hold", outcomes["busy_interruption"])
        self.assertIn("reconciles", outcomes["busy_interruption"])
        self.assertIn("do not act", outcomes["apparent_replacement"])

        categories = example["cleanup_categories"]
        self.assertEqual(set(categories), {
            "disposable_run_files", "pinned_artifacts", "pre_existing_operator_data"
        })
        self.assertTrue(categories["disposable_run_files"])
        self.assertTrue(categories["pinned_artifacts"])
        self.assertTrue(categories["pre_existing_operator_data"])
        normalized_section = " ".join(section.split())
        self.assertIn("remove only disposable run files", normalized_section)
        self.assertIn("Keep pinned", normalized_section)
        self.assertIn("Preserve pre-existing operator data", normalized_section)
        self.assertIn("preserve the unresolved evidence privately", normalized_section)
        self.assertIn("label and minute alone are insufficient", normalized_section)
        self.assertIn("do not claim verified shutdown", normalized_section)
        procedure = models.split("### Review local operation before any prompt", 1)[1].split("\n### ", 1)[0]
        self.assertIn("independent instance evidence", procedure)
        self.assertIn("independent start evidence", procedure)
        self.assertIn("known time basis", procedure)
        self.assertIn("enough precision", procedure)

    def test_worked_offline_service_comparison_is_self_consistent(self):
        models = (SKILL_DIR / "MODELS.md").read_text()
        heading = "### Worked offline service comparison"
        self.assertIn(heading, models)
        section = models.split(heading, 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(blocks), 1)
        example = json.loads(blocks[0])

        intended = example["intended"]
        self.assertEqual(set(example), {"intended", "observations", "outcomes", "restart_ambiguity", "restart_outcomes"})
        self.assertEqual(set(intended), {
            "offline", "strict_model", "reject_overlong_input", "bind_scope",
            "text_slots", "drafting", "context_tokens", "version", "model",
            "identity", "started_at", "instance_evidence", "start_evidence",
        })
        expected_types = {
            "offline": bool,
            "strict_model": bool,
            "reject_overlong_input": bool,
            "bind_scope": str,
            "text_slots": int,
            "drafting": bool,
            "context_tokens": int,
            "version": str,
            "model": str,
            "identity": str,
            "started_at": str,
            "instance_evidence": str,
            "start_evidence": str,
        }
        self.assertEqual({key: type(value) for key, value in intended.items()}, expected_types)
        self.assertTrue(intended["offline"])
        self.assertTrue(intended["strict_model"])
        self.assertTrue(intended["reject_overlong_input"])
        self.assertEqual(intended["bind_scope"], "loopback")
        self.assertEqual(intended["text_slots"], 1)
        self.assertFalse(intended["drafting"])
        self.assertGreaterEqual(intended["context_tokens"], 8192)
        self.assertIn("6.0 GiB available", section)

        observations = example["observations"]
        expected_cases = {
            "matching", "restarted", "unknown_capability", "busy",
            "below_budget", "unknown_memory",
        }
        self.assertEqual(set(observations), expected_cases)
        matching = observations["matching"]
        restarted = observations["restarted"]
        observation_fields = set(intended) | {"instance_evidence", "start_evidence", "available_service_memory_gib", "busy"}
        matching_expected = dict(intended)
        matching_expected.update(instance_evidence="<synthetic-instance-record-a>",
                                 start_evidence="<synthetic-start-record-a>",
                                 available_service_memory_gib=6.0, busy=False)
        self.assertEqual(set(matching), observation_fields)
        self.assertEqual(matching, matching_expected)
        self.assertEqual({key: type(value) for key, value in matching.items()}, {
            **expected_types, "instance_evidence": str, "start_evidence": str,
            "available_service_memory_gib": float, "busy": bool,
        })

        def assert_only_changes(case_name, changed_fields, replacements):
            observation = observations[case_name]
            self.assertEqual(set(observation), observation_fields, case_name)
            expected_case_types = {
                **expected_types, "instance_evidence": str, "start_evidence": str,
                "available_service_memory_gib": float, "busy": bool,
            }
            expected_case_types.update({key: type(value) for key, value in replacements.items()})
            self.assertEqual({key: type(value) for key, value in observation.items()},
                             expected_case_types, case_name)
            expected = dict(matching_expected)
            expected.update(replacements)
            self.assertEqual(observation, expected, case_name)
            self.assertEqual(
                {key for key in observation_fields if observation[key] != matching[key]},
                set(changed_fields),
                case_name,
            )

        self.assertEqual(restarted["started_at"], matching["started_at"])
        self.assertEqual(restarted["start_precision"], "<synthetic-minute-only>")
        self.assertEqual(restarted["time_basis"], "<synthetic-unknown-time-basis>")
        self.assertIsNone(restarted["instance_evidence"])
        self.assertIsNone(restarted["start_evidence"])
        assert_only_changes("unknown_capability", {"reject_overlong_input"}, {
            "reject_overlong_input": "unknown",
        })
        assert_only_changes("busy", {"busy"}, {"busy": True})
        assert_only_changes("below_budget", {"available_service_memory_gib"}, {
            "available_service_memory_gib": 5.9,
        })
        assert_only_changes("unknown_memory", {"available_service_memory_gib"}, {
            "available_service_memory_gib": None,
        })

        self.assertEqual(intended["context_tokens"], 8192)
        self.assertEqual(matching["context_tokens"], intended["context_tokens"])
        for field in ("offline", "strict_model", "reject_overlong_input"):
            self.assertTrue(matching[field])
        self.assertEqual(matching["bind_scope"], intended["bind_scope"])
        self.assertEqual(matching["text_slots"], intended["text_slots"])
        self.assertFalse(matching["drafting"])
        self.assertFalse(matching["busy"])
        self.assertFalse(restarted["busy"])

        ambiguity = example["restart_ambiguity"]
        original = ambiguity["original_observation"]
        second = ambiguity["second_observation"]
        for field in ("version", "model", "identity_label", "displayed_start", "available_precision", "time_basis"):
            self.assertEqual(original[field], second[field], field)
        self.assertEqual(original["displayed_start"], "<synthetic-minute-a>")
        self.assertEqual(original["available_precision"], "<synthetic-minute-only>")
        self.assertEqual(original["time_basis"], "<synthetic-unknown-time-basis>")
        self.assertIsNone(ambiguity["independent_instance_evidence"])
        self.assertIsNone(ambiguity["independent_start_evidence"])

        replacement = ambiguity["confirmed_replacement"]
        self.assertTrue(replacement["identity_evidence"].startswith("<synthetic-"))
        self.assertTrue(replacement["start_evidence"].startswith("<synthetic-"))
        self.assertNotEqual(replacement["identity_evidence"], matching["instance_evidence"])
        self.assertNotEqual(replacement["start_evidence"], matching["start_evidence"])
        self.assertTrue(replacement["time_basis"].startswith("<synthetic-verified"))

        interruption = ambiguity["interruption"]
        closeout = ambiguity["closeout"]
        self.assertEqual(interruption["pinned_observation"], "original_observation")
        self.assertEqual(closeout["pinned_observation"], "original_observation")
        self.assertTrue(interruption["service_busy"])
        self.assertFalse(closeout["identity_resolved"])
        self.assertIsNone(closeout["idle_evidence"])
        self.assertIsNone(closeout["stopped_evidence"])
        self.assertIn("do not send prompts", interruption["decision"])
        self.assertIn("infer shutdown", interruption["decision"])
        self.assertIn("do not claim verified shutdown", closeout["decision"])

        restart_outcomes = example["restart_outcomes"]
        self.assertIn("independent instance and start evidence", restart_outcomes["fully_matched_control"])
        self.assertIn("hold", restart_outcomes["unresolved_same_minute"])
        self.assertIn("unknown", restart_outcomes["unresolved_same_minute"])
        self.assertIn("do not send prompts", restart_outcomes["confirmed_replacement"])
        self.assertIn("pinned instance", restart_outcomes["confirmed_replacement"])

        outcomes = example["outcomes"]
        self.assertEqual(set(outcomes), expected_cases)
        self.assertTrue(all(type(outcome) is str for outcome in outcomes.values()))
        self.assertIn("allow", outcomes["matching"].lower())
        self.assertIn("available_service_memory_gib", outcomes["matching"])
        self.assertIn("at least 6.0", outcomes["matching"])
        self.assertIn("lower the context", outcomes["matching"])
        self.assertIn("hold", outcomes["restarted"].lower())
        self.assertIn("matching displayed minute", outcomes["restarted"].lower())
        self.assertIn("new fit check", section.lower())
        self.assertIn("matching observation", section.lower())
        self.assertIn("stop", outcomes["unknown_capability"].lower())
        self.assertIn("unknown", outcomes["unknown_capability"].lower())
        self.assertIn("stop", outcomes["busy"].lower())
        self.assertIn("busy", outcomes["busy"].lower())
        self.assertIn("stop", outcomes["below_budget"].lower())
        self.assertIn("stop", outcomes["unknown_memory"].lower())
        normalized_section = " ".join(section.split())
        self.assertIn("instance-scoped evidence", normalized_section)
        self.assertIn("independent start evidence", normalized_section)
        self.assertIn("known basis", normalized_section)
        self.assertIn("provenance", normalized_section)
        self.assertIn("withhold prompts", normalized_section)
        self.assertIn("make no claim that shutdown was verified", normalized_section)
        self.assertIn("shutdown", section.lower())
        self.assertIn("cleanup", section.lower())

    def test_strata_pointer_targets_worksheet_heading(self):
        skill = (SKILL_DIR / "SKILL.md").read_text()
        models = (SKILL_DIR / "MODELS.md").read_text()

        match = re.search(r"\]\(MODELS\.md#([^)]*)\)", skill)
        self.assertIsNotNone(match)
        heading_anchor = "strata-preparation-worksheet"
        self.assertEqual(match.group(1), heading_anchor)
        self.assertRegex(models, r"(?m)^## Strata preparation worksheet$")

    def test_published_strata_inventories_match_synthetic_probe(self):
        models = (SKILL_DIR / "MODELS.md").read_text()
        dry_run = models.split("### Offline synthetic hardware dry run", 1)[1]
        dry_run = dry_run.split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", dry_run)
        self.assertEqual(len(blocks), 2)
        published = [json.loads(block, object_pairs_hook=_unique_object) for block in blocks]

        intel = Fake()
        intel.files["/proc/cpuinfo"] = "\n\n".join(
            f"processor: {number}\nflags: sse4_2 avx2"
            for number in range(4)
        )
        arm = Fake()
        arm.architecture = lambda: "aarch64"
        arm.files["/proc/cpuinfo"] = "\n\n".join(
            f"processor: {number}\nFeatures: neon asimd"
            for number in range(4)
        )
        arm.files["/proc/meminfo"] = PermissionError()
        arm.files["/cg/tenant/job/memory.max"] = PermissionError()
        arm.files["/cg/tenant/memory.max"] = PermissionError()
        arm.files["/cg/memory.max"] = PermissionError()
        arm.dirs["/sys/bus/pci/devices"] = ["0000:00:02.0"]
        arm.files["/sys/bus/pci/devices/0000:00:02.0/vendor"] = "0x8086"
        arm.files["/sys/bus/pci/devices/0000:00:02.0/class"] = "0x030000"
        arm.dirs["/sys/class/drm"] = ["card0"]
        arm.files["/sys/class/drm/card0/device/vendor"] = "0x8086"

        observed = [hardware.probe(intel), hardware.probe(arm)]

        required_paths = (REQUIRED_X86_STRATA_PATHS, REQUIRED_ARM_STRATA_PATHS)
        for index, (documented, inventory) in enumerate(zip(published, observed)):
            with self.subTest(example=index):
                _assert_published_inventory(documented, inventory, required_paths[index])
                self.assertIsNone(inventory["memory"]["effective_available_bytes"])
                self.assertEqual(inventory["gpu"]["backend_status"], "not_checked")

        arm_documented = published[1]
        arm_inventory = observed[1]
        negative = copy.deepcopy(arm_inventory)
        del negative["memory"]["effective_available_bytes"]
        with self.assertRaises(AssertionError):
            _assert_published_inventory(arm_documented, negative, REQUIRED_ARM_STRATA_PATHS)

        negative = copy.deepcopy(arm_inventory)
        negative["gpu"] = {}
        with self.assertRaises(AssertionError):
            _assert_published_inventory(arm_documented, negative, REQUIRED_ARM_STRATA_PATHS)

        negative = copy.deepcopy(arm_inventory)
        negative["gpu"]["pci"]["counts"]["intel"] = True
        with self.assertRaises(AssertionError):
            _assert_published_inventory(arm_documented, negative, REQUIRED_ARM_STRATA_PATHS)

        with self.assertRaises(ValueError):
            json.loads('{"gpu":{"pci":1,"pci":2}}', object_pairs_hook=_unique_object)

    def test_strata_synthetic_artifact_byte_comparison(self):
        models = (SKILL_DIR / "MODELS.md").read_text()
        heading = "### Synthetic artifact byte comparison"
        self.assertIn(heading, models)
        section = models.split(heading, 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(blocks), 1)
        example = json.loads(blocks[0])
        self.assertRegex(example["expected_sha256"], r"^[0-9a-f]{64}$")
        code_blocks = re.findall(r"```(?:python|sh)\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(code_blocks), 1)
        documented_code = code_blocks[0]
        heredoc = re.search(r"python3\s+-\s+<<'PY'\n([\s\S]*?)\nPY", documented_code)
        if heredoc:
            documented_code = heredoc.group(1)

        outcomes = example["outcomes"]
        self.assertEqual(set(outcomes), {"match", "changed_copy", "missing_input"})
        old_names = (
            "synthetic-artifact.bin",
            "synthetic-artifact-changed.bin",
            "synthetic-artifact-missing.bin",
        )
        sentinels = {name: f"sentinel:{name}".encode() for name in old_names}
        with tempfile.TemporaryDirectory() as scratch:
            work = pathlib.Path(scratch)
            for name, contents in sentinels.items():
                (work / name).write_bytes(contents)

            for run in range(2):
                result = subprocess.run(
                    [sys.executable, "-B", "-c", documented_code],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                observed = {}
                for line in result.stdout.splitlines():
                    label, value = line.split(maxsplit=1)
                    observed[label] = value
                self.assertEqual(observed, outcomes, f"run {run + 1}")
                self.assertEqual(
                    {path.name for path in work.iterdir()}, set(old_names),
                    f"run {run + 1} left artifacts in the working directory",
                )
                for name, contents in sentinels.items():
                    self.assertEqual((work / name).read_bytes(), contents)

    def test_this_test_is_included_in_source_archives(self):
        repo = SKILL_DIR.parents[2]
        if not (repo / ".git").exists():
            self.skipTest("not a git checkout")

        path = "openclaw/skills/tests/test_docs.py"

        ignored = subprocess.run(
            ["git", "check-ignore", "--no-index", path], cwd=repo,
            capture_output=True, text=True, check=False)
        self.assertEqual(ignored.returncode, 1, ignored.stdout + ignored.stderr)

        exported = subprocess.run(
            ["git", "check-attr", "export-ignore", "--", path], cwd=repo,
            capture_output=True, text=True, check=True)
        self.assertEqual(exported.stdout.strip(), f"{path}: export-ignore: unset")
