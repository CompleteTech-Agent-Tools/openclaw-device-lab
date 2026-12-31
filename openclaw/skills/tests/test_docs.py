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
    def test_sanitized_preparation_summary_preserves_only_safe_decisions(self):
        models = (SKILL_DIR / "MODELS.md").read_text()
        heading = "### Sanitized preparation summary"
        self.assertIn(heading, models)
        section = models.split(heading, 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(blocks), 1)
        example = json.loads(blocks[0], object_pairs_hook=_unique_object)
        self.assertEqual(set(example), {"safe_fields", "private_record", "summary"})

        safe_fields = example["safe_fields"]
        self.assertEqual(type(safe_fields), list)
        expected_safe_fields = {
            "summary.capability_categories.inventory_cases[].name",
            "summary.capability_categories.inventory_cases[].provisional_target",
            "summary.capability_categories.inventory_cases[].provisional_status",
            "summary.capability_categories.inventory_cases[].capabilities[]",
            "summary.pin_comparisons[].item", "summary.pin_comparisons[].outcome",
            "summary.unresolved_prerequisites[].case",
            "summary.unresolved_prerequisites[].category",
            "summary.unresolved_prerequisites[].status", "summary.decision[]",
        }
        self.assertEqual(set(safe_fields), expected_safe_fields)

        private_record = example["private_record"]
        summary = example["summary"]
        self.assertEqual(set(summary), {
            "capability_categories", "pin_comparisons", "unresolved_prerequisites", "decision",
        })
        self.assertEqual(set(summary["capability_categories"]), {"inventory_cases"})
        cases = summary["capability_categories"]["inventory_cases"]
        self.assertEqual({case["name"] for case in cases}, {"x86_64", "aarch64"})
        for case in cases:
            self.assertEqual(set(case), {
                "name", "provisional_target", "provisional_status", "capabilities",
            })
            self.assertTrue(case["capabilities"])

        inventories = models.split("### Offline synthetic hardware dry run", 1)[1]
        inventories = inventories.split("\n### ", 1)[0]
        inventory_blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", inventories)
        self.assertEqual(len(inventory_blocks), 2)
        published = [json.loads(block, object_pairs_hook=_unique_object)
                     for block in inventory_blocks]
        by_architecture = {item["platform"]["architecture"]: item for item in published}
        self.assertEqual(set(by_architecture), {"x86_64", "aarch64"})
        for case in cases:
            inventory = by_architecture[case["name"]]
            self.assertEqual(case["provisional_target"], case["name"])
            self.assertTrue(inventory["platform"]["supported"])
            self.assertTrue(case["capabilities"])
        self.assertEqual({c["name"]: c["provisional_status"] for c in cases}, {
            "x86_64": "investigate", "aarch64": "research",
        })
        x86, arm = (next(c for c in cases if c["name"] == name)
                    for name in ("x86_64", "aarch64"))
        self.assertIn("avx2", " ".join(x86["capabilities"]))
        self.assertIn("unknown", " ".join(x86["capabilities"]))
        self.assertIn("asimd", " ".join(arm["capabilities"]))
        self.assertIn("overlapping", " ".join(arm["capabilities"]))

        pins = summary["pin_comparisons"]
        self.assertEqual({pin["outcome"] for pin in pins}, {"match", "mismatch", "unknown"})
        self.assertTrue(all(set(pin) == {"item", "outcome"} for pin in pins))
        self.assertEqual({pin["item"]: pin["outcome"] for pin in pins}, {
            "source": "match", "tokenizer": "mismatch", "model": "unknown",
        })
        prerequisites = summary["unresolved_prerequisites"]
        self.assertTrue(prerequisites)
        self.assertTrue(all(set(item) == {"case", "category", "status"}
                            for item in prerequisites))
        self.assertTrue(all(item["status"] in {"missing", "mismatch", "unknown", "hold"}
                            for item in prerequisites))
        decisions = summary["decision"]
        self.assertEqual(len(decisions), 3)
        self.assertTrue(all("hold" in decision.lower() for decision in decisions[:2]))
        self.assertTrue(any("x86_64" in decision and "effective" in decision.lower()
                            for decision in decisions))
        self.assertTrue(any("aarch64" in decision and "memory" in decision.lower()
                            and "accelerator" in decision.lower() for decision in decisions))
        self.assertTrue(any("mismatch" in decision.lower() and "missing" in decision.lower()
                            for decision in decisions))
        prereq_pairs = {(item["case"], item["category"], item["status"])
                        for item in prerequisites}
        for required in (
            ("x86_64", "memory budget", "unknown"),
            ("aarch64", "memory budget", "unknown"),
            ("aarch64", "accelerator placement", "unknown"),
            ("both", "tokenizer pin discrepancy", "mismatch"),
            ("both", "model pin evidence", "unknown"),
        ):
            self.assertIn(required, prereq_pairs)

        private_text = json.dumps(private_record, sort_keys=True)
        self.assertIn("<synthetic-", private_text)
        service_heading = "### Worked offline service comparison"
        service_section = models.split(service_heading, 1)[1].split("\n### ", 1)[0]
        service_blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", service_section)
        self.assertEqual(len(service_blocks), 1)
        service_record = json.loads(service_blocks[0], object_pairs_hook=_unique_object)
        self.assertEqual(private_record["service_identity"],
                         service_record["intended"]["identity"])
        self.assertEqual(private_record["service_started_at"],
                         service_record["intended"]["started_at"])

        # Interpret the documented allowlist as a projection over the summary.
        # Wildcard paths select all records at that array level; no private path
        # or instance marker can enter this projected output.
        def allowed_projection(document):
            output = {}
            for path in safe_fields:
                parts = path.split(".")[1:]
                values = [document["summary"]]
                for part in parts:
                    if part.endswith("[]"):
                        key = part[:-2]
                        values = [entry for value in values for entry in value[key]]
                    else:
                        values = [value[part] for value in values]
                output[path] = values
            return output

        allowed = allowed_projection(example)
        summary_text = json.dumps(allowed, sort_keys=True)
        self.assertNotIn("<synthetic-", summary_text)
        for private_location in private_record["local_artifact_locations"]:
            self.assertNotIn(private_location, summary_text)
        # Private locations and service-instance markers must not affect shared output.
        changed_private = copy.deepcopy(private_record)

        def replace_private(value):
            if isinstance(value, dict):
                return {key: replace_private(item) for key, item in value.items()}
            if isinstance(value, list):
                return [replace_private(item) for item in value]
            if isinstance(value, str):
                return "<synthetic-changed>"
            return value

        changed_private = replace_private(changed_private)
        self.assertNotEqual(changed_private, private_record)
        changed_example = {"private_record": changed_private, "summary": copy.deepcopy(summary)}
        self.assertEqual(allowed_projection(changed_example), allowed)
        self.assertIn("local_artifact_locations", private_record)
        self.assertIn("service_identity", private_record)
        self.assertIn("service_started_at", private_record)

    def test_worked_service_closeout_documents_safe_decisions(self):
        models = (SKILL_DIR / "MODELS.md").read_text()
        heading = "### Worked service closeout"
        self.assertIn(heading, models)
        section = models.split(heading, 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(blocks), 1)
        example = json.loads(blocks[0])
        intended = example["intended"]
        self.assertEqual(set(intended), {"identity", "started_at"})
        self.assertTrue(intended["identity"].startswith("<synthetic-"))
        self.assertTrue(intended["started_at"].startswith("<synthetic-"))

        cases = example["cases"]
        expected_cases = {
            "normal_completion", "busy_interruption", "apparent_replacement"
        }
        self.assertEqual(set(cases), expected_cases)
        for field in ("identity", "started_at"):
            self.assertEqual(cases["normal_completion"]["idle_evidence"][field], intended[field])
            self.assertEqual(cases["normal_completion"]["stopped_evidence"][field], intended[field])
            self.assertEqual(cases["busy_interruption"]["idle_evidence"][field], intended[field])

        replacement = cases["apparent_replacement"]
        self.assertEqual(replacement["idle_evidence"]["identity"], intended["identity"])
        self.assertEqual(replacement["idle_evidence"]["started_at"], intended["started_at"])
        observed_instance = replacement["observed_instance"]
        self.assertEqual(observed_instance["identity"], intended["identity"])
        self.assertNotEqual(observed_instance["started_at"], intended["started_at"])
        self.assertTrue(observed_instance["started_at"].startswith("<synthetic-"))

        outcomes = example["outcomes"]
        self.assertEqual(set(outcomes), expected_cases)
        self.assertIn("idle", outcomes["normal_completion"])
        self.assertIn("stopped", outcomes["normal_completion"])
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

    def test_worked_offline_service_comparison_is_self_consistent(self):
        models = (SKILL_DIR / "MODELS.md").read_text()
        heading = "### Worked offline service comparison"
        self.assertIn(heading, models)
        section = models.split(heading, 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(blocks), 1)
        example = json.loads(blocks[0])

        intended = example["intended"]
        self.assertEqual(set(example), {"intended", "observations", "outcomes"})
        self.assertEqual(set(intended), {
            "offline", "strict_model", "reject_overlong_input", "bind_scope",
            "text_slots", "drafting", "context_tokens", "version", "model",
            "identity", "started_at",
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
        observation_fields = set(intended) | {"available_service_memory_gib", "busy"}
        matching_expected = dict(intended)
        matching_expected.update(available_service_memory_gib=6.0, busy=False)
        self.assertEqual(set(matching), observation_fields)
        self.assertEqual(matching, matching_expected)
        self.assertEqual({key: type(value) for key, value in matching.items()}, {
            **expected_types, "available_service_memory_gib": float, "busy": bool,
        })

        def assert_only_changes(case_name, changed_fields, replacements):
            observation = observations[case_name]
            self.assertEqual(set(observation), observation_fields, case_name)
            expected_case_types = {
                **expected_types, "available_service_memory_gib": float, "busy": bool,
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

        assert_only_changes("restarted", {"started_at"}, {
            "started_at": "<synthetic-time-b>",
        })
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
        self.assertNotEqual(matching["started_at"], restarted["started_at"])
        self.assertEqual(matching["context_tokens"], intended["context_tokens"])
        for field in ("offline", "strict_model", "reject_overlong_input"):
            self.assertTrue(matching[field])
        self.assertEqual(matching["bind_scope"], intended["bind_scope"])
        self.assertEqual(matching["text_slots"], intended["text_slots"])
        self.assertFalse(matching["drafting"])
        self.assertFalse(matching["busy"])
        self.assertFalse(restarted["busy"])

        outcomes = example["outcomes"]
        self.assertEqual(set(outcomes), expected_cases)
        self.assertTrue(all(type(outcome) is str for outcome in outcomes.values()))
        self.assertIn("allow", outcomes["matching"].lower())
        self.assertIn("available_service_memory_gib", outcomes["matching"])
        self.assertIn("at least 6.0", outcomes["matching"])
        self.assertIn("lower the context", outcomes["matching"])
        self.assertIn("new fit check", section.lower())
        self.assertIn("matching observation", section.lower())
        self.assertIn("stop", outcomes["restarted"].lower())
        self.assertIn("start", outcomes["restarted"].lower())
        self.assertIn("stop", outcomes["unknown_capability"].lower())
        self.assertIn("unknown", outcomes["unknown_capability"].lower())
        self.assertIn("stop", outcomes["busy"].lower())
        self.assertIn("busy", outcomes["busy"].lower())
        self.assertIn("stop", outcomes["below_budget"].lower())
        self.assertIn("stop", outcomes["unknown_memory"].lower())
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
