import copy
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(SKILL_DIR / "scripts"))
from test_hardware import Fake
import hardware


COMPANION_PATH = SKILL_DIR / "STRATA_BUILD_TIME.md"
NEW_ARCHIVE_PATHS = (
    "openclaw/skills/device-lab/STRATA_BUILD_TIME.md",
    "openclaw/skills/tests/test_strata_build_time.py",
)

REQUIRED_X86_PATHS = (
    ("platform", "os"), ("platform", "architecture"), ("platform", "supported"),
    ("cpu", "logical_count"), ("cpu", "affinity_count"), ("cpu", "features"),
    ("cpu", "visible_quota_cores"), ("cpu", "quota_cores"), ("cpu", "cgroup_status"),
    ("memory", "total_bytes"), ("memory", "available_bytes"),
    ("memory", "visible_cgroup_limit_bytes"), ("memory", "visible_cgroup_headroom_bytes"),
    ("memory", "effective_available_bytes"), ("memory", "address_limit_bytes"),
    ("memory", "cgroup_status"), ("gpu", "pci", "status"), ("gpu", "pci", "counts"),
    ("gpu", "drm", "status"), ("gpu", "drm", "counts"), ("gpu", "backend_status"),
)
REQUIRED_ARM_PATHS = (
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


def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _section(doc, heading):
    if heading not in doc:
        raise AssertionError(f"missing heading: {heading}")
    return doc.split(heading, 1)[1].split("\n## ", 1)[0].split("\n### ", 1)[0]


def _json_blocks(text):
    return [
        json.loads(block, object_pairs_hook=_unique_object)
        for block in re.findall(r"```json\s*([\s\S]*?)\s*```", text)
    ]


def _timestamp_freshness(source_mtime_ns, generated_mtime_ns, granularity_ns):
    source_bucket = source_mtime_ns // granularity_ns
    generated_bucket = generated_mtime_ns // granularity_ns
    return "current" if generated_bucket >= source_bucket else "stale"


def _content_freshness(source_sha256, derived_from_source_sha256):
    return "current" if source_sha256 == derived_from_source_sha256 else "stale"


class StrataBuildTimeTests(unittest.TestCase):
    def test_synthetic_inventories_match_hardware_probe(self):
        doc = COMPANION_PATH.read_text(encoding="utf-8")
        section = _section(doc, "## Scope and existing synthetic inventories")
        published = _json_blocks(section)
        self.assertEqual(len(published), 2)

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
        required_paths = (REQUIRED_X86_PATHS, REQUIRED_ARM_PATHS)
        for index, (expected, actual) in enumerate(zip(published, observed)):
            with self.subTest(inventory=index):
                for path in required_paths[index]:
                    _path_value(expected, path)
                _assert_exact_json(expected, actual)
                self.assertIsNone(actual["memory"]["effective_available_bytes"])
                self.assertEqual(actual["gpu"]["backend_status"], "not_checked")

        # Duplicate keys must be rejected by the JSON parser hook.
        with self.assertRaises(ValueError):
            json.loads('{"platform":{"os":"linux","os":"darwin"}}',
                       object_pairs_hook=_unique_object)

    def test_stale_generated_input_timestamps_and_content(self):
        doc = COMPANION_PATH.read_text(encoding="utf-8")
        section = _section(doc, "### Worked incremental stale generated input after copy")
        blocks = _json_blocks(section)
        self.assertEqual(len(blocks), 1)
        example = blocks[0]

        self.assertEqual(set(example), {"sources", "generated_artifacts", "cases"})
        sources = example["sources"]
        generated = example["generated_artifacts"]
        for name, item in sources.items():
            self.assertEqual(set(item), {"bytes", "sha256"}, name)
            self.assertEqual(_sha256_text(item["bytes"]), item["sha256"], name)
        for name, item in generated.items():
            self.assertEqual(
                set(item), {"bytes", "sha256", "derived_from_source_sha256"}, name
            )
            self.assertEqual(_sha256_text(item["bytes"]), item["sha256"], name)

        expected_cases = {
            "equal_timestamps_stale",
            "reversed_timestamps_stale",
            "rounded_timestamps_stale",
            "strictly_newer_source_stale",
            "current_matching_content",
        }
        cases = example["cases"]
        self.assertEqual(set(cases), expected_cases)

        for name, case in cases.items():
            with self.subTest(case=name):
                src = sources[case["source_version"]]
                gen = generated[case["generated_version"]]
                ts_decision = _timestamp_freshness(
                    case["source_mtime_ns"],
                    case["generated_mtime_ns"],
                    case["granularity_ns"],
                )
                content_decision = _content_freshness(
                    src["sha256"], gen["derived_from_source_sha256"]
                )
                self.assertEqual(ts_decision, case["timestamp_decision"])
                self.assertEqual(content_decision, case["content_decision"])

        equal_case = cases["equal_timestamps_stale"]
        self.assertEqual(equal_case["source_mtime_ns"], equal_case["generated_mtime_ns"])
        self.assertEqual(equal_case["timestamp_decision"], "current")
        self.assertEqual(equal_case["content_decision"], "stale")

        reversed_case = cases["reversed_timestamps_stale"]
        self.assertLess(reversed_case["source_mtime_ns"], reversed_case["generated_mtime_ns"])
        self.assertEqual(reversed_case["timestamp_decision"], "current")
        self.assertEqual(reversed_case["content_decision"], "stale")

        rounded_case = cases["rounded_timestamps_stale"]
        self.assertGreater(rounded_case["source_mtime_ns"], rounded_case["generated_mtime_ns"])
        self.assertGreater(rounded_case["granularity_ns"], 1)
        self.assertEqual(
            _timestamp_freshness(
                rounded_case["source_mtime_ns"],
                rounded_case["generated_mtime_ns"],
                1,
            ),
            "stale",
        )
        self.assertEqual(rounded_case["timestamp_decision"], "current")
        self.assertEqual(rounded_case["content_decision"], "stale")

        matching_case = cases["current_matching_content"]
        self.assertEqual(matching_case["timestamp_decision"], "current")
        self.assertEqual(matching_case["content_decision"], "current")

    def test_clean_rebuild_output_pins_within_each_target(self):
        doc = COMPANION_PATH.read_text(encoding="utf-8")
        section = _section(doc, "### Worked clean rebuild output comparison")
        blocks = _json_blocks(section)
        self.assertEqual(len(blocks), 1)
        example = blocks[0]

        self.assertEqual(set(example), {"comparisons"})
        comparisons = example["comparisons"]
        expected = {
            "x86_native_matching": ("x86_64", "native-a", "match", "reproducible-within-target"),
            "x86_native_embedded_date_divergent": ("x86_64", "native-a", "mismatch", "unresolved"),
            "arm_nix_matching": ("aarch64", "nix-a", "match", "reproducible-within-target"),
            "arm_nix_embedded_date_divergent": ("aarch64", "nix-a", "mismatch", "unresolved"),
        }
        self.assertEqual(set(comparisons), set(expected))

        for name, (target, build_id, outcome, explanation) in expected.items():
            with self.subTest(comparison=name):
                entry = comparisons[name]
                self.assertEqual(entry["target"], target)
                self.assertEqual(entry["build_id"], build_id)
                self.assertEqual(entry["source_revision"], "<synthetic-source-r1>")

                ts_input = entry["timestamp_input"]
                self.assertEqual(
                    set(ts_input), {"name", "units", "provenance", "tool_support"}
                )
                if outcome == "match":
                    self.assertEqual(ts_input["tool_support"], "documented")
                    self.assertTrue(ts_input["units"])
                    self.assertTrue(ts_input["provenance"])
                else:
                    self.assertEqual(ts_input["tool_support"], "unknown")
                    self.assertIsNone(ts_input["units"])
                    self.assertIsNone(ts_input["provenance"])

                digest_a = _sha256_text(entry["rebuild_a"]["bytes"])
                digest_b = _sha256_text(entry["rebuild_b"]["bytes"])
                self.assertEqual(digest_a, entry["rebuild_a"]["sha256"])
                self.assertEqual(digest_b, entry["rebuild_b"]["sha256"])
                derived_outcome = "match" if digest_a == digest_b else "mismatch"
                self.assertEqual(derived_outcome, outcome)
                self.assertEqual(entry["outcome"], outcome)
                self.assertEqual(entry["explanation_status"], explanation)

        # Cross-target outputs must never match as a single target's rebuild.
        x86_det = comparisons["x86_native_matching"]["rebuild_a"]["sha256"]
        arm_det = comparisons["arm_nix_matching"]["rebuild_a"]["sha256"]
        self.assertNotEqual(x86_det, arm_det)

        # Changing only one byte in a matching rebuild flips it to mismatch.
        mutated = copy.deepcopy(comparisons["x86_native_matching"])
        mutated["rebuild_b"]["bytes"] = mutated["rebuild_b"]["bytes"].replace("fixed", "later")
        self.assertNotEqual(
            _sha256_text(mutated["rebuild_a"]["bytes"]),
            _sha256_text(mutated["rebuild_b"]["bytes"]),
        )

    def test_walkthrough_does_not_claim_strata_honors_specific_variable(self):
        doc = COMPANION_PATH.read_text(encoding="utf-8")
        lowered = " ".join(doc.split()).lower()
        self.assertNotIn("source_date_epoch", lowered)
        self.assertIn("makes no claim that strata", lowered)
        self.assertIn("units", lowered)
        self.assertIn("provenance", lowered)
        self.assertIn("unresolved", lowered)
        self.assertIn("within the same target", lowered)
        self.assertIn("MODELS.md#strata-preparation-worksheet", doc)

    def test_both_new_paths_are_included_in_source_archives(self):
        repo = SKILL_DIR.parents[2]
        if not (repo / ".git").exists():
            self.skipTest("not a git checkout")

        for path in NEW_ARCHIVE_PATHS:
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
                self.assertEqual(
                    exported.stdout.strip(), f"{path}: export-ignore: unset"
                )
