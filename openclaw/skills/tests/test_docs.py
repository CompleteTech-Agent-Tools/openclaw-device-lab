import json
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


class DocumentationLinkTests(unittest.TestCase):
    def test_worked_offline_service_comparison_is_self_consistent(self):
        models = (SKILL_DIR / "MODELS.md").read_text()
        heading = "### Worked offline service comparison"
        self.assertIn(heading, models)
        section = models.split(heading, 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(blocks), 1)
        example = json.loads(blocks[0])

        intended = example["intended"]
        self.assertTrue(intended["offline"])
        self.assertTrue(intended["strict_model"])
        self.assertTrue(intended["reject_overlong_input"])
        self.assertEqual(intended["bind_scope"], "loopback")
        self.assertEqual(intended["text_slots"], 1)
        self.assertFalse(intended["drafting"])
        self.assertGreaterEqual(intended["context_tokens"], 8192)
        self.assertIn("6.0 GiB available", section)

        observations = example["observations"]
        expected_cases = {"matching", "restarted", "unknown_capability", "busy"}
        self.assertEqual(set(observations), expected_cases)
        matching = observations["matching"]
        restarted = observations["restarted"]
        identity_fields = ("version", "model", "identity", "context_tokens", "started_at")
        for field, value in intended.items():
            self.assertEqual(matching[field], value, field)
            if field != "started_at":
                self.assertEqual(restarted[field], value, field)
        for field in identity_fields:
            self.assertIn(field, matching)
            self.assertIn(field, restarted)
        for field in identity_fields[:-1]:
            self.assertEqual(matching[field], restarted[field], field)
        self.assertNotEqual(matching["started_at"], restarted["started_at"])
        self.assertEqual(matching["context_tokens"], intended["context_tokens"])
        for field in ("offline", "strict_model", "reject_overlong_input"):
            self.assertTrue(matching[field])
        self.assertEqual(matching["bind_scope"], intended["bind_scope"])
        self.assertEqual(matching["text_slots"], intended["text_slots"])
        self.assertFalse(matching["drafting"])
        self.assertEqual(matching["available_service_memory_gib"], 6.0)
        self.assertFalse(matching["busy"])
        self.assertFalse(restarted["busy"])
        self.assertEqual(observations["unknown_capability"]["reject_overlong_input"], "unknown")
        self.assertTrue(observations["busy"]["busy"])

        outcomes = example["outcomes"]
        self.assertEqual(set(outcomes), expected_cases)
        self.assertIn("allow", outcomes["matching"].lower())
        self.assertIn("available_service_memory_gib", outcomes["matching"])
        self.assertIn("at least 6.0", outcomes["matching"])
        self.assertIn("lower the context", outcomes["matching"])
        self.assertIn("stop", outcomes["restarted"].lower())
        self.assertIn("start", outcomes["restarted"].lower())
        self.assertIn("stop", outcomes["unknown_capability"].lower())
        self.assertIn("unknown", outcomes["unknown_capability"].lower())
        self.assertIn("stop", outcomes["busy"].lower())
        self.assertIn("busy", outcomes["busy"].lower())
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
        published = [json.loads(block) for block in blocks]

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

        def published_fields_match(expected, actual):
            if isinstance(expected, dict):
                return (isinstance(actual, dict) and
                        all(key in actual and published_fields_match(value, actual[key])
                            for key, value in expected.items()))
            return expected == actual

        for index, (documented, inventory) in enumerate(zip(published, observed), 1):
            with self.subTest(example=index):
                self.assertTrue(published_fields_match(documented, inventory))
                self.assertIsNone(inventory["memory"]["effective_available_bytes"])
                self.assertEqual(inventory["gpu"]["backend_status"], "not_checked")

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
