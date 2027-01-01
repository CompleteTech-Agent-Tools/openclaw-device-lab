import copy
import hashlib
import json
import pathlib
import re
import subprocess
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
GUIDE_PATH = SKILL_DIR / "STRATA_DEPENDENCIES.md"
MODELS_PATH = SKILL_DIR / "MODELS.md"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _load_section_json(markdown, heading):
    assert heading in markdown, f"missing heading: {heading}"
    section = markdown.split(heading, 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    assert len(blocks) == 1, f"expected 1 JSON block under {heading}, got {len(blocks)}"
    return json.loads(blocks[0], object_pairs_hook=_unique_object)


def _derive_closure(graph, selected_target, local_store):
    """Independently walk from the selected target root and check exact variants."""
    nodes = graph["nodes"]
    targets = graph["targets"]
    all_nodes = sorted(nodes)

    if selected_target is None or selected_target not in targets:
        return {
            "required_artifacts": [],
            "unused_artifacts": all_nodes,
            "blocking_reasons": [{"artifact": None, "status": "unknown_target"}],
            "decision": "hold",
        }

    required = set()
    stack = [targets[selected_target]]
    while stack:
        node_id = stack.pop()
        if node_id in required:
            continue
        required.add(node_id)
        for dep in nodes[node_id]["depends_on"]:
            stack.append(dep)

    required_sorted = sorted(required)
    unused_sorted = sorted(set(all_nodes) - required)
    blocking = []

    for node_id in required_sorted:
        node = nodes[node_id]
        exact_matches = [
            entry for entry in local_store.values()
            if (
                entry["name"] == node["name"]
                and entry["version"] == node["version"]
                and entry["target"] == node["target"]
            )
        ]
        if exact_matches:
            entry = exact_matches[0]
            computed_sha = hashlib.sha256(entry["bytes"].encode("utf-8")).hexdigest()
            if computed_sha != entry["record_sha256"]:
                blocking.append({"artifact": node_id, "status": "record_corrupt"})
            elif computed_sha != node["independent_pin"]:
                blocking.append({"artifact": node_id, "status": "digest_mismatch"})
            continue

        same_name_version_wrong_target = [
            entry for entry in local_store.values()
            if (
                entry["name"] == node["name"]
                and entry["version"] == node["version"]
                and entry["target"] != node["target"]
            )
        ]
        if same_name_version_wrong_target:
            blocking.append({"artifact": node_id, "status": "wrong_target"})
        else:
            blocking.append({"artifact": node_id, "status": "missing"})

    return {
        "required_artifacts": required_sorted,
        "unused_artifacts": unused_sorted,
        "blocking_reasons": blocking,
        "decision": "allow" if not blocking else "hold",
    }


class StrataDependenciesGuideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = GUIDE_PATH.read_text(encoding="utf-8")
        cls.models = MODELS_PATH.read_text(encoding="utf-8")
        cls.inventories_doc = _load_section_json(
            cls.guide, "## Two synthetic hardware inventories"
        )
        cls.graph = _load_section_json(
            cls.guide, "## Placeholder dependency graph and independent pins"
        )
        cls.worked = _load_section_json(
            cls.guide, "## Worked offline dependency cases"
        )

    def test_synthetic_inventories_match_models_worksheet(self):
        dry_run = self.models.split("### Offline synthetic hardware dry run", 1)[1]
        dry_run = dry_run.split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", dry_run)
        self.assertEqual(len(blocks), 2)
        models_inventories = {
            item["platform"]["architecture"]: item
            for item in (json.loads(b, object_pairs_hook=_unique_object) for b in blocks)
        }

        doc_inventories = self.inventories_doc["inventories"]
        self.assertEqual(set(doc_inventories), {"x86_64", "aarch64"})
        for arch in ("x86_64", "aarch64"):
            with self.subTest(arch=arch):
                published = dict(doc_inventories[arch])
                holds = published.pop("separate_holds")
                self.assertTrue(holds)
                self.assertEqual(published, models_inventories[arch])
                self.assertIsNone(published["memory"]["effective_available_bytes"])
                self.assertEqual(published["gpu"]["backend_status"], "not_checked")

    def test_placeholder_graph_structure_and_lockfile_pin(self):
        lockfile = self.graph["lockfile"]
        computed_lock = hashlib.sha256(lockfile["bytes"].encode("utf-8")).hexdigest()
        self.assertEqual(lockfile["sha256"], computed_lock)
        self.assertEqual(self.worked["lockfile_id"], lockfile["id"])
        self.assertEqual(self.worked["lockfile_sha256"], lockfile["sha256"])

        nodes = self.graph["nodes"]
        roles = {node["role"] for node in nodes.values()}
        self.assertEqual(roles, {"root", "build_tool", "target_library", "shared_indirect"})
        self.assertEqual(set(self.graph["targets"]), {"x86_64", "aarch64"})

        # Alternative target libraries share name and version but differ in target.
        lib_x86 = nodes["lib-x86_64"]
        lib_arm = nodes["lib-aarch64"]
        self.assertEqual(lib_x86["name"], lib_arm["name"])
        self.assertEqual(lib_x86["version"], lib_arm["version"])
        self.assertNotEqual(lib_x86["target"], lib_arm["target"])
        self.assertIn("shared-indirect", nodes["build-tool"]["depends_on"])
        self.assertIn("shared-indirect", lib_x86["depends_on"])
        self.assertIn("shared-indirect", lib_arm["depends_on"])

        for node_id, node in nodes.items():
            with self.subTest(node=node_id):
                self.assertRegex(node["independent_pin"], r"^[0-9a-f]{64}$")
                for dep in node["depends_on"]:
                    self.assertIn(dep, nodes)

    def test_worked_cases_match_independently_derived_closures_and_decisions(self):
        cases = self.worked["cases"]
        expected_cases = {
            "complete_x86_64",
            "complete_aarch64",
            "unused_variant_does_not_block",
            "missing_indirect_input",
            "wrong_target_variant",
            "changed_digest",
            "unknown_target_info",
        }
        self.assertEqual(set(cases), expected_cases)

        for name, case in cases.items():
            with self.subTest(case=name):
                for entry_id, entry in case["local_store"].items():
                    computed = hashlib.sha256(entry["bytes"].encode("utf-8")).hexdigest()
                    self.assertEqual(
                        entry["record_sha256"], computed,
                        f"{name}/{entry_id}: record_sha256 does not match bytes",
                    )

                derived = _derive_closure(
                    self.graph, case["selected_target"], case["local_store"]
                )
                self.assertEqual(case["required_artifacts"], derived["required_artifacts"])
                self.assertEqual(case["unused_artifacts"], derived["unused_artifacts"])
                self.assertEqual(case["blocking_reasons"], derived["blocking_reasons"])
                self.assertEqual(case["decision"], derived["decision"])

        self.assertEqual(cases["complete_x86_64"]["decision"], "allow")
        self.assertEqual(cases["complete_aarch64"]["decision"], "allow")
        self.assertEqual(cases["unused_variant_does_not_block"]["decision"], "allow")
        self.assertEqual(cases["missing_indirect_input"]["decision"], "hold")
        self.assertEqual(cases["wrong_target_variant"]["decision"], "hold")
        self.assertEqual(cases["changed_digest"]["decision"], "hold")
        self.assertEqual(cases["unknown_target_info"]["decision"], "hold")

    def test_unused_variant_corruption_does_not_block_other_target(self):
        case = self.worked["cases"]["unused_variant_does_not_block"]
        self.assertIn("lib-aarch64", case["local_store"])
        self.assertIn("lib-aarch64", case["unused_artifacts"])
        self.assertNotEqual(
            case["local_store"]["lib-aarch64"]["record_sha256"],
            self.graph["nodes"]["lib-aarch64"]["independent_pin"],
        )
        derived = _derive_closure(self.graph, "x86_64", case["local_store"])
        self.assertEqual(derived["decision"], "allow")

        # Switching to aarch64 with the exact same local store must hold.
        switched = copy.deepcopy(case["local_store"])
        switched["root-aarch64"] = self.worked["cases"]["complete_aarch64"]["local_store"]["root-aarch64"]
        derived_arm = _derive_closure(self.graph, "aarch64", switched)
        self.assertEqual(derived_arm["decision"], "hold")
        self.assertEqual(
            derived_arm["blocking_reasons"],
            [{"artifact": "lib-aarch64", "status": "digest_mismatch"}],
        )

    def test_guide_avoids_prohibited_commands_and_claims(self):
        lower = self.guide.lower()
        for forbidden in (
            "nix build",
            "nix-build",
            "cargo build",
            "pip install",
            "apt install",
            "apt-get",
            "npm install",
            "brew install",
            "git clone",
            "curl ",
            "wget ",
            "systemctl ",
            "docker ",
            "cmake ",
        ):
            self.assertNotIn(forbidden, lower, f"unexpected command fragment: {forbidden!r}")

    def test_companion_files_are_included_in_source_archives(self):
        repo = SKILL_DIR.parents[2]
        if not (repo / ".git").exists():
            self.skipTest("not a git checkout")

        for rel_path in (
            "openclaw/skills/device-lab/STRATA_DEPENDENCIES.md",
            "openclaw/skills/tests/test_strata_dependencies.py",
        ):
            with self.subTest(path=rel_path):
                ignored = subprocess.run(
                    ["git", "check-ignore", "--no-index", rel_path],
                    cwd=repo,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(ignored.returncode, 1, ignored.stdout + ignored.stderr)

                exported = subprocess.run(
                    ["git", "check-attr", "export-ignore", "--", rel_path],
                    cwd=repo,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(
                    exported.stdout.strip(), f"{rel_path}: export-ignore: unset"
                )
