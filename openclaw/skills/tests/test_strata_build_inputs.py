import copy
import json
import pathlib
import re
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
DOC_PATH = SKILL_DIR / "STRATA_BUILD_INPUTS.md"
MODELS_PATH = SKILL_DIR / "MODELS.md"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _load_example():
    text = DOC_PATH.read_text(encoding="utf-8")
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", text)
    if len(blocks) != 1:
        raise AssertionError(f"expected exactly 1 JSON block, found {len(blocks)}")
    return text, json.loads(blocks[0], object_pairs_hook=_unique_object)


def _apply_overrides(nodes, overrides):
    graph = copy.deepcopy(nodes)
    for node_id, patch in overrides.items():
        if node_id not in graph:
            raise KeyError(f"override references unknown node: {node_id}")
        graph[node_id].update(patch)
    return graph


def _walk_target(nodes, target_id):
    """Independently walk dependencies from target_id with cycle detection.

    Returns (outcome, verified_inputs, local_outputs, edge_counts).
    """
    visiting = set()
    visited = set()
    verified_inputs = set()
    local_outputs = set()
    edge_counts = {}

    def visit(node_id):
        if node_id not in nodes:
            return "stop-unknown-node"
        if node_id in visiting:
            return "stop-dependency-cycle"
        if node_id in visited:
            return None

        visiting.add(node_id)
        node = nodes[node_id]
        origin = node["origin"]

        for dep in node["depends_on"]:
            edge_counts[dep] = edge_counts.get(dep, 0) + 1
            err = visit(dep)
            if err is not None:
                return err

        visiting.remove(node_id)
        visited.add(node_id)

        if origin == "produced_locally":
            local_outputs.add(node_id)
            return None
        if origin == "verified_input":
            verified_inputs.add(node_id)
            if not node["available"]:
                return "stop-offline-input-missing"
            if node["observed_revision"] != node["pinned_revision"]:
                return "stop-revision-mismatch"
            if node["digest_status"] != "match":
                return "stop-digest-mismatch"
            return None
        return "stop-unknown-origin"

    err = visit(target_id)
    outcome = err if err is not None else "paper-check-pass"
    return outcome, sorted(verified_inputs), sorted(local_outputs), edge_counts


class StrataBuildInputsTests(unittest.TestCase):
    def test_graph_maps_to_models_md_synthetic_inventories(self):
        text, data = _load_example()
        self.assertEqual(data["schema"], "synthetic-build-input-check/1")
        self.assertIn("MODELS.md#strata-preparation-worksheet", text)
        self.assertIn("MODELS.md#offline-synthetic-hardware-dry-run", text)

        models_text = MODELS_PATH.read_text(encoding="utf-8")
        dry_run = models_text.split("### Offline synthetic hardware dry run", 1)[1]
        dry_run = dry_run.split("\n### ", 1)[0]
        inv_blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", dry_run)
        self.assertEqual(len(inv_blocks), 2)
        inventories = [json.loads(block, object_pairs_hook=_unique_object) for block in inv_blocks]
        model_archs = {inv["platform"]["architecture"] for inv in inventories}
        self.assertEqual(model_archs, {"x86_64", "aarch64"})

        targets = data["targets"]
        self.assertEqual(set(targets), {"target-x86_64", "target-aarch64"})
        target_archs = {info["architecture"] for info in targets.values()}
        self.assertEqual(target_archs, model_archs)
        self.assertEqual(targets["target-x86_64"]["provisional_status"], "investigate")
        self.assertEqual(targets["target-aarch64"]["provisional_status"], "research")
        for target_id, info in targets.items():
            self.assertRegex(info["inventory_ref"], r"^<synthetic-[^>]+>$")
            self.assertEqual(info["context_8k_status"], "hold")
            self.assertIn(target_id, data["nodes"])
            self.assertEqual(data["nodes"][target_id]["origin"], "produced_locally")

    def test_closures_separate_verified_inputs_from_local_outputs_and_shared_nodes(self):
        _, data = _load_example()
        nodes = data["nodes"]
        expected_closures = data["expected_closures"]

        results = {}
        for target_id in data["targets"]:
            outcome, verified, local_out, edge_counts = _walk_target(nodes, target_id)
            self.assertEqual(outcome, "paper-check-pass", target_id)
            self.assertEqual(verified, expected_closures[target_id]["verified_inputs"], target_id)
            self.assertEqual(local_out, expected_closures[target_id]["local_outputs"], target_id)
            self.assertTrue(set(verified).isdisjoint(local_out), target_id)
            # shared-lib is reached both directly from the target and via generator-tool
            self.assertGreaterEqual(edge_counts.get("shared-lib", 0), 2, target_id)
            # Unrelated nodes must never enter either target closure
            self.assertNotIn("unrelated-target", local_out)
            self.assertNotIn("unrelated-missing-input", verified)
            results[target_id] = (verified, local_out)

        x86_verified, x86_local = results["target-x86_64"]
        arm_verified, arm_local = results["target-aarch64"]
        self.assertNotEqual(x86_local, arm_local)
        self.assertNotEqual(x86_verified, arm_verified)
        shared = sorted(set(x86_verified) & set(arm_verified))
        self.assertEqual(shared, sorted(data["shared_inputs"]))
        self.assertIn("shared-lib", shared)
        self.assertIn("source-main", shared)
        self.assertIn("generator-spec", shared)
        self.assertIn("x86_64-profile", set(x86_verified) - set(arm_verified))
        self.assertIn("aarch64-profile", set(arm_verified) - set(x86_verified))

        # Local outputs do not need to pre-exist when rebuilding from an empty output location.
        for output_id in ("generator-tool", "target-x86_64", "target-aarch64"):
            self.assertEqual(nodes[output_id]["origin"], "produced_locally")
            self.assertIs(nodes[output_id]["available"], False)
            self.assertEqual(nodes[output_id]["digest_status"], "not_built")

    def test_documented_cases_match_independent_walker(self):
        _, data = _load_example()
        cases = data["cases"]
        self.assertEqual(set(cases), {
            "empty_output_rebuild_ready",
            "missing_build_only_leaf",
            "wrong_revision",
            "cycle_in_generator",
            "unrelated_target_unavailable",
        })
        for case_name, case in cases.items():
            with self.subTest(case=case_name):
                graph = _apply_overrides(data["nodes"], case["overrides"])
                for target_id, expected_outcome in case["expected"].items():
                    outcome, _, _, _ = _walk_target(graph, target_id)
                    self.assertEqual(outcome, expected_outcome, f"{case_name}:{target_id}")

        self.assertIs(cases["missing_build_only_leaf"]["prior_executable_present"], True)
        self.assertIs(cases["wrong_revision"]["prior_executable_present"], True)
        self.assertIs(cases["cycle_in_generator"]["prior_executable_present"], True)
        self.assertIs(cases["unrelated_target_unavailable"]["prior_executable_present"], False)

    def test_negative_mutations_fail_closed(self):
        _, data = _load_example()
        base = data["nodes"]

        # Missing build-only leaf even if every other input is verified.
        missing_leaf = _apply_overrides(base, {
            "generator-spec": {"available": False, "observed_revision": None, "digest_status": "missing"}
        })
        for target_id in data["targets"]:
            self.assertEqual(_walk_target(missing_leaf, target_id)[0], "stop-offline-input-missing")

        # Wrong revision on a pinned source or shared dependency.
        wrong_source = _apply_overrides(base, {
            "source-main": {"observed_revision": "<synthetic-source-r999>", "digest_status": "mismatch"}
        })
        for target_id in data["targets"]:
            self.assertEqual(_walk_target(wrong_source, target_id)[0], "stop-revision-mismatch")

        # Target-specific wrong revision blocks only that target.
        wrong_x86 = _apply_overrides(base, {
            "x86_64-profile": {"observed_revision": "<synthetic-x86-profile-r2>", "digest_status": "mismatch"}
        })
        self.assertEqual(_walk_target(wrong_x86, "target-x86_64")[0], "stop-revision-mismatch")
        self.assertEqual(_walk_target(wrong_x86, "target-aarch64")[0], "paper-check-pass")

        # Direct self-cycle on generator-tool.
        self_cycle = _apply_overrides(base, {
            "generator-tool": {"depends_on": ["generator-tool"]}
        })
        for target_id in data["targets"]:
            self.assertEqual(_walk_target(self_cycle, target_id)[0], "stop-dependency-cycle")

        # Indirect cycle back to target root.
        root_cycle = _apply_overrides(base, {
            "source-main": {"depends_on": ["target-x86_64"]}
        })
        self.assertEqual(_walk_target(root_cycle, "target-x86_64")[0], "stop-dependency-cycle")
        self.assertEqual(_walk_target(root_cycle, "target-aarch64")[0], "stop-dependency-cycle")

        # Unavailable unrelated target still passes for both selected targets.
        unrelated = _apply_overrides(base, {
            "unrelated-target": {"available": False, "digest_status": "missing"},
            "unrelated-missing-input": {"available": False, "observed_revision": None, "digest_status": "missing"},
        })
        for target_id in data["targets"]:
            self.assertEqual(_walk_target(unrelated, target_id)[0], "paper-check-pass")
        self.assertEqual(_walk_target(unrelated, "unrelated-target")[0], "stop-offline-input-missing")

    def test_labels_remain_synthetic_and_avoid_live_commands(self):
        text, data = _load_example()
        for node_id, node in data["nodes"].items():
            self.assertRegex(node["pinned_revision"], r"^<synthetic-[^>]+>$", node_id)
            if node["observed_revision"] is not None:
                self.assertRegex(node["observed_revision"], r"^<synthetic-[^>]+>$", node_id)

        lowered = text.lower()
        for forbidden in ("nix build", "nix develop", "nix flake", "http://", "https://"):
            self.assertNotIn(forbidden, lowered)


if __name__ == "__main__":
    unittest.main()
