import hashlib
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
        closeout = (
            "After verified closeout, remove only disposable run files confirmed as\n"
            "created for this run, under local handling rules. Until then, keep those\n"
            "files private and intact so unresolved closeout evidence remains available.\n"
            "Keep pinned source, model, tokenizer, and build artifacts intact; they are\n"
            "inputs or evidence, not run scratch. Preserve pre-existing operator data.\n"
            "When ownership or disposition is unclear, leave the item untouched and\n"
            "preserve the unresolved evidence privately for operator reconciliation."
        )
        self.assertEqual(models.count(closeout), 1)
        self.assertLess(models.index(closeout), models.index(heading))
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


    def test_worked_context_fit_decision_recomputes_byte_budgets(self):
        models = (SKILL_DIR / "MODELS.md").read_text()
        heading = "### Worked context fit decision"
        self.assertIn(heading, models)
        section = models.split(heading, 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(blocks), 1)
        example = json.loads(blocks[0])
        self.assertEqual(set(example), {"requirement_bytes", "cases", "lower_context"})
        requirement = example["requirement_bytes"]
        self.assertEqual(type(requirement), int)
        self.assertEqual(requirement, 6 * 1024 ** 3)

        component_names = {"weights", "runtime", "context", "other_allocations", "reserve"}
        cases = example["cases"]
        self.assertEqual(set(cases), {"exact_fit", "shortfall", "unknown_capacity"})
        for name, decision in (("exact_fit", "fit"), ("shortfall", "shortfall"),
                               ("unknown_capacity", "unknown")):
            case = cases[name]
            self.assertEqual(set(case), {"components_bytes", "available_bytes", "decision"})
            components = case["components_bytes"]
            self.assertEqual(set(components), component_names)
            self.assertTrue(all(type(value) is int and value >= 0 for value in components.values()))
            total = sum(components.values())
            self.assertEqual(total, requirement)
            available = case["available_bytes"]
            self.assertTrue(available is None or (type(available) is int and available >= 0))
            recomputed = "unknown" if available is None else "fit" if available >= total else "shortfall"
            self.assertEqual(case["decision"], recomputed, name)
            self.assertEqual(case["decision"], decision, name)
        self.assertEqual(cases["exact_fit"]["available_bytes"], requirement)
        self.assertEqual(cases["shortfall"]["available_bytes"], requirement - 1)
        self.assertIsNone(cases["unknown_capacity"]["available_bytes"])

        lower = example["lower_context"]
        self.assertEqual(set(lower), {"context_budget_bytes", "new_intended", "observations", "outcomes"})
        budget = lower["context_budget_bytes"]
        self.assertEqual(set(budget), {"context_tokens", "components_bytes", "total_bytes", "documented_support"})
        self.assertEqual(budget["context_tokens"], 4096)
        self.assertIs(type(budget["documented_support"]), bool)
        budget_components = budget["components_bytes"]
        self.assertEqual(set(budget_components), component_names)
        self.assertTrue(all(type(value) is int and value >= 0 for value in budget_components.values()))
        self.assertEqual(type(budget["total_bytes"]), int)
        self.assertEqual(sum(budget_components.values()), budget["total_bytes"])
        self.assertLess(budget["total_bytes"], requirement)

        intended = lower["new_intended"]
        intended_fields = {
            "offline", "strict_model", "reject_overlong_input", "bind_scope",
            "text_slots", "drafting", "context_tokens", "version", "model",
            "identity", "started_at",
        }
        self.assertEqual(set(intended), intended_fields)
        self.assertEqual(intended["context_tokens"], budget["context_tokens"])
        self.assertTrue(intended["offline"])
        self.assertTrue(intended["strict_model"])
        self.assertTrue(intended["reject_overlong_input"])
        self.assertEqual(intended["bind_scope"], "loopback")
        self.assertEqual(intended["text_slots"], 1)
        self.assertFalse(intended["drafting"])

        observations = lower["observations"]
        self.assertEqual(set(observations), {"matching", "stale_8192", "missing_support"})
        observation_fields = intended_fields | {
            "available_service_memory_bytes", "idle", "documented_support",
        }
        for name, observation in observations.items():
            self.assertEqual(set(observation), observation_fields, name)
            self.assertIs(type(observation["available_service_memory_bytes"]), int)
            self.assertIs(type(observation["idle"]), bool)
            self.assertTrue(observation["documented_support"] is None or
                            type(observation["documented_support"]) is bool)
        expected = dict(intended)
        expected.update(available_service_memory_bytes=budget["total_bytes"], idle=True,
                        documented_support=True)
        self.assertEqual(observations["matching"], expected)
        self.assertGreaterEqual(observations["matching"]["available_service_memory_bytes"],
                                budget["total_bytes"])
        self.assertTrue(budget["documented_support"])

        stale = observations["stale_8192"]
        self.assertEqual(stale["context_tokens"], 8192)
        self.assertNotEqual(stale["context_tokens"], intended["context_tokens"])
        for field in observation_fields - {"context_tokens"}:
            self.assertEqual(stale[field], expected[field], field)
        missing = observations["missing_support"]
        self.assertIsNone(missing["documented_support"])
        for field in observation_fields - {"documented_support"}:
            self.assertEqual(missing[field], expected[field], field)

        outcomes = lower["outcomes"]
        self.assertEqual(set(outcomes), set(observations))
        self.assertTrue(all(type(value) is str for value in outcomes.values()))
        self.assertIn("allow", outcomes["matching"].lower())
        self.assertIn("stop", outcomes["stale_8192"].lower())
        self.assertIn("8192", outcomes["stale_8192"])
        self.assertIn("stop", outcomes["missing_support"].lower())
        self.assertIn("support", outcomes["missing_support"].lower())
        normalized_section = " ".join(section.split()).lower()
        for phrase in ("new intended", "fresh observation", "repeat", "offline", "strict-model",
                       "overlong", "loopback", "idle"):
            self.assertIn(phrase, normalized_section)

    def test_worked_context_cache_block_reservation_recomputes_totals(self):
        import math

        models = (SKILL_DIR / "MODELS.md").read_text()
        heading = "### Worked context cache block reservation"
        self.assertIn(heading, models)
        section = models.split(heading, 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(blocks), 1)
        example = json.loads(blocks[0], object_pairs_hook=_unique_object)
        self.assertEqual(set(example), {"declaration", "cases", "inventory_holds"})

        declaration = example["declaration"]
        self.assertEqual(set(declaration), {
            "source", "text_slots", "drafting", "usable_tokens_per_block",
            "bytes_per_block", "fixed_overhead_bytes", "non_cache_bytes",
        })
        self.assertTrue(declaration["source"].startswith("<synthetic-"))
        self.assertEqual(declaration["text_slots"], 1)
        self.assertIs(declaration["drafting"], False)
        self.assertEqual(type(declaration["non_cache_bytes"]), int)
        self.assertEqual(declaration["non_cache_bytes"], 5 * 1024 ** 3)
        non_cache = declaration["non_cache_bytes"]

        def evaluate(case):
            usable = case["usable_tokens_per_block"]
            bpb = case["bytes_per_block"]
            overhead = case["fixed_overhead_bytes"]
            requested = case["requested_tokens"]
            budget = case["cache_budget_bytes"]
            if any(value is None for value in (usable, bpb, overhead, requested, budget)):
                return {
                    "blocks": None,
                    "reserved_tokens": None,
                    "nominal_cache_bytes": None,
                    "reserved_cache_bytes": None,
                    "total_service_bytes": None,
                    "nominal_fits": None,
                    "decision": "unknown",
                }
            for value in (usable, bpb, overhead, requested, budget):
                self.assertIs(type(value), int)
            self.assertGreater(usable, 0)
            self.assertGreater(bpb, 0)
            self.assertGreaterEqual(overhead, 0)
            self.assertGreater(requested, 0)
            block_count = math.ceil(requested / usable)
            reserved_tokens = block_count * usable
            nominal_bytes = (requested * bpb + usable - 1) // usable + overhead
            reserved_bytes = block_count * bpb + overhead
            return {
                "blocks": block_count,
                "reserved_tokens": reserved_tokens,
                "nominal_cache_bytes": nominal_bytes,
                "reserved_cache_bytes": reserved_bytes,
                "total_service_bytes": non_cache + reserved_bytes,
                "nominal_fits": nominal_bytes <= budget,
                "decision": "fit" if reserved_bytes <= budget else "exceeds_budget",
            }

        expected_cases = {
            "requested_8192", "requested_4096_rounding_exceeds",
            "boundary_3840", "boundary_plus_one_3841",
            "boundary_7680", "boundary_plus_one_7681",
            "missing_layout_evidence",
        }
        cases = example["cases"]
        self.assertEqual(set(cases), expected_cases)
        case_fields = {
            "label", "supported_by_build", "usable_tokens_per_block",
            "bytes_per_block", "fixed_overhead_bytes", "requested_tokens",
            "cache_budget_bytes", "blocks", "reserved_tokens",
            "nominal_cache_bytes", "reserved_cache_bytes",
            "total_service_bytes", "nominal_fits", "decision",
        }
        for name, case in cases.items():
            with self.subTest(case=name):
                self.assertEqual(set(case), case_fields)
                self.assertTrue(case["label"].startswith("<synthetic-"))
                self.assertIs(case["supported_by_build"], True)
                recomputed = evaluate(case)
                for field, value in recomputed.items():
                    self.assertEqual(case[field], value, f"{name}.{field}")

        # 8192 request distinguishes requested ceiling from reserved capacity.
        c8192 = cases["requested_8192"]
        self.assertEqual(c8192["requested_tokens"], 8192)
        self.assertGreater(c8192["reserved_tokens"], c8192["requested_tokens"])
        self.assertEqual(c8192["decision"], "exceeds_budget")

        # Smaller supported size: nominal bytes fit, rounding exceeds budget.
        c4096 = cases["requested_4096_rounding_exceeds"]
        self.assertLess(c4096["requested_tokens"], 8192)
        self.assertIs(c4096["nominal_fits"], True)
        self.assertEqual(c4096["decision"], "exceeds_budget")
        self.assertGreater(c4096["reserved_cache_bytes"], c4096["cache_budget_bytes"])
        self.assertLessEqual(c4096["nominal_cache_bytes"], c4096["cache_budget_bytes"])

        # Block boundary and one token beyond both budgets.
        for low_name, high_name in (
            ("boundary_3840", "boundary_plus_one_3841"),
            ("boundary_7680", "boundary_plus_one_7681"),
        ):
            low, high = cases[low_name], cases[high_name]
            self.assertEqual(low["requested_tokens"] % low["usable_tokens_per_block"], 0)
            self.assertEqual(high["requested_tokens"], low["requested_tokens"] + 1)
            self.assertEqual(high["blocks"], low["blocks"] + 1)
            self.assertEqual(low["cache_budget_bytes"], high["cache_budget_bytes"])
            self.assertEqual(low["decision"], "fit")
            self.assertEqual(high["decision"], "exceeds_budget")
            self.assertIs(high["nominal_fits"], True)

        # Missing layout evidence stays unknown for every derived field.
        missing = cases["missing_layout_evidence"]
        self.assertIsNone(missing["usable_tokens_per_block"])
        self.assertEqual(missing["decision"], "unknown")
        self.assertIsNone(missing["blocks"])
        self.assertIsNone(missing["reserved_tokens"])
        self.assertIsNone(missing["nominal_cache_bytes"])
        self.assertIsNone(missing["reserved_cache_bytes"])
        self.assertIsNone(missing["total_service_bytes"])

        # Existing inventory holds remain in place with resolving evidence.
        holds = example["inventory_holds"]
        self.assertEqual(set(holds), {"x86_64", "aarch64"})
        for arch in ("x86_64", "aarch64"):
            hold = holds[arch]
            self.assertEqual(set(hold), {"status", "existing_hold_reason", "resolving_evidence"})
            self.assertEqual(hold["status"], "hold")
            self.assertTrue(hold["existing_hold_reason"])
            self.assertTrue(hold["resolving_evidence"])
            self.assertTrue(all(item.startswith("<") and item.endswith(">")
                                for item in hold["resolving_evidence"]))

        normalized = " ".join(section.split()).lower()
        for phrase in ("weight quantization", "upstream allocation rule",
                       "one text slot", "drafting disabled", "unknown"):
            self.assertIn(phrase, normalized)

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
            "normal_completion", "busy_interruption", "apparent_replacement",
            "missing_stop_evidence", "still_running", "different_generation",
            "delayed_confirmation",
        }
        self.assertEqual(set(cases), expected_cases)
        match_fields = ("identity", "started_at", "instance_evidence", "start_evidence", "time_basis")

        def matches_intended(observation, state_field, state_value):
            if not isinstance(observation, dict):
                return False
            for field in match_fields:
                self.assertIs(type(observation[field]), str, field)
            precision = observation["start_precision"]
            self.assertIs(type(precision), str)
            self.assertIs(type(observation[state_field]), bool)
            return (
                all(observation[field] == intended[field] for field in match_fields)
                and observation["time_basis"].startswith("<synthetic-verified")
                and precision.startswith("<synthetic-sufficient")
                and observation[state_field] is state_value
            )

        expected_matches = {
            "normal_completion": (True, True),
            "busy_interruption": (False, False),
            "apparent_replacement": (True, False),
            "missing_stop_evidence": (True, False),
            "still_running": (True, False),
            "different_generation": (True, False),
            "delayed_confirmation": (True, True),
        }
        derived_matches = {}
        for case_name, case in cases.items():
            idle = case["idle_evidence"]
            idle_matches = matches_intended(idle, "busy", False)
            stopped = case["stopped_evidence"]
            stopped_matches = matches_intended(stopped, "stopped", True)
            derived_matches[case_name] = (idle_matches, stopped_matches)
            self.assertEqual(derived_matches[case_name], expected_matches[case_name], case_name)
            if "workload_complete" in case:
                self.assertIs(type(case["workload_complete"]), bool)

        self.assertIs(cases["normal_completion"]["workload_complete"], True)
        self.assertIs(cases["busy_interruption"]["workload_complete"], False)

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
        self.assertIsNone(cases["missing_stop_evidence"]["stopped_evidence"])
        running = cases["still_running"]["stopped_evidence"]
        self.assertEqual(running["identity"], intended["identity"])
        self.assertEqual(running["started_at"], intended["started_at"])
        self.assertIs(running["stopped"], False)
        replacement = cases["different_generation"]["stopped_evidence"]
        self.assertEqual(replacement["identity"], intended["identity"])
        self.assertEqual(replacement["started_at"], intended["started_at"])
        self.assertNotEqual(replacement["instance_evidence"], intended["instance_evidence"])
        self.assertNotEqual(replacement["start_evidence"], intended["start_evidence"])
        delayed = cases["delayed_confirmation"]["stopped_evidence"]
        self.assertEqual(delayed["identity"], intended["identity"])
        self.assertEqual(delayed["started_at"], intended["started_at"])
        self.assertIs(delayed["stopped"], True)
        self.assertIn("hold", outcomes["missing_stop_evidence"].lower())
        self.assertIn("hold", outcomes["still_running"].lower())
        self.assertIn("do not act", outcomes["different_generation"].lower())
        self.assertIn("close", outcomes["delayed_confirmation"].lower())

        categories = example["cleanup_categories"]
        self.assertEqual(set(categories), {
            "disposable_run_files", "pinned_artifacts", "pre_existing_operator_data"
        })
        self.assertTrue(categories["disposable_run_files"])
        self.assertTrue(categories["pinned_artifacts"])
        self.assertTrue(categories["pre_existing_operator_data"])
        normalized_section = " ".join(section.split())
        self.assertIn("remove only disposable run files", normalized_section)
        self.assertIn("wait", normalized_section.lower())
        self.assertIn("Keep pinned", normalized_section)
        self.assertIn("Preserve pre-existing operator data", normalized_section)
        self.assertIn("preserve the unresolved evidence privately", normalized_section)
        self.assertIn("label and minute alone are insufficient", normalized_section)
        self.assertIn("do not claim verified shutdown", normalized_section)
        self.assertNotIn("valid evidence for that intended instance", normalized_section)
        self.assertNotIn("the intended pair", normalized_section)
        for phrase in (
            "the idle and stopped observations must match",
            "instance evidence", "start evidence", "known time basis",
            "enough precision", "delayed confirmation resolves a delay",
        ):
            self.assertIn(phrase, normalized_section)
        self.assertNotIn("valid evidence for that intended instance", normalized_section)
        for phrase in (
            "counts only when it matches the original identity",
            "independent instance evidence", "independent start evidence",
            "known time basis", "enough precision to distinguish candidate starts",
        ):
            self.assertIn(phrase, normalized_section)
        procedure = models.split("### Review local operation before any prompt", 1)[1].split("\n### ", 1)[0]
        self.assertIn("independent instance evidence", procedure)
        self.assertIn("independent start evidence", procedure)
        self.assertIn("known time basis", procedure)
        self.assertIn("enough precision", procedure)

    def test_local_capability_evidence_matches_the_pinned_output(self):
        models = (SKILL_DIR / "MODELS.md").read_text()
        heading = "### Check local help against the output pin"
        self.assertEqual(models.count(heading), 1)
        section = models.split(heading, 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(blocks), 1)
        example = json.loads(blocks[0], object_pairs_hook=_unique_object)
        pin = example["output_pin"]
        captures = example["help_captures"]
        service = example["service_observation"]
        cases = example["cases"]
        requirements = ("offline", "strict_model", "reject_overlong_input")
        self.assertEqual(set(pin), {"output_ref", "source_revision", "version", "output_sha256"})
        for field in ("output_ref", "source_revision", "version"):
            self.assertRegex(pin[field], r"^<synthetic-[^>]+>$")
        self.assertEqual(set(service), set(requirements))
        self.assertEqual(set(cases), {"same_version_rebuild", "missing_reference", "matching"})
        self.assertEqual(set(example["outcomes"]), set(cases))

        matched = cases["matching"]
        stale = cases["same_version_rebuild"]
        missing = cases["missing_reference"]
        current = captures[matched["help_ref"]]
        previous = captures[stale["help_ref"]]
        self.assertEqual(set(captures), {matched["help_ref"], stale["help_ref"]})
        self.assertEqual(current["pin"], pin)
        self.assertEqual(
            {key for key in pin if previous["pin"][key] != pin[key]}, {"output_sha256"}
        )

        def output_digest(capture):
            return hashlib.sha256(bytes.fromhex(capture["output_bytes_hex"])).hexdigest()

        refs = set()
        for help_ref, capture in captures.items():
            self.assertRegex(help_ref, r"^<synthetic-[^>]+>$")
            self.assertEqual(set(capture["pin"]), set(pin))
            self.assertEqual(output_digest(capture), capture["pin"]["output_sha256"])
            self.assertEqual(set(capture["findings"]), set(requirements))
            for finding in capture["findings"].values():
                ref = finding["local_ref"]
                self.assertRegex(ref, r"^<synthetic-[^>]+>$")
                self.assertNotIn(ref, refs)
                refs.add(ref)
                self.assertIs(finding["verified"], True)

        def decision(case, observed=service, records=captures):
            capture = records.get(case.get("help_ref"))
            if not capture or capture["pin"] != pin or output_digest(capture) != pin["output_sha256"]:
                return "stop-stale-help"
            for key in requirements:
                finding = capture["findings"].get(key, {})
                ref = case["references"].get(key)
                if not ref or ref != finding.get("local_ref") or finding.get("verified") is not True:
                    return "stop-unverified-capability"
            if any(observed.get(key) is not True for key in requirements):
                return "stop-service"
            return "continue-service-review"

        self.assertEqual(missing["help_ref"], matched["help_ref"])
        self.assertEqual(missing["references"], {**matched["references"], "strict_model": None})
        for name, expected in (
            ("same_version_rebuild", "stop-stale-help"),
            ("missing_reference", "stop-unverified-capability"),
            ("matching", "continue-service-review"),
        ):
            case = cases[name]
            self.assertEqual(set(case["references"]), set(requirements))
            derived = decision(case)
            self.assertEqual(derived, expected, name)
            self.assertEqual(example["outcomes"][name], derived, name)

        # Isolate the output pin mismatch even when every old reference is valid.
        for key in requirements:
            self.assertEqual(stale["references"][key], previous["findings"][key]["local_ref"])
        changed = copy.deepcopy(captures)
        changed[matched["help_ref"]]["output_bytes_hex"] = previous["output_bytes_hex"]
        self.assertEqual(decision(matched, records=changed), "stop-stale-help")
        for field in pin:
            with self.subTest(pin=field):
                changed = copy.deepcopy(captures)
                other = previous["pin"][field] if field == "output_sha256" else "<synthetic-other>"
                changed[matched["help_ref"]]["pin"][field] = other
                self.assertEqual(decision(matched, records=changed), "stop-stale-help")
        for key in requirements:
            with self.subTest(requirement=key):
                for ref in (None, "", stale["references"][key]):
                    changed = copy.deepcopy(matched)
                    changed["references"][key] = ref
                    self.assertEqual(decision(changed), "stop-unverified-capability")
                for value in (False, None, "unknown", 1):
                    changed = copy.deepcopy(captures)
                    changed[matched["help_ref"]]["findings"][key]["verified"] = value
                    self.assertEqual(decision(matched, records=changed), "stop-unverified-capability")
                    self.assertEqual(decision(matched, {**service, key: value}), "stop-service")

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

    def test_operation_chooser_separates_strata_prep_from_profiles(self):
        skill = (SKILL_DIR / "SKILL.md").read_text()
        models = (SKILL_DIR / "MODELS.md").read_text()

        chooser = skill.split("## Choose the requested operation", 1)[1].split("\n## ", 1)[0]
        match = re.search(r"\]\((MODELS\.md)#([^)]*)\)", chooser)
        self.assertIsNotNone(match)
        target, heading_anchor = match.groups()
        self.assertEqual(heading_anchor, "strata-preparation-worksheet")
        self.assertRegex(models, r"(?m)^## Strata preparation worksheet$")

        normalized = " ".join(chooser.split()).lower()
        self.assertIn("offline strata preparation", normalized)
        self.assertIn("does not run strata", normalized)
        self.assertIn("stop before any strata run", normalized)
        self.assertIn("independent", normalized)
        self.assertIn("manifest", normalized)
        self.assertIn("pin", normalized)
        self.assertIn("generated classifier", normalized)
        self.assertIn("synthetic hardware dry run", models.lower())
        dry_run = models.split("### Offline synthetic hardware dry run", 1)[1].split("\n### ", 1)[0]
        self.assertEqual(len(re.findall(r"```json\s*([\s\S]*?)\s*```", dry_run)), 2)

        # Resolve the link as an operator would after copying the installed skill.
        with tempfile.TemporaryDirectory(prefix="copied skill ") as scratch:
            copied = pathlib.Path(scratch) / "device-lab"
            copied.mkdir()
            for name in ("SKILL.md", "MODELS.md"):
                (copied / name).write_text((SKILL_DIR / name).read_text())
            resolved = copied / target
            self.assertTrue(resolved.is_file())
            self.assertRegex(resolved.read_text(), rf"(?m)^## {re.escape('Strata preparation worksheet')}$")

    def test_worked_model_bundle_comparison_recomputes_pins_and_decisions(self):
        models = (SKILL_DIR / "MODELS.md").read_text()
        heading = "### Worked model bundle comparison"
        self.assertIn(heading, models)
        section = models.split(heading, 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(blocks), 1)
        example = json.loads(blocks[0], object_pairs_hook=_unique_object)
        self.assertEqual(set(example), {"intended", "cases"})

        intended = example["intended"]
        self.assertEqual(set(intended), {"model", "tokenizer", "quantization", "template"})
        for artifact in ("model", "tokenizer", "template"):
            self.assertEqual(set(intended[artifact]), {"revision", "sha256"})
            self.assertRegex(intended[artifact]["revision"], r"^<synthetic-[^>]+>$")
            self.assertRegex(intended[artifact]["sha256"], r"^[0-9a-f]{64}$")
        self.assertIs(type(intended["quantization"]), str)
        self.assertTrue(intended["quantization"])

        cases = example["cases"]
        expected_cases = {
            "matching", "different_tokenizer_revision", "quantization_disagreement",
            "missing_template_pin",
        }
        self.assertEqual(set(cases), expected_cases)
        artifact_names = ("model", "tokenizer", "template")
        derived = {}
        for name, case in cases.items():
            with self.subTest(case=name):
                self.assertEqual(set(case), {*artifact_names, "quantization", "decision"})
                checks = {}
                for artifact in artifact_names:
                    observed = case[artifact]
                    if observed is None:
                        checks[artifact] = False
                        continue
                    self.assertEqual(set(observed), {"revision", "bytes", "record_sha256"})
                    self.assertIs(type(observed["bytes"]), str)
                    calculated = hashlib.sha256(observed["bytes"].encode("utf-8")).hexdigest()
                    self.assertEqual(observed["record_sha256"], calculated, artifact)
                    pin = intended[artifact]
                    checks[artifact] = (
                        observed["revision"] == pin["revision"]
                        and observed["record_sha256"] == pin["sha256"]
                    )
                checks["quantization"] = case["quantization"] == intended["quantization"]
                failed = {artifact for artifact, matches in checks.items() if not matches}
                derived[name] = failed
                decision = case["decision"]
                self.assertIs(type(decision), str)
                if failed:
                    self.assertTrue(decision.lower().startswith("stop:"), name)
                    for artifact in failed:
                        self.assertIn(artifact, decision.lower(), name)
                else:
                    self.assertEqual(decision, "all four intended pins match; byte consistency only")

        self.assertEqual(derived["matching"], set())
        self.assertEqual(derived["different_tokenizer_revision"], {"tokenizer"})
        self.assertEqual(derived["quantization_disagreement"], {"quantization"})
        self.assertEqual(derived["missing_template_pin"], {"template"})

        tokenizer_case = cases["different_tokenizer_revision"]
        tokenizer_record = tokenizer_case["tokenizer"]
        self.assertNotEqual(tokenizer_record["revision"], intended["tokenizer"]["revision"])
        self.assertEqual(
            hashlib.sha256(tokenizer_record["bytes"].encode("utf-8")).hexdigest(),
            tokenizer_record["record_sha256"],
        )
        self.assertIn("revision", tokenizer_case["decision"].lower())
        self.assertNotEqual(cases["quantization_disagreement"]["quantization"],
                            intended["quantization"])
        self.assertIsNone(cases["missing_template_pin"]["template"])
        self.assertIn("pin", cases["missing_template_pin"]["decision"].lower())
        normalized = " ".join(section.split()).lower()
        for phrase in ("digest", "revision", "quantization", "template", "authorship"):
            self.assertIn(phrase, normalized)

    def test_strata_context_ceiling_reconciliation_is_self_consistent(self):
        models = (SKILL_DIR / "MODELS.md").read_text()
        heading = "### Worked context ceiling reconciliation"
        self.assertIn(heading, models)
        section = models.split(heading, 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(blocks), 1)
        example = json.loads(blocks[0], object_pairs_hook=_unique_object)
        self.assertEqual(set(example), {"cases"})
        cases = example["cases"]
        self.assertEqual(set(cases), {
            "exact_8192_fit", "model_ceiling_below_request",
            "missing_or_conflicting_ceiling",
        })

        expected_fields = {
            "inventory", "advertised_model_tokens", "advertised_build_tokens",
            "affordable_per_slot_tokens", "selected_context_tokens",
            "observed_context_tokens", "capacity_components_gib",
            "affordable_per_slot_gib", "service_accepts_selected",
            "ceiling_evidence_status", "expected_decision",
        }
        for name, case in cases.items():
            with self.subTest(case=name):
                self.assertEqual(set(case), expected_fields)
                self.assertRegex(case["inventory"], r"^<synthetic-(?:x86|arm|x86-or-arm)-inventory>$")
                components = case["capacity_components_gib"]
                self.assertEqual(set(components), {
                    "weights", "runtime", "context_cache", "other_allocations",
                    "safety_reserve",
                })
                self.assertTrue(all(type(value) in (int, float) and value >= 0
                                    for value in components.values()))
                self.assertAlmostEqual(sum(components.values()),
                                       case["affordable_per_slot_gib"])
                self.assertEqual(case["affordable_per_slot_gib"], 6.0)
                self.assertTrue(type(case["affordable_per_slot_tokens"]) is int)
                self.assertTrue(type(case["selected_context_tokens"]) is int)
                self.assertTrue(type(case["observed_context_tokens"]) is int)
                self.assertIs(type(case["service_accepts_selected"]), bool)
                self.assertTrue(case["service_accepts_selected"])

                if case["ceiling_evidence_status"] == "verified":
                    ceilings = (
                        case["advertised_model_tokens"],
                        case["advertised_build_tokens"],
                        case["affordable_per_slot_tokens"],
                    )
                    self.assertTrue(all(type(value) is int and value > 0 for value in ceilings))
                    allowed = min(ceilings)
                    self.assertEqual(
                        case["expected_decision"],
                        "allow" if case["selected_context_tokens"] <= allowed
                        and case["observed_context_tokens"] == case["selected_context_tokens"]
                        else "hold",
                    )
                else:
                    self.assertEqual(case["ceiling_evidence_status"], "missing-or-conflicting")
                    self.assertEqual(case["expected_decision"], "hold")
                    self.assertIsNone(case["advertised_model_tokens"])

        exact = cases["exact_8192_fit"]
        self.assertEqual(exact["expected_decision"], "allow")
        self.assertEqual(exact["affordable_per_slot_tokens"], 8192)
        self.assertEqual(exact["selected_context_tokens"], 8192)
        self.assertEqual(exact["observed_context_tokens"], 8192)
        self.assertEqual(exact["advertised_model_tokens"], 12288)
        self.assertEqual(exact["advertised_build_tokens"], 16384)

        lower_model = cases["model_ceiling_below_request"]
        self.assertEqual(lower_model["advertised_model_tokens"], 4096)
        self.assertGreater(lower_model["advertised_build_tokens"], 8192)
        self.assertGreater(lower_model["affordable_per_slot_tokens"], 8192)
        self.assertEqual(lower_model["selected_context_tokens"], 8192)
        self.assertEqual(lower_model["observed_context_tokens"], 8192)
        self.assertEqual(lower_model["expected_decision"], "hold")
        self.assertIn("even though the service", section.lower())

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

    def test_strata_synthetic_build_selection_keeps_evidence_together(self):
        models = (SKILL_DIR / "MODELS.md").read_text()
        heading = "### Synthetic native and Nix output selection"
        self.assertIn(heading, models)
        section = models.split(heading, 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(blocks), 1)
        example = json.loads(blocks[0], object_pairs_hook=_unique_object)
        builds = {build["id"]: build for build in example["builds"]}
        native_id = next(key for key in builds if key.startswith("native"))
        nix_id = next(key for key in builds if key.startswith("nix"))
        self.assertEqual(set(builds), {native_id, nix_id})

        # Both outputs claim the same revision and version. Those two fields
        # cannot establish which executable, options, help, and model check
        # belong to an observation.
        native, nix = builds[native_id], builds[nix_id]
        self.assertEqual(native["source_revision"], nix["source_revision"])
        self.assertEqual(native["version"], nix["version"])
        self.assertNotEqual(native["options"], nix["options"])
        self.assertNotEqual(native["output_sha256"], nix["output_sha256"])
        self.assertNotEqual(native["output_bytes_hex"], nix["output_bytes_hex"])
        for build in (native, nix):
            self.assertEqual(
                hashlib.sha256(bytes.fromhex(build["output_bytes_hex"])).hexdigest(),
                build["output_sha256"],
            )
        self.assertNotEqual(native["help"], nix["help"])

        def evidence_is_coherent(case):
            build = builds[case["build_id"]]
            return (
                case["output_ref"] == build["output_ref"]
                and case["help"] == build["help"]
                and case["model_evidence_build"] == build["strict_model"]["evidence_build"]
                and build["strict_model"]["evidence_build"] == build["id"]
            )

        def conclusion(case):
            return "complete" if evidence_is_coherent(case) else "inconsistent"

        cases = example["cases"]
        selected = cases["selected"]
        self.assertTrue(evidence_is_coherent(selected))
        self.assertEqual(conclusion(selected), selected["conclusion"])
        self.assertEqual(selected["conclusion"], "complete")
        self.assertEqual(selected["fresh_checks"], "required-on-selected-output")
        self.assertEqual(builds[selected["build_id"]]["strict_model"]["result"], "pass")

        mixed = cases["mixed"]
        self.assertFalse(evidence_is_coherent(mixed))
        self.assertEqual(mixed["conclusion"], "inconsistent")
        self.assertNotEqual(mixed["model_evidence_build"], mixed["build_id"])

        fallback = cases["native_fallback"]
        self.assertEqual(fallback["build_id"], native_id)
        self.assertTrue(evidence_is_coherent(fallback))
        self.assertEqual(fallback["conclusion"], "incomplete-until-fresh-checks")
        self.assertEqual(fallback["fresh_checks"], "required-and-pending-on-native-output")
        missing = cases["missing_locked_inputs"]
        self.assertEqual(missing["conclusion"], "stop-nix-path")
        self.assertEqual(cases["native_fallback"]["availability"], "Nix unavailable")
        self.assertEqual(missing["availability"], "offline input missing")

        # Change only one reference at a time; the record must cease to bind
        # to the selected executable in either case.
        bad_help = copy.deepcopy(selected)
        bad_help["help"] = nix["help"] if selected["build_id"] == native_id else native["help"]
        self.assertNotEqual(conclusion(bad_help), conclusion(selected))
        self.assertEqual(conclusion(bad_help), "inconsistent")
        bad_output = copy.deepcopy(selected)
        other = nix_id if selected["build_id"] == native_id else native_id
        bad_output["output_ref"] = builds[other]["output_ref"]
        self.assertNotEqual(conclusion(bad_output), conclusion(selected))
        self.assertEqual(conclusion(bad_output), "inconsistent")

    def test_strata_offline_relocation_worksheet(self):
        models = (SKILL_DIR / "MODELS.md").read_text()
        heading = "### Worked offline relocation"
        self.assertIn(heading, models)
        section = models.split(heading, 1)[1].split("\n### ", 1)[0]
        code_blocks = re.findall(r"```python\s*([\s\S]*?)\s*```", section)
        self.assertEqual(len(code_blocks), 1)

        with tempfile.TemporaryDirectory(prefix="relocation worksheet ") as scratch:
            result = subprocess.run(
                [sys.executable, "-B", "-c", code_blocks[0]],
                cwd=scratch,
                capture_output=True,
                text=True,
                check=True,
            )
            observed = {}
            for line in result.stdout.splitlines():
                label, value = line.split(maxsplit=1)
                observed[label] = value
            self.assertEqual(set(observed), {
                "stale_reference", "missing_dependency", "clean_relocation",
            })
            self.assertIn("resolves in first tree", observed["stale_reference"])
            self.assertIn("missing in second tree", observed["missing_dependency"])
            self.assertIn("survives original removal", observed["clean_relocation"])
            self.assertNotIn(str(scratch), result.stdout + result.stderr)
            self.assertNotRegex(result.stdout + result.stderr, r"/[A-Za-z0-9 _.-]+/")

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
