import copy
import json
import pathlib
import re
import subprocess
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
REPO_ROOT = SKILL_DIR.parents[2]
ROUTE_DOC = SKILL_DIR / "STRATA_LOCAL_ROUTE.md"
MODELS_DOC = SKILL_DIR / "MODELS.md"
TEST_RELPATH = "openclaw/skills/tests/test_strata_local_route.py"
DOC_RELPATH = "openclaw/skills/device-lab/STRATA_LOCAL_ROUTE.md"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _load_route_example():
    text = ROUTE_DOC.read_text(encoding="utf-8")
    section = text.split("## Worked route comparison", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    if len(blocks) != 1:
        raise AssertionError(f"expected 1 JSON block, found {len(blocks)}")
    return json.loads(blocks[0], object_pairs_hook=_unique_object)


def _evaluate_case(pinned, inventories, case):
    """Independently recompute route and overall decisions from raw fields."""
    route_holds = []

    if case["control_checks_matched"] is not True:
        route_holds.append("control-unmatched")

    scope = case["declared_listener_scope"]
    if scope is None:
        route_holds.append("listener-scope-unknown")
    elif scope != pinned["declared_listener_scope"]:
        route_holds.append("listener-scope-not-loopback")

    client_route = case["effective_client_route"]
    if client_route is None:
        route_holds.append("route-unknown")
    elif client_route != pinned["expected_client_route"]:
        route_holds.append("route-not-direct")

    relay = case["relay_or_redirect"]
    if relay is None:
        route_holds.append("relay-status-unknown")
    elif relay != pinned["expected_relay_or_redirect"]:
        route_holds.append("relay-or-redirect-detected")

    recipient = case["final_recipient"]
    if not isinstance(recipient, dict):
        route_holds.append("recipient-unverified")
    else:
        required_keys = (
            "identity", "started_at", "instance_evidence",
            "start_evidence", "time_basis", "start_precision",
        )
        if any(not isinstance(recipient.get(k), str) or not recipient[k] for k in required_keys):
            route_holds.append("recipient-unverified")
        elif (
            not recipient["time_basis"].startswith("<synthetic-verified")
            or not recipient["start_precision"].startswith("<synthetic-sufficient")
        ):
            route_holds.append("recipient-unverified")
        elif any(recipient[k] != pinned[k] for k in ("identity", "started_at", "instance_evidence", "start_evidence", "time_basis")):
            route_holds.append("recipient-mismatch")

    route_decision = "route-matched" if not route_holds else "hold"

    inventory = inventories[case["inventory"]]
    independent_holds = []
    if inventory["platform_supported"] is not True:
        independent_holds.append("platform-unsupported")
    if inventory["capacity_status"] != "verified-fit":
        independent_holds.append("capacity")
    if inventory["accelerator_placement_status"] == "unknown":
        independent_holds.append("accelerator-placement")
    if inventory["upstream_support_status"] != "verified":
        independent_holds.append("upstream-support")

    hold_reasons = route_holds + independent_holds
    overall_decision = "allow" if not hold_reasons else "hold"
    return route_decision, overall_decision, hold_reasons


class StrataLocalRouteTests(unittest.TestCase):
    def test_links_back_to_models_worksheet(self):
        route_text = ROUTE_DOC.read_text(encoding="utf-8")
        models_text = MODELS_DOC.read_text(encoding="utf-8")
        self.assertIn("](MODELS.md#strata-preparation-worksheet)", route_text)
        self.assertRegex(models_text, r"(?m)^## Strata preparation worksheet$")

    def test_contains_no_addresses_env_dumps_commands_or_upstream_options(self):
        text = ROUTE_DOC.read_text(encoding="utf-8")
        # No IPv4 or IPv6 loopback/any addresses, URLs, or host:port strings
        self.assertNotRegex(text, r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
        self.assertNotIn("::1", text)
        self.assertNotRegex(text, r"https?://")
        self.assertNotRegex(text, r"\blocalhost\b")
        self.assertNotRegex(text, r"\b(?:HTTP|HTTPS|ALL|NO)_PROXY\s*=")
        self.assertNotRegex(text, r"```(?:sh|bash|shell|console)\b")

    def test_worked_examples_recompute_decisions(self):
        example = _load_route_example()
        self.assertEqual(set(example), {"pinned_service", "inventories", "cases"})
        pinned = example["pinned_service"]
        inventories = example["inventories"]
        cases = example["cases"]

        self.assertIn("x86_64", inventories)
        self.assertIn("aarch64", inventories)
        self.assertIsNone(inventories["x86_64"]["effective_available_bytes"])
        self.assertIsNone(inventories["aarch64"]["effective_available_bytes"])
        self.assertEqual(inventories["x86_64"]["capacity_status"], "hold")
        self.assertEqual(inventories["aarch64"]["capacity_status"], "hold")
        self.assertEqual(inventories["aarch64"]["accelerator_placement_status"], "unknown")
        self.assertFalse(inventories["unsupported-os"]["platform_supported"])

        expected_cases = {
            "direct_match_x86_holds_kept",
            "direct_match_aarch64_holds_kept",
            "all_gates_cleared_hypothetical",
            "different_recipient",
            "relay_involved",
            "redirect_detected",
            "route_unknown",
            "recipient_unverified",
            "listener_only_not_loopback",
            "unsupported_platform_with_direct_route",
        }
        self.assertEqual(set(cases), expected_cases)

        for name, case in cases.items():
            with self.subTest(case=name):
                route_decision, overall_decision, hold_reasons = _evaluate_case(
                    pinned, inventories, case,
                )
                self.assertEqual(case["route_decision"], route_decision, name)
                self.assertEqual(case["overall_decision"], overall_decision, name)
                self.assertEqual(case["hold_reasons"], hold_reasons, name)

        # Explicitly verify that independent holds survive a matching route
        for inv_name in ("x86_64", "aarch64"):
            inv = inventories[inv_name]
            _, overall, holds = _evaluate_case(
                pinned, inventories, cases[f"direct_match_{inv_name.replace('_64', '')}_holds_kept"],
            )
            self.assertEqual(overall, "hold")
            self.assertEqual(holds, inv["independent_holds"])

    def test_conflicting_and_missing_evidence_in_memory(self):
        example = _load_route_example()
        pinned = example["pinned_service"]
        inventories = example["inventories"]
        base = example["cases"]["all_gates_cleared_hypothetical"]

        # Baseline hypothetical case clears all gates
        self.assertEqual(_evaluate_case(pinned, inventories, base), ("route-matched", "allow", []))

        mutations = {
            "proxy_conflict": ({"relay_or_redirect": "proxy-detected"}, "relay-or-redirect-detected"),
            "external_route": ({"effective_client_route": "external-or-non-loopback"}, "route-not-direct"),
            "missing_listener_scope": ({"declared_listener_scope": None}, "listener-scope-unknown"),
            "missing_route": ({"effective_client_route": None}, "route-unknown"),
            "missing_relay": ({"relay_or_redirect": None}, "relay-status-unknown"),
            "missing_recipient": ({"final_recipient": None}, "recipient-unverified"),
            "unmatched_control": ({"control_checks_matched": False}, "control-unmatched"),
            "different_identity": (
                {"final_recipient": {**base["final_recipient"], "identity": "<synthetic-service-b>"}},
                "recipient-mismatch",
            ),
            "different_start": (
                {"final_recipient": {**base["final_recipient"], "start_evidence": "<synthetic-other-start>"}},
                "recipient-mismatch",
            ),
            "minute_only_precision": (
                {"final_recipient": {**base["final_recipient"], "start_precision": "<synthetic-minute-only>"}},
                "recipient-unverified",
            ),
            "unknown_time_basis": (
                {"final_recipient": {**base["final_recipient"], "time_basis": "<synthetic-unknown-time-basis>"}},
                "recipient-unverified",
            ),
        }

        for label, (patch, expected_reason) in mutations.items():
            with self.subTest(mutation=label):
                case = copy.deepcopy(base)
                case.update(patch)
                route_decision, overall_decision, holds = _evaluate_case(
                    pinned, inventories, case,
                )
                self.assertEqual(route_decision, "hold", label)
                self.assertEqual(overall_decision, "hold", label)
                self.assertIn(expected_reason, holds, label)

    def test_new_paths_are_in_archive_allowlists(self):
        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        gitattributes = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()

        for relpath in (DOC_RELPATH, TEST_RELPATH):
            with self.subTest(path=relpath):
                self.assertIn(f"!/{relpath}", gitignore)
                self.assertIn(f"/{relpath} -export-ignore", gitattributes)

        if not (REPO_ROOT / ".git").exists():
            self.skipTest("not a git checkout")

        for relpath in (DOC_RELPATH, TEST_RELPATH):
            with self.subTest(git_check=relpath):
                ignored = subprocess.run(
                    ["git", "check-ignore", "--no-index", relpath],
                    cwd=REPO_ROOT, capture_output=True, text=True, check=False,
                )
                self.assertEqual(ignored.returncode, 1, ignored.stdout + ignored.stderr)

                exported = subprocess.run(
                    ["git", "check-attr", "export-ignore", "--", relpath],
                    cwd=REPO_ROOT, capture_output=True, text=True, check=True,
                )
                self.assertEqual(exported.stdout.strip(), f"{relpath}: export-ignore: unset")


if __name__ == "__main__":
    unittest.main()
