import copy
import json
import pathlib
import re
import subprocess
import tarfile
import io
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
REPO_ROOT = SKILL_DIR.parents[2]
DOC_PATH = SKILL_DIR / "STRATA_NORMALIZATION.md"
MODELS_PATH = SKILL_DIR / "MODELS.md"
ALLOWLIST_PATHS = (
    "openclaw/skills/device-lab/STRATA_NORMALIZATION.md",
    "openclaw/skills/tests/test_strata_normalization.py",
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _extract_json_blocks(markdown_text, heading):
    section = markdown_text.split(heading, 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    return [json.loads(block, object_pairs_hook=_unique_object) for block in blocks]


def _evaluate_observation(reference, observation):
    """Independently compare one observation against the pinned reference."""
    if (
        observation.get("build_id") != reference["build_id"]
        or observation.get("vocab_size") != reference["vocab_size"]
        or observation.get("special_token_ids") != reference["special_token_ids"]
    ):
        return ("mismatch", None, None, "unknown")

    observed_vectors = observation.get("vectors")
    if not isinstance(observed_vectors, dict):
        return ("hold", None, None, "unknown")

    expected_by_id = {v["id"]: v for v in reference["vectors"]}
    if set(observed_vectors.keys()) != set(expected_by_id.keys()):
        return ("hold", None, None, "unknown")

    total = 0
    any_missing = False
    any_mismatch = False
    for vec_id, ref_vec in expected_by_id.items():
        obs = observed_vectors[vec_id]
        if obs is None:
            any_missing = True
            continue
        raw_bytes = ref_vec["text"].encode("utf-8")
        if obs.get("utf8_hex") != raw_bytes.hex():
            any_mismatch = True
        ids = obs.get("token_ids")
        if not isinstance(ids, list) or not all(type(tok) is int for tok in ids):
            any_mismatch = True
            continue
        if obs.get("count") != len(ids):
            any_mismatch = True
        total += len(ids)
        if ids != ref_vec["expected_ids"]:
            any_mismatch = True

    if any_missing:
        return ("hold", None, None, "unknown")

    budget = reference["fit_budget"]
    max_prompt = (
        budget["context_limit_tokens"]
        - budget["reserved_overhead_tokens"]
        - budget["safety_margin_tokens"]
    )
    remaining = max_prompt - total
    fit = "fit" if remaining >= 0 else "overflow"
    status = "mismatch" if any_mismatch else "match"
    return (status, total, remaining, fit)


def _overall_decision(earlier_hardware_hold, tokenizer_check, fit_decision):
    if earlier_hardware_hold != "clear":
        return "hold"
    if tokenizer_check != "match" or fit_decision != "fit":
        return "hold"
    return "allow"


class StrataNormalizationCompanionTests(unittest.TestCase):
    def setUp(self):
        self.doc = DOC_PATH.read_text(encoding="utf-8")
        self.models = MODELS_PATH.read_text(encoding="utf-8")

        ref_blocks = _extract_json_blocks(self.doc, "## Pinned synthetic reference vectors")
        self.assertEqual(len(ref_blocks), 1)
        self.reference = ref_blocks[0]["reference"]

        obs_blocks = _extract_json_blocks(self.doc, "## Worked observations from the intended build")
        self.assertEqual(len(obs_blocks), 1)
        self.observations = obs_blocks[0]["observations"]

        walk_blocks = _extract_json_blocks(
            self.doc, "## Walkthrough across both published synthetic inventories"
        )
        self.assertEqual(len(walk_blocks), 1)
        self.walkthrough = walk_blocks[0]["inventory_walkthrough"]

    def test_links_models_worksheet_and_uses_placeholders_only(self):
        self.assertIn("(MODELS.md#strata-preparation-worksheet)", self.doc)
        self.assertRegex(self.models, r"(?m)^## Strata preparation worksheet$")
        self.assertRegex(self.reference["build_id"], r"^<synthetic-[^>]+>$")
        self.assertRegex(self.reference["model_revision"], r"^<synthetic-[^>]+>$")
        self.assertRegex(self.reference["tokenizer_revision"], r"^<synthetic-[^>]+>$")
        for forbidden in ("http://", "https://", "/home/", "/Users/", "127.0.0.1", "localhost"):
            self.assertNotIn(forbidden, self.doc)

    def test_reference_vectors_bytes_ids_counts_and_fit_arithmetic(self):
        vectors = self.reference["vectors"]
        by_id = {v["id"]: v for v in vectors}
        self.assertEqual(
            set(by_id),
            {"composed_accent", "decomposed_accent", "leading_space", "repeated_whitespace"},
        )

        # Verify composed vs decomposed UTF-8 byte representations are distinct.
        self.assertEqual(by_id["composed_accent"]["text"], "caf\u00e9")
        self.assertEqual(by_id["decomposed_accent"]["text"], "cafe\u0301")
        self.assertNotEqual(
            by_id["composed_accent"]["text"].encode("utf-8"),
            by_id["decomposed_accent"]["text"].encode("utf-8"),
        )
        self.assertTrue(by_id["leading_space"]["text"].encode("utf-8").startswith(b" "))
        self.assertIn(b"  ", by_id["repeated_whitespace"]["text"].encode("utf-8"))

        total_expected = 0
        for vec in vectors:
            with self.subTest(vector=vec["id"]):
                encoded = vec["text"].encode("utf-8")
                self.assertEqual(vec["utf8_hex"], encoded.hex())
                self.assertEqual(vec["utf8_byte_length"], len(encoded))
                ids = vec["expected_ids"]
                self.assertIs(type(ids), list)
                self.assertTrue(all(type(tok) is int for tok in ids))
                self.assertEqual(vec["expected_count"], len(ids))
                total_expected += len(ids)

        budget = self.reference["fit_budget"]
        recomputed_max = (
            budget["context_limit_tokens"]
            - budget["reserved_overhead_tokens"]
            - budget["safety_margin_tokens"]
        )
        self.assertEqual(budget["max_prompt_tokens"], recomputed_max)
        self.assertEqual(self.reference["total_expected_tokens"], total_expected)
        expected_remaining = recomputed_max - total_expected
        self.assertEqual(self.reference["expected_remaining_tokens"], expected_remaining)
        self.assertEqual(
            self.reference["expected_fit"],
            "fit" if expected_remaining >= 0 else "overflow",
        )

    def test_observations_keep_metadata_and_bytes_constant_and_match_recomputation(self):
        expected_cases = {
            "matching",
            "normalization_mismatch",
            "splitting_mismatch",
            "same_length_substitution",
            "missing_observation",
        }
        self.assertEqual(set(self.observations), expected_cases)

        for name, obs in self.observations.items():
            with self.subTest(case=name):
                self.assertEqual(obs["build_id"], self.reference["build_id"])
                self.assertEqual(obs["vocab_size"], self.reference["vocab_size"])
                self.assertEqual(obs["special_token_ids"], self.reference["special_token_ids"])

                for vec in self.reference["vectors"]:
                    entry = obs["vectors"][vec["id"]]
                    if entry is not None:
                        self.assertEqual(entry["utf8_hex"], vec["text"].encode("utf-8").hex())

                status, total, remaining, fit = _evaluate_observation(self.reference, obs)
                self.assertEqual(obs["tokenizer_check"], status)
                self.assertEqual(obs["total_tokens"], total)
                self.assertEqual(obs["remaining_tokens"], remaining)
                self.assertEqual(obs["fit_decision"], fit)

        # Splitting mismatch invalidates the context fit decision.
        splitting = self.observations["splitting_mismatch"]
        self.assertGreater(splitting["total_tokens"], self.reference["fit_budget"]["max_prompt_tokens"])
        self.assertLess(splitting["remaining_tokens"], 0)
        self.assertEqual(splitting["fit_decision"], "overflow")
        self.assertEqual(splitting["tokenizer_check"], "mismatch")

    def test_same_length_substitution_is_rejected_despite_matching_counts_and_fit(self):
        ref_by_id = {v["id"]: v for v in self.reference["vectors"]}
        sub = self.observations["same_length_substitution"]

        # Every vector preserves exact expected count and total fits the budget.
        for vec_id, ref_vec in ref_by_id.items():
            obs_vec = sub["vectors"][vec_id]
            self.assertEqual(obs_vec["count"], ref_vec["expected_count"])
            self.assertEqual(len(obs_vec["token_ids"]), len(ref_vec["expected_ids"]))
        self.assertEqual(sub["total_tokens"], self.reference["total_expected_tokens"])
        self.assertEqual(sub["fit_decision"], "fit")

        # Ordered token IDs differ on leading_space, so the check must mismatch.
        self.assertNotEqual(
            sub["vectors"]["leading_space"]["token_ids"],
            ref_by_id["leading_space"]["expected_ids"],
        )
        status, _, _, _ = _evaluate_observation(self.reference, sub)
        self.assertEqual(status, "mismatch")
        self.assertEqual(sub["tokenizer_check"], "mismatch")

        # Synthetic mutation check: substituting an ID on any vector also mismatches.
        mutated = copy.deepcopy(self.observations["matching"])
        mutated["vectors"]["composed_accent"]["token_ids"][1] += 1
        mut_status, mut_total, _, mut_fit = _evaluate_observation(self.reference, mutated)
        self.assertEqual(mut_status, "mismatch")
        self.assertEqual(mut_total, self.reference["total_expected_tokens"])
        self.assertEqual(mut_fit, "fit")

        # Metadata / byte / missing-vector mutation checks.
        bad_vocab = copy.deepcopy(self.observations["matching"])
        bad_vocab["vocab_size"] += 1
        self.assertEqual(_evaluate_observation(self.reference, bad_vocab)[0], "mismatch")

        bad_special = copy.deepcopy(self.observations["matching"])
        bad_special["special_token_ids"]["eos"] = 99
        self.assertEqual(_evaluate_observation(self.reference, bad_special)[0], "mismatch")

        bad_bytes = copy.deepcopy(self.observations["matching"])
        bad_bytes["vectors"]["leading_space"]["utf8_hex"] = "00"
        self.assertEqual(_evaluate_observation(self.reference, bad_bytes)[0], "mismatch")

        dropped = copy.deepcopy(self.observations["matching"])
        del dropped["vectors"]["repeated_whitespace"]
        self.assertEqual(_evaluate_observation(self.reference, dropped)[0], "hold")

    def test_both_published_synthetic_inventories_preserve_earlier_hardware_hold(self):
        dry_run = self.models.split("### Offline synthetic hardware dry run", 1)[1]
        dry_run = dry_run.split("\n### ", 1)[0]
        inv_blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", dry_run)
        self.assertEqual(len(inv_blocks), 2)
        published = [json.loads(b, object_pairs_hook=_unique_object) for b in inv_blocks]
        published_by_arch = {item["platform"]["architecture"]: item for item in published}
        self.assertEqual(set(published_by_arch), {"x86_64", "aarch64"})

        walk_by_arch = {entry["inventory"]: entry for entry in self.walkthrough}
        self.assertEqual(set(walk_by_arch), {"x86_64", "aarch64"})

        for arch, entry in walk_by_arch.items():
            with self.subTest(inventory=arch):
                pub = published_by_arch[arch]
                self.assertEqual(
                    entry["effective_available_bytes"],
                    pub["memory"]["effective_available_bytes"],
                )
                self.assertIsNone(entry["effective_available_bytes"])
                self.assertEqual(entry["earlier_hardware_hold"], "hold")
                self.assertEqual(set(entry["scenarios"]), set(self.observations))

                for scenario_name, scenario in entry["scenarios"].items():
                    obs = self.observations[scenario_name]
                    self.assertEqual(scenario["tokenizer_check"], obs["tokenizer_check"])
                    self.assertEqual(scenario["fit_decision"], obs["fit_decision"])
                    expected_overall = _overall_decision(
                        entry["earlier_hardware_hold"],
                        scenario["tokenizer_check"],
                        scenario["fit_decision"],
                    )
                    self.assertEqual(scenario["overall_decision"], expected_overall)
                    self.assertEqual(scenario["overall_decision"], "hold")
                    self.assertTrue(
                        any(h.startswith("hardware:") for h in scenario["preserved_holds"])
                    )

    def test_both_new_paths_are_in_literal_allowlists_and_source_archives(self):
        gitignore_lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        gitattributes_lines = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()

        for path in ALLOWLIST_PATHS:
            with self.subTest(path=path):
                self.assertIn(f"!/{path}", gitignore_lines)
                self.assertIn(f"/{path} -export-ignore", gitattributes_lines)

        if not (REPO_ROOT / ".git").exists():
            self.skipTest("not a git checkout")

        for path in ALLOWLIST_PATHS:
            ignored = subprocess.run(
                ["git", "check-ignore", "--no-index", path],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ignored.returncode, 1, ignored.stdout + ignored.stderr)

            exported = subprocess.run(
                ["git", "check-attr", "export-ignore", "--", path],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(exported.stdout.strip(), f"{path}: export-ignore: unset")

        archive = subprocess.run(
            ["git", "archive", "--format=tar", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            check=False,
        )
        # Note: verify HEAD archive once committed; for working-tree checks use git check-attr.
        if archive.returncode == 0:
            with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:") as tf:
                names = set(tf.getnames())
            # When uncommitted, check-attr above validates the rules.
            if all(
                subprocess.run(
                    ["git", "ls-files", "--error-unmatch", path],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    check=False,
                ).returncode
                == 0
                for path in ALLOWLIST_PATHS
            ):
                for path in ALLOWLIST_PATHS:
                    self.assertIn(path, names)


if __name__ == "__main__":
    unittest.main()
