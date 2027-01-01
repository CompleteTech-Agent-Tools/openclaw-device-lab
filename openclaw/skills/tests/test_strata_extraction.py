import hashlib
import json
import pathlib
import posixpath
import re
import sys
import tempfile
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SKILL_DIR = REPO_ROOT / "openclaw" / "skills" / "device-lab"
DOC_PATH = SKILL_DIR / "STRATA_EXTRACTION.md"
MODELS_PATH = SKILL_DIR / "MODELS.md"
GITIGNORE_PATH = REPO_ROOT / ".gitignore"
GITATTRIBUTES_PATH = REPO_ROOT / ".gitattributes"

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(SKILL_DIR / "scripts"))
from test_hardware import Fake
import hardware


IN_MEMORY_MEMBERS = (
    ("placeholder-source-v1/BUILD.manifest", b"build-manifest: primary-v1\n"),
    ("placeholder-source-v1/src/entry.c", b"entry: primary-v1\n"),
    ("placeholder-source-v1/include/config.h", b"config: primary-v1\n"),
    ("placeholder-source-v1/locks/runtime.lock", b"lock: primary-v1\n"),
    ("placeholder-source-v1/cmake/modules/target.cmake", b"module: primary-v1\n"),
    ("placeholder-source-v1/extras/alt-profile.txt", b"alt-profile: optional-v1\n"),
    ("placeholder-source-v1/subproject/BUILD.manifest", b"build-manifest: decoy-subproject\n"),
    ("placeholder-source-v1/subproject/src/entry.c", b"entry: decoy-subproject\n"),
)

OPTIONAL_RELPATH = "extras/alt-profile.txt"
MODIFIED_OPTIONAL_BYTES = b"alt-profile: modified\n"
UNEXPECTED_RELPATH = "locks/override.lock"
UNEXPECTED_BYTES = b"lock: unexpected-override\n"
DISPLACED_FROM = "locks/runtime.lock"
DISPLACED_TO = "runtime.lock"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def _normalize_relpath(raw_path):
    if not raw_path or raw_path.startswith("/") or "\\" in raw_path:
        raise ValueError(f"unsafe relative path: {raw_path!r}")
    normalized = posixpath.normpath(raw_path)
    if normalized in (".", "..") or normalized.startswith("../") or "/../" in normalized:
        raise ValueError(f"unsafe relative path: {raw_path!r}")
    return normalized


def _simulate_unpack(members, *, root_prefix=None, strip_components=0):
    """Map an in-memory member list to relative paths without touching disk."""
    unpacked = {}
    dropped = []
    collisions = []
    for archive_path, payload in members:
        clean_path = _normalize_relpath(archive_path)
        if root_prefix is not None:
            prefix = _normalize_relpath(root_prefix) + "/"
            if not clean_path.startswith(prefix):
                dropped.append(clean_path)
                continue
            parts = clean_path[len(prefix):].split("/")
        else:
            parts = clean_path.split("/")
            if strip_components < 0:
                raise ValueError("strip_components must be non-negative")
            if len(parts) <= strip_components:
                dropped.append(clean_path)
                continue
            parts = parts[strip_components:]
        target = _normalize_relpath("/".join(parts))
        if target in unpacked:
            collisions.append(target)
        unpacked[target] = payload
    return unpacked, sorted(dropped), sorted(collisions)


def _evaluate_tree(unpacked, required_pins, optional_pins):
    """Verify relative names and SHA-256 commitments against independent pins."""
    expected_all = {**required_pins, **optional_pins}
    missing_required = sorted(path for path in required_pins if path not in unpacked)
    mismatched = sorted(
        path
        for path, expected_digest in expected_all.items()
        if path in unpacked and _sha256_hex(unpacked[path]) != expected_digest
    )
    unexpected = sorted(path for path in unpacked if path not in expected_all)

    optional_status = {}
    for path, expected_digest in sorted(optional_pins.items()):
        if path not in unpacked:
            optional_status[path] = "absent_optional"
        elif _sha256_hex(unpacked[path]) == expected_digest:
            optional_status[path] = "match"
        else:
            optional_status[path] = "mismatch"

    displaced = []
    if missing_required and unexpected:
        missing_by_basename = {}
        for path in missing_required:
            missing_by_basename.setdefault(posixpath.basename(path), []).append(path)
        for path in unexpected:
            base = posixpath.basename(path)
            if base in missing_by_basename:
                displaced.append(path)

    if missing_required or mismatched or unexpected:
        decision = "hold"
    else:
        decision = "proceed_to_build_selection_review"

    return {
        "missing_required": missing_required,
        "mismatched": mismatched,
        "unexpected": unexpected,
        "displaced": sorted(displaced),
        "optional_status": optional_status,
        "decision": decision,
    }


def _expected_pins_from_members():
    unpacked, dropped, collisions = _simulate_unpack(IN_MEMORY_MEMBERS, strip_components=1)
    assert not dropped and not collisions
    required = {}
    optional = {}
    for relpath, payload in sorted(unpacked.items()):
        digest = _sha256_hex(payload)
        if relpath == OPTIONAL_RELPATH:
            optional[relpath] = digest
        else:
            required[relpath] = digest
    return required, optional


def _materialize_tree(root, mapping):
    root.mkdir(parents=True, exist_ok=True)
    for relpath, payload in mapping.items():
        _normalize_relpath(relpath)
        destination = root / relpath
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)


def _read_tree(root):
    mapping = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            relpath = path.relative_to(root).as_posix()
            mapping[relpath] = path.read_bytes()
    return mapping


def _json_blocks_in(text):
    return [
        json.loads(block, object_pairs_hook=_unique_object)
        for block in re.findall(r"```json\s*([\s\S]*?)\s*```", text)
    ]


class StrataExtractionAllowlistTests(unittest.TestCase):
    def test_both_files_are_in_both_literal_archive_allowlists(self):
        gitignore_lines = set(GITIGNORE_PATH.read_text().splitlines())
        gitattributes_lines = set(GITATTRIBUTES_PATH.read_text().splitlines())
        for relpath in (
            "openclaw/skills/device-lab/STRATA_EXTRACTION.md",
            "openclaw/skills/tests/test_strata_extraction.py",
        ):
            self.assertIn(f"!/{relpath}", gitignore_lines)
            self.assertIn(f"/{relpath} -export-ignore", gitattributes_lines)


class StrataExtractionDocumentTests(unittest.TestCase):
    def setUp(self):
        self.text = DOC_PATH.read_text()
        self.blocks = _json_blocks_in(self.text)

    def test_links_back_to_models_worksheet_and_states_offline_scope(self):
        self.assertIn("(MODELS.md#strata-preparation-worksheet)", self.text)
        models_text = MODELS_PATH.read_text()
        self.assertIn("## Strata preparation worksheet", models_text)
        lowered = self.text.lower()
        for phrase in (
            "no extraction utility",
            "no downloads",
            "no actual builds",
            "no upstream layout assumptions",
            "fresh scratch",
        ):
            self.assertIn(phrase, lowered)
        self.assertNotIn("/home/", self.text)
        self.assertNotIn("http://", self.text)
        self.assertNotIn("https://", self.text)

    def test_published_inventory_cases_match_synthetic_probes(self):
        self.assertGreaterEqual(len(self.blocks), 2)
        scenarios_block = self.blocks[1]
        cases = scenarios_block["inventory_cases"]
        self.assertEqual([case["name"] for case in cases], ["x86_64", "aarch64"])

        intel = Fake()
        intel.files["/proc/cpuinfo"] = "\n\n".join(
            f"processor: {number}\nflags: sse4_2 avx2" for number in range(4)
        )
        arm = Fake()
        arm.architecture = lambda: "aarch64"
        arm.files["/proc/cpuinfo"] = "\n\n".join(
            f"processor: {number}\nFeatures: neon asimd" for number in range(4)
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

        x86_inv = hardware.probe(intel)
        arm_inv = hardware.probe(arm)

        x86_doc, arm_doc = cases
        self.assertEqual(x86_doc["provisional_target"], x86_inv["platform"]["architecture"])
        self.assertEqual(x86_doc["provisional_status"], "investigate")
        self.assertIsNone(x86_inv["memory"]["effective_available_bytes"])
        self.assertEqual(x86_doc["effective_available_bytes"], None)
        self.assertEqual(x86_doc["gpu_backend_status"], x86_inv["gpu"]["backend_status"])

        self.assertEqual(arm_doc["provisional_target"], arm_inv["platform"]["architecture"])
        self.assertEqual(arm_doc["provisional_status"], "research")
        self.assertIsNone(arm_inv["memory"]["effective_available_bytes"])
        self.assertEqual(arm_doc["effective_available_bytes"], None)
        self.assertEqual(arm_doc["gpu_backend_status"], arm_inv["gpu"]["backend_status"])
        self.assertEqual(arm_doc["pci_intel_count"], arm_inv["gpu"]["pci"]["counts"]["intel"])
        self.assertEqual(arm_doc["drm_intel_count"], arm_inv["gpu"]["drm"]["counts"]["intel"])

    def test_pinned_tree_matches_independent_in_memory_recomputation(self):
        pinned = self.blocks[0]
        required_pins, optional_pins = _expected_pins_from_members()

        doc_members = [
            (entry["archive_path"], entry["payload_utf8"].encode("utf-8"))
            for entry in pinned["archive_members"]
        ]
        self.assertEqual(doc_members, list(IN_MEMORY_MEMBERS))
        for entry in pinned["archive_members"]:
            self.assertEqual(
                entry["sha256"],
                _sha256_hex(entry["payload_utf8"].encode("utf-8")),
                entry["archive_path"],
            )

        self.assertEqual(pinned["expected_root_prefix"], "placeholder-source-v1")
        self.assertEqual(pinned["expected_strip_components"], 1)
        self.assertEqual(pinned["required"], required_pins)
        self.assertEqual(pinned["optional"], optional_pins)

    def test_all_documented_scenarios_match_independent_evaluation(self):
        required_pins, optional_pins = _expected_pins_from_members()
        scenarios = self.blocks[1]["scenarios"]

        base_clean, dropped, collisions = _simulate_unpack(IN_MEMORY_MEMBERS, strip_components=1)
        self.assertEqual(dropped, [])
        self.assertEqual(collisions, [])

        without_optional = dict(base_clean)
        del without_optional[OPTIONAL_RELPATH]

        optional_mismatch = dict(base_clean)
        optional_mismatch[OPTIONAL_RELPATH] = MODIFIED_OPTIONAL_BYTES

        wrong_top, wrong_top_dropped, wrong_top_collisions = _simulate_unpack(
            IN_MEMORY_MEMBERS, root_prefix="placeholder-source-v1/subproject"
        )
        self.assertEqual(wrong_top_collisions, [])
        self.assertIn("placeholder-source-v1/BUILD.manifest", wrong_top_dropped)
        self.assertIn("BUILD.manifest", wrong_top)
        self.assertIn("src/entry.c", wrong_top)

        over_stripped, over_dropped, over_collisions = _simulate_unpack(
            IN_MEMORY_MEMBERS, strip_components=2
        )
        self.assertEqual(over_collisions, [])
        self.assertEqual(over_dropped, ["placeholder-source-v1/BUILD.manifest"])
        self.assertIn("BUILD.manifest", over_stripped)
        self.assertEqual(
            over_stripped["BUILD.manifest"], b"build-manifest: decoy-subproject\n"
        )
        self.assertEqual(over_stripped["src/entry.c"], b"entry: decoy-subproject\n")

        missing_req = dict(base_clean)
        del missing_req[DISPLACED_FROM]

        unexpected = dict(base_clean)
        unexpected[UNEXPECTED_RELPATH] = UNEXPECTED_BYTES

        displaced = dict(base_clean)
        displaced[DISPLACED_TO] = displaced.pop(DISPLACED_FROM)

        computed = {
            "clean_reconstruction": _evaluate_tree(base_clean, required_pins, optional_pins),
            "clean_without_optional": _evaluate_tree(without_optional, required_pins, optional_pins),
            "optional_component_mismatch": _evaluate_tree(
                optional_mismatch, required_pins, optional_pins
            ),
            "wrong_top_directory": _evaluate_tree(wrong_top, required_pins, optional_pins),
            "over_stripped_components": _evaluate_tree(over_stripped, required_pins, optional_pins),
            "missing_required_input": _evaluate_tree(missing_req, required_pins, optional_pins),
            "unexpected_extra_input": _evaluate_tree(unexpected, required_pins, optional_pins),
            "displaced_input": _evaluate_tree(displaced, required_pins, optional_pins),
        }

        self.assertEqual(set(scenarios.keys()), set(computed.keys()))
        for name, expected_result in computed.items():
            with self.subTest(scenario=name):
                self.assertEqual(scenarios[name], expected_result)

        # Positive cases proceed only to build-selection review; all failure cases hold.
        self.assertEqual(
            computed["clean_reconstruction"]["decision"], "proceed_to_build_selection_review"
        )
        self.assertEqual(
            computed["clean_without_optional"]["decision"], "proceed_to_build_selection_review"
        )
        self.assertEqual(
            computed["clean_without_optional"]["optional_status"][OPTIONAL_RELPATH],
            "absent_optional",
        )
        for failure in (
            "optional_component_mismatch",
            "wrong_top_directory",
            "over_stripped_components",
            "missing_required_input",
            "unexpected_extra_input",
            "displaced_input",
        ):
            self.assertEqual(computed[failure]["decision"], "hold")

    def test_clean_reconstruction_and_relocation_preserve_decision(self):
        required_pins, optional_pins = _expected_pins_from_members()
        original_members = tuple(IN_MEMORY_MEMBERS)

        broken, _, _ = _simulate_unpack(original_members, strip_components=2)
        clean, _, _ = _simulate_unpack(original_members, strip_components=1)

        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            broken_dir = base / "broken-alpha"
            fresh_dir = base / "fresh-alpha"
            relocated_clean = base / "relocated-beta" / "nested"
            relocated_broken = base / "relocated-gamma" / "nested"

            _materialize_tree(broken_dir, broken)
            _materialize_tree(fresh_dir, clean)
            broken_snapshot = _read_tree(broken_dir)

            first_clean_eval = _evaluate_tree(_read_tree(fresh_dir), required_pins, optional_pins)
            first_broken_eval = _evaluate_tree(broken_snapshot, required_pins, optional_pins)

            # Relocate both trees under unrelated parent paths and verify decisions are unchanged.
            _materialize_tree(relocated_clean, _read_tree(fresh_dir))
            _materialize_tree(relocated_broken, _read_tree(broken_dir))

            relocated_clean_eval = _evaluate_tree(
                _read_tree(relocated_clean), required_pins, optional_pins
            )
            relocated_broken_eval = _evaluate_tree(
                _read_tree(relocated_broken), required_pins, optional_pins
            )

            self.assertEqual(first_clean_eval, relocated_clean_eval)
            self.assertEqual(first_broken_eval, relocated_broken_eval)
            self.assertEqual(
                relocated_clean_eval["decision"], "proceed_to_build_selection_review"
            )
            self.assertEqual(relocated_broken_eval["decision"], "hold")
            # Reconstructing in fresh scratch space leaves the broken directory untouched.
            self.assertEqual(_read_tree(broken_dir), broken_snapshot)
            # In-memory source bundle remains unchanged.
            self.assertEqual(tuple(IN_MEMORY_MEMBERS), original_members)

    def test_verifier_rejects_unsafe_paths_and_duplicate_json_keys(self):
        for unsafe in ("/abs/path", "../escape", "a/../../b", "a\\b", ""):
            with self.subTest(path=unsafe):
                with self.assertRaises(ValueError):
                    _normalize_relpath(unsafe)
        with self.assertRaises(ValueError):
            json.loads('{"a": 1, "a": 2}', object_pairs_hook=_unique_object)
