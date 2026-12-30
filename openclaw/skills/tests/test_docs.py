import pathlib
import re
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"


class DocumentationLinkTests(unittest.TestCase):
    def test_strata_pointer_targets_worksheet_heading(self):
        skill = (SKILL_DIR / "SKILL.md").read_text()
        models = (SKILL_DIR / "MODELS.md").read_text()

        match = re.search(r"\]\(MODELS\.md#([^)]*)\)", skill)
        self.assertIsNotNone(match)
        heading_anchor = "strata-preparation-worksheet"
        self.assertEqual(match.group(1), heading_anchor)
        self.assertRegex(models, r"(?m)^## Strata preparation worksheet$")
