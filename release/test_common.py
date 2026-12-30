"""Private JSON exports stay within the release reader's byte limit."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import common


class PrivateExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_exact_fit_round_trips_multibyte_and_escaped_text(self):
        cases = (
            {'text': 'café 雪'},
            {'text': 'quote " slash \\ newline\n tab\t'},
        )
        for index, value in enumerate(cases):
            with self.subTest(value=value):
                path = self.root / f'exact-{index}.json'
                expected = common.encode(value) + b'\n'
                with patch.object(common, 'MAX_FILE_BYTES', len(expected)):
                    fingerprint = common.save(path, value)
                    self.assertEqual(path.read_bytes(), expected)
                    self.assertEqual(fingerprint, common.sha(expected))
                    self.assertEqual(common.load(path, fingerprint), value)

    def test_one_byte_over_limit_is_rejected_before_creation(self):
        value = {'text': 'abc'}
        encoded = common.encode(value) + b'\n'
        path = self.root / 'too-large.json'
        with patch.object(common, 'MAX_FILE_BYTES', len(encoded) - 1):
            with self.assertRaises(common.Hold):
                common.save(path, value)
        self.assertFalse(path.exists())

    def test_rejected_write_does_not_change_existing_destination(self):
        value = {'text': 'abc'}
        encoded = common.encode(value) + b'\n'
        path = self.root / 'existing.json'
        original = b'original private bytes\n'
        path.write_bytes(original)
        with patch.object(common, 'MAX_FILE_BYTES', len(encoded) - 1):
            with self.assertRaises(common.Hold):
                common.save(path, value)
        self.assertEqual(path.read_bytes(), original)

    def test_reader_rejects_oversize_input_independently(self):
        path = self.root / 'oversize-input.json'
        raw = b'{"value":"long"}\n'
        path.write_bytes(raw)
        with patch.object(common, 'MAX_FILE_BYTES', len(raw) - 1):
            with self.assertRaises(common.Hold):
                common.load(path, common.sha(raw))


if __name__ == '__main__':
    unittest.main()
