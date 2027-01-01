"""CPU offset-invariance checks for private linear classification manifests."""
import copy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts' / 'model.py'
spec = importlib.util.spec_from_file_location('device_lab_model', PATH)
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)

ENGINES = ('dense', 'sparse')
PRECISIONS = ('i16', 'int8', 'int4')
BATCHES = (1, 32)
PACKED_BYTES = {
    'i16': model.CLASSES * model.FEATURES * 2,
    'int8': model.CLASSES * model.FEATURES,
    'int4': model.CLASSES * model.FEATURES // 2,
}


def _independent_scores(weights, tokens):
    return [sum(weights[c][t] for t in tokens) for c in range(model.CLASSES)]


def _first_max(scores):
    best_index = 0
    best_value = scores[0]
    for index in range(1, len(scores)):
        if scores[index] > best_value:
            best_value = scores[index]
            best_index = index
    return best_index


def _pairwise_margins(scores):
    return {(i, j): scores[i] - scores[j]
            for i in range(model.CLASSES)
            for j in range(i + 1, model.CLASSES)}


def _case_digest(cases):
    encoded = json.dumps(cases, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return sha256(encoded).hexdigest()


def _apply_offset(weights, offsets):
    return [[weights[c][f] + offsets[f] for f in range(model.FEATURES)]
            for c in range(model.CLASSES)]


def _build_fixture():
    weights = [[0] * model.FEATURES for _ in range(model.CLASSES)]
    columns = {
        0: (-1, 2, 0, -2),
        1: (0, 0, 0, 0),
        2: (-1, -2, -3, -4),
        3: (-2, 3, 1, 3),
        4: (2, 0, 1, -1),
        5: (-1, 1, -1, 2),
        6: (1, 2, 1, 0),
        7: (-2, -4, -2, 0),
        9: (3, -2, 1, 0),
        model.FEATURES - 1: (0, -1, 2, 2),
    }
    for feature, column in columns.items():
        for label, value in enumerate(column):
            weights[label][feature] = value

    negative_offset = [0] * model.FEATURES
    for feature, shift in {
        0: -3,
        1: -3,
        2: -3,
        3: -4,
        4: -2,
        5: -2,
        6: -3,
        7: -3,
        9: -2,
        model.FEATURES - 1: -4,
    }.items():
        negative_offset[feature] = shift

    positive_offset = [0] * model.FEATURES
    for feature, shift in {
        0: 3,
        1: 3,
        2: 2,
        3: 2,
        4: 2,
        5: 2,
        6: 2,
        7: 2,
        9: 2,
        model.FEATURES - 1: 3,
    }.items():
        positive_offset[feature] = shift

    baseline_cases = [
        {'tokens': [0], 'label': 1},
        {'tokens': [1], 'label': 0},
        {'tokens': [2], 'label': 0},
        {'tokens': [3], 'label': 1},
        {'tokens': [4, 5], 'label': 0},
        {'tokens': [4, 5, 5], 'label': 3},
        {'tokens': [6, 6, 7], 'label': 0},
        {'tokens': [model.FEATURES - 1], 'label': 2},
    ]
    dev_cases = [{'tokens': [9, 9], 'label': 0}]

    manifest = {
        'schema': 'device-lab/linear/1',
        'weights': weights,
        'cases': {
            'baseline': baseline_cases,
            'dev': dev_cases,
        },
    }
    return manifest, negative_offset, positive_offset


def _wrong_label(winner):
    return (winner + 1) % model.CLASSES


class LinearOffsetTests(unittest.TestCase):
    def _manifest_with_weights(self, base_manifest, weights):
        shifted = copy.deepcopy(base_manifest)
        shifted['weights'] = weights
        return shifted

    def _assert_cpu_matrix(self, manifest, split, expected_correct, expected_digest):
        base, space = model.private_plan(manifest)
        self.assertEqual(space['context'], [64])
        self.assertEqual(space['memory'], ['stream'])
        cases = manifest['cases'][split]
        for engine in ENGINES:
            for precision in PRECISIONS:
                for batch in BATCHES:
                    config = {**base, 'engine': engine, 'precision': precision,
                              'batch': batch}
                    with self.subTest(engine=engine, precision=precision, batch=batch):
                        result = model.private_measure(manifest, config, split, 17)
                        self.assertEqual(result['correct'], expected_correct)
                        self.assertEqual(result['total'], len(cases))
                        self.assertEqual(result['effective'], config)
                        self.assertEqual(result['case_digest'], expected_digest)
                        details = result['details']
                        self.assertEqual(details['features'], model.FEATURES)
                        self.assertEqual(details['classes'], model.CLASSES)
                        self.assertEqual(details['packed_bytes'], PACKED_BYTES[precision])
                        self.assertTrue(details['quantization_verified'])
                        self.assertEqual(details['engine'], engine)
                        self.assertEqual(details['batch'], batch)
                        self.assertEqual(details['context'], 64)
                        self.assertEqual(details['memory'], 'stream')
                        self.assertEqual(details['cache_hits'], 0)
                        self.assertEqual(details['cache_entries'], 0)

    def _verify_each_case_winner(self, manifest, split, expected_winners, config):
        original_cases = manifest['cases'][split]
        for index, expected in enumerate(expected_winners):
            for candidate in range(model.CLASSES):
                varied = copy.deepcopy(manifest)
                for j, case in enumerate(varied['cases'][split]):
                    case['label'] = candidate if j == index else expected_winners[j]
                result = model.private_measure(varied, config, split, 29)
                expected_total = len(original_cases) - (0 if candidate == expected else 1)
                with self.subTest(case=index, candidate=candidate):
                    self.assertEqual(result['correct'], expected_total)
                    self.assertEqual(result['total'], len(original_cases))
                    self.assertEqual(result['case_digest'],
                                     _case_digest(varied['cases'][split]))

    def test_common_offset_preserves_margins_winners_and_cpu_parity(self):
        base_manifest, negative_offset, positive_offset = _build_fixture()
        cases = base_manifest['cases']['baseline']
        expected_digest = _case_digest(cases)
        base_weights = base_manifest['weights']
        neg_weights = _apply_offset(base_weights, negative_offset)
        pos_weights = _apply_offset(base_weights, positive_offset)

        base_scores = [_independent_scores(base_weights, c['tokens']) for c in cases]
        expected_winners = [_first_max(row) for row in base_scores]
        self.assertEqual([c['label'] for c in cases], expected_winners)

        flipped_pos_to_neg = []
        flipped_neg_to_pos = []
        for label, shifted_weights, offset in (
            ('negative', neg_weights, negative_offset),
            ('positive', pos_weights, positive_offset),
        ):
            shifted_manifest = self._manifest_with_weights(base_manifest, shifted_weights)
            for idx, case in enumerate(cases):
                before = base_scores[idx]
                after = _independent_scores(shifted_weights, case['tokens'])
                delta = sum(offset[t] for t in case['tokens'])
                self.assertEqual(after, [v + delta for v in before])
                self.assertEqual(_pairwise_margins(after), _pairwise_margins(before))
                self.assertEqual(_first_max(after), expected_winners[idx])
                winner = expected_winners[idx]
                if before[winner] > 0 and after[winner] < 0:
                    flipped_pos_to_neg.append((label, idx))
                if before[winner] < 0 and after[winner] > 0:
                    flipped_neg_to_pos.append((label, idx))

            with self.subTest(offset=label):
                self._assert_cpu_matrix(shifted_manifest, 'baseline',
                                        len(cases), expected_digest)

        self.assertTrue(flipped_pos_to_neg)
        self.assertTrue(flipped_neg_to_pos)
        self._assert_cpu_matrix(base_manifest, 'baseline', len(cases), expected_digest)

        # Verify each case's first maximum by varying labels in separate calls.
        base_config, _ = model.private_plan(base_manifest)
        self._verify_each_case_winner(base_manifest, 'baseline', expected_winners,
                                      {**base_config, 'engine': 'dense',
                                       'precision': 'i16', 'batch': 32})
        neg_manifest = self._manifest_with_weights(base_manifest, neg_weights)
        self._verify_each_case_winner(neg_manifest, 'baseline', expected_winners,
                                      {**base_config, 'engine': 'sparse',
                                       'precision': 'int4', 'batch': 1})

        # Deliberately wrong labels must fail scoring across base and shifted views.
        wrong_manifest = copy.deepcopy(neg_manifest)
        for case, winner in zip(wrong_manifest['cases']['baseline'], expected_winners):
            case['label'] = _wrong_label(winner)
        self.assertNotEqual(_case_digest(wrong_manifest['cases']['baseline']), expected_digest)
        self._assert_cpu_matrix(wrong_manifest, 'baseline', 0,
                                _case_digest(wrong_manifest['cases']['baseline']))

    def test_single_class_control_flips_expected_winner(self):
        base_manifest, negative_offset, _ = _build_fixture()
        shifted_weights = _apply_offset(base_manifest['weights'], negative_offset)
        shifted_manifest = self._manifest_with_weights(base_manifest, shifted_weights)
        cases = shifted_manifest['cases']['baseline']
        expected_digest = _case_digest(cases)
        base_config, _ = model.private_plan(shifted_manifest)

        control_weights = copy.deepcopy(shifted_weights)
        # Only class 2 changes at feature 0: -3 -> +1 flips case [0] from class 1 to class 2.
        control_weights[2][0] = 1
        for c in range(model.CLASSES):
            if c != 2:
                self.assertEqual(control_weights[c], shifted_weights[c])

        before_scores = _independent_scores(shifted_weights, cases[0]['tokens'])
        after_scores = _independent_scores(control_weights, cases[0]['tokens'])
        self.assertEqual(_first_max(before_scores), 1)
        self.assertEqual(_first_max(after_scores), 2)
        self.assertNotEqual(_pairwise_margins(after_scores), _pairwise_margins(before_scores))

        control_manifest = self._manifest_with_weights(shifted_manifest, control_weights)
        self._assert_cpu_matrix(control_manifest, 'baseline', len(cases) - 1,
                                expected_digest)

        updated_winners = [_first_max(_independent_scores(control_weights, c['tokens']))
                           for c in cases]
        self.assertEqual(updated_winners[0], 2)
        self._verify_each_case_winner(control_manifest, 'baseline', updated_winners,
                                      {**base_config, 'engine': 'dense',
                                       'precision': 'int8', 'batch': 1})

    def test_shifted_row_outside_manifest_range_fails_before_scoring(self):
        base_manifest, negative_offset, positive_offset = _build_fixture()
        base_config, _ = model.private_plan(base_manifest)

        too_high = _apply_offset(base_manifest['weights'], positive_offset)
        too_high[1][3] = 8
        too_low = _apply_offset(base_manifest['weights'], negative_offset)
        too_low[3][2] = -8

        for label, bad_weights in (('above_max', too_high), ('below_min', too_low)):
            bad_manifest = self._manifest_with_weights(base_manifest, bad_weights)
            with self.subTest(bound=label):
                with self.assertRaises(ValueError):
                    model.private_plan(bad_manifest)
                with patch.object(model, '_run') as run:
                    with self.assertRaises(ValueError):
                        model.private_measure(bad_manifest, base_config, 'baseline', 17)
                    run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
