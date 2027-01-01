"""CPU regression tests for model.private_plan and model.private_measure."""

import copy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts' / 'model.py'
spec = importlib.util.spec_from_file_location('device_lab_model_linear_context', PATH)
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)

MAX_INDEX = model.FEATURES - 1
CONTEXT_LIMIT = 64


def _independent_scores(weights, tokens):
    """Score tokens directly against the original signed weights."""
    totals = [0] * model.CLASSES
    for token in tokens:
        for label in range(model.CLASSES):
            totals[label] += weights[label][token]
    return totals


def _independent_winner(weights, tokens):
    totals = _independent_scores(weights, tokens)
    return max(range(model.CLASSES), key=lambda label: totals[label])


def _independent_digest(cases):
    encoded = json.dumps(cases, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return sha256(encoded).hexdigest()


def _build_weights():
    weights = [[0] * model.FEATURES for _ in range(model.CLASSES)]
    # Small per-class prefix signals (+1 on the target class).
    for label in range(model.CLASSES):
        weights[label][label] = 1
    # Repeated-feature discriminators (+2 on label, -1 on next label).
    for label in range(model.CLASSES):
        weights[label][4 + label] = 2
        weights[(label + 1) % model.CLASSES][4 + label] = -1
    # Decisive single-token flip weights (+7 on target, -7 on all others).
    flip_features = (10, 11, 12, MAX_INDEX)
    for target, feature in enumerate(flip_features):
        for label in range(model.CLASSES):
            weights[label][feature] = 7 if label == target else -7
    # Secondary negative-and-positive column near the upper index boundary.
    weights[0][MAX_INDEX - 1] = -3
    weights[1][MAX_INDEX - 1] = 4
    weights[2][MAX_INDEX - 1] = -2
    weights[3][MAX_INDEX - 1] = 1
    return weights


def _flip_case(weights, prefix_label, final_token, filler_id, repeats=5):
    """Construct a 64-token case whose first 63 tokens favor prefix_label
    and whose final token flips the winner to another label."""
    # Prefix holds repeated signal tokens plus neutral filler (weight 0).
    # One unique filler id keeps every sequence distinct across groups.
    repeated_neutral = 100
    tokens = ([prefix_label] * repeats + [filler_id]
              + [repeated_neutral] * (CONTEXT_LIMIT - 1 - repeats - 1)
              + [final_token])
    assert len(tokens) == CONTEXT_LIMIT
    assert _independent_winner(weights, tokens[:CONTEXT_LIMIT - 1]) == prefix_label
    winner = _independent_winner(weights, tokens)
    assert winner != prefix_label
    return {'tokens': tokens, 'label': winner}


def _build_manifest():
    weights = _build_weights()
    flip_features = (10, 11, 12, MAX_INDEX)

    # 34 baseline cases -> with batch=32, first batch has 32 rows and the
    # partial final batch has 2 rows: a full 64-token flip case beside a short case.
    baseline = []
    for i in range(32):
        prefix_label = i % model.CLASSES
        final_token = flip_features[(prefix_label + 1) % model.CLASSES]
        repeats = 3 + (i % 4)
        baseline.append(_flip_case(weights, prefix_label, final_token, 200 + i, repeats=repeats))
    # Final partial batch: full-length 64-token row using MAX_INDEX beside a short row.
    baseline.append(_flip_case(weights, 0, MAX_INDEX, 250, repeats=5))
    baseline.append({'tokens': [5, 5, MAX_INDEX - 1], 'label': _independent_winner(weights, [5, 5, MAX_INDEX - 1])})

    dev = [
        _flip_case(weights, 1, MAX_INDEX, 300, repeats=4),
        _flip_case(weights, 2, 10, 301, repeats=6),
        _flip_case(weights, 3, 11, 302, repeats=3),
        {'tokens': [MAX_INDEX], 'label': _independent_winner(weights, [MAX_INDEX])},
        {'tokens': [6, 6, 6], 'label': _independent_winner(weights, [6, 6, 6])},
    ]

    confirm_1 = [
        _flip_case(weights, 0, 12, 400, repeats=5),
        _flip_case(weights, 2, MAX_INDEX, 401, repeats=4),
        {'tokens': [4, 4, 10], 'label': _independent_winner(weights, [4, 4, 10])},
    ]

    return {
        'schema': 'device-lab/linear/1',
        'weights': weights,
        'cases': {
            'baseline': baseline,
            'dev': dev,
            'confirm-1': confirm_1,
        },
    }


class LinearContextRegressionTests(unittest.TestCase):
    def test_last_token_flips_winner_and_groups_are_disjoint(self):
        manifest = _build_manifest()
        weights = manifest['weights']
        groups = manifest['cases']

        # Weight rows are valid, distinct, nonzero, and bounded.
        self.assertEqual(len(weights), model.CLASSES)
        self.assertEqual(len({tuple(row) for row in weights}), model.CLASSES)
        for row in weights:
            self.assertEqual(len(row), model.FEATURES)
            self.assertTrue(any(row))
            self.assertTrue(all(type(v) is int and -7 <= v <= 7 for v in row))

        # Every group has disjoint sequences by sorted token multiset.
        seen = set()
        for split, cases in groups.items():
            for case in cases:
                key = tuple(sorted(case['tokens']))
                self.assertNotIn(key, seen, f'duplicate sequence in {split}')
                seen.add(key)

        # Partial final batch in baseline contains both a full-length row and a short row.
        self.assertEqual(len(groups['baseline']), 34)
        final_batch = groups['baseline'][32:]
        self.assertEqual([len(case['tokens']) for case in final_batch], [64, 3])
        self.assertEqual(final_batch[0]['tokens'][-1], MAX_INDEX)

        # Full-length cases flip winner on token 64 and include repeated indices and MAX_INDEX.
        saw_max_index = False
        saw_repeated = False
        saw_flip = False
        for split, cases in groups.items():
            for case in cases:
                tokens = case['tokens']
                if MAX_INDEX in tokens:
                    saw_max_index = True
                if len(set(tokens)) < len(tokens):
                    saw_repeated = True
                if len(tokens) == CONTEXT_LIMIT:
                    prefix_winner = _independent_winner(weights, tokens[:CONTEXT_LIMIT - 1])
                    full_winner = _independent_winner(weights, tokens)
                    self.assertNotEqual(prefix_winner, full_winner, split)
                    self.assertEqual(case['label'], full_winner, split)
                    saw_flip = True
        self.assertTrue(saw_max_index)
        self.assertTrue(saw_repeated)
        self.assertTrue(saw_flip)

    def test_cpu_engines_precisions_and_batches_match_independent_reference(self):
        manifest = _build_manifest()
        weights = manifest['weights']
        base, space = model.private_plan(manifest)

        # Existing operator context, streaming, and CPU-only defaults stay intact.
        self.assertEqual(base['context'], CONTEXT_LIMIT)
        self.assertEqual(space['context'], [CONTEXT_LIMIT])
        self.assertEqual(base['memory'], 'stream')
        self.assertEqual(space['memory'], ['stream'])
        self.assertEqual(space['engine'], ['dense', 'sparse'])
        self.assertEqual(space['precision'], ['i16', 'int8', 'int4'])
        self.assertEqual(space['batch'], [1, 32])

        splits = ('baseline', 'dev', 'confirm-1')
        expected_digests = {split: _independent_digest(manifest['cases'][split])
                            for split in splits}
        self.assertEqual(len(set(expected_digests.values())), len(splits))

        for split, seed in zip(splits, (17, 29, 43)):
            cases = manifest['cases'][split]
            expected_correct = sum(
                _independent_winner(weights, case['tokens']) == case['label']
                for case in cases
            )
            self.assertEqual(expected_correct, len(cases))
            for engine in space['engine']:
                for precision in space['precision']:
                    for batch in space['batch']:
                        with self.subTest(split=split, engine=engine,
                                          precision=precision, batch=batch):
                            config = {
                                **base,
                                'engine': engine,
                                'precision': precision,
                                'batch': batch,
                            }
                            result = model.private_measure(manifest, config, split, seed)
                            self.assertEqual(result['correct'], expected_correct)
                            self.assertEqual(result['total'], len(cases))
                            self.assertEqual(result['case_digest'], expected_digests[split])
                            self.assertEqual(result['effective'], config)
                            self.assertEqual(result['details']['context'], CONTEXT_LIMIT)
                            self.assertEqual(result['details']['memory'], 'stream')
                            self.assertEqual(result['details']['cache_hits'], 0)
                            self.assertEqual(result['details']['cache_entries'], 0)
                            self.assertTrue(result['details']['quantization_verified'])

    def test_case_digest_depends_on_order_and_wrong_labels_lower_correctness(self):
        manifest = _build_manifest()
        weights = manifest['weights']
        base, _ = model.private_plan(manifest)

        # Reordering baseline changes the ordered case digest while preserving exactness.
        reordered = copy.deepcopy(manifest)
        reordered['cases']['baseline'] = list(reversed(reordered['cases']['baseline']))
        original_result = model.private_measure(manifest, base, 'baseline', 17)
        reordered_result = model.private_measure(reordered, base, 'baseline', 17)
        self.assertEqual(reordered_result['correct'], original_result['correct'])
        self.assertNotEqual(reordered_result['case_digest'], original_result['case_digest'])
        self.assertEqual(reordered_result['case_digest'],
                         _independent_digest(reordered['cases']['baseline']))

        # Wrong-label control: label every 64-token case with its prefix-63 winner,
        # and shift every short case to a different class.
        wrong = copy.deepcopy(manifest)
        for case in wrong['cases']['baseline']:
            tokens = case['tokens']
            if len(tokens) == CONTEXT_LIMIT:
                case['label'] = _independent_winner(weights, tokens[:CONTEXT_LIMIT - 1])
            else:
                case['label'] = (case['label'] + 1) % model.CLASSES
        wrong_result = model.private_measure(wrong, base, 'baseline', 17)
        self.assertEqual(wrong_result['correct'], 0)
        self.assertEqual(wrong_result['total'], len(wrong['cases']['baseline']))
        self.assertNotEqual(wrong_result['case_digest'], original_result['case_digest'])
        self.assertEqual(wrong_result['case_digest'],
                         _independent_digest(wrong['cases']['baseline']))

    def test_65th_token_in_unselected_group_invalidates_before_scoring(self):
        manifest = _build_manifest()
        base, _ = model.private_plan(manifest)

        bad = copy.deepcopy(manifest)
        bad['cases']['confirm-2'] = [{'tokens': [500] * 65, 'label': 0}]
        bad_before = copy.deepcopy(bad)

        with self.assertRaises(ValueError):
            model.private_plan(bad)

        with patch.object(model, '_run') as run, \
                patch.object(model, '_pack') as pack, \
                patch.object(model, 'Counter') as counter:
            with self.assertRaises(ValueError):
                model.private_measure(bad, base, 'baseline', 17)
        run.assert_not_called()
        pack.assert_not_called()
        counter.assert_not_called()
        self.assertEqual(bad, bad_before)

    def test_context_and_streaming_restrictions_are_enforced(self):
        manifest = _build_manifest()
        base, _ = model.private_plan(manifest)

        for override in ({'context': 16}, {'context': 32}, {'memory': 'cached'}):
            with self.subTest(override=override):
                with patch.object(model, '_run') as run:
                    with self.assertRaises(ValueError):
                        model.private_measure(manifest, {**base, **override}, 'baseline', 17)
                run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
