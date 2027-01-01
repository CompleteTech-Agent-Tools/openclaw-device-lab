import importlib.util
import copy
from pathlib import Path
import unittest
import sys
from types import SimpleNamespace
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts' / 'model.py'
spec = importlib.util.spec_from_file_location('device_lab_model', PATH)
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)


class ModelTests(unittest.TestCase):
    def test_generated_cases_have_fresh_effective_inputs_and_ordered_digests(self):
        from collections import Counter
        from hashlib import sha256
        import json

        contexts = (16, 32, 64)
        splits = ('baseline', 'dev', 'confirm-1', 'confirm-2', 'confirm-3')
        seeds = (17, 29, 43)

        def visible(case, context):
            counts = Counter()
            for token in case['text'].split()[:context]:
                if token.startswith('t') and token[1:].isdigit():
                    index = int(token[1:])
                    if 0 <= index < model.FEATURES:
                        counts[index] += 1
            return tuple(sorted(counts.items()))

        def independent_digest(cases):
            encoded = json.dumps(cases, sort_keys=True,
                                 separators=(',', ':')).encode('utf-8')
            return sha256(encoded).hexdigest()

        cohorts = {}
        for split in splits:
            for seed in seeds:
                with self.subTest(split=split, seed=seed):
                    cases = model._cases(split, seed)
                    self.assertEqual(cases, model._cases(split, seed))
                    self.assertEqual(len(cases), model.CASES)
                    self.assertEqual([case['label'] for case in cases],
                                     [i % model.CLASSES for i in range(model.CASES)])

                    # The class's four signal IDs are all present in the
                    # supported prefix, and no distractor is a class signal.
                    for case in cases:
                        words = case['text'].split()
                        label = case['label']
                        self.assertEqual(len(words), 65)
                        self.assertTrue(words[-1].startswith('case-'))
                        self.assertTrue(all(not word.startswith('case-')
                                            for word in words[:64]))
                        ids = [int(word[1:]) for word in words[:64]]
                        signal_range = set(range(label * 8, label * 8 + 8))
                        self.assertEqual(sum(token in signal_range for token in ids[:4]), 4)
                        self.assertTrue(all(token not in signal_range for token in ids[4:]))
                        self.assertTrue(all(32 <= token < model.FEATURES
                                            for token in ids[4:]))

                    vectors = {context: [visible(case, context) for case in cases]
                               for context in contexts}
                    for context, rows in vectors.items():
                        # Templates repeat within a cohort and therefore retain
                        # valid shared feature vectors despite unique names.
                        self.assertLess(len(set(rows)), len(rows))
                        self.assertEqual(len(set(rows)), 32)

                    config = {'engine': 'dense', 'precision': 'i16',
                              'context': 64, 'memory': 'stream', 'batch': 32}
                    measured = model.measure(config, split, seed)
                    self.assertEqual(measured['case_digest'], independent_digest(cases))
                    self.assertEqual(measured['total'], len(cases))
                    cohorts[(split, seed)] = vectors

        # Every distinct cohort has fresh visible inputs at every supported
        # context; identifiers live at word 65 and cannot cause that result.
        for context in contexts:
            representatives = [set(cohorts[key][context]) for key in cohorts]
            for left in range(len(representatives)):
                for right in range(left + 1, len(representatives)):
                    self.assertTrue(representatives[left].isdisjoint(representatives[right]),
                                    (context, left, right))

        # Prove the overlap assertion rejects cohorts whose only difference is
        # a fresh case name beyond every supported window.
        negative = [
            [{'text': 't1 t2 t3 t4 t5 case-a-' + str(i), 'label': i % 4}
             for i in range(8)],
            [{'text': 't1 t2 t3 t4 t5 case-b-' + str(i), 'label': i % 4}
             for i in range(8)],
        ]
        for context in contexts:
            left = {visible(case, context) for case in negative[0]}
            right = {visible(case, context) for case in negative[1]}
            self.assertFalse(left.isdisjoint(right))

    def test_packing_known_signed_weights_and_row_boundary_nibbles(self):
        weights = [[0] * model.FEATURES for _ in range(model.CLASSES)]
        known = {0: -1, 1: 2, 1023: -3, 1024: 5, 1025: 7,
                 1026: -8, 4095: -1}
        for index, value in known.items():
            weights[index // model.FEATURES][index % model.FEATURES] = value

        expected_i16 = bytearray(model.CLASSES * model.FEATURES * 2)
        for index, pair in {0: (0xff, 0xff), 1: (0x02, 0x00),
                            1023: (0xfd, 0xff), 1024: (0x05, 0x00),
                            1025: (0x07, 0x00), 1026: (0xf8, 0xff),
                            4095: (0xff, 0xff)}.items():
            expected_i16[index * 2:index * 2 + 2] = bytes(pair)
        expected_i8 = bytearray(model.CLASSES * model.FEATURES)
        for index, value in {0: 0xff, 1: 0x02, 1023: 0xfd, 1024: 0x05,
                             1025: 0x07, 1026: 0xf8, 4095: 0xff}.items():
            expected_i8[index] = value
        expected_i4 = bytearray(model.CLASSES * model.FEATURES // 2)
        for index, value in {0: 0x2f, 511: 0xd0, 512: 0x75, 513: 0x08,
                             2047: 0xf0}.items():
            expected_i4[index] = value

        for precision, expected in (('i16', bytes(expected_i16)),
                                    ('int8', bytes(expected_i8)),
                                    ('int4', bytes(expected_i4))):
            with self.subTest(precision=precision):
                packed = model._pack(weights, precision)
                self.assertEqual(packed, expected)
                self.assertEqual(model._unpack(expected, precision), weights)

    def test_unpack_rejects_short_and_extended_buffers_for_each_precision(self):
        for precision, size in (('i16', 2 * model.CLASSES * model.FEATURES),
                                ('int8', model.CLASSES * model.FEATURES),
                                ('int4', model.CLASSES * model.FEATURES // 2)):
            for data in (bytes(size - 1), bytes(size + 1)):
                with self.subTest(precision=precision, size=len(data)):
                    with self.assertRaises(ValueError):
                        model._unpack(data, precision)

    def test_truncated_pack_stops_cpu_measurement_before_scoring(self):
        base, _ = model.plan()
        pack = model._pack
        with patch.object(model, '_pack', side_effect=lambda weights, precision:
                          pack(weights, precision)[:-1]), \
                patch.object(model, '_features') as features:
            with self.assertRaises(ValueError):
                model.measure(base, 'dev', 17)
        features.assert_not_called()

    def test_same_size_corrupt_packs_refuse_generated_and_operator_measurements(self):
        base, _ = model.plan()
        weights = [[0] * model.FEATURES for _ in range(model.CLASSES)]
        for label in range(model.CLASSES):
            weights[label][label] = 7
            weights[label][50 + label] = -7
        # Feature 900 is not present in any operator case. Changing it must
        # still invalidate the packed matrix before a seemingly good score.
        weights[0][900] = 1
        manifest = {
            'schema': 'device-lab/linear/1',
            'weights': weights,
            'cases': {
                'baseline': [{'tokens': [0], 'label': 0},
                             {'tokens': [1, 1], 'label': 1}],
                'dev': [{'tokens': [2, 2], 'label': 2}],
            },
        }
        manifest_before = copy.deepcopy(manifest)
        generated_weights_before = copy.deepcopy(model._train())
        operator_base, _ = model.private_plan(manifest)
        original_pack = model._pack

        def damaged_packer(weights_to_pack, precision):
            packed = bytearray(original_pack(weights_to_pack, precision))
            # Each precision changes a scored entry and the unused feature;
            # int4 additionally changes the high nibble immediately before
            # the class 0/1 row boundary and the first value across it.
            if precision == 'i16':
                offsets = (0, 900 * 2, model.FEATURES * 2)
                masks = (1, 1, 1)
            elif precision == 'int8':
                offsets = (0, 900, model.FEATURES)
                masks = (1, 1, 1)
            else:
                offsets = (0, 900 // 2, 1023 // 2, 1024 // 2)
                masks = (0x01, 0x01, 0x10, 0x01)
            expected_size = {'i16': 8192, 'int8': 4096, 'int4': 2048}[precision]
            self.assertEqual(len(packed), expected_size)
            original = copy.deepcopy(weights_to_pack)
            for offset, mask in zip(offsets, masks):
                packed[offset] ^= mask
            corrupted = bytes(packed)
            decoded = model._unpack(corrupted, precision)
            self.assertNotEqual(decoded, original)
            self.assertEqual(len(corrupted), expected_size)
            return corrupted

        for engine in ('dense', 'sparse'):
            config = {**base, 'engine': engine}
            operator_config = {**operator_base, 'engine': engine}
            for precision in ('i16', 'int8', 'int4'):
                with self.subTest(engine=engine, precision=precision, workload='generated'):
                    with patch.object(model, '_pack', side_effect=damaged_packer), \
                            patch.object(model, '_features') as features:
                        with self.assertRaisesRegex(ValueError, 'quantization changed'):
                            model.measure({**config, 'precision': precision}, 'dev', 17)
                    features.assert_not_called()
                    self.assertEqual(model._train(), generated_weights_before)
                    result = model.measure({**config, 'precision': precision}, 'dev', 17)
                    self.assertTrue(result['details']['quantization_verified'])

                with self.subTest(engine=engine, precision=precision, workload='operator'):
                    with patch.object(model, '_pack', side_effect=damaged_packer), \
                            patch.object(model, 'Counter') as feature_counts:
                        with self.assertRaisesRegex(ValueError, 'quantization changed'):
                            model.private_measure(
                                manifest, {**operator_config, 'precision': precision},
                                'baseline', 17)
                    feature_counts.assert_not_called()
                    self.assertEqual(manifest, manifest_before)
                    result = model.private_measure(
                        manifest, {**operator_config, 'precision': precision},
                        'baseline', 17)
                    self.assertTrue(result['details']['quantization_verified'])

    def test_engines_and_quantization_agree(self):
        base, axes = model.plan()
        self.assertEqual(axes['engine'], ['dense', 'sparse'])
        self.assertEqual(model.plan(cuda=True)[1]['engine'][-2:], ['cuda-64', 'cuda-128'])
        self.assertEqual(model.plan(rocm=True)[1]['engine'],
                         ['dense', 'sparse', 'rocm-64', 'rocm-128'])
        self.assertEqual(model.plan(cuda=True, rocm=True)[1]['engine'][-4:],
                         ['cuda-64', 'cuda-128', 'rocm-64', 'rocm-128'])
        reference = model.measure(base, 'dev', 17)
        for engine in axes['engine']:
            for precision in axes['precision']:
                with self.subTest(engine=engine, precision=precision):
                    config = {**base, 'engine': engine, 'precision': precision}
                    result = model.measure(config, 'dev', 17)
                    self.assertEqual(result['correct'], result['total'])
                    self.assertEqual(result['case_digest'], reference['case_digest'])
                    self.assertEqual(result['effective'], config)
                    self.assertTrue(result['details']['quantization_verified'])
        weights = model._train()
        for precision, size in [('i16', 8192), ('int8', 4096), ('int4', 2048)]:
            packed = model._pack(weights, precision)
            self.assertEqual(len(packed), size)
            self.assertEqual(model._unpack(packed, precision), weights)

    def test_context_memory_uses_selected_prefix_and_resets_per_measurement(self):
        base, _ = model.plan()
        shared = ['t0'] * 4 + ['t1'] * 4 + ['t2'] * 8
        cases = []
        for label, start, prefix, suffixes in (
                (0, 0, shared, (['t3'] * 48, ['t4'] * 48,
                                ['t3'] * 16 + ['t5'] * 32, ['t3'] * 16 + ['t5'] * 32)),
                (1, 8, ['t8'] * 4 + ['t9'] * 4 + ['t10'] * 8,
                 (['t11'] * 48, ['t12'] * 48, ['t11'] * 16 + ['t13'] * 32,
                  ['t11'] * 16 + ['t14'] * 32))):
            for offset, suffix in enumerate(suffixes):
                text = ' '.join([*prefix, *suffix, 't' + str(start + offset)])
                cases.append({'text': text, 'label': label})
        # Repeat the same cohort so a repeated prefix also appears after the
        # 32-row batch boundary.
        cases *= 8
        weights = model._train()
        def expected_correct(context):
            correct = 0
            for case in cases:
                features = {}
                for token in case['text'].split()[:context]:
                    if token.startswith('t') and token[1:].isdigit():
                        index = int(token[1:])
                        features[index] = features.get(index, 0) + 1
                scores = [sum(weights[c][i] * n for i, n in features.items())
                          for c in range(model.CLASSES)]
                correct += max(range(model.CLASSES), key=lambda c: scores[c]) == case['label']
            return correct

        def visible_prefix_hits(context):
            prefixes = [tuple(case['text'].split()[:context]) for case in cases]
            return len(prefixes) - len(set(prefixes))

        def expected_digest():
            from hashlib import sha256
            import json
            return sha256(json.dumps(cases, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

        for engine in ('dense', 'sparse'):
            for context in (16, 32, 64):
                for memory in ('cached', 'stream'):
                    calls = []
                    original = model._features
                    def wrapped(text, selected_context):
                        calls.append((text, selected_context))
                        return original(text, selected_context)
                    config = {**base, 'engine': engine, 'context': context,
                              'memory': memory, 'batch': 32}
                    with patch.object(model, '_cases', return_value=cases), \
                         patch.object(model, '_features', side_effect=wrapped):
                        result = model.measure(config, 'baseline', 17)
                    expected_hits = visible_prefix_hits(context) if memory == 'cached' else 0
                    expected_work = len(cases) - expected_hits
                    self.assertEqual(len(calls), expected_work)
                    self.assertTrue(all(selected_context == context
                                        for _, selected_context in calls))
                    self.assertEqual(result['details']['cache_hits'], expected_hits)
                    self.assertEqual(result['details']['cache_entries'],
                                     len(set(tuple(case['text'].split()[:context]) for case in cases))
                                     if memory == 'cached' else 0)
                    self.assertEqual(result['correct'], expected_correct(context))
                    self.assertEqual(result['total'], len(cases))
                    self.assertEqual(result['case_digest'], expected_digest())

        # Repeating the same configuration starts empty again; changing context
        # changes the key and does not reuse the preceding measurement's cache.
        for context in (16, 64, 16):
            calls = []
            original = model._features
            def wrapped(text, selected_context):
                calls.append(text)
                return original(text, selected_context)
            with patch.object(model, '_cases', return_value=cases), \
                 patch.object(model, '_features', side_effect=wrapped):
                result = model.measure({**base, 'memory': 'cached', 'context': context,
                                        'batch': 32}, 'baseline', 17)
            self.assertEqual(len(calls), len(set(tuple(c['text'].split()[:context])
                                                  for c in cases)))
            self.assertEqual(result['details']['cache_hits'], visible_prefix_hits(context))

        splits = [model._cases(split, 29) for split in ('baseline', 'dev', 'confirm-1', 'confirm-2')]
        self.assertEqual(len({case['text'] for batch in splits for case in batch}), 4 * model.CASES)
        self.assertEqual(len({model.measure({**base, 'engine': 'sparse'}, split, 29)['case_digest']
                              for split in ('baseline', 'dev', 'confirm-1', 'confirm-2')}), 4)
        self.assertNotEqual(model._features(splits[0][0]['text'], 16),
                            model._features(splits[0][0]['text'], 64))
        with self.assertRaises(ValueError):
            model._features('t1 t2 t3 t4', 3)

    def test_fake_cuda_batches(self):
        calls = []
        def score(weights, rows, variant):
            calls.append(len(rows))
            result = [[sum(a * b for a, b in zip(row, weight)) for weight in weights]
                      for row in rows]
            return result, {'backend': 'cuda', 'variant': variant, 'dispatches': 1,
                            'synchronized': True, 'block_size': 64, 'elapsed_ns': len(calls),
                            'free_bytes_before': 1024 * 1024 * 1024 - len(calls),
                            'total_bytes': 2 * 1024 * 1024 * 1024,
                            'workspace_bytes': len(rows), 'reserve_bytes': 768 * 1024 * 1024,
                            'parity_verified': True}
        base, _ = model.plan()
        config = {**base, 'engine': 'cuda-64', 'batch': 32}
        with patch.dict(sys.modules, {'kernels': SimpleNamespace(score=score)}):
            result = model.measure(config, 'confirm-1', 101)
        self.assertEqual(result['correct'], result['total'])
        self.assertEqual(result['details']['kernel_dispatches'], 8)
        self.assertEqual(result['details']['kernel_elapsed_ns'], sum(range(1, 9)))
        self.assertEqual(result['details']['kernel_free_bytes_before'], 1024 * 1024 * 1024 - 8)
        self.assertEqual(result['details']['kernel_workspace_bytes'], 32)
        kernel_fields = {'backend', 'variant', 'dispatches', 'synchronized', 'block_size',
                         'elapsed_ns', 'free_bytes_before', 'total_bytes', 'workspace_bytes',
                         'reserve_bytes', 'parity_verified'}
        self.assertEqual({key.removeprefix('kernel_') for key in result['details']
                          if key.startswith('kernel_')}, kernel_fields)

    def test_kernel_details_reject_extra_fields_on_every_batch(self):
        sentinel = 'private-kernel-sentinel-7f31'
        weights = [[0] * model.FEATURES for _ in range(model.CLASSES)]
        for i, row in enumerate(weights):
            row[i] = 1
        operator_manifest = {
            'schema': 'device-lab/linear/1', 'weights': weights,
            'cases': {'baseline': [{'tokens': [i], 'label': 0} for i in range(65)],
                      'dev': [{'tokens': [100], 'label': 0}]}}
        base, _ = model.plan()
        private_base, _ = model.private_plan(operator_manifest, cuda=True)

        def run_with_extra(input_kind, bad_batch):
            calls = []

            def score(score_weights, rows, variant):
                calls.append(len(calls) + 1)
                result = [[sum(a * b for a, b in zip(row, weight))
                           for weight in score_weights] for row in rows]
                backend, block = variant.split('-')
                proof = {'backend': backend, 'variant': variant, 'dispatches': 1,
                         'synchronized': True, 'block_size': int(block), 'elapsed_ns': 1,
                         'free_bytes_before': 1024 * 1024 * 1024,
                         'total_bytes': 2 * 1024 * 1024 * 1024,
                         'workspace_bytes': len(rows), 'reserve_bytes': 768 * 1024 * 1024,
                         'parity_verified': True}
                if calls[-1] == bad_batch:
                    extra = {1: ('note', sentinel), 2: ('unexpected_count', 9),
                             3: ('unexpected_flag', True)}[bad_batch]
                    proof[extra[0]] = extra[1]
                return result, proof

            with patch.dict(sys.modules, {'kernels': SimpleNamespace(score=score)}):
                if input_kind == 'generated':
                    model.measure({**base, 'engine': 'cuda-64', 'batch': 32}, 'dev', 17)
                else:
                    model.private_measure(operator_manifest,
                                          {**private_base, 'engine': 'cuda-64', 'batch': 32},
                                          'baseline', 17)

        for input_kind in ('generated', 'operator'):
            for bad_batch in (1, 2, 3):
                with self.subTest(input_kind=input_kind, bad_batch=bad_batch):
                    with self.assertRaises(ValueError) as raised:
                        run_with_extra(input_kind, bad_batch)
                    self.assertNotIn(sentinel, str(raised.exception))

    def test_operator_cuda_batches_export_only_expected_details(self):
        weights = [[0] * model.FEATURES for _ in range(model.CLASSES)]
        for i, row in enumerate(weights):
            row[i] = 1
        manifest = {'schema': 'device-lab/linear/1', 'weights': weights,
                    'cases': {'baseline': [{'tokens': [i], 'label': 0}
                                           for i in range(65)],
                              'dev': [{'tokens': [100], 'label': 0}]}}
        calls = []

        def score(score_weights, rows, variant):
            calls.append(len(rows))
            backend, block = variant.split('-')
            return ([[0] * model.CLASSES for _ in rows],
                    {'backend': backend, 'variant': variant, 'dispatches': 1,
                     'synchronized': True, 'block_size': int(block), 'elapsed_ns': len(calls),
                     'free_bytes_before': 1024 * 1024 * 1024,
                     'total_bytes': 2 * 1024 * 1024 * 1024,
                     'workspace_bytes': len(rows), 'reserve_bytes': 768 * 1024 * 1024,
                     'parity_verified': True})

        base, _ = model.private_plan(manifest, cuda=True)
        with patch.dict(sys.modules, {'kernels': SimpleNamespace(score=score)}):
            result = model.private_measure(manifest, {**base, 'engine': 'cuda-64', 'batch': 32},
                                           'baseline', 17)
        self.assertEqual(calls, [32, 32, 1])
        self.assertEqual(result['details']['kernel_dispatches'], 3)
        self.assertEqual(result['details']['kernel_elapsed_ns'], 6)
        self.assertEqual(result['details']['kernel_workspace_bytes'], 32)
        expected = {'kernel_backend', 'kernel_variant', 'kernel_dispatches',
                    'kernel_synchronized', 'kernel_block_size', 'kernel_elapsed_ns',
                    'kernel_free_bytes_before', 'kernel_total_bytes',
                    'kernel_workspace_bytes', 'kernel_reserve_bytes',
                    'kernel_parity_verified'}
        self.assertEqual({key for key in result['details'] if key.startswith('kernel_')}, expected)

    def test_fake_rocm_and_mismatched_proof(self):
        calls = []
        corrupt = {}
        def score(weights, rows, variant):
            calls.append(variant)
            result = [[sum(a * b for a, b in zip(row, weight)) for weight in weights]
                      for row in rows]
            backend, block = variant.split('-')
            proof = {'backend': backend, 'variant': variant, 'dispatches': 1,
                     'synchronized': True, 'block_size': int(block), 'elapsed_ns': 2,
                     'free_bytes_before': 1024 * 1024 * 1024,
                     'total_bytes': 2 * 1024 * 1024 * 1024,
                     'workspace_bytes': len(rows), 'reserve_bytes': 768 * 1024 * 1024,
                     'parity_verified': True}
            if len(calls) == 2:
                proof.update(corrupt)
            return result, proof
        base, _ = model.plan()
        with patch.dict(sys.modules, {'kernels': SimpleNamespace(score=score)}):
            for engine in ('rocm-64', 'rocm-128'):
                calls.clear()
                result = model.measure({**base, 'engine': engine}, 'dev', 17)
                self.assertEqual(result['correct'], result['total'])
                self.assertEqual(calls, [engine] * 8)
                self.assertEqual(result['details']['kernel_backend'], 'rocm')
                self.assertEqual(result['details']['kernel_dispatches'], 8)
                self.assertEqual(result['details']['kernel_elapsed_ns'], 16)
            for engine, bad in [('rocm-64', {'backend': 'cuda'}),
                                ('cuda-64', {'backend': 'rocm'}),
                                ('rocm-64', {'variant': 'cuda-64'}),
                                ('rocm-128', {'block_size': 64}),
                                ('rocm-64', {'parity_verified': False}),
                                ('rocm-64', {'dispatches': 0}),
                                ('rocm-64', {'reserve_bytes': 0}),
                                ('rocm-64', {'free_bytes_before': 768 * 1024 * 1024})]:
                calls.clear()
                corrupt.clear()
                corrupt.update(bad)
                with self.subTest(engine=engine, bad=bad), self.assertRaises(ValueError):
                    model.measure({**base, 'engine': engine}, 'dev', 17)
                self.assertEqual(len(calls), 2)

    def test_operator_model(self):
        weights = [[0] * model.FEATURES for _ in range(4)]
        for i, row in enumerate(weights):
            row[i] = 7
            row[50 + i] = -7
        manifest = {'schema': 'device-lab/linear/1', 'weights': weights,
                    'cases': {'baseline': [{'tokens': [0], 'label': 0},
                                           {'tokens': [1, 1], 'label': 1}],
                              'dev': [{'tokens': [2] * 63 + [3], 'label': 2}],
                              'confirm-1': [{'tokens': [3], 'label': 3}]}}
        base, space = model.private_plan(manifest)
        self.assertEqual(base['context'], 64)
        self.assertEqual(space['context'], [64])
        self.assertEqual(space['memory'], ['stream'])
        self.assertNotIn('cuda-64', space['engine'])
        self.assertIn('cuda-64', model.private_plan(manifest, cuda=True)[1]['engine'])
        self.assertIn('rocm-64', model.private_plan(manifest, rocm=True)[1]['engine'])
        reference = model.private_measure(manifest, base, 'baseline', 17)
        self.assertEqual(reference['correct'], 2)
        for engine in ('dense', 'sparse'):
            for precision in ('i16', 'int8', 'int4'):
                result = model.private_measure(manifest, {**base, 'engine': engine,
                                                          'precision': precision}, 'baseline', 29)
                self.assertEqual(result['correct'], 2)
                self.assertEqual(result['case_digest'], reference['case_digest'])
        self.assertEqual(model.private_measure(manifest, base, 'dev', 17)['correct'], 1)
        self.assertEqual(model.private_measure(manifest, base, 'confirm-1', 101)['correct'], 1)
        for changes in ({'context': 32}, {'memory': 'cached'}):
            with self.assertRaises(ValueError):
                model.private_measure(manifest, {**base, **changes}, 'baseline', 17)
        with self.assertRaises(ValueError):
            model.private_measure(manifest, base, 'confirm-2', 101)

    def test_private_first_highest_occurrences_and_packing(self):
        # Rows are distinct and nonzero. Each case uses its own feature bag so
        # the expected scores can be calculated directly from these entries.
        weights = [[0] * model.FEATURES for _ in range(model.CLASSES)]
        values = {
            0: (-1, 2, -2, 2),       # tied winner: class 1 beats class 3
            1: (0, 0, 0, 0),         # four-way tie, first index wins
            2: (-1, -2, -3, -4),    # every score is negative; class 0 wins
            3: (0, 3, 1, 0),        # separate case bags
            4: (0, 0, 0, 2),
            5: (0, 2, 0, 0),
            6: (0, 1, 0, 3),        # repeating this token changes the winner
            model.FEATURES - 1: (-1, 2, -2, 2),  # highest supported feature
        }
        for feature, column in values.items():
            for label, value in enumerate(column):
                weights[label][feature] = value
        cases = [
            {'tokens': [model.FEATURES - 1], 'label': 1},
            {'tokens': [1], 'label': 0},
            {'tokens': [2], 'label': 0},
            {'tokens': [3, 4], 'label': 1},
            {'tokens': [5, 6, 6], 'label': 3},
        ]
        manifest = {'schema': 'device-lab/linear/1', 'weights': weights,
                    'cases': {'baseline': cases, 'dev': [
                        {'tokens': [10], 'label': 0}]}}
        base, _ = model.private_plan(manifest)
        expected = [1, 0, 0, 1, 3]
        # These wrong labels make the tie rules observable: selecting the
        # later tied class or ignoring token multiplicity fails the assertions.
        wrong = [3, 1, 2, 3, 1]
        self.assertNotEqual(expected, wrong)
        self.assertEqual([max(range(model.CLASSES), key=lambda c: sum(
            weights[c][token] for token in case['tokens'])) for case in cases], expected)

        reference = model.private_measure(manifest, {**base, 'batch': 32}, 'baseline', 17)
        self.assertEqual(reference['correct'], len(expected))
        self.assertEqual(reference['total'], len(expected))
        deliberately_wrong = copy.deepcopy(manifest)
        for case, label in zip(deliberately_wrong['cases']['baseline'], [0, 3, 1, 3, 1]):
            case['label'] = label
        wrong_result = model.private_measure(deliberately_wrong, {**base, 'batch': 32},
                                             'baseline', 17)
        self.assertEqual(wrong_result['correct'], 0)
        self.assertEqual(wrong_result['total'], len(expected))
        self.assertEqual(reference['case_digest'], model.private_measure(
            manifest, {**base, 'engine': 'sparse', 'precision': 'int4', 'batch': 1},
            'baseline', 101)['case_digest'])
        for engine in ('dense', 'sparse'):
            for precision in ('i16', 'int8', 'int4'):
                result = model.private_measure(manifest, {**base, 'engine': engine,
                                                          'precision': precision,
                                                          'batch': 32}, 'baseline', 29)
                with self.subTest(engine=engine, precision=precision):
                    self.assertEqual(result['correct'], len(expected))
                    self.assertEqual(result['total'], len(expected))
                    self.assertEqual(result['case_digest'], reference['case_digest'])

        # Exercise the signed representation boundaries independently of the
        # manifest's narrower, documented weight range.
        extremes = [[-32768] * model.FEATURES, [32767] * model.FEATURES,
                    [-128] * model.FEATURES, [127] * model.FEATURES]
        for precision, matrix in (('i16', extremes[:2]), ('int8', extremes[2:])):
            padded = matrix + [[0] * model.FEATURES for _ in range(model.CLASSES - len(matrix))]
            self.assertEqual(model._unpack(model._pack(padded, precision), precision), padded)
        nibble = [[-8] * model.FEATURES, [7] * model.FEATURES,
                  [0] * model.FEATURES, [1] * model.FEATURES]
        self.assertEqual(model._unpack(model._pack(nibble, 'int4'), 'int4'), nibble)

    def test_operator_manifest_rejections(self):
        weights = [[0] * model.FEATURES for _ in range(4)]
        for i in range(4):
            weights[i][i] = 1
        valid = {'schema': 'device-lab/linear/1', 'weights': weights,
                 'cases': {'baseline': [{'tokens': [0], 'label': 0}],
                           'dev': [{'tokens': [1], 'label': 1}]}}
        invalid = []
        bad = copy.deepcopy(valid); bad['extra'] = True; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['weights'][0][0] = 8; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['weights'][0][0] = True; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['weights'][1] = bad['weights'][0]; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['cases']['dev'][0]['tokens'] = [0]; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['cases']['baseline'][0]['tokens'] = [0, 1]; bad['cases']['dev'][0]['tokens'] = [1, 0]; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['cases']['dev'][0]['tokens'] = [1] * 65; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['cases']['dev'][0]['tokens'] = [True]; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['cases']['dev'][0]['label'] = True; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['cases'][' dev'] = bad['cases'].pop('dev'); invalid.append(bad)
        bad = copy.deepcopy(valid); bad['cases']['confirm-01'] = [{'tokens': [2], 'label': 2}]; invalid.append(bad)
        for manifest in invalid:
            with self.subTest(manifest=invalid.index(manifest)), self.assertRaises(ValueError):
                model.private_plan(manifest)

    def test_private_manifest_isolation_across_all_groups(self):
        weights = [[0] * model.FEATURES for _ in range(model.CLASSES)]
        for i in range(model.CLASSES):
            weights[i][i] = i + 1
        cases = {
            'baseline': [{'tokens': [0, 0, 1], 'label': 0}],
            'dev': [{'tokens': [2, 2, 3], 'label': 1}],
            'confirm-1': [{'tokens': [4, 4, 5], 'label': 2}],
            'confirm-2': [{'tokens': [4, 5, 5], 'label': 3}],
        }
        manifest = {'schema': 'device-lab/linear/1', 'weights': weights, 'cases': cases}
        base, _ = model.private_plan(manifest)

        # Token order is immaterial to isolation, but repeated-token counts
        # are material. Distinct multiplicities remain valid in each group.
        measured = model.private_measure(manifest, base, 'baseline', 17)
        self.assertEqual(measured['total'], 1)
        long_case = copy.deepcopy(manifest)
        long_case['cases']['confirm-2'] = [{'tokens': [8] * 64, 'label': 3}]
        self.assertEqual(model.private_measure(long_case, base, 'confirm-2', 17)['total'], 1)

        # A reordered copy of a sequence is still a duplicate across groups,
        # including when its label differs.
        for source, destination in (('confirm-1', 'confirm-2'), ('dev', 'confirm-2')):
            bad = copy.deepcopy(manifest)
            bad['cases'][destination] = [
                {'tokens': list(reversed(bad['cases'][source][0]['tokens'])), 'label': 3}]
            with self.subTest(source=source, destination=destination):
                with self.assertRaises(ValueError):
                    model.private_plan(bad)

        duplicate = copy.deepcopy(manifest)
        duplicate['cases']['confirm-2'].append(
            {'tokens': [5, 4, 5], 'label': 0})
        with self.assertRaises(ValueError):
            model.private_plan(duplicate)

        # Both planning and measurement validate every supplied group before
        # execution, even if the malformed group is not the requested split.
        malformed = copy.deepcopy(manifest)
        malformed['cases']['confirm-2'][0]['tokens'] = [8] * 65
        with self.assertRaises(ValueError):
            model.private_plan(malformed)
        with patch.object(model, '_run') as run:
            with self.assertRaises(ValueError):
                model.private_measure(malformed, base, 'baseline', 17)
            run.assert_not_called()

        # An absent confirmation is an error, never a fallback to another
        # supplied confirmation cohort.
        with patch.object(model, '_run') as run:
            with self.assertRaises(ValueError):
                model.private_measure(manifest, base, 'confirm-3', 17)
            run.assert_not_called()

    def test_private_linear_feature_and_class_remapping(self):
        from hashlib import sha256
        import json
        from random import Random

        def independent_digest(cases):
            encoded = json.dumps(cases, sort_keys=True,
                                 separators=(',', ':')).encode('utf-8')
            return sha256(encoded).hexdigest()

        def expected_scores(weights, tokens):
            counts = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            return [
                sum(weights[cls][token] * count for token, count in counts.items())
                for cls in range(model.CLASSES)
            ]

        def first_max_class(scores):
            best = scores[0]
            winner = 0
            for cls in range(1, len(scores)):
                if scores[cls] > best:
                    best = scores[cls]
                    winner = cls
            return winner

        # Explicit columns for packing boundaries, ties, negative-only scores,
        # and token multiplicity.
        reserved = {
            0: (4, -2, 4, -5),       # tie: 0 vs 2
            1: (3, 3, -4, -1),       # tie: 0 vs 1 (same int4 byte as 0)
            2: (-1, -4, -2, -5),     # all negative, unique winner 0
            3: (0, 0, 0, 0),         # four-way tie
            10: (4, 0, -1, 1),       # multiplicity pair A
            11: (-2, 3, 2, -1),      # multiplicity pair B
            510: (2, 5, -3, 5),      # tie: 1 vs 3
            511: (1, -6, 6, 6),      # tie: 2 vs 3 (midpoint boundary left)
            512: (-3, 2, 7, -4),     # unique winner 2 (midpoint boundary right)
            513: (6, 1, -2, 0),      # unique winner 0
            1020: (0, -2, 3, -1),    # unique winner 2
            1021: (5, -1, 2, 5),     # tie: 0 vs 3
            1022: (-2, 4, 1, -3),    # unique winner 1 (last byte low nibble)
            1023: (2, 2, 2, -6),     # three-way tie: 0, 1, 2 (row boundary)
        }
        weights = [[0] * model.FEATURES for _ in range(model.CLASSES)]
        used_columns = set(reserved.values())
        rng = Random(2027)
        for feature in range(model.FEATURES):
            if feature in reserved:
                column = reserved[feature]
            else:
                while True:
                    column = tuple(rng.randrange(-7, 8) for _ in range(model.CLASSES))
                    if column not in used_columns:
                        used_columns.add(column)
                        break
            for cls, value in enumerate(column):
                weights[cls][feature] = value

        # Every column is distinguishable and every class row is distinct.
        columns = [tuple(weights[c][f] for c in range(model.CLASSES))
                   for f in range(model.FEATURES)]
        self.assertEqual(len(set(columns)), model.FEATURES)
        self.assertEqual(len({tuple(row) for row in weights}), model.CLASSES)

        # Build cases covering every feature 0..FEATURES-1, including explicit
        # single-token cases on both sides of packing boundaries and ties.
        boundary_features = [0, 1, 2, 3, 510, 511, 512, 513,
                             1020, 1021, 1022, 1023]
        token_lists = [[f] for f in boundary_features]
        token_lists.extend([[10, 11], [10, 10, 11], [10, 11, 11]])
        covered = {token for tokens in token_lists for token in tokens}
        remaining = [f for f in range(model.FEATURES) if f not in covered]
        for start in range(0, len(remaining), 8):
            token_lists.append(remaining[start:start + 8])
        self.assertEqual({token for tokens in token_lists for token in tokens},
                         set(range(model.FEATURES)))

        def make_cases(weight_matrix, sequences):
            return [{'tokens': list(tokens),
                     'label': first_max_class(expected_scores(weight_matrix, tokens))}
                    for tokens in sequences]

        def with_wrong_labels(cases, delta=1):
            return [{'tokens': list(case['tokens']),
                     'label': (case['label'] + delta) % model.CLASSES}
                    for case in cases]

        def make_manifest(weight_matrix, baseline_cases, dev_tokens):
            dev_case = {
                'tokens': list(dev_tokens),
                'label': first_max_class(expected_scores(weight_matrix, dev_tokens)),
            }
            return {
                'schema': 'device-lab/linear/1',
                'weights': [list(row) for row in weight_matrix],
                'cases': {'baseline': baseline_cases, 'dev': [dev_case]},
            }

        def measure_all(manifest, expected_correct, expected_digest, label):
            base, axes = model.private_plan(manifest)
            self.assertEqual(axes['engine'], ['dense', 'sparse'])
            self.assertEqual(axes['precision'], ['i16', 'int8', 'int4'])
            total = len(manifest['cases']['baseline'])
            for engine in axes['engine']:
                for precision in axes['precision']:
                    with self.subTest(case=label, engine=engine, precision=precision):
                        result = model.private_measure(
                            manifest,
                            {**base, 'engine': engine, 'precision': precision},
                            'baseline', 17)
                        self.assertEqual(result['correct'], expected_correct)
                        self.assertEqual(result['total'], total)
                        self.assertEqual(result['case_digest'], expected_digest)
                        self.assertTrue(result['details']['quantization_verified'])

        # 1. Original manifest: clean control and deliberately wrong labels.
        orig_cases = make_cases(weights, token_lists)
        orig_dev_tokens = [10, 10, 10]
        orig_manifest = make_manifest(weights, orig_cases, orig_dev_tokens)
        orig_digest = independent_digest(orig_cases)
        self.assertNotEqual(orig_digest, independent_digest(list(reversed(orig_cases))))
        measure_all(orig_manifest, len(orig_cases), orig_digest, 'orig-clean')

        orig_wrong_cases = with_wrong_labels(orig_cases)
        orig_wrong_manifest = make_manifest(weights, orig_wrong_cases, orig_dev_tokens)
        measure_all(orig_wrong_manifest, 0, independent_digest(orig_wrong_cases),
                    'orig-wrong')

        # 2. Bijection on weight columns and corresponding token IDs.
        # (f * 37 + 13) % 1024 is a bijection that flips every int4 nibble parity.
        feat_perm = [(f * 37 + 13) % model.FEATURES for f in range(model.FEATURES)]
        self.assertEqual(len(set(feat_perm)), model.FEATURES)
        self.assertTrue(all((feat_perm[f] & 1) != (f & 1)
                            for f in range(model.FEATURES)))

        feat_weights = [[0] * model.FEATURES for _ in range(model.CLASSES)]
        for old_f, new_f in enumerate(feat_perm):
            for cls in range(model.CLASSES):
                feat_weights[cls][new_f] = weights[cls][old_f]
        feat_sequences = [[feat_perm[t] for t in tokens] for tokens in token_lists]
        feat_dev_tokens = [feat_perm[t] for t in orig_dev_tokens]
        feat_cases = [
            {'tokens': list(new_tokens), 'label': orig_case['label']}
            for new_tokens, orig_case in zip(feat_sequences, orig_cases)
        ]
        # Scores and winners must be identical under a matching feature bijection.
        for orig_case, feat_case in zip(orig_cases, feat_cases):
            self.assertEqual(expected_scores(feat_weights, feat_case['tokens']),
                             expected_scores(weights, orig_case['tokens']))
        feat_digest = independent_digest(feat_cases)
        self.assertNotEqual(feat_digest, orig_digest)
        measure_all(make_manifest(feat_weights, feat_cases, feat_dev_tokens),
                    len(feat_cases), feat_digest, 'feat-clean')

        # 3. Independently permute class rows and remap labels.
        # Maps original class 0->2, 1->0, 2->3, 3->1.
        new_from_old_class = [2, 0, 3, 1]
        remapped_weights = [None] * model.CLASSES
        for old_cls, new_cls in enumerate(new_from_old_class):
            remapped_weights[new_cls] = list(feat_weights[old_cls])

        remapped_cases = []
        stale_tie_cases = []
        unique_checked = 0
        flipped_ties = 0
        for orig_case, feat_tokens in zip(orig_cases, feat_sequences):
            orig_s = expected_scores(weights, orig_case['tokens'])
            new_s = expected_scores(remapped_weights, feat_tokens)
            for old_cls, new_cls in enumerate(new_from_old_class):
                self.assertEqual(new_s[new_cls], orig_s[old_cls])
            expected_label = first_max_class(new_s)
            mapped_old_winner = new_from_old_class[first_max_class(orig_s)]
            if orig_s.count(max(orig_s)) == 1:
                self.assertEqual(expected_label, mapped_old_winner)
                unique_checked += 1
            elif expected_label != mapped_old_winner:
                flipped_ties += 1
            remapped_cases.append({'tokens': list(feat_tokens), 'label': expected_label})
            stale_tie_cases.append({'tokens': list(feat_tokens), 'label': mapped_old_winner})

        self.assertGreater(unique_checked, 0)
        self.assertGreaterEqual(flipped_ties, 5)
        remapped_digest = independent_digest(remapped_cases)
        self.assertNotEqual(remapped_digest, feat_digest)
        measure_all(make_manifest(remapped_weights, remapped_cases, feat_dev_tokens),
                    len(remapped_cases), remapped_digest, 'remapped-clean')
        # Using mapped original winners misses every tie whose first max changed.
        measure_all(make_manifest(remapped_weights, stale_tie_cases, feat_dev_tokens),
                    len(remapped_cases) - flipped_ties,
                    independent_digest(stale_tie_cases), 'remapped-stale-ties')
        remapped_wrong_cases = with_wrong_labels(remapped_cases)
        measure_all(make_manifest(remapped_weights, remapped_wrong_cases, feat_dev_tokens),
                    0, independent_digest(remapped_wrong_cases), 'remapped-wrong')

        # 4. One-sided permutation: permute weight columns without remapping
        # token IDs and confirm a known prediction changes.
        one_sided_manifest = make_manifest(feat_weights, orig_cases, orig_dev_tokens)
        one_sided_correct = sum(
            first_max_class(expected_scores(feat_weights, case['tokens'])) == case['label']
            for case in orig_cases
        )
        self.assertLess(one_sided_correct, len(orig_cases))
        measure_all(one_sided_manifest, one_sided_correct, orig_digest,
                    'one-sided-feature-perm')

    def test_invalid_values(self):
        base, _ = model.plan()
        for config in ({**base, 'batch': True}, {**base, 'context': 3},
                       {**base, 'extra': 1}, {**base, 'engine': 'bogus'}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                model.measure(config, 'dev', 17)
        for split, seed in [('confirm-0', 17), ('confirm-01', 17), ('dev', True), ('dev', 18)]:
            with self.subTest(split=split, seed=seed), self.assertRaises(ValueError):
                model.measure(base, split, seed)
        with self.assertRaises(ValueError):
            model.plan(cuda=1)
        with self.assertRaises(ValueError):
            model.plan(rocm=1)


if __name__ == '__main__':
    unittest.main()
