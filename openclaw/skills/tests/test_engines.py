"""Offline adapter contract tests; no model, device, or network access."""
import copy
import json
import os
from hashlib import sha256
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import engines


def manifest():
    base = {'engine': 'onnxruntime', 'model': 'fp32', 'context': 4,
            'padding': 'context', 'memory': 'default'}
    return {'schema': 'device-lab/onnx-classifier/1', 'pad_id': 7,
            'models': {'fp32': {'path': '/private/model', 'sha256': 'a'*64, 'family': 'classifier', 'precision': 'fp32'},
                       'int8': {'path': '/private/int8', 'sha256': 'b'*64, 'family': 'classifier', 'precision': 'int8'}},
            'cases': {'baseline': [{'input_ids': [1, 2, 3], 'expected': 1}],
                      'dev': [{'input_ids': [4, 5, 6], 'expected': 0}],
                      'confirm-1': [{'input_ids': [8], 'expected': 1}]},
            'baseline': base,
            'space': {'engine': ['onnxruntime', 'openvino'], 'model': ['fp32', 'int8'],
                      'context': [2, 4, 8], 'padding': ['context', 'bucket'],
                      'memory': ['default', 'optimized']}}


class Logits:
    def __init__(self, rows, shape=None):
        self.rows = rows
        self.shape = shape if shape is not None else (len(rows), len(rows[0]))
    def __getitem__(self, key):
        return self.rows[key]


class ArrayLikeLogits:
    """Minimal array protocol used to keep output checks independent of NumPy."""
    def __init__(self, row, shape=None):
        self.row = row
        self.shape = shape if shape is not None else (1, len(row))
    def __getitem__(self, key):
        if key != 0:
            raise IndexError(key)
        return self.row


class ChangingRow:
    def __init__(self):
        self.iterations = 0
    def __iter__(self):
        self.iterations += 1
        return iter((0.0, 1.0) if self.iterations == 1 else (1.0, 0.0))


class ContractTests(unittest.TestCase):
    def test_plan_no_import_or_artifact_access(self):
        m = manifest()
        with patch.object(engines, '_artifact', side_effect=AssertionError):
            base, space = engines.plan(m)
        base['context'] = 2
        space['engine'].append('other')
        self.assertEqual(m['baseline']['context'], 4)
        self.assertEqual(len(m['space']['engine']), 2)

    def test_structure_refuses_duplicate_cases_and_bad_shapes(self):
        for mutation, code in [
            (lambda m: m['cases']['dev'].append(m['cases']['baseline'][0]), 'duplicate_case'),
            (lambda m: m['cases']['dev'][0].update(input_ids=[True]), 'invalid_cases'),
            (lambda m: m['space']['context'].append(True), 'invalid_config'),
            (lambda m: m['models']['int8'].update(sha256='a'*64), 'duplicate_model'),
        ]:
            m = manifest(); mutation(m)
            with self.subTest(code=code), self.assertRaisesRegex(engines.EngineError, '^'+code+'$'):
                engines.plan(m)

    def test_padding_digests_and_wrong_answers(self):
        m = manifest(); observed = []
        def predict(ids, mask):
            observed.append((ids, mask))
            return Logits([[0.0, 1.0]])
        with patch.object(engines, '_artifact', return_value=b'model'), patch.object(engines, '_open', return_value=predict):
            a = engines.measure(m, m['baseline'], 'baseline', 1)
            b = engines.measure(m, {**m['baseline'], 'context': 4, 'padding': 'bucket'}, 'baseline', 9)
            wrong = engines.measure(m, m['baseline'], 'dev', 1)
        self.assertEqual(observed[0], ([1, 2, 3, 7], [1, 1, 1, 0]))
        self.assertEqual(observed[1], observed[0])
        self.assertEqual(a['case_digest'], b['case_digest'])
        self.assertNotEqual(a['case_digest'], wrong['case_digest'])
        self.assertEqual((a['correct'], a['total'], wrong['correct']), (1, 1, 0))
        self.assertEqual(b['effective']['padding'], 'bucket')

    def test_mixed_length_padding_preserves_order_digest_and_score(self):
        m = manifest()
        m['pad_id'] = 11
        m['space']['context'].append(10)
        # Input IDs, expected class, bucket width in deliberately unsorted order.
        # Only the nine-token row reaches the cap, by rounding up.
        cases = [
            ([1, 11, 3, 4, 5], 1, 8),
            ([0, 2], 0, 2),
            ([1, 2, 3, 4, 5, 6, 7, 8, 9], 1, 10),
            ([0], 0, 1),
            ([1, 2, 3, 4], 1, 4),
            ([0, 2, 3, 4, 5, 6, 7], 0, 8),
            ([0, 3, 11], 1, 4),  # Real trailing pad_id and one deliberate miss.
            ([1, 2, 3, 4, 5, 6, 7, 8], 1, 8),
        ]
        rows = [{'input_ids': ids, 'expected': label} for ids, label, _ in cases]
        m['cases']['dev'] = copy.deepcopy(rows)
        encoded = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode('ascii')
        digest = sha256(encoded).hexdigest()

        def predict(ids, mask):
            observed.append((ids[:], mask[:]))
            return Logits([[1.0, 0.0] if ids[0] == 0 else [0.0, 1.0]])

        for policy, extrema in (('context', (10, 10)), ('bucket', (1, 10))):
            cfg = {**m['baseline'], 'context': 10, 'padding': policy}
            observed = []
            with self.subTest(padding=policy), \
                    patch.object(engines, '_artifact', return_value=b'model'), \
                    patch.object(engines, '_open', return_value=predict):
                result = engines.measure(m, dict(cfg), 'dev', 1)
                self.assertEqual(len(observed), len(cases))
                for (ids, _, bucket_width), (padded, mask) in zip(cases, observed):
                    with self.subTest(length=len(ids)):
                        extra = (10 if policy == 'context' else bucket_width) - len(ids)
                        self.assertEqual(padded, ids + [11] * extra)
                        self.assertEqual(mask, [1] * len(ids) + [0] * extra)
                details = result['details']
                self.assertEqual(details['cases'], len(cases))
                self.assertEqual((details['padded_min'], details['padded_max']), extrema)
                self.assertEqual(result['case_digest'], digest)
                self.assertEqual(m['cases']['dev'], rows)
                self.assertEqual((result['correct'], result['total']), (7, 8))
                self.assertEqual(result['effective'], cfg)

    def test_overlong_final_row_rejects_whole_split_before_artifact(self):
        m = manifest()
        m['cases']['dev'].extend([
            {'input_ids': [1, 2, 3, 4], 'expected': 0},
            {'input_ids': [1, 2, 3, 4, 5], 'expected': 1},
        ])
        for policy in ('context', 'bucket'):
            cfg = {**m['baseline'], 'padding': policy}
            with self.subTest(padding=policy), \
                    patch.object(engines, '_artifact', side_effect=AssertionError), \
                    patch.object(engines, '_open', side_effect=AssertionError), \
                    self.assertRaisesRegex(engines.EngineError, '^context_overflow$'):
                engines.measure(m, cfg, 'dev', 1)

    def test_bucket_requires_a_full_window_in_the_selected_split(self):
        m = manifest()
        m['cases']['baseline'].append({'input_ids': list(range(8)), 'expected': 1})
        m['cases']['dev'].append({'input_ids': [1, 2, 3, 4], 'expected': 0})
        cfg = {**m['baseline'], 'context': 8, 'padding': 'bucket'}
        with patch.object(engines, '_artifact', side_effect=AssertionError), \
                patch.object(engines, '_open', side_effect=AssertionError), \
                self.assertRaisesRegex(engines.EngineError, '^inert_context$'):
            engines.measure(m, cfg, 'dev', 1)

    def test_refusals_before_artifact(self):
        m = manifest()
        for cfg, split, seed, code in [
            ({**m['baseline'], 'context': 2}, 'baseline', 1, 'context_overflow'),
            (m['baseline'], 'confirm-2', 1, 'split_missing'),
            (m['baseline'], 'baseline', True, 'invalid_seed'),
            ({**m['baseline'], 'engine': 'auto'}, 'baseline', 1, 'invalid_config'),
        ]:
            with self.subTest(code=code), patch.object(engines, '_artifact', side_effect=AssertionError), self.assertRaisesRegex(engines.EngineError, '^'+code+'$'):
                engines.measure(m, cfg, split, seed)

    def test_invalid_output_and_sanitized_exception(self):
        m = manifest()
        for prediction, code in [(lambda *_: Logits([[1, 1]]), 'ambiguous_output'),
                                  (lambda *_: Logits([[float('nan'), 1]]), 'invalid_output'),
                                  (lambda *_: (_ for _ in ()).throw(RuntimeError('private content')), 'inference_failed')]:
            with patch.object(engines, '_artifact', return_value=b'model'), patch.object(engines, '_open', return_value=prediction), self.assertRaisesRegex(engines.EngineError, '^'+code+'$'):
                engines.measure(m, m['baseline'], 'baseline', 1)

    def test_cpu_logits_must_be_one_complete_numeric_row(self):
        m = manifest()
        malformed = [
            ('text', Logits([['private-score', 0.0]])),
            ('boolean', Logits([[True, 0.0]])),
            ('complex', Logits([[1 + 2j, 0.0]])),
            ('short row', Logits([[1.0]], shape=(1, 2))),
            ('long row', Logits([[1.0, 0.0, -1.0]], shape=(1, 2))),
            ('ragged rows', Logits([[1.0, 0.0], [2.0]])),
            ('multiple rows', Logits([[1.0, 0.0], [0.0, 1.0]])),
            ('boolean batch dimension', Logits([[1.0, 0.0]], shape=(True, 2))),
            # Iterating dict keys used to turn this into scores [0, 1],
            # falsely selecting the expected class without looking at values.
            ('mapping row', ArrayLikeLogits({0: -5.0, 1: -6.0})),
            ('set row', ArrayLikeLogits({-5.0, -6.0})),
            ('bytes row', ArrayLikeLogits(b'\x00\x01')),
        ]
        for label, logits in malformed:
            with self.subTest(label=label), \
                    patch.object(engines, '_artifact', return_value=b'model'), \
                    patch.object(engines, '_open', return_value=lambda *_: logits), \
                    self.assertRaisesRegex(engines.EngineError, '^invalid_output$') as caught:
                engines.measure(m, m['baseline'], 'baseline', 1)
            self.assertNotIn('private-score', str(caught.exception))
            self.assertNotIn('model', str(caught.exception))

        with patch.object(engines, '_artifact', return_value=b'model'), \
                patch.object(engines, '_open', return_value=lambda *_: Logits([[-3.5, -1.0]])):
            result = engines.measure(m, m['baseline'], 'baseline', 1)
        self.assertEqual((result['correct'], result['total']), (1, 1))

    def test_onnx_classifier_requires_one_class_space_for_the_split(self):
        m = manifest()
        m['cases']['baseline'] = [
            {'input_ids': [1], 'expected': 0},
            {'input_ids': [2, 3, 4], 'expected': 1},
        ]
        # Different bucket padding lengths are allowed when the classifier
        # keeps the same output class count.
        outputs = iter([Logits([[2.0, 1.0]]), Logits([[0.0, 3.0]])])
        observed = []
        def stable_predict(ids, mask):
            observed.append(len(ids))
            return next(outputs)

        with patch.object(engines, '_artifact', return_value=b'model'), \
                patch.object(engines, '_open', return_value=stable_predict):
            result = engines.measure(m, {**m['baseline'], 'padding': 'bucket'}, 'baseline', 1)
        self.assertEqual((result['correct'], result['total']), (2, 2))
        self.assertEqual(observed, [1, 4])

        for first_width, later_width in ((2, 3), (3, 2)):
            with self.subTest(first_width=first_width, later_width=later_width):
                first_scores = [3.0, 1.0] + ([0.0] if first_width == 3 else [])
                later_scores = [3.0, 2.0] + ([1.0] if later_width == 3 else [])
                outputs = iter([Logits([first_scores]), Logits([later_scores])])
                def changing_predict(_ids, _mask):
                    return next(outputs)
                with patch.object(engines, '_artifact', return_value=b'model'), \
                        patch.object(engines, '_open', return_value=changing_predict), \
                        self.assertRaisesRegex(engines.EngineError, '^invalid_output$'):
                    engines.measure(m, m['baseline'], 'baseline', 1)

    def test_onnx_classifier_checks_late_expected_index_and_width_endpoints(self):
        m = manifest()
        m['cases']['baseline'].append({'input_ids': [9], 'expected': 2})
        calls = []
        def late_bad_label(ids, mask):
            calls.append(ids)
            return Logits([[1.0, 2.0]])
        with patch.object(engines, '_artifact', return_value=b'model'), \
                patch.object(engines, '_open', return_value=late_bad_label), \
                self.assertRaisesRegex(engines.EngineError, '^invalid_output$'):
            engines.measure(m, m['baseline'], 'baseline', 1)
        self.assertEqual(len(calls), 2)

        m = manifest()
        for width in (2, 65536):
            with self.subTest(width=width):
                scores = [0.0] * width
                scores[1] = 1.0
                with patch.object(engines, '_artifact', return_value=b'model'), \
                        patch.object(engines, '_open', return_value=lambda *_: Logits([scores])):
                    result = engines.measure(m, m['baseline'], 'baseline', 1)
                self.assertEqual((result['correct'], result['total']), (1, 1))

    def test_late_class_space_failure_discards_cuda_arm_and_finishes_profile(self):
        m = manifest()
        m['space']['engine'].append('onnxruntime-cuda')
        cfg = {**m['baseline'], 'engine': 'onnxruntime-cuda'}
        m['cases']['baseline'].append({'input_ids': [9], 'expected': 1})

        class ProfiledPredictor:
            def __init__(self):
                self.calls = 0
                self.finish_calls = []
            def __call__(self, *_):
                self.calls += 1
                width = 2 if self.calls == 1 else 3
                return Logits([[1.0, 2.0] + ([0.0] if width == 3 else [])])
            def finish(self, verify=True):
                self.finish_calls.append(verify)
                return {'verified': verify}

        predictor = ProfiledPredictor()
        with patch.object(engines, '_artifact', return_value=b'model'), \
                patch.object(engines, '_open', return_value=predictor), \
                self.assertRaisesRegex(engines.EngineError, '^invalid_output$'):
            engines.measure(m, cfg, 'baseline', 1)
        self.assertEqual(predictor.calls, 2)
        self.assertEqual(predictor.finish_calls, [False])

    def test_cpu_logits_snapshots_one_array_like_row_before_scoring(self):
        m = manifest()
        m['cases']['baseline'][0]['expected'] = 0
        row = ChangingRow()
        predictor_calls = []
        def fake_cpu_predictor(ids, mask):
            predictor_calls.append((ids, mask))
            return ArrayLikeLogits(row, shape=(1, 2))

        with patch.object(engines, '_artifact', return_value=b'model'), \
                patch.object(engines, '_open', return_value=fake_cpu_predictor):
            result = engines.measure(m, m['baseline'], 'baseline', 1)
        # The first and only row snapshot is [0, 1], so class 0 is incorrect.
        # A second iteration would reverse the winner and fabricate a correct
        # score for class 0 in this fixture.
        self.assertEqual((result['correct'], result['total']), (0, 1))
        self.assertEqual(row.iterations, 1)
        self.assertEqual(len(predictor_calls), 1)

    def test_cpu_mapping_keys_cannot_create_a_spurious_correct_answer(self):
        m = manifest()
        m['cases']['baseline'][0]['expected'] = 1
        output = ArrayLikeLogits({0: -10.0, 1: -20.0})
        with patch.object(engines, '_artifact', return_value=b'model'), \
                patch.object(engines, '_open', return_value=lambda *_: output), \
                self.assertRaisesRegex(engines.EngineError, '^invalid_output$'):
            engines.measure(m, m['baseline'], 'baseline', 1)

    def test_asset_digest_fails_before_parser(self):
        import tempfile
        with tempfile.NamedTemporaryFile() as f:
            f.write(b'wrong'); f.flush()
            with self.assertRaisesRegex(engines.EngineError, '^artifact_digest$'):
                engines._artifact({'path': f.name, 'sha256': sha256(b'right').hexdigest()})

    def test_external_tensor_rejected(self):
        import tempfile
        tensor = types.SimpleNamespace(DESCRIPTOR=types.SimpleNamespace(full_name='onnx.TensorProto'),
                                       external_data=['shard'], data_location=1)
        field = types.SimpleNamespace(message_type=True, is_repeated=True)
        model = types.SimpleNamespace(DESCRIPTOR=types.SimpleNamespace(full_name='onnx.ModelProto'),
                                      ListFields=lambda: [(field, [tensor])])
        onnx = types.SimpleNamespace(load_model_from_string=lambda _: model)
        with tempfile.NamedTemporaryFile() as f:
            f.write(b'model'); f.flush()
            with patch.dict(sys.modules, {'onnx': onnx}), self.assertRaisesRegex(engines.EngineError, '^external_data$'):
                engines._artifact({'path': f.name, 'sha256': sha256(b'model').hexdigest()})

    def test_artifact_walks_nested_messages_and_rejects_each_external_marker(self):
        import tempfile

        class Field:
            def __init__(self, message_type=None, repeated=False):
                self.message_type = message_type
                self.is_repeated = repeated

        class Message:
            def __init__(self, name, **values):
                self.DESCRIPTOR = types.SimpleNamespace(full_name='onnx.' + name)
                self.values = values
            def ListFields(self):
                return [(field, value) for field, value in self.values.values()]

        scalar = Field()
        tensor_field = Field(message_type=object())
        repeated_tensors = Field(message_type=object(), repeated=True)
        repeated_messages = Field(message_type=object(), repeated=True)

        def tensor(external_data=(), data_location=0):
            result = Message('TensorProto', external_data=(scalar, list(external_data)),
                             data_location=(scalar, data_location))
            result.external_data = list(external_data)
            result.data_location = data_location
            return result

        def install_model(model):
            return types.SimpleNamespace(load_model_from_string=lambda _: model)

        def artifact(model, expected=b'nested-model'):
            with tempfile.NamedTemporaryFile() as f:
                f.write(expected); f.flush()
                with patch.dict(sys.modules, {'onnx': install_model(model)}):
                    return engines._artifact({'path': f.name, 'sha256': sha256(expected).hexdigest()})

        embedded = tensor()
        external_data = tensor(['weight.bin'])
        external_location = tensor(data_location=1)
        # Scalar fields are present but must not be treated as child messages.
        nested = Message('GraphProto',
                         label=(scalar, 'graph'),
                         initializer=(repeated_tensors, [embedded]),
                         nodes=(repeated_messages, [
                             Message('NodeProto', attributes=(repeated_messages, [
                                 Message('AttributeProto', tensor=(tensor_field, embedded),
                                         graphs=(repeated_messages, [
                                             Message('GraphProto',
                                                     initializer=(repeated_tensors, [tensor()]),
                                                     nodes=(repeated_messages, [
                                                         Message('NodeProto', attributes=(repeated_messages, [
                                                             Message('AttributeProto', tensor=(tensor_field, external_data))
                                                         ]))
                                                     ]))
                                         ]))
                             ]))
                         ]))
        model = Message('ModelProto', graph=(tensor_field, nested), producer=(scalar, 'test'))
        with self.assertRaisesRegex(engines.EngineError, '^external_data$'):
            artifact(model)

        # data_location is an independent refusal condition when external_data is empty.
        graph = Message('GraphProto', nodes=(repeated_messages, [
            Message('NodeProto', attributes=(repeated_messages, [
                Message('AttributeProto', tensor=(tensor_field, embedded),
                        graphs=(repeated_messages, [Message('GraphProto',
                            initializer=(repeated_tensors, [external_location]))]))
            ]))
        ]))
        with self.assertRaisesRegex(engines.EngineError, '^external_data$'):
            artifact(Message('ModelProto', graph=(tensor_field, graph)))

        safe_subgraph = Message('GraphProto',
                                initializer=(repeated_tensors, [tensor(), tensor()]),
                                label=(scalar, 'safe'))
        safe_attribute = Message('AttributeProto', tensor=(tensor_field, tensor()),
                                 graphs=(repeated_messages, [safe_subgraph]))
        safe_node = Message('NodeProto', attributes=(repeated_messages, [safe_attribute]))
        safe_graph = Message('GraphProto',
                             nodes=(repeated_messages, [safe_node]),
                             initializer=(repeated_tensors, [tensor()]),
                             version=(scalar, 3))
        safe = Message('ModelProto', graph=(tensor_field, safe_graph))
        self.assertEqual(artifact(safe, b'pinned-embedded-bytes'), b'pinned-embedded-bytes')

    def test_artifact_parser_failure_is_generic(self):
        import tempfile
        sentinel = 'sentinel-parser-private-path'
        onnx = types.SimpleNamespace(load_model_from_string=lambda _: (_ for _ in ()).throw(
            RuntimeError(sentinel)))
        with tempfile.NamedTemporaryFile() as f:
            f.write(b'model'); f.flush()
            with patch.dict(sys.modules, {'onnx': onnx}), \
                    self.assertRaisesRegex(engines.EngineError, '^artifact_unavailable$') as caught:
                engines._artifact({'path': f.name, 'sha256': sha256(b'model').hexdigest()})
        self.assertNotIn(sentinel, str(caught.exception))
        self.assertNotIn(f.name, str(caught.exception))

    def test_onnxruntime_effective_options_and_drift_after_run(self):
        class Options:
            pass
        class Session:
            def __init__(self, raw, sess_options, providers):
                self.options = sess_options
                self.calls = 0
                self.asserted = providers
            def get_providers(self):
                self.calls += 1
                return ['CPUExecutionProvider'] if self.calls < 3 else ['other']
            def get_session_options(self):
                return self.options
            def get_inputs(self):
                return [types.SimpleNamespace(name=n, type='tensor(int64)', shape=[1, None])
                        for n in ('input_ids', 'attention_mask')]
            def get_outputs(self):
                return [object()]
            def run(self, _, feed):
                return [Logits([[0, 1]])]
        ort = types.SimpleNamespace(SessionOptions=Options, InferenceSession=Session,
                                    get_available_providers=lambda: ['CPUExecutionProvider'])
        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': types.SimpleNamespace(asarray=lambda x, **_: x, int64=object())}):
            predict = engines._open('onnxruntime', b'model', 'optimized')
            with self.assertRaisesRegex(engines.EngineError, '^provider_drift$'):
                predict([1, 2], [1, 1])

    def test_cuda_dispatch_proof_and_refusals(self):
        class Options:
            def __init__(self):
                self.entries = {}
            def add_session_config_entry(self, key, value):
                self.entries[key] = value
            def get_session_config_entry(self, key):
                return self.entries[key]
        class Session:
            events = None
            provider = 'CUDAExecutionProvider'
            last_dir = None
            def __init__(self, raw, sess_options, providers):
                self.options = sess_options
                assert providers == [('CUDAExecutionProvider', {'device_id': 0})]
                Session.last_dir = os.path.dirname(sess_options.profile_file_prefix)
            def disable_fallback(self):
                pass
            def get_providers(self):
                return [self.provider, 'CPUExecutionProvider']
            def get_provider_options(self):
                return {'CUDAExecutionProvider': {'device_id': '0'}}
            def get_session_options(self):
                return self.options
            def get_inputs(self):
                return [types.SimpleNamespace(name=n, type='tensor(int64)', shape=[1, None])
                        for n in ('input_ids', 'attention_mask')]
            def get_outputs(self):
                return [object()]
            def run(self, _, feed):
                return [Logits([[0, 1]])]
            def end_profiling(self):
                path = self.options.profile_file_prefix + '.json'
                with open(path, 'w') as f:
                    json.dump(self.events, f)
                return path
        ort = types.SimpleNamespace(SessionOptions=Options, InferenceSession=Session,
                                    get_available_providers=lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'])
        numpy = types.SimpleNamespace(asarray=lambda x, **_: x, int64=object())
        m = manifest()
        m['space']['engine'].append('onnxruntime-cuda')
        cfg = {**m['baseline'], 'engine': 'onnxruntime-cuda'}
        event = lambda provider: {'cat': 'Node', 'name': 'private_kernel_time', 'ts': 1, 'dur': 1, 'args': {'provider': provider}}
        run = {'cat': 'Session', 'name': 'model_run', 'ts': 0, 'dur': 3}
        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': numpy}), patch.object(engines, '_artifact', return_value=b'model'):
            for events, succeeds in [([event('CUDAExecutionProvider')], True),
                                     ([event('CPUExecutionProvider')], False),
                                     ([event('CUDAExecutionProvider'), event('CPUExecutionProvider')], False),
                                     ([], False), ([{'cat': 'Node', 'name': 'x_kernel_time', 'args': {}}], False)]:
                Session.events = [run, *events]
                if succeeds:
                    result = engines.measure(m, cfg, 'baseline', 1)
                    self.assertEqual(result['details']['dispatch']['cuda_node_events'], 1)
                    self.assertTrue(result['details']['dispatch']['dispatch_verified'])
                    self.assertNotIn('private_kernel_time', json.dumps(result))
                else:
                    with self.assertRaisesRegex(engines.EngineError, '^dispatch_unverified$'):
                        engines.measure(m, cfg, 'baseline', 1)
                self.assertFalse(os.path.exists(Session.last_dir))
            Session.provider = 'CPUExecutionProvider'
            with self.assertRaisesRegex(engines.EngineError, '^provider_drift$'):
                engines.measure(m, cfg, 'baseline', 1)
            self.assertFalse(os.path.exists(Session.last_dir))
        m['baseline']['engine'] = 'onnxruntime-cuda'
        with self.assertRaisesRegex(engines.EngineError, '^gpu_baseline_forbidden$'):
            engines.plan(m)

    def test_onnx_runtime_results_must_be_single_ordered_collection(self):
        class Options:
            def __init__(self):
                self.enable_mem_pattern = False
                self.enable_cpu_mem_arena = False
                self.intra_op_num_threads = 1
                self.inter_op_num_threads = 1
                self.entries = {}
            def add_session_config_entry(self, key, value):
                self.entries[key] = value
            def get_session_config_entry(self, key):
                return self.entries[key]

        class Session:
            result = None
            last_dir = None
            def __init__(self, raw, sess_options, providers):
                self.options = sess_options
                if getattr(sess_options, 'enable_profiling', False):
                    Session.last_dir = os.path.dirname(sess_options.profile_file_prefix)
            def disable_fallback(self):
                pass
            def get_providers(self):
                return (['CUDAExecutionProvider', 'CPUExecutionProvider']
                        if getattr(self.options, 'enable_profiling', False)
                        else ['CPUExecutionProvider'])
            def get_provider_options(self):
                return {'CUDAExecutionProvider': {'device_id': '0'}}
            def get_session_options(self):
                return self.options
            def get_inputs(self):
                return [types.SimpleNamespace(name=name, type='tensor(int64)', shape=[1, None])
                        for name in ('input_ids', 'attention_mask')]
            def get_outputs(self):
                return [object()]
            def run(self, _, feed):
                return Session.result
            def end_profiling(self):
                path = self.options.profile_file_prefix + '.json'
                with open(path, 'w') as f:
                    json.dump([
                        {'cat': 'Session', 'name': 'model_run', 'ts': 0, 'dur': 3},
                        {'cat': 'Node', 'name': 'x_kernel_time', 'ts': 1, 'dur': 1,
                         'args': {'provider': 'CUDAExecutionProvider'}},
                    ], f)
                return path

        ort = types.SimpleNamespace(SessionOptions=Options, InferenceSession=Session,
            get_available_providers=lambda: ['CPUExecutionProvider', 'CUDAExecutionProvider'])
        numpy = types.SimpleNamespace(asarray=lambda value, **kwargs: value,
                                      zeros=lambda shape, **kwargs: [[0] * shape[1]],
                                      int64=object())
        cases = [
            ('empty', [], False),
            ('two arrays', [Logits([[0, 1]]), Logits([[1, 0]])], False),
            ('numeric-key mapping', {0: Logits([[0, 1]])}, False),
            ('singleton', [Logits([[0, 1]])], True),
        ]
        m = manifest()
        configs = [m['baseline']]
        m['space']['engine'].append('onnxruntime-cuda')
        configs.append({**m['baseline'], 'engine': 'onnxruntime-cuda'})
        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': numpy}), \
                patch.object(engines, '_artifact', return_value=b'model'):
            for cfg in configs:
                for label, output, valid in cases:
                    with self.subTest(engine=cfg['engine'], result=label):
                        Session.result = output
                        if valid:
                            result = engines.measure(m, cfg, 'baseline', 1)
                            self.assertEqual(result['correct'], 1)
                        else:
                            with self.assertRaises(engines.EngineError) as caught:
                                engines.measure(m, cfg, 'baseline', 1)
                            self.assertEqual(str(caught.exception), 'invalid_output')
                            self.assertNotIn('private', str(caught.exception))
                            self.assertNotIn('correct', caught.exception.args)
                            if cfg['engine'] == 'onnxruntime-cuda':
                                self.assertFalse(os.path.exists(Session.last_dir))

    def test_cuda_run_evidence_is_distinct_and_unambiguous(self):
        import tempfile

        def run(ts, duration):
            return {'cat': 'Session', 'name': 'model_run', 'ts': ts, 'dur': duration}

        def node(ts, duration):
            return {'cat': 'Node', 'name': 'x_kernel_time', 'ts': ts, 'dur': duration,
                    'args': {'provider': 'CUDAExecutionProvider'}}

        cases = [
            ('separate', [run(0, 3), run(4, 3), node(1, 1), node(5, 1)], True),
            ('adjacent', [run(0, 3), run(3, 3), node(1, 1), node(4, 1)], True),
            ('repeated runs', [run(0, 3), run(0, 3), node(1, 1)], False),
            ('overlap', [run(0, 4), run(3, 3), node(1, 1), node(4, 1)], False),
            ('missing run evidence', [run(0, 3), run(4, 3), node(1, 1)], False),
            ('repeated nodes cannot cover a missing run',
             [run(0, 3), run(4, 3), node(1, 1), node(1, 1)], False),
            ('coincident nodes in one run', [run(0, 3), run(4, 3), node(1, 1), node(1, 1), node(5, 1)], True),
            ('unassociated node', [run(0, 3), run(4, 3), node(1, 1), node(5, 1), node(8, 1)], False),
            ('ambiguous boundary', [run(0, 3), run(3, 3), node(1, 1), node(3, 0), node(4, 1)], False),
            ('zero run', [run(0, 0), run(4, 3), node(0, 0), node(5, 1)], False),
            ('infinite run end', [run(1e308, 1e308), run(4, 3), node(5, 1)], False),
            ('infinite node end', [run(0, 3), run(4, 3), node(1, 1), node(1e308, 1e308)], False),
        ]
        for name, events, valid in cases:
            with self.subTest(name=name):
                scratch = tempfile.TemporaryDirectory()
                path = os.path.join(scratch.name, 'profile.json')
                with open(path, 'w') as f:
                    json.dump(events, f)
                predictor = engines._CudaPredictor(types.SimpleNamespace(end_profiling=lambda: path), [], None, scratch)
                predictor.runs = 2
                if valid:
                    self.assertEqual(predictor.finish()['inference_runs'], 2)
                else:
                    with self.assertRaisesRegex(engines.EngineError, '^dispatch_unverified$'):
                        predictor.finish()
                self.assertFalse(os.path.exists(scratch.name))

    def test_cuda_profile_requires_complete_explicit_interval_phases(self):
        class Options:
            def __init__(self):
                self.entries = {}
            def add_session_config_entry(self, key, value):
                self.entries[key] = value
            def get_session_config_entry(self, key):
                return self.entries[key]

        class Session:
            events = None
            last_dir = None
            def __init__(self, raw, sess_options, providers):
                self.options = sess_options
                Session.last_dir = os.path.dirname(sess_options.profile_file_prefix)
            def disable_fallback(self):
                pass
            def get_providers(self):
                return ['CUDAExecutionProvider', 'CPUExecutionProvider']
            def get_provider_options(self):
                return {'CUDAExecutionProvider': {'device_id': '0'}}
            def get_session_options(self):
                return self.options
            def get_inputs(self):
                return [types.SimpleNamespace(name=n, type='tensor(int64)', shape=[1, None])
                        for n in ('input_ids', 'attention_mask')]
            def get_outputs(self):
                return [object()]
            def run(self, _, feed):
                return [Logits([[0, 1]])]
            def end_profiling(self):
                path = self.options.profile_file_prefix + '.json'
                with open(path, 'w') as f:
                    json.dump(Session.events, f)
                return path

        ort = types.SimpleNamespace(SessionOptions=Options, InferenceSession=Session,
            get_available_providers=lambda: ['CPUExecutionProvider', 'CUDAExecutionProvider'])
        numpy = types.SimpleNamespace(asarray=lambda value, **kwargs: value,
                                      zeros=lambda shape, **kwargs: [[0] * shape[1]],
                                      int64=object())
        m = manifest()
        m['space']['engine'].append('onnxruntime-cuda')
        cfg = {**m['baseline'], 'engine': 'onnxruntime-cuda'}

        def run(ts, phase_marker=...):
            event = {'cat': 'Session', 'name': 'model_run', 'ts': ts, 'dur': 3}
            if phase_marker is not ...:
                event['ph'] = phase_marker
            return event

        def node(ts, phase_marker=...):
            event = {'cat': 'Node', 'name': 'x_kernel_time', 'ts': ts, 'dur': 1,
                     'args': {'provider': 'CUDAExecutionProvider'}}
            if phase_marker is not ...:
                event['ph'] = phase_marker
            return event

        # Each profile has exactly the number of interval events needed for its
        # inference calls. Explicit X and legacy phase-less events both work.
        profiles = [
            ('single explicit complete', [run(0, 'X'), node(1, 'X')], 1, True),
            ('single phase-less compatibility', [run(0), node(1)], 1, True),
            ('single instant run beside valid kernel',
             [run(0, 'i'), node(1)], 1, False),
            ('single counter run', [run(0, 'C'), node(1)], 1, False),
            ('single unmatched run begin', [run(0, 'B'), node(1)], 1, False),
            ('single malformed run phase', [run(0, ['X']), node(1)], 1, False),
            ('single conflicting kernel beside valid kernel',
             [run(0), node(1), node(2, 'E')], 1, False),
            ('multiple complete explicit intervals',
             [run(0, 'X'), run(4, 'X'), node(1, 'X'), node(5, 'X')], 2, True),
            ('multiple phase-less compatibility',
             [run(0), run(4), node(1), node(5)], 2, True),
            ('multiple node instant beside valid kernel',
             [run(0, 'X'), run(4, 'X'), node(1, 'i'), node(5, 'X')], 2, False),
            ('multiple second run unmatched end',
             [run(0), run(4, 'E'), node(1), node(5)], 2, False),
            ('metadata and fences are not interval evidence',
             [{'cat': 'Metadata', 'name': 'trace_header', 'ph': 'B'},
              run(0, 'X'), run(4, 'X'),
              {'cat': 'Node', 'name': 'x_fence_before', 'ph': 'i'},
              node(1, 'X'), {'cat': 'Node', 'name': 'x_fence_after', 'ph': 'C'},
              node(5, 'X')], 2, True),
        ]

        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': numpy}), \
                patch.object(engines, '_artifact', return_value=b'model'):
            for label, events, calls, valid in profiles:
                with self.subTest(profile=label):
                    Session.events = events
                    m['cases']['baseline'] = [
                        {'input_ids': [1 + index], 'expected': 1}
                        for index in range(calls)]
                    if valid:
                        result = engines.measure(m, cfg, 'baseline', 1)
                        self.assertEqual(result['correct'], calls)
                        self.assertEqual(result['details']['dispatch']['inference_runs'], calls)
                        self.assertEqual(result['details']['dispatch']['cuda_node_events'], calls)
                    else:
                        with self.assertRaisesRegex(engines.EngineError,
                                                    '^dispatch_unverified$') as caught:
                            engines.measure(m, cfg, 'baseline', 1)
                        self.assertEqual(caught.exception.args, ('dispatch_unverified',))
                    self.assertFalse(os.path.exists(Session.last_dir))

    def test_cuda_profile_raw_json_must_be_unambiguous(self):
        import tempfile

        valid = (b'[{"cat":"Session","name":"model_run","ts":0.25,"dur":2.5},'
                 b'{"cat":"Session","name":"model_run","ts":3.0,"dur":2.5},'
                 b'{"cat":"Node","name":"a_fence_before"},'
                 b'{"cat":"Node","name":"a_kernel_time","ts":0.5,"dur":0.25,'
                 b'"args":{"provider":"CUDAExecutionProvider"}},'
                 b'{"cat":"Node","name":"a_fence_after"},'
                 b'{"cat":"Node","name":"b_kernel_time","ts":3.25,"dur":0.5,'
                 b'"args":{"provider":"CUDAExecutionProvider"}}]')
        invalid = [
            ('provider cuda then cpu', b'{"cat":"Node","name":"x_kernel_time","ts":1,"dur":1,"args":{"provider":"CUDAExecutionProvider","provider":"CPUExecutionProvider"}}'),
            ('provider cpu then cuda', b'{"cat":"Node","name":"x_kernel_time","ts":1,"dur":1,"args":{"provider":"CPUExecutionProvider","provider":"CUDAExecutionProvider"}}'),
            ('duplicate category', b'{"cat":"Node","cat":"Session","name":"x_kernel_time","ts":1,"dur":1,"args":{"provider":"CUDAExecutionProvider"}}'),
            ('duplicate timestamp', b'{"cat":"Node","name":"x_kernel_time","ts":1,"ts":2,"dur":1,"args":{"provider":"CUDAExecutionProvider"}}'),
            ('duplicate run timestamp', b'[{"cat":"Session","name":"model_run","ts":0,"ts":1,"dur":2},{"cat":"Node","name":"x_kernel_time","ts":1.5,"dur":0.5,"args":{"provider":"CUDAExecutionProvider"}}]'),
            ('duplicate run boundary', b'[{"cat":"Session","name":"model_run","ts":0,"dur":2},{"cat":"Session","name":"model_run","ts":0,"dur":2},{"cat":"Node","name":"x_kernel_time","ts":1,"dur":0.5,"args":{"provider":"CUDAExecutionProvider"}}]'),
            ('nonfinite number', b'[{"cat":"Session","name":"model_run","ts":0,"dur":NaN}]'),
            ('invalid utf8', b'[{"cat":"Session","name":"model_run","ts":0,"dur":1,"note":"\xff"}]'),
        ]

        def finish_bytes(raw, runs):
            scratch = tempfile.TemporaryDirectory()
            path = os.path.join(scratch.name, 'profile.json')
            with open(path, 'wb') as f:
                f.write(raw)
            predictor = engines._CudaPredictor(
                types.SimpleNamespace(end_profiling=lambda: path), [], None, scratch)
            predictor.runs = runs
            return scratch, predictor

        scratch, predictor = finish_bytes(valid, 2)
        result = predictor.finish()
        self.assertTrue(result['dispatch_verified'])
        self.assertEqual(result['inference_runs'], 2)
        self.assertFalse(os.path.exists(scratch.name))

        for label, raw in invalid:
            with self.subTest(profile=label):
                scratch, predictor = finish_bytes(raw, 2 if label == 'duplicate run boundary' else 1)
                with self.assertRaisesRegex(engines.EngineError, '^dispatch_unverified$') as caught:
                    predictor.finish()
                self.assertEqual(str(caught.exception), 'dispatch_unverified')
                self.assertFalse(os.path.exists(scratch.name))

    def test_cuda_profile_raw_json_preserves_interval_precision(self):
        import tempfile

        def finish_bytes(raw):
            scratch = tempfile.TemporaryDirectory()
            path = os.path.join(scratch.name, 'profile.json')
            with open(path, 'wb') as f:
                f.write(raw)
            predictor = engines._CudaPredictor(
                types.SimpleNamespace(end_profiling=lambda: path), [], None, scratch)
            predictor.runs = 2
            return scratch, predictor

        def event(category, name, ts, dur, node=False):
            args = b',"args":{"provider":"CUDAExecutionProvider"}' if node else b''
            return (b'{"cat":"' + category + b'","name":"' + name +
                    b'","ts":' + ts + b',"dur":' + dur + args + b'}')

        run = lambda ts, dur: event(b'Session', b'model_run', ts, dur)
        node = lambda ts, dur: event(b'Node', b'x_kernel_time', ts, dur, True)
        cases = [
            ('overlapping large integer runs appear adjacent as floats',
             b'[' + run(b'9007199254740991', b'1') + b',' +
             run(b'9007199254740991.5', b'2') + b',' +
             node(b'9007199254740991', b'0.5') + b',' +
             node(b'9007199254740992.5', b'0.5') + b']', False),
            ('node decimal overrun rounds onto run boundary',
             b'[' + run(b'0', b'1') + b',' + run(b'2', b'1') + b',' +
             node(b'0.5', b'0.5000000000000001') + b',' +
             node(b'2.25', b'0.25') + b']', False),
            ('fractional gap is accepted',
             b'[' + run(b'0', b'1') + b',' +
             run(b'1.0000000000000001', b'1') + b',' +
             node(b'0.25', b'0.25') + b',' + node(b'1.5', b'0.25') + b']', True),
            ('exactly touching runs are accepted',
             b'[' + run(b'0', b'1') + b',' + run(b'1', b'1') + b',' +
             node(b'0.25', b'0.25') + b',' + node(b'1.25', b'0.25') + b']', True),
            ('extreme exponent is refused within bounded parsing',
             b'[' + run(b'0', b'1e999999999999999999') + b',' +
             run(b'2', b'1') + b',' + node(b'0.25', b'0.25') + b',' +
             node(b'2.25', b'0.25') + b']', False),
        ]
        for label, raw, valid in cases:
            with self.subTest(profile=label):
                scratch, predictor = finish_bytes(raw)
                if valid:
                    self.assertEqual(predictor.finish(), {
                        'dispatch_verified': True,
                        'backend': 'CUDAExecutionProvider',
                        'cuda_node_events': 2,
                        'inference_runs': 2,
                        'instrumented': True,
                    })
                else:
                    with self.assertRaisesRegex(engines.EngineError, '^dispatch_unverified$') as caught:
                        predictor.finish()
                    self.assertEqual(caught.exception.args, ('dispatch_unverified',))
                self.assertFalse(os.path.exists(scratch.name))

    def test_cuda_profile_file_lifecycle_and_size_limit(self):
        import tempfile

        limit = 16 * 1024 * 1024
        profile = (b'[{"cat":"Session","name":"model_run","ts":0,"dur":3},'
                   b'{"cat":"Node","name":"x_kernel_time","ts":1,"dur":1,'
                   b'"args":{"provider":"CUDAExecutionProvider"}}]')

        def run_case(kind):
            scratch = tempfile.TemporaryDirectory()
            path = os.path.join(scratch.name, 'profile.json')
            outside = None
            if kind in ('limit', 'oversize'):
                raw = profile + b' ' * (limit + (kind == 'oversize') - len(profile))
                with open(path, 'wb') as stream:
                    stream.write(raw)
            elif kind == 'missing':
                pass
            elif kind == 'directory':
                os.mkdir(path)
            elif kind == 'symlink':
                target = os.path.join(scratch.name, 'target.json')
                with open(target, 'wb') as stream:
                    stream.write(profile)
                os.symlink(target, path)
            elif kind == 'outside':
                outside = tempfile.NamedTemporaryFile(delete=False)
                outside.write(profile)
                outside.close()
                path = outside.name
            def end_profiling():
                if kind == 'end_error':
                    raise RuntimeError('private profiler detail')
                return path
            predictor = engines._CudaPredictor(
                types.SimpleNamespace(end_profiling=end_profiling), [], None, scratch)
            predictor.runs = 1
            try:
                if kind == 'limit':
                    result = predictor.finish()
                    self.assertEqual(result, {
                        'dispatch_verified': True, 'backend': 'CUDAExecutionProvider',
                        'cuda_node_events': 1, 'inference_runs': 1, 'instrumented': True})
                else:
                    with self.assertRaisesRegex(engines.EngineError, '^dispatch_unverified$') as caught:
                        predictor.finish()
                    self.assertEqual(caught.exception.args, ('dispatch_unverified',))
                    self.assertNotIn(scratch.name, str(caught.exception))
                    self.assertNotIn('private profiler detail', str(caught.exception))
            finally:
                if outside is not None:
                    os.unlink(outside.name)
            self.assertFalse(os.path.exists(scratch.name))

        for kind in ('limit', 'oversize', 'missing', 'directory', 'symlink', 'outside', 'end_error'):
            with self.subTest(profile=kind):
                run_case(kind)

    def test_cuda_prediction_failure_survives_profiler_cleanup_failure(self):
        m = manifest()
        m['space']['engine'].append('onnxruntime-cuda')
        cfg = {**m['baseline'], 'engine': 'onnxruntime-cuda'}

        class BrokenPredictor:
            def __init__(self):
                self.finish_calls = []
            def __call__(self, *_):
                raise engines.EngineError('invalid_output')
            def finish(self, verify=True):
                self.finish_calls.append(verify)
                raise RuntimeError('private profiler detail')

        predictor = BrokenPredictor()
        with patch.object(engines, '_artifact', return_value=b'model'), \
                patch.object(engines, '_open', return_value=predictor), \
                self.assertRaisesRegex(engines.EngineError, '^invalid_output$') as caught:
            engines.measure(m, cfg, 'baseline', 1)
        self.assertEqual(caught.exception.args, ('invalid_output',))
        self.assertNotIn('private profiler detail', str(caught.exception))
        self.assertEqual(predictor.finish_calls, [False])

    def test_non_regular_and_inert_context_refused(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            fifo = os.path.join(d, 'fifo')
            os.mkfifo(fifo)
            with self.assertRaisesRegex(engines.EngineError, '^invalid_artifact$'):
                engines._artifact({'path': fifo, 'sha256': 'a'*64})
        m = manifest()
        with patch.object(engines, '_artifact', side_effect=AssertionError), self.assertRaisesRegex(engines.EngineError, '^inert_context$'):
            engines.measure(m, {**m['baseline'], 'context': 8, 'padding': 'bucket'}, 'baseline', 1)

    def test_provider_drift_and_options(self):
        class Options:
            pass
        class Session:
            def __init__(self, raw, sess_options, providers):
                self.options = sess_options
            def get_providers(self):
                return ['CPUExecutionProvider', 'other']
        ort = types.SimpleNamespace(SessionOptions=Options, InferenceSession=Session,
                                    get_available_providers=lambda: ['CPUExecutionProvider'])
        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': types.SimpleNamespace()}), self.assertRaisesRegex(engines.EngineError, '^provider_drift$'):
            engines._open('onnxruntime', b'model', 'optimized')

    def test_onnxruntime_option_readback_is_strict_for_both_memory_modes(self):
        class Options:
            def __init__(self):
                self.enable_mem_pattern = False
                self.enable_cpu_mem_arena = False
                self.intra_op_num_threads = 1
                self.inter_op_num_threads = 1

        class Session:
            mutate = None
            def __init__(self, raw, sess_options, providers):
                self.options = sess_options
            def get_providers(self):
                return ['CPUExecutionProvider']
            def get_session_options(self):
                if Session.mutate:
                    name, value = Session.mutate
                    setattr(self.options, name, value)
                return self.options
            def get_inputs(self):
                return [types.SimpleNamespace(name=name, type='tensor(int64)', shape=[1, None])
                        for name in ('input_ids', 'attention_mask')]
            def get_outputs(self):
                return [object()]

        ort = types.SimpleNamespace(SessionOptions=Options, InferenceSession=Session,
                                    get_available_providers=lambda: ['CPUExecutionProvider'])
        numpy = types.SimpleNamespace()
        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': numpy}):
            for memory in ('default', 'optimized'):
                Session.mutate = None
                engines._open('onnxruntime', b'model', memory)
                expected = memory == 'optimized'
                for name in ('enable_mem_pattern', 'enable_cpu_mem_arena'):
                    for invalid in (1, 0):
                        with self.subTest(memory=memory, option=name, value=invalid):
                            Session.mutate = (name, invalid)
                            with self.assertRaisesRegex(engines.EngineError, '^profile_mismatch$'):
                                engines._open('onnxruntime', b'model', memory)
                    Session.mutate = None
                for name in ('intra_op_num_threads', 'inter_op_num_threads'):
                    for invalid in (True, 1.0, 1.5):
                        with self.subTest(memory=memory, option=name, value=invalid):
                            Session.mutate = (name, invalid)
                            with self.assertRaisesRegex(engines.EngineError, '^profile_mismatch$'):
                                engines._open('onnxruntime', b'model', memory)
                Session.mutate = None

    def test_openvino_thread_readback_is_unambiguous_and_cpu_inference_runs(self):
        class Port:
            element_type = 'i64'
            partial_shape = [1, None]
            def __init__(self, name):
                self.name = name
            def get_any_name(self):
                return self.name

        class Compiled:
            threads = '1'
            calls = 0
            inputs = [Port('input_ids'), Port('attention_mask')]
            outputs = [object()]
            def get_property(self, name):
                return ['CPU'] if name == 'EXECUTION_DEVICES' else self.threads
            def __call__(self, feed):
                Compiled.calls += 1
                return {'scores': Logits([[0, 1]])}
            def output(self, index):
                return 'scores'

        class Core:
            def read_model(self, model):
                return model
            def compile_model(self, model, device, properties):
                self.device, self.properties = device, properties
                return Compiled()

        ov = types.SimpleNamespace(Core=Core)
        numpy = types.SimpleNamespace(asarray=lambda x, **_: x, int64=object())
        with patch.dict(sys.modules, {'openvino': ov, 'numpy': numpy}):
            for valid in ('1', 1):
                Compiled.threads = valid
                Compiled.calls = 0
                predictor = engines._open('openvino', b'model', 'default')
                self.assertEqual(predictor([1, 2], [1, 1]).rows, [[0, 1]])
                self.assertEqual(Compiled.calls, 1)
            for invalid in (True, 1.0, 1.5, '01', '1.0'):
                with self.subTest(threads=invalid):
                    Compiled.threads = invalid
                    Compiled.calls = 0
                    with self.assertRaisesRegex(engines.EngineError, '^profile_mismatch$'):
                        engines._open('openvino', b'model', 'default')
                    self.assertEqual(Compiled.calls, 0)

    def test_openvino_requires_exactly_one_accessible_output_per_call(self):
        class Port:
            element_type = 'i64'
            partial_shape = [1, None]
            def __init__(self, name):
                self.name = name
            def get_any_name(self):
                return self.name

        class Response:
            """Mapping-like OpenVINO result without dict-specific behavior."""
            def __init__(self, values):
                self.values = values
            def __getitem__(self, key):
                return self.values[key]
            def __iter__(self):
                return iter(self.values)
            def __len__(self):
                return len(self.values)
            def keys(self):
                return self.values.keys()

        class Compiled:
            inputs = [Port('input_ids'), Port('attention_mask')]
            output_port = Port('scores')
            outputs = [output_port]
            threads = 1
            response = None
            calls = 0
            def get_property(self, name):
                return ['CPU'] if name == 'EXECUTION_DEVICES' else self.threads
            def __call__(self, feed):
                Compiled.calls += 1
                if isinstance(Compiled.response, list):
                    return Compiled.response.pop(0)
                return Compiled.response
            def output(self, index):
                return Compiled.outputs[index]

        class Core:
            def read_model(self, model):
                return model
            def compile_model(self, model, device, properties):
                self.device, self.properties = device, properties
                return Compiled()

        ov = types.SimpleNamespace(Core=Core)
        numpy = types.SimpleNamespace(asarray=lambda x, **_: x, int64=object())
        m = manifest()
        cfg = {**m['baseline'], 'engine': 'openvino'}
        with patch.dict(sys.modules, {'openvino': ov, 'numpy': numpy}), \
                patch.object(engines, '_artifact', return_value=b'model'):
            # Ordinary mapping-style access works, and the port value is scored.
            Compiled.calls = 0
            Compiled.response = Response({Compiled.output_port: ArrayLikeLogits([0.0, 1.0])})
            result = engines.measure(m, cfg, 'baseline', 1)
            self.assertEqual((result['correct'], result['total']), (1, 1))
            self.assertEqual(Compiled.calls, 1)

            malformed = [
                ('no outputs', Response({})),
                ('unexpected key', Response({Port('unexpected'): ArrayLikeLogits([0.0, 1.0])})),
                ('extra output', Response({Compiled.output_port: ArrayLikeLogits([0.0, 1.0]),
                                           Port('private-extra'): ArrayLikeLogits([0.0, 1.0])})),
            ]
            for label, response in malformed:
                with self.subTest(label=label):
                    Compiled.response = response
                    Compiled.calls = 0
                    with self.assertRaisesRegex(engines.EngineError, '^invalid_output$') as caught:
                        engines.measure(m, cfg, 'baseline', 1)
                    self.assertEqual(Compiled.calls, 1)
                    self.assertNotIn('private', str(caught.exception))
                    self.assertNotIn('scores', str(caught.exception))

            # A later malformed result refuses the whole measurement, so an
            # earlier correct prediction cannot be returned as partial scoring.
            m['cases']['baseline'].append({'input_ids': [9], 'expected': 1})
            Compiled.response = [Response({Compiled.output_port: ArrayLikeLogits([0.0, 1.0])}),
                                 Response({Compiled.output_port: ArrayLikeLogits([0.0, 1.0]),
                                           Port('private-extra'): ArrayLikeLogits([1.0, 0.0])})]
            Compiled.calls = 0
            with self.assertRaisesRegex(engines.EngineError, '^invalid_output$') as caught:
                engines.measure(m, cfg, 'baseline', 1)
            self.assertEqual(Compiled.calls, 2)
            self.assertNotIn('private-extra', str(caught.exception))

    def test_invalid_ort_profiling_readback_refuses_and_cleans_scratch(self):
        class Options:
            enable_mem_pattern = False
            enable_cpu_mem_arena = False
            intra_op_num_threads = 1
            inter_op_num_threads = 1
            enable_profiling = False
            profile_file_prefix = None
            def add_session_config_entry(self, key, value):
                pass
            def get_session_config_entry(self, key):
                return '1'

        class Session:
            options = None
            profile_dir = None
            profile_value = True
            def __init__(self, raw, sess_options, providers):
                self.options = sess_options
                Session.profile_dir = os.path.dirname(sess_options.profile_file_prefix)
            def disable_fallback(self):
                pass
            def get_providers(self):
                return ['CUDAExecutionProvider', 'CPUExecutionProvider']
            def get_provider_options(self):
                return {'CUDAExecutionProvider': {'device_id': '0'}}
            def get_session_options(self):
                self.options.enable_profiling = Session.profile_value
                return self.options

        ort = types.SimpleNamespace(SessionOptions=Options, InferenceSession=Session,
                                    get_available_providers=lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'])
        numpy = types.SimpleNamespace()
        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': numpy}):
            for invalid in (False, 1, 0, 'true'):
                with self.subTest(enable_profiling=invalid):
                    Session.profile_value = invalid
                    with self.assertRaisesRegex(engines.EngineError, '^profile_mismatch$'):
                        engines._open('onnxruntime-cuda', b'model', 'default')
                    self.assertFalse(os.path.exists(Session.profile_dir))

    def test_cuda_profile_prefix_is_checked_against_requested_value(self):
        class Options:
            def __init__(self):
                self.enable_mem_pattern = False
                self.enable_cpu_mem_arena = False
                self.intra_op_num_threads = 1
                self.inter_op_num_threads = 1
                self.enable_profiling = False
                self.profile_file_prefix = None
            def add_session_config_entry(self, key, value): pass
            def get_session_config_entry(self, key): return '1'

        class Session:
            constructor_rewrite = False
            drift_after_run = False
            profile_dir = None
            option_reads = 0
            run_calls = 0
            def __init__(self, raw, sess_options, providers):
                self.options = sess_options
                Session.profile_dir = os.path.dirname(sess_options.profile_file_prefix)
                if Session.constructor_rewrite:
                    sess_options.profile_file_prefix += '-rewritten'
            def disable_fallback(self): pass
            def get_providers(self):
                return ['CUDAExecutionProvider', 'CPUExecutionProvider']
            def get_provider_options(self):
                return {'CUDAExecutionProvider': {'device_id': '0'}}
            def get_session_options(self):
                Session.option_reads += 1
                # Return a distinct effective options object. In the constructor
                # mutation case it reflects the rewritten value, which must not
                # become the value this request is authorized to use.
                actual = Options()
                actual.enable_profiling = True
                actual.profile_file_prefix = self.options.profile_file_prefix
                if Session.drift_after_run and Session.option_reads >= 3:
                    actual.profile_file_prefix += '-drift'
                return actual
            def get_inputs(self):
                return [types.SimpleNamespace(name=name, type='tensor(int64)', shape=[1, None])
                        for name in ('input_ids', 'attention_mask')]
            def get_outputs(self): return [object()]
            def run(self, _, feed):
                Session.run_calls += 1
                return [Logits([[0, 1]])]
            def end_profiling(self): return None

        ort = types.SimpleNamespace(SessionOptions=Options, InferenceSession=Session,
            get_available_providers=lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'])
        numpy = types.SimpleNamespace(asarray=lambda value, **kwargs: value, int64=object())
        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': numpy}):
            # A constructor rewrite and an independent readback object both
            # report the replacement. The original requested prefix is still
            # the authority, so construction must refuse before inference.
            Session.constructor_rewrite = True
            Session.drift_after_run = False
            Session.option_reads = Session.run_calls = 0
            with self.assertRaisesRegex(engines.EngineError, '^profile_mismatch$') as caught:
                engines._open('onnxruntime-cuda', b'model', 'default')
            self.assertEqual(Session.run_calls, 0)
            self.assertNotIn(Session.profile_dir, str(caught.exception))
            self.assertFalse(os.path.exists(Session.profile_dir))

            # With an unchanged constructor readback succeeds. A later
            # independent readback drift after run must discard the measurement
            # and remove its profiler scratch directory.
            Session.constructor_rewrite = False
            Session.drift_after_run = True
            Session.option_reads = Session.run_calls = 0
            m = manifest()
            m['space']['engine'].append('onnxruntime-cuda')
            cfg = {**m['baseline'], 'engine': 'onnxruntime-cuda'}
            with patch.object(engines, '_artifact', return_value=b'model'):
                with self.assertRaisesRegex(engines.EngineError, '^profile_mismatch$') as caught:
                    engines.measure(m, cfg, 'baseline', 1)
            self.assertEqual(Session.run_calls, 1)
            self.assertNotIn(Session.profile_dir, str(caught.exception))
            self.assertFalse(os.path.exists(Session.profile_dir))

    def test_adapter_input_ports_are_complete_unique_and_name_driven(self):
        class Port:
            def __init__(self, name):
                self.name = name
                self.type = 'tensor(int64)'
                self.shape = [1, None]
                self.element_type = 'i64'
                self.partial_shape = [1, None]
            def get_any_name(self):
                return self.name

        class Numpy:
            int64 = object()
            @staticmethod
            def asarray(value, **kwargs):
                return value
            @staticmethod
            def zeros(shape, **kwargs):
                return [[0] * shape[1] for _ in range(shape[0])]

        malformed = [
            ('duplicate in two ports', ['input_ids', 'input_ids']),
            ('duplicate in three ports', ['input_ids', 'attention_mask', 'input_ids']),
            ('missing required port', ['input_ids']),
            ('extra port', ['input_ids', 'attention_mask', 'token_type_ids', 'extra']),
        ]

        for engine in ('onnxruntime', 'openvino'):
            for names in (['attention_mask', 'input_ids'],
                          ['token_type_ids', 'attention_mask', 'input_ids']):
                with self.subTest(engine=engine, names=names):
                    observed = []
                    ports = [Port(name) for name in names]
                    if engine == 'onnxruntime':
                        class Options:
                            enable_mem_pattern = False
                            enable_cpu_mem_arena = False
                            intra_op_num_threads = 1
                            inter_op_num_threads = 1
                        class Session:
                            def get_providers(self): return ['CPUExecutionProvider']
                            def get_session_options(self): return Options()
                            def get_inputs(self): return ports
                            def get_outputs(self): return [object()]
                            def run(self, _, feed):
                                observed.append(feed)
                                return [Logits([[0, 1]])]
                        ort = types.SimpleNamespace(SessionOptions=Options,
                            InferenceSession=lambda *args, **kwargs: Session(),
                            get_available_providers=lambda: ['CPUExecutionProvider'])
                        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': Numpy}):
                            predict = engines._open(engine, b'model', 'default')
                            predict([3, 4], [1, 1])
                    else:
                        class Compiled:
                            inputs = ports
                            outputs = [object()]
                            def get_property(self, key):
                                return ['CPU'] if key == 'EXECUTION_DEVICES' else '1'
                            def __call__(self, feed):
                                observed.append(feed)
                                return {'scores': Logits([[0, 1]])}
                            def output(self, index): return 'scores'
                        class Core:
                            def read_model(self, model): return model
                            def compile_model(self, model, device, properties): return Compiled()
                        with patch.dict(sys.modules, {'openvino': types.SimpleNamespace(Core=Core), 'numpy': Numpy}):
                            predict = engines._open(engine, b'model', 'default')
                            predict([3, 4], [1, 1])
                    self.assertEqual(len(observed), 1)
                    feed = observed[0]
                    self.assertEqual(set(feed), set(names))
                    self.assertEqual(feed['input_ids'], [[3, 4]])
                    self.assertEqual(feed['attention_mask'], [[1, 1]])
                    if 'token_type_ids' in names:
                        self.assertEqual(feed['token_type_ids'], [[0, 0]])

            for label, names in malformed:
                with self.subTest(engine=engine, case=label):
                    calls = []
                    ports = [Port(name) for name in names]
                    if engine == 'onnxruntime':
                        class Options:
                            enable_mem_pattern = False
                            enable_cpu_mem_arena = False
                            intra_op_num_threads = 1
                            inter_op_num_threads = 1
                        class Session:
                            def get_providers(self): return ['CPUExecutionProvider']
                            def get_session_options(self): return Options()
                            def get_inputs(self): return ports
                            def get_outputs(self): return [object()]
                            def run(self, *_): calls.append('run')
                        ort = types.SimpleNamespace(SessionOptions=Options,
                            InferenceSession=lambda *args, **kwargs: Session(),
                            get_available_providers=lambda: ['CPUExecutionProvider'])
                        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': Numpy}):
                            with self.assertRaisesRegex(engines.EngineError, '^unsupported_model$'):
                                engines._open(engine, b'model', 'default')
                    else:
                        class Compiled:
                            inputs = ports
                            outputs = [object()]
                            def get_property(self, key):
                                return ['CPU'] if key == 'EXECUTION_DEVICES' else '1'
                            def __call__(self, *_): calls.append('run')
                        class Core:
                            def read_model(self, model): return model
                            def compile_model(self, model, device, properties): return Compiled()
                        with patch.dict(sys.modules, {'openvino': types.SimpleNamespace(Core=Core), 'numpy': Numpy}):
                            with self.assertRaisesRegex(engines.EngineError, '^unsupported_model$'):
                                engines._open(engine, b'model', 'default')
                    self.assertEqual(calls, [])

        # A malformed CUDA port list must also dispose of its temporary profiler directory.
        class Options:
            enable_mem_pattern = False
            enable_cpu_mem_arena = False
            intra_op_num_threads = 1
            inter_op_num_threads = 1
            def add_session_config_entry(self, key, value): pass
            def get_session_config_entry(self, key): return '1'
        class CudaSession:
            profile_dir = None
            def __init__(self, raw, sess_options, providers):
                self.options = sess_options
                CudaSession.profile_dir = os.path.dirname(sess_options.profile_file_prefix)
            def disable_fallback(self): pass
            def get_providers(self): return ['CUDAExecutionProvider', 'CPUExecutionProvider']
            def get_provider_options(self): return {'CUDAExecutionProvider': {'device_id': '0'}}
            def get_session_options(self): return self.options
            def get_inputs(self): return [Port('input_ids'), Port('input_ids')]
            def get_outputs(self): return [object()]
        ort = types.SimpleNamespace(SessionOptions=Options,
            InferenceSession=lambda *args, **kwargs: CudaSession(*args, **kwargs),
            get_available_providers=lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'])
        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': Numpy}):
            with self.assertRaisesRegex(engines.EngineError, '^unsupported_model$'):
                engines._open('onnxruntime-cuda', b'model', 'default')
        self.assertFalse(os.path.exists(CudaSession.profile_dir))

    def test_ort_input_signature_is_stable_after_session_open(self):
        class Port:
            def __init__(self, name, port_type='tensor(int64)', shape=None):
                self.name = name
                self.type = port_type
                self.shape = [1, None] if shape is None else shape

        class Options:
            enable_mem_pattern = False
            enable_cpu_mem_arena = False
            intra_op_num_threads = 1
            inter_op_num_threads = 1

        class Numpy:
            int64 = object()
            @staticmethod
            def asarray(value, **kwargs): return value
            @staticmethod
            def zeros(shape, **kwargs): return [[0] * shape[1] for _ in range(shape[0])]

        for names in (('attention_mask', 'input_ids'),
                      ('token_type_ids', 'attention_mask', 'input_ids')):
            with self.subTest(names=names):
                ports = [Port(name) for name in names]
                observed = []
                class Session:
                    input_reads = 0
                    def get_providers(self): return ['CPUExecutionProvider']
                    def get_session_options(self): return Options()
                    def get_inputs(self):
                        Session.input_reads += 1
                        return ports
                    def get_outputs(self): return [object()]
                    def run(self, _, feed):
                        observed.append(feed)
                        return [Logits([[0, 1]])]

                ort = types.SimpleNamespace(SessionOptions=Options,
                    InferenceSession=lambda *args, **kwargs: Session(),
                    get_available_providers=lambda: ['CPUExecutionProvider'])
                with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': Numpy}):
                    predict = engines._open('onnxruntime', b'model', 'default')
                    # Mutate the exact collection returned by the session after
                    # opening and again between calls. The validated signature
                    # must continue to determine both feeds.
                    ports[:] = [Port('input_ids')]
                    predict([3, 4], [1, 1])
                    ports[:] = [Port('input_ids'), Port('attention_mask'), Port('extra')]
                    predict([5, 6], [1, 1])

                self.assertEqual(Session.input_reads, 1)
                self.assertEqual(len(observed), 2)
                for feed, ids in zip(observed, ([[3, 4]], [[5, 6]])):
                    self.assertEqual(set(feed), set(names))
                    self.assertEqual(feed['input_ids'], ids)
                    self.assertEqual(feed['attention_mask'], [[1, 1]])
                    if 'token_type_ids' in names:
                        self.assertEqual(feed['token_type_ids'], [[0, 0]])

        # The profiled CUDA predictor uses the same captured signature. Its
        # temporary directory is explicitly disposed after these predictions.
        class CudaOptions(Options):
            def __init__(self):
                self.enable_mem_pattern = False
                self.enable_cpu_mem_arena = False
                self.intra_op_num_threads = 1
                self.inter_op_num_threads = 1
                self.enable_profiling = False
                self.profile_file_prefix = None
            def add_session_config_entry(self, key, value): pass
            def get_session_config_entry(self, key): return '1'

        names = ('token_type_ids', 'attention_mask', 'input_ids')
        ports = [Port(name) for name in names]
        observed = []
        class CudaSession:
            profile_dir = None
            input_reads = 0
            def __init__(self, raw, sess_options, providers):
                self.options = sess_options
                CudaSession.profile_dir = os.path.dirname(sess_options.profile_file_prefix)
            def disable_fallback(self): pass
            def get_providers(self): return ['CUDAExecutionProvider', 'CPUExecutionProvider']
            def get_provider_options(self): return {'CUDAExecutionProvider': {'device_id': '0'}}
            def get_session_options(self): return self.options
            def get_inputs(self):
                CudaSession.input_reads += 1
                return ports
            def get_outputs(self): return [object()]
            def run(self, _, feed):
                observed.append(feed)
                return [Logits([[0, 1]])]
            def end_profiling(self): return ''

        ort = types.SimpleNamespace(SessionOptions=CudaOptions,
            InferenceSession=lambda *args, **kwargs: CudaSession(*args, **kwargs),
            get_available_providers=lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'])
        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': Numpy}):
            predict = engines._open('onnxruntime-cuda', b'model', 'default')
            ports[:] = [Port('input_ids')]
            predict([7, 8], [1, 1])
            ports[:] = [Port('input_ids'), Port('attention_mask')]
            predict([9, 10], [1, 1])
            predict.finish(verify=False)
        self.assertEqual(CudaSession.input_reads, 1)
        self.assertEqual([set(feed) for feed in observed], [set(names), set(names)])
        self.assertEqual([feed['token_type_ids'] for feed in observed], [[[0, 0]], [[0, 0]]])
        self.assertFalse(os.path.exists(CudaSession.profile_dir))

    def test_ort_single_pass_input_signatures_validate_type_and_rank(self):
        class Options:
            enable_mem_pattern = False
            enable_cpu_mem_arena = False
            intra_op_num_threads = 1
            inter_op_num_threads = 1

        class Port:
            def __init__(self, name, port_type='tensor(int64)', shape=None):
                self.name = name
                self.type = port_type
                self.shape = [1, None] if shape is None else shape

        for label, bad_port in (
                ('type', Port('attention_mask', 'tensor(float)')),
                ('rank', Port('attention_mask', shape=[None]))):
            with self.subTest(label=label):
                calls = []
                ports = [Port('input_ids'), bad_port]
                class Session:
                    def get_providers(self): return ['CPUExecutionProvider']
                    def get_session_options(self): return Options()
                    def get_inputs(self): return iter(ports)
                    def get_outputs(self): return [object()]
                    def run(self, *_): calls.append('run')

                ort = types.SimpleNamespace(SessionOptions=Options,
                    InferenceSession=lambda *args, **kwargs: Session(),
                    get_available_providers=lambda: ['CPUExecutionProvider'])
                with patch.dict(sys.modules, {'onnxruntime': ort,
                                               'numpy': types.SimpleNamespace()}):
                    with self.assertRaisesRegex(engines.EngineError, '^unsupported_model$'):
                        engines._open('onnxruntime', b'model', 'default')
                self.assertEqual(calls, [])

    def test_ort_options_are_rechecked_before_and_after_each_prediction(self):
        class Options:
            def __init__(self):
                self.enable_mem_pattern = False
                self.enable_cpu_mem_arena = False
                self.intra_op_num_threads = 1
                self.inter_op_num_threads = 1

        class Session:
            drift_at = None
            option_reads = 0
            run_calls = 0
            def __init__(self, raw, sess_options, providers):
                self.options = sess_options
            def get_providers(self):
                return ['CPUExecutionProvider']
            def get_session_options(self):
                Session.option_reads += 1
                if Session.option_reads == Session.drift_at:
                    self.options.intra_op_num_threads = 2
                return self.options
            def get_inputs(self):
                return [types.SimpleNamespace(name=name, type='tensor(int64)', shape=[1, None])
                        for name in ('input_ids', 'attention_mask')]
            def get_outputs(self):
                return [object()]
            def run(self, _, feed):
                Session.run_calls += 1
                return [Logits([[0, 1]])]

        ort = types.SimpleNamespace(SessionOptions=Options, InferenceSession=Session,
                                    get_available_providers=lambda: ['CPUExecutionProvider'])
        numpy = types.SimpleNamespace(asarray=lambda value, **kwargs: value, int64=object())
        m = manifest()
        m['cases']['baseline'] = [
            {'input_ids': [1], 'expected': 1},
            {'input_ids': [2], 'expected': 1},
            {'input_ids': [3], 'expected': 1},
        ]
        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': numpy}), \
                patch.object(engines, '_artifact', return_value=b'model'):
            for memory in ('default', 'optimized'):
                cfg = {**m['baseline'], 'memory': memory}
                Session.option_reads = Session.run_calls = 0
                Session.drift_at = None
                result = engines.measure(m, cfg, 'baseline', 1)
                self.assertEqual((result['correct'], result['total']), (3, 3))
                # Read #1 validates construction; #2 is before row 1; #3 after
                # row 1; #4 before row 2; #5 after row 2.
                for drift_at, expected_runs in ((2, 0), (4, 1), (5, 2), (7, 3)):
                    with self.subTest(memory=memory, drift_at=drift_at):
                        Session.option_reads = Session.run_calls = 0
                        Session.drift_at = drift_at
                        with self.assertRaisesRegex(engines.EngineError, '^profile_mismatch$'):
                            engines.measure(m, cfg, 'baseline', 1)
                        self.assertEqual(Session.run_calls, expected_runs)
                        self.assertEqual(Session.option_reads, drift_at)

    def test_openvino_threads_are_rechecked_with_device_before_and_after_each_prediction(self):
        class Port:
            element_type = 'i64'
            partial_shape = [1, None]
            def __init__(self, name): self.name = name
            def get_any_name(self): return self.name

        class Compiled:
            thread_reads = 0
            drift_at = None
            run_calls = 0
            inputs = [Port('input_ids'), Port('attention_mask')]
            outputs = [object()]
            def get_property(self, name):
                if name == 'EXECUTION_DEVICES':
                    return ['CPU']
                Compiled.thread_reads += 1
                if Compiled.thread_reads == Compiled.drift_at:
                    return '2'
                return '1'
            def __call__(self, feed):
                Compiled.run_calls += 1
                return {'scores': Logits([[0, 1]])}
            def output(self, index): return 'scores'

        class Core:
            def read_model(self, model): return model
            def compile_model(self, model, device, properties): return Compiled()

        m = manifest()
        m['cases']['baseline'] = [
            {'input_ids': [1], 'expected': 1},
            {'input_ids': [2], 'expected': 1},
            {'input_ids': [3], 'expected': 1},
        ]
        cfg = {**m['baseline'], 'engine': 'openvino', 'memory': 'default'}
        with patch.dict(sys.modules, {'openvino': types.SimpleNamespace(Core=Core),
                                      'numpy': types.SimpleNamespace(asarray=lambda value, **kwargs: value,
                                                                     int64=object())}), \
                patch.object(engines, '_artifact', return_value=b'model'):
            for drift_at, expected_runs in ((2, 0), (4, 1), (5, 2), (7, 3)):
                with self.subTest(drift_at=drift_at):
                    Compiled.thread_reads = Compiled.run_calls = 0
                    Compiled.drift_at = drift_at
                    with self.assertRaisesRegex(engines.EngineError, '^profile_mismatch$'):
                        engines.measure(m, cfg, 'baseline', 1)
                    self.assertEqual(Compiled.run_calls, expected_runs)
                    self.assertEqual(Compiled.thread_reads, drift_at)

    def test_device_readback_requires_bounded_ordered_plain_names(self):
        class StrLookalike(str):
            def __eq__(self, other):
                return True

        class ObjLookalike:
            def __eq__(self, other):
                return True

        class EqualList(list):
            def __eq__(self, other):
                return True

        class EqualContainer:
            def __eq__(self, other):
                return True

        class GuardedEndlessSource:
            def __init__(self, prefix):
                self.prefix = tuple(prefix)
                self.reads = 0
            def __iter__(self):
                return self
            def __next__(self):
                self.reads += 1
                if self.reads <= len(self.prefix):
                    return self.prefix[self.reads - 1]
                raise AssertionError('read past expected entries plus one surplus')

        class Port:
            def __init__(self, name):
                self.name = name
                self.type = 'tensor(int64)'
                self.shape = [1, None]
                self.element_type = 'i64'
                self.partial_shape = [1, None]
            def get_any_name(self):
                return self.name

        class Options:
            def __init__(self):
                self.enable_mem_pattern = False
                self.enable_cpu_mem_arena = False
                self.intra_op_num_threads = 1
                self.inter_op_num_threads = 1
                self.enable_profiling = False
                self.profile_file_prefix = None
                self.entries = {}
            def add_session_config_entry(self, key, value):
                self.entries[key] = value
            def get_session_config_entry(self, key):
                return self.entries[key]

        numpy = types.SimpleNamespace(asarray=lambda value, **kwargs: value,
                                      zeros=lambda shape, **kwargs: [[0] * shape[1]],
                                      int64=object())

        def run_open(engine, factory, device_id='0'):
            if engine in ('onnxruntime', 'onnxruntime-cuda'):
                cuda = engine == 'onnxruntime-cuda'
                state = {'profile_dir': None, 'run_calls': 0}

                class Session:
                    def __init__(self, raw, sess_options, providers):
                        self.options = sess_options
                        if cuda:
                            state['profile_dir'] = os.path.dirname(sess_options.profile_file_prefix)
                    def disable_fallback(self):
                        pass
                    def get_providers(self):
                        return factory()
                    def get_provider_options(self):
                        return {'CUDAExecutionProvider': {'device_id': device_id}}
                    def get_session_options(self):
                        return self.options
                    def get_inputs(self):
                        return [Port('input_ids'), Port('attention_mask')]
                    def get_outputs(self):
                        return [object()]
                    def run(self, _, feed):
                        state['run_calls'] += 1
                        return [Logits([[0, 1]])]
                    def end_profiling(self):
                        return ''

                ort = types.SimpleNamespace(
                    SessionOptions=Options,
                    InferenceSession=Session,
                    get_available_providers=lambda: ['CPUExecutionProvider', 'CUDAExecutionProvider'],
                )
                with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': numpy}):
                    return engines._open(engine, b'model', 'default'), state

            state = {'profile_dir': None, 'run_calls': 0}

            class Compiled:
                inputs = [Port('input_ids'), Port('attention_mask')]
                outputs = [object()]
                def get_property(self, name):
                    return factory() if name == 'EXECUTION_DEVICES' else '1'
                def __call__(self, feed):
                    state['run_calls'] += 1
                    return {'scores': Logits([[0, 1]])}
                def output(self, index):
                    return 'scores'

            class Core:
                def read_model(self, model):
                    return model
                def compile_model(self, model, device, properties):
                    return Compiled()

            with patch.dict(sys.modules, {'openvino': types.SimpleNamespace(Core=Core), 'numpy': numpy}):
                return engines._open(engine, b'model', 'default'), state

        engines_expected = [
            ('onnxruntime', ('CPUExecutionProvider',)),
            ('onnxruntime-cuda', ('CUDAExecutionProvider', 'CPUExecutionProvider')),
            ('openvino', ('CPU',)),
        ]

        orig_mkdtemp = engines.tempfile.TemporaryDirectory

        for engine, expected in engines_expected:
            # Valid return shapes: list, tuple, and finite ordered iterator.
            for shape_name, factory in (
                ('list', lambda e=expected: list(e)),
                ('tuple', lambda e=expected: tuple(e)),
                ('generator', lambda e=expected: (name for name in e)),
            ):
                with self.subTest(engine=engine, valid=shape_name):
                    predict, state = run_open(engine, factory)
                    if engine == 'onnxruntime-cuda':
                        predict.finish(verify=False)
                        self.assertFalse(os.path.exists(state['profile_dir']))

            # Invalid readbacks must raise sanitized provider_drift and clean up profiler scratch.
            guarded_holder = []

            def make_guarded(e=expected):
                src = GuardedEndlessSource((*e, 'private-surplus'))
                guarded_holder.append(src)
                return src

            invalid_factories = [
                ('mapping', lambda e=expected: {name: 'private-val' for name in e}),
                ('mapping_proxy', lambda e=expected: types.MappingProxyType({name: 'private' for name in e})),
                ('set', lambda e=expected: set(e)),
                ('frozenset', lambda e=expected: frozenset(e)),
                ('string', lambda e=expected: e[0]),
                ('bytes', lambda e=expected: e[0].encode('ascii')),
                ('bytearray', lambda e=expected: bytearray(e[0].encode('ascii'))),
                ('str_subclass', lambda e=expected: [StrLookalike('private') for _ in e]),
                ('obj_lookalike', lambda e=expected: [ObjLookalike() for _ in e]),
                ('equal_list_wrong', lambda e=expected: EqualList(['private-wrong'])),
                ('equal_container', lambda: EqualContainer()),
                ('surplus_entry', lambda e=expected: [*e, 'private-surplus']),
                ('surplus_duplicate', lambda e=expected: [*e, e[0]]),
                ('empty', lambda: []),
                ('wrong_case', lambda e=expected: [name.lower() for name in e]),
                ('guarded_endless', make_guarded),
            ]
            if len(expected) == 2:
                invalid_factories.extend([
                    ('reversed_order', lambda e=expected: [e[1], e[0]]),
                    ('missing_fallback', lambda e=expected: [e[0]]),
                ])

            for label, factory in invalid_factories:
                with self.subTest(engine=engine, invalid=label):
                    guarded_holder.clear()
                    captured_dir = []
                    if engine == 'onnxruntime-cuda':
                        def tracking_tmpdir(*args, **kwargs):
                            tmp = orig_mkdtemp(*args, **kwargs)
                            captured_dir.append(tmp.name)
                            return tmp
                        with patch.object(engines.tempfile, 'TemporaryDirectory', side_effect=tracking_tmpdir), \
                                self.assertRaises(engines.EngineError) as caught:
                            run_open(engine, factory)
                        self.assertTrue(captured_dir)
                        self.assertFalse(os.path.exists(captured_dir[0]))
                    else:
                        with self.assertRaises(engines.EngineError) as caught:
                            run_open(engine, factory)
                    self.assertEqual(caught.exception.args, ('provider_drift',))
                    self.assertNotIn('private', str(caught.exception))
                    if label == 'guarded_endless':
                        self.assertEqual(guarded_holder[0].reads, len(expected) + 1)

        # Preserve existing CUDA device_id check on open.
        captured_dir = []
        def tracking_tmpdir(*args, **kwargs):
            tmp = orig_mkdtemp(*args, **kwargs)
            captured_dir.append(tmp.name)
            return tmp
        with patch.object(engines.tempfile, 'TemporaryDirectory', side_effect=tracking_tmpdir), \
                self.assertRaises(engines.EngineError) as caught:
            run_open('onnxruntime-cuda', lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'], device_id='1')
        self.assertEqual(caught.exception.args, ('provider_drift',))
        self.assertTrue(captured_dir)
        self.assertFalse(os.path.exists(captured_dir[0]))

    def test_device_readback_drift_after_later_call_has_no_partial_score(self):
        class Port:
            def __init__(self, name):
                self.name = name
                self.type = 'tensor(int64)'
                self.shape = [1, None]
                self.element_type = 'i64'
                self.partial_shape = [1, None]
            def get_any_name(self):
                return self.name

        class Options:
            def __init__(self):
                self.enable_mem_pattern = False
                self.enable_cpu_mem_arena = False
                self.intra_op_num_threads = 1
                self.inter_op_num_threads = 1
                self.enable_profiling = False
                self.profile_file_prefix = None
                self.entries = {}
            def add_session_config_entry(self, key, value):
                self.entries[key] = value
            def get_session_config_entry(self, key):
                return self.entries[key]

        class GuardedEndlessSource:
            def __init__(self, prefix):
                self.prefix = tuple(prefix)
                self.reads = 0
            def __iter__(self):
                return self
            def __next__(self):
                self.reads += 1
                if self.reads <= len(self.prefix):
                    return self.prefix[self.reads - 1]
                raise AssertionError('read past expected entries plus one surplus')

        numpy = types.SimpleNamespace(asarray=lambda value, **kwargs: value,
                                      zeros=lambda shape, **kwargs: [[0] * shape[1]],
                                      int64=object())
        m = manifest()
        m['space']['engine'].append('onnxruntime-cuda')
        m['cases']['baseline'] = [
            {'input_ids': [1], 'expected': 1},
            {'input_ids': [2], 'expected': 1},
        ]

        scenarios = [
            ('onnxruntime', ('CPUExecutionProvider',), 5),
            ('onnxruntime-cuda', ('CUDAExecutionProvider', 'CPUExecutionProvider'), 5),
            ('openvino', ('CPU',), 4),
        ]

        for engine, expected, drift_at in scenarios:
            for kind in ('mapping', 'guarded_endless'):
                with self.subTest(engine=engine, kind=kind):
                    cfg = {**m['baseline'], 'engine': engine, 'memory': 'default'}
                    state = {'reads': 0, 'runs': 0, 'profile_dir': None, 'guarded': None}

                    def next_devices(e=expected, k=kind, s=state, target=drift_at):
                        s['reads'] += 1
                        if s['reads'] == target:
                            if k == 'mapping':
                                return {name: 'private-val' for name in e}
                            src = GuardedEndlessSource((*e, 'private-surplus'))
                            s['guarded'] = src
                            return src
                        return list(e)

                    if engine in ('onnxruntime', 'onnxruntime-cuda'):
                        cuda = engine == 'onnxruntime-cuda'

                        class Session:
                            def __init__(self, raw, sess_options, providers):
                                self.options = sess_options
                                if cuda:
                                    state['profile_dir'] = os.path.dirname(sess_options.profile_file_prefix)
                            def disable_fallback(self):
                                pass
                            def get_providers(self):
                                return next_devices()
                            def get_provider_options(self):
                                return {'CUDAExecutionProvider': {'device_id': '0'}}
                            def get_session_options(self):
                                return self.options
                            def get_inputs(self):
                                return [Port('input_ids'), Port('attention_mask')]
                            def get_outputs(self):
                                return [object()]
                            def run(self, _, feed):
                                state['runs'] += 1
                                return [Logits([[0, 1]])]
                            def end_profiling(self):
                                return ''

                        ort = types.SimpleNamespace(
                            SessionOptions=Options,
                            InferenceSession=Session,
                            get_available_providers=lambda: ['CPUExecutionProvider', 'CUDAExecutionProvider'],
                        )
                        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': numpy}), \
                                patch.object(engines, '_artifact', return_value=b'model'), \
                                self.assertRaises(engines.EngineError) as caught:
                            engines.measure(m, cfg, 'baseline', 1)
                    else:
                        class Compiled:
                            inputs = [Port('input_ids'), Port('attention_mask')]
                            outputs = [object()]
                            def get_property(self, name):
                                return next_devices() if name == 'EXECUTION_DEVICES' else '1'
                            def __call__(self, feed):
                                state['runs'] += 1
                                return {'scores': Logits([[0, 1]])}
                            def output(self, index):
                                return 'scores'

                        class Core:
                            def read_model(self, model):
                                return model
                            def compile_model(self, model, device, properties):
                                return Compiled()

                        with patch.dict(sys.modules, {'openvino': types.SimpleNamespace(Core=Core), 'numpy': numpy}), \
                                patch.object(engines, '_artifact', return_value=b'model'), \
                                self.assertRaises(engines.EngineError) as caught:
                            engines.measure(m, cfg, 'baseline', 1)

                    self.assertEqual(caught.exception.args, ('provider_drift',))
                    self.assertNotIn('private', str(caught.exception))
                    self.assertEqual(state['runs'], 1)
                    if kind == 'guarded_endless':
                        self.assertEqual(state['guarded'].reads, len(expected) + 1)
                    if engine == 'onnxruntime-cuda':
                        self.assertIsNotNone(state['profile_dir'])
                        self.assertFalse(os.path.exists(state['profile_dir']))


if __name__ == '__main__':
    unittest.main()
