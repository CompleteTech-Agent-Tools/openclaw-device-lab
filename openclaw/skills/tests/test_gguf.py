from array import array
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

PATH = Path(__file__).resolve().parents[1] / 'device-lab/scripts/gguf_adapter.py'
spec = importlib.util.spec_from_file_location('device_lab_gguf', PATH)
gguf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gguf)


class FakeLlama:
    metadata = {'general.architecture': 'family', 'general.version': 'v1',
                'tokenizer.ggml.model': 'tokenizer', 'general.file_type': '2'}
    mutation = None
    phase_mutations = {}
    instances = []
    evaluated = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.n_batch = kwargs['n_batch']
        self.model_params = types.SimpleNamespace(n_gpu_layers=kwargs['n_gpu_layers'], use_mmap=kwargs['use_mmap'])
        self.context_params = types.SimpleNamespace(**{k: kwargs[k] for k in ('n_ctx', 'n_batch', 'n_threads', 'n_threads_batch')})
        self.scores = [[0, 1, 3, 2] for _ in range(kwargs['n_ctx'])]
        self.closed = False
        self.n_tokens = 0
        self.instances.append(self)
        if self.mutation:
            self.mutation(self)

    def n_ctx(self):
        return self.context_params.n_ctx

    def n_vocab(self):
        return 4

    def tokenize(self, prompt, add_bos, special):
        assert add_bos and not special
        tokens = [0, {b'a': 1, b'dev': 2, b'confirm': 3}[prompt.split()[0]]]
        callback = type(self).phase_mutations.get('tokenize')
        if callback:
            callback(self, prompt)
        return tokens

    def reset(self):
        self.n_tokens = 0
        callback = type(self).phase_mutations.get('reset')
        if callback:
            callback(self)

    def eval(self, tokens):
        type(self).evaluated.append(tuple(tokens))
        self.n_tokens += len(tokens)
        callback = type(self).phase_mutations.get('eval')
        if callback:
            callback(self, len(type(self).evaluated))

    def close(self):
        self.closed = True
        self.close_count = getattr(self, 'close_count', 0) + 1
        callback = type(self).phase_mutations.get('close')
        if callback:
            callback(self)


class GGUFTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = os.path.join(self.temp.name, 'model.gguf')
        with open(self.path, 'wb') as f:
            f.write(b'operator artifact')
        self.manifest = {
            'schema': 'device-lab/gguf/1',
            'model': {'family': 'family', 'revision': 'v1', 'tokenizer': 'tokenizer',
                      'variants': [{'id': 'q4', 'path': self.path, 'file_type': 2,
                                    'sha256': hashlib.sha256(b'operator artifact').hexdigest()}]},
            'base': {'variant': 'q4', 'n_ctx': 16, 'n_batch': 8, 'n_threads': 2, 'use_mmap': True},
            'space': {'n_threads': [1, 2], 'use_mmap': [False]},
            'cases': {'baseline': [{'prompt': 'a secret prompt', 'expected_token': 2}],
                      'dev': [{'prompt': 'dev prompt', 'expected_token': 1}],
                      'confirm-1': [{'prompt': 'confirm prompt', 'expected_token': 2}]},
        }
        self.fake = types.SimpleNamespace(Llama=FakeLlama, __version__='0.3.0')
        affinity = mock.patch.object(gguf.os, 'sched_getaffinity', return_value={0, 1}, create=True)
        affinity.start()
        self.addCleanup(affinity.stop)
        self.modules = mock.patch.dict(sys.modules, {'llama_cpp': self.fake})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        FakeLlama.mutation = None
        FakeLlama.phase_mutations = {}
        FakeLlama.instances = []
        FakeLlama.evaluated = []
        self.addCleanup(setattr, FakeLlama, 'mutation', None)
        self.addCleanup(setattr, FakeLlama, 'phase_mutations', {})

    def measure(self, config=None, split='baseline'):
        return gguf.measure(self.manifest, config or self.manifest['base'], split, 42)

    def test_plan_does_not_read_or_import_and_returns_copies(self):
        with mock.patch('os.open', side_effect=AssertionError('opened')):
            base, space = gguf.plan(self.manifest)
        base['n_ctx'] = 5
        space['n_threads'].append(3)
        self.assertEqual(self.manifest['base']['n_ctx'], 16)
        self.assertEqual(self.manifest['space']['n_threads'], [1, 2])
        self.assertEqual(set(space), set(self.manifest['base']))
        self.assertEqual(space['use_mmap'], [True, False])
        self.assertEqual(space['n_ctx'], [16])

    def test_prompt_utf8_byte_ceiling_and_unencodable_surrogate(self):
        at_limit = '\N{LATIN SMALL LETTER E WITH ACUTE}' * 32768
        self.assertEqual(len(at_limit.encode('utf-8')), 65536)
        over_limit = at_limit + 'x'
        self.assertEqual(len(over_limit.encode('utf-8')), 65537)

        for prompt, valid in ((at_limit, True), (over_limit, False), ('bad\ud800prompt', False)):
            for group in ('baseline', 'dev', 'confirm-1'):
                with self.subTest(byte_length=len(prompt.encode('utf-8', 'replace')), group=group):
                    manifest = copy.deepcopy(self.manifest)
                    manifest['cases'][group][0]['prompt'] = prompt
                    # A malformed supplied group must fail while planning, before
                    # the artifact path can be opened or the runtime imported.
                    with mock.patch('os.open', side_effect=AssertionError('artifact accessed')) as opened:
                        if valid:
                            gguf.plan(manifest)
                        else:
                            with self.assertRaisesRegex(gguf.GGUFError, '^invalid_manifest$'):
                                gguf.plan(manifest)
                        opened.assert_not_called()

    def test_tokenizer_receives_exact_utf8_bytes_and_fixed_options(self):
        prompt = '\N{LATIN SMALL LETTER E WITH ACUTE}' * 32768
        self.manifest['cases']['baseline'][0]['prompt'] = prompt
        seen = []

        def tokenize(model, raw, add_bos, special):
            seen.append((raw, add_bos, special))
            if raw == prompt.encode('utf-8'):
                return [0, 1]
            if raw.startswith(b'dev'):
                return [0, 2]
            return [0, 3]

        with mock.patch.object(FakeLlama, 'tokenize', autospec=True, side_effect=tokenize):
            result = self.measure()
        self.assertEqual(seen[0], (prompt.encode('utf-8'), True, False))
        self.assertEqual((result['correct'], result['total']), (1, 1))

    def test_context_capacity_requires_one_prediction_slot_in_every_group(self):
        original_cases = self.manifest['cases']
        self.manifest['cases'] = {
            'baseline': [{'prompt': 'a selected', 'expected_token': 2}],
            'dev': [{'prompt': 'dev other', 'expected_token': 1}],
            'confirm-1': [{'prompt': 'confirm capacity', 'expected_token': 3}],
        }

        def tokenize(model, raw, add_bos, special):
            self.assertTrue(add_bos)
            self.assertFalse(special)
            if raw.startswith(b'confirm'):
                return [0] * 16
            if raw.startswith(b'a'):
                return [0] * 15
            return [0, 2]

        try:
            FakeLlama.instances = []
            FakeLlama.evaluated = []
            with mock.patch.object(FakeLlama, 'tokenize', autospec=True, side_effect=tokenize):
                with self.assertRaisesRegex(gguf.GGUFError, '^context_exceeded$') as caught:
                    self.measure(split='baseline')
            self.assertEqual(str(caught.exception), 'context_exceeded')
            self.assertEqual(FakeLlama.evaluated, [])
            self.assertEqual(len(FakeLlama.instances), 1)
            self.assertTrue(FakeLlama.instances[0].closed)

            # Removing the over-capacity confirmation case proves context-1 is
            # accepted and leaves the selected prompt available for scoring.
            self.manifest['cases']['confirm-1'] = [{'prompt': 'confirm capacity', 'expected_token': 3}]
            with mock.patch.object(FakeLlama, 'tokenize', autospec=True,
                                   side_effect=lambda model, raw, **kw:
                                   [0] * 15 if raw.startswith(b'a') else
                                   [0, 2] if raw.startswith(b'dev') else [0, 3]):
                result = self.measure(split='baseline')
            self.assertEqual(result['total'], 1)
            self.assertEqual(FakeLlama.evaluated, [(0,) * 15])
        finally:
            self.manifest['cases'] = original_cases

    def test_matched_digest_and_correctness(self):
        first = self.measure()
        candidate = dict(self.manifest['base'], n_threads=1, use_mmap=False)
        second = self.measure(candidate)
        self.assertEqual((first['correct'], first['total']), (1, 1))
        self.assertEqual(first['case_digest'], second['case_digest'])
        self.assertEqual(len(first['case_digest']), 64)
        self.assertEqual(second['effective'], candidate)
        self.assertEqual(second['details']['runtime_version'], '0.3.0')
        self.assertEqual(second['details']['model_sha256'], self.manifest['model']['variants'][0]['sha256'])
        self.assertEqual(second['details']['file_type'], 2)
        self.assertEqual(gguf.measure(self.manifest, candidate, 'baseline', 99)['case_digest'], first['case_digest'])
        self.assertEqual(self.measure(split='dev')['correct'], 0)
        self.assertNotIn('secret prompt', str(first))
        self.assertNotIn(self.path, str(first))

    def test_mmap_modes_have_same_scores_and_case_binding(self):
        on = self.measure(dict(self.manifest['base'], use_mmap=True))
        off_config = dict(self.manifest['base'], use_mmap=False)
        off = self.measure(off_config)
        self.assertEqual((on['correct'], on['total']), (off['correct'], off['total']))
        self.assertEqual(on['case_digest'], off['case_digest'])
        self.assertEqual(on['effective']['use_mmap'], True)
        self.assertEqual(off['effective']['use_mmap'], False)

    def test_refuse_unpinned_shards_and_overlapping_cases(self):
        for mutate in (
            lambda m: m['model']['variants'][0].update(path='/tmp/model-00001-of-00002.gguf'),
            lambda m: m['cases']['dev'][0].update(prompt=m['cases']['baseline'][0]['prompt']),
            lambda m: m['model']['variants'][0].update(sha256='x' * 64),
            lambda m: m.update(schema='wrong'),
            lambda m: m['base'].update(n_threads=True),
            lambda m: m['cases']['baseline'].append(dict(m['cases']['baseline'][0])),
            lambda m: m['model']['variants'].append(dict(m['model']['variants'][0], id='alias')),
            lambda m: m['model']['variants'].append(dict(m['model']['variants'][0], id='alias', sha256='a' * 64)),
        ):
            manifest = copy.deepcopy(self.manifest)
            mutate(manifest)
            with self.subTest(manifest=manifest['schema']), self.assertRaises(gguf.GGUFError):
                gguf.plan(manifest)

    def test_distinct_strings_with_identical_tokens_rejected_before_grading(self):
        for split in ('dev', 'confirm-1'):
            rows = self.manifest['cases'][split]
            rows.append({'prompt': 'dev alias', 'expected_token': 2})
            try:
                FakeLlama.instances = []
                with self.subTest(split=split), mock.patch.object(FakeLlama, 'eval') as evaluate:
                    with self.assertRaisesRegex(gguf.GGUFError, '^duplicate_token_sequence$'):
                        self.measure()
                    evaluate.assert_not_called()
                    self.assertEqual(len(FakeLlama.instances), 1)
                    self.assertTrue(FakeLlama.instances[0].closed)
            finally:
                rows.pop()

    def test_reused_token_buffer_is_snapshotted_across_splits(self):
        original_cases = self.manifest['cases']
        self.manifest['cases'] = {
            'baseline': [{'prompt': 'a first', 'expected_token': 2},
                         {'prompt': 'a second', 'expected_token': 3}],
            'dev': [{'prompt': 'dev first', 'expected_token': 1},
                    {'prompt': 'dev second', 'expected_token': 2}],
            'confirm-1': [{'prompt': 'confirm first', 'expected_token': 3},
                          {'prompt': 'confirm second', 'expected_token': 1}],
        }
        ids = {b'a first': (0, 1), b'a second': (0, 2),
               b'dev first': (0, 3), b'dev second': (1, 1),
               b'confirm first': (1, 2), b'confirm second': (1, 3)}
        try:
            # Fresh lists define the expected per split digest and eval inputs.
            fresh_results = {}
            for split in ('baseline', 'dev', 'confirm-1'):
                FakeLlama.evaluated = []
                with mock.patch.object(FakeLlama, 'tokenize', autospec=True,
                                       side_effect=lambda self, raw, **kw: list(ids[raw])):
                    result = self.measure(split=split)
                fresh_results[split] = (result['case_digest'], list(FakeLlama.evaluated))

            shared = [0, 0]
            def reuse_buffer(model, raw, **kwargs):
                shared[:] = ids[raw]
                return shared

            # Reverse mapping order to ensure group validation order cannot mask mutation.
            self.manifest['cases'] = dict(reversed(list(self.manifest['cases'].items())))
            for split in ('confirm-1', 'dev', 'baseline'):
                FakeLlama.evaluated = []
                with mock.patch.object(FakeLlama, 'tokenize', autospec=True, side_effect=reuse_buffer):
                    result = self.measure(split=split)
                self.assertEqual((result['case_digest'], FakeLlama.evaluated), fresh_results[split])
        finally:
            self.manifest['cases'] = original_cases

    def test_case_binding_uses_effective_tokens(self):
        before = self.measure()['case_digest']
        self.manifest['cases']['baseline'][0]['prompt'] = 'a different string'
        self.assertEqual(self.measure()['case_digest'], before)
        with mock.patch.object(FakeLlama, 'tokenize', autospec=True,
                               side_effect=lambda self, raw, **kw: [1, raw[0] % 4]):
            self.assertNotEqual(self.measure()['case_digest'], before)

    def test_effective_case_validation_rejects_bad_vocab_and_tokens_before_scoring(self):
        bad_cases = (
            ('invalid vocabulary', lambda model: setattr(model, 'n_vocab', lambda: 0),
             lambda raw: [0], 'invalid_vocabulary'),
            ('boolean vocabulary', lambda model: setattr(model, 'n_vocab', lambda: True),
             lambda raw: [0], 'invalid_vocabulary'),
            ('negative vocabulary', lambda model: setattr(model, 'n_vocab', lambda: -1),
             lambda raw: [0], 'invalid_vocabulary'),
            ('boolean token', None, lambda raw: [0, True], 'invalid_case'),
            ('negative token', None, lambda raw: [0, -1], 'invalid_case'),
            ('token equals vocabulary', None, lambda raw: [0, 4], 'invalid_case'),
            ('empty tokens', None, lambda raw: [], 'context_exceeded'),
            ('tuple tokens', None, lambda raw: (0, 1), 'context_exceeded'),
            ('bytes tokens', None, lambda raw: b'\x00\x01', 'context_exceeded'),
        )
        for label, mutate, tokenize, code in bad_cases:
            FakeLlama.instances = []
            FakeLlama.evaluated = []
            FakeLlama.mutation = staticmethod(mutate) if mutate else None
            with self.subTest(case=label), mock.patch.object(
                    FakeLlama, 'tokenize', autospec=True,
                    side_effect=lambda model, raw, add_bos, special, f=tokenize: f(raw)):
                with self.assertRaisesRegex(gguf.GGUFError, '^' + code + '$'):
                    self.measure()
            self.assertEqual(FakeLlama.evaluated, [])
            self.assertEqual(len(FakeLlama.instances), 1)
            self.assertTrue(FakeLlama.instances[0].closed)

    def test_effective_cases_validate_all_groups_before_any_scoring(self):
        # A baseline measurement must still validate the confirmation group's
        # expected token before evaluating the selected baseline case.
        self.manifest['cases']['confirm-1'][0]['expected_token'] = 4
        FakeLlama.instances = []
        FakeLlama.evaluated = []
        with self.assertRaisesRegex(gguf.GGUFError, '^invalid_case$'):
            self.measure(split='baseline')
        self.assertEqual(FakeLlama.evaluated, [])
        self.assertEqual(len(FakeLlama.instances), 1)
        self.assertTrue(FakeLlama.instances[0].closed)

        # An invalid prompt token in an unselected group also blocks scoring.
        self.manifest['cases']['confirm-1'][0]['expected_token'] = 2
        FakeLlama.instances = []
        FakeLlama.evaluated = []
        with mock.patch.object(FakeLlama, 'tokenize', autospec=True,
                               side_effect=lambda model, raw, **kw:
                               ([0, 4] if raw.startswith(b'confirm') else
                                [0, 2] if raw.startswith(b'dev') else [0, 1])):
            with self.assertRaisesRegex(gguf.GGUFError, '^invalid_case$'):
                self.measure(split='baseline')
        self.assertEqual(FakeLlama.evaluated, [])
        self.assertEqual(len(FakeLlama.instances), 1)
        self.assertTrue(FakeLlama.instances[0].closed)

    def test_unreadable_initial_vocabulary_is_sanitized(self):
        with mock.patch.object(FakeLlama, 'n_vocab', side_effect=RuntimeError('private detail')):
            with self.assertRaisesRegex(gguf.GGUFError, '^invalid_vocabulary$'):
                self.measure()
        self.assertEqual(FakeLlama.evaluated, [])
        self.assertEqual(FakeLlama.instances[0].close_count, 1)

    def test_vocabulary_change_during_unselected_tokenization_is_rejected(self):
        FakeLlama.instances = []
        FakeLlama.evaluated = []

        def change_on_dev(model, prompt):
            if prompt.startswith(b'dev '):
                model.n_vocab = lambda: 5

        FakeLlama.phase_mutations = {'tokenize': change_on_dev}
        with self.assertRaisesRegex(gguf.GGUFError, '^invalid_vocabulary$'):
            self.measure(split='baseline')
        self.assertEqual(FakeLlama.evaluated, [])
        self.assertEqual(len(FakeLlama.instances), 1)
        self.assertEqual(FakeLlama.instances[0].close_count, 1)

    def test_vocabulary_change_at_reset_is_rejected_before_evaluation(self):
        FakeLlama.instances = []
        FakeLlama.evaluated = []
        FakeLlama.phase_mutations = {
            'reset': lambda model: setattr(model, 'n_vocab', lambda: 5)}
        with self.assertRaisesRegex(gguf.GGUFError, '^invalid_vocabulary$'):
            self.measure()
        self.assertEqual(FakeLlama.evaluated, [])
        self.assertEqual(len(FakeLlama.instances), 1)
        self.assertEqual(FakeLlama.instances[0].close_count, 1)

    def test_vocabulary_change_between_cases_stops_before_next_evaluation(self):
        self.manifest['cases']['baseline'].append(
            {'prompt': 'a second prompt', 'expected_token': 3})
        FakeLlama.instances = []
        FakeLlama.evaluated = []

        def change_after_first_eval(model, count):
            if count == 1:
                model.n_vocab = lambda: 5

        FakeLlama.phase_mutations = {'eval': change_after_first_eval}
        with mock.patch.object(FakeLlama, 'tokenize', autospec=True,
                               side_effect=lambda model, raw, **kw:
                               ([0, 0] if raw == b'a second prompt' else
                                [0, 2] if raw.startswith(b'dev') else
                                [0, 3] if raw.startswith(b'confirm') else [0, 1])):
            with self.assertRaisesRegex(gguf.GGUFError, '^invalid_vocabulary$'):
                self.measure()
        self.assertEqual(FakeLlama.evaluated, [(0, 1)])
        self.assertEqual(len(FakeLlama.instances), 1)
        self.assertEqual(FakeLlama.instances[0].close_count, 1)

    def test_vocabulary_change_on_last_evaluation_returns_no_partial_score(self):
        FakeLlama.instances = []
        FakeLlama.evaluated = []

        def change_after_last_eval(model, count):
            model.n_vocab = lambda: 5

        FakeLlama.phase_mutations = {'eval': change_after_last_eval}
        with self.assertRaisesRegex(gguf.GGUFError, '^invalid_vocabulary$') as raised:
            self.measure()
        self.assertEqual(str(raised.exception), 'invalid_vocabulary')
        self.assertEqual(FakeLlama.evaluated, [(0, 1)])
        self.assertEqual(len(FakeLlama.instances), 1)
        self.assertEqual(FakeLlama.instances[0].close_count, 1)

    def test_vocabulary_change_during_option_readback_stops_before_eval_or_scores(self):
        def install_mutating_n_ctx(model, *args):
            def change_vocabulary_during_readback():
                model.n_vocab = lambda: 5
                return model.context_params.n_ctx

            model.n_ctx = change_vocabulary_during_readback
            model.scores = mock.MagicMock()

        for phase, evaluated in (('reset', []), ('eval', [(0, 1)])):
            with self.subTest(phase=phase):
                FakeLlama.evaluated = []
                FakeLlama.phase_mutations = {phase: install_mutating_n_ctx}
                with self.assertRaisesRegex(gguf.GGUFError, '^invalid_vocabulary$'):
                    self.measure()
                self.assertEqual(FakeLlama.evaluated, evaluated)
                model = FakeLlama.instances[-1]
                model.scores.__len__.assert_not_called()
                self.assertEqual(model.close_count, 1)

    def test_vocabulary_change_during_score_row_lookup_is_rejected(self):
        def install_rows(model, count):
            class Rows(list):
                def __getitem__(self, index):
                    model.n_vocab = lambda: 5
                    return super().__getitem__(index) + extra_scores

            model.scores = Rows(model.scores)

        FakeLlama.phase_mutations = {'eval': install_rows}
        for extra_scores in ([], [0]):
            with self.subTest(row_width=4 + len(extra_scores)):
                with self.assertRaisesRegex(gguf.GGUFError, '^invalid_vocabulary$'):
                    self.measure()
                self.assertEqual(FakeLlama.instances[-1].close_count, 1)

    def test_vocabulary_unreadable_on_last_score_stops_before_next_reset(self):
        cases = self.manifest['cases']
        cases['baseline'].extend(cases.pop('confirm-1'))
        reset = mock.Mock()

        def install_row(model, count):
            class Row(list):
                def __getitem__(self, index):
                    if index == len(self) - 1:
                        model.n_vocab = mock.Mock(side_effect=RuntimeError('private detail'))
                    return super().__getitem__(index)

            model.scores[1] = Row(model.scores[1])

        FakeLlama.phase_mutations = {'reset': reset, 'eval': install_row}
        with self.assertRaisesRegex(gguf.GGUFError, '^invalid_vocabulary$'):
            self.measure()
        reset.assert_called_once()
        self.assertEqual(FakeLlama.evaluated, [(0, 1)])
        self.assertEqual(FakeLlama.instances[0].close_count, 1)

    def test_zero_and_last_valid_effective_tokens_can_win(self):
        for expected in (0, 3):
            with self.subTest(expected=expected):
                FakeLlama.instances = []
                FakeLlama.evaluated = []
                self.manifest['cases']['baseline'][0]['expected_token'] = expected

                def score_expected(model, target=expected):
                    model.scores = [[-5, -4, -3, -2] for _ in range(16)]
                    model.scores = [list(row) for row in model.scores]
                    model.scores[1][target] = 1

                FakeLlama.mutation = staticmethod(score_expected)
                with mock.patch.object(FakeLlama, 'tokenize', autospec=True,
                                       side_effect=lambda model, raw, **kw:
                                       ([0, 1] if raw.startswith(b'a') else
                                        [0, 2] if raw.startswith(b'dev') else [0, 3])):
                    result = self.measure()
                self.assertEqual((result['correct'], result['total']), (1, 1))
                self.assertEqual(FakeLlama.evaluated, [(0, 1)])
                self.assertTrue(FakeLlama.instances[0].closed)
        self.manifest['cases']['baseline'][0]['expected_token'] = 2

    def test_digest_mismatch_and_missing_artifact(self):
        with open(self.path, 'ab') as f:
            f.write(b'changed')
        with self.assertRaisesRegex(gguf.GGUFError, '^sha256_mismatch$'):
            self.measure()
        os.unlink(self.path)
        with self.assertRaisesRegex(gguf.GGUFError, '^invalid_artifact$'):
            self.measure()

    def test_measure_binds_cases_config_variant_and_split_before_callbacks(self):
        self.manifest['cases']['baseline'] = [
            {'prompt': 'a first', 'expected_token': 1},
            {'prompt': 'a later', 'expected_token': 2},
        ]
        alternate_path = os.path.join(self.temp.name, 'alternate.gguf')
        with open(alternate_path, 'wb') as artifact:
            artifact.write(b'alternate artifact')
        alternate_variant = {
            'id': 'q8', 'path': alternate_path, 'file_type': 3,
            'sha256': hashlib.sha256(b'alternate artifact').hexdigest(),
        }
        self.manifest['model']['variants'].append(alternate_variant)
        input_config = dict(self.manifest['base'])
        expected_data = [[[0, 1], 1], [[0, 3], 2]]
        expected_digest = hashlib.sha256(
            json.dumps(expected_data, separators=(',', ':')).encode('ascii')
        ).hexdigest()

        def mutate_constructor(model):
            # The constructor runs after measure entry. These changes must not
            # redirect the chosen variant or change the selected split length.
            input_config['variant'] = 'q8'
            self.manifest['cases']['baseline'].append(
                {'prompt': 'a appended', 'expected_token': 2})

        def mutate_tokenizer(model, prompt):
            if prompt == b'a first':
                # Flip a wrong expected answer into the winning token and
                # replace a prompt that has not yet been tokenized.
                self.manifest['cases']['baseline'][0]['expected_token'] = 2
                self.manifest['cases']['baseline'][1]['prompt'] = 'dev replaced'

        def mutate_evaluation(model, count):
            if count == 1:
                self.manifest['cases']['baseline'][1]['prompt'] = 'a eval replacement'

        FakeLlama.mutation = staticmethod(mutate_constructor)
        FakeLlama.phase_mutations = {
            'tokenize': mutate_tokenizer, 'eval': mutate_evaluation}

        def tokenize_with_hook(model, raw, **kw):
            hook = type(model).phase_mutations.get('tokenize')
            if hook:
                hook(model, raw)
            return {
                b'a first': [0, 1],
                b'a later': [0, 3],
                b'dev replaced': [0, 2],
                b'a appended': [0, 2],
                b'dev prompt': [0, 2],
                b'confirm prompt': [1, 3],
            }[raw]

        with mock.patch.object(FakeLlama, 'tokenize', autospec=True,
                               side_effect=tokenize_with_hook):
            result = gguf.measure(self.manifest, input_config, 'baseline', 42)

        self.assertEqual(result['correct'], 1)
        self.assertEqual(result['total'], 2)
        self.assertEqual(result['case_digest'], expected_digest)
        self.assertEqual(result['effective']['variant'], 'q4')
        self.assertEqual(result['details']['model_sha256'],
                         self.manifest['model']['variants'][0]['sha256'])
        self.assertEqual(result['details']['file_type'], 2)
        self.assertEqual(FakeLlama.evaluated, [(0, 1), (0, 3)])
        self.assertTrue(FakeLlama.instances[0].closed)
        self.assertEqual(FakeLlama.instances[0].close_count, 1)

    def test_mutating_callback_failure_closes_model_once(self):
        def mutate_then_fail(model, prompt):
            self.manifest['cases']['baseline'][0]['expected_token'] = 1
            self.manifest['cases']['baseline'].append(
                {'prompt': 'a appended', 'expected_token': 2})
            raise RuntimeError('callback failed')

        FakeLlama.phase_mutations = {'tokenize': mutate_then_fail}
        with self.assertRaisesRegex(gguf.GGUFError, '^inference_failed$'):
            self.measure()

        self.assertEqual(FakeLlama.evaluated, [])
        self.assertEqual(len(FakeLlama.instances), 1)
        self.assertTrue(FakeLlama.instances[0].closed)
        self.assertEqual(FakeLlama.instances[0].close_count, 1)

    def test_stable_artifact_identity_control(self):
        result = self.measure()
        self.assertEqual((result['correct'], result['total']), (1, 1))
        self.assertEqual(len(FakeLlama.instances), 1)
        self.assertTrue(FakeLlama.instances[0].closed)
        self.assertEqual(len(FakeLlama.evaluated), 1)

    def test_runtime_version_drift_at_runtime_boundaries_is_rejected(self):
        # Exercise the loaded module attribute directly; distribution metadata
        # is deliberately absent from this fake runtime.
        original_version = self.fake.__version__

        def drift(value):
            if value is None:
                if hasattr(self.fake, '__version__'):
                    del self.fake.__version__
            else:
                self.fake.__version__ = value

        boundaries = ('construct', 'tokenize', 'reset', 'eval', 'close')
        readbacks = ('0.3.1', None, 'not a version')
        for boundary in boundaries:
            for readback in readbacks:
                with self.subTest(boundary=boundary, readback=readback):
                    self.fake.__version__ = original_version
                    FakeLlama.instances = []
                    FakeLlama.evaluated = []
                    FakeLlama.mutation = None
                    FakeLlama.phase_mutations = {}
                    if boundary == 'construct':
                        FakeLlama.mutation = staticmethod(lambda model, value=readback: drift(value))
                    elif boundary == 'tokenize':
                        FakeLlama.phase_mutations = {
                            'tokenize': lambda model, prompt, value=readback: drift(value)}
                    elif boundary == 'reset':
                        FakeLlama.phase_mutations = {
                            'reset': lambda model, value=readback: drift(value)}
                    elif boundary == 'eval':
                        FakeLlama.phase_mutations = {
                            'eval': lambda model, count, value=readback: drift(value)}
                    else:
                        FakeLlama.phase_mutations = {
                            'close': lambda model, value=readback: drift(value)}

                    with self.assertRaisesRegex(gguf.GGUFError, '^unsupported_runtime$') as caught:
                        self.measure()
                    self.assertEqual(str(caught.exception), 'unsupported_runtime')
                    self.assertNotIn(str(readback), str(caught.exception))
                    self.assertEqual(len(FakeLlama.instances), 1)
                    self.assertTrue(FakeLlama.instances[0].closed)
                    self.assertEqual(FakeLlama.instances[0].close_count, 1)
                    self.assertEqual(len(FakeLlama.evaluated), 1 if boundary in ('eval', 'close') else 0)
        self.fake.__version__ = original_version
        FakeLlama.mutation = None

    def test_runtime_version_stays_module_value_without_distribution_lookup(self):
        self.fake.__version__ = '0.3.0+local'
        with mock.patch('importlib.metadata.version', side_effect=AssertionError('distribution lookup')):
            result = self.measure()
        self.assertEqual(result['details']['runtime_version'], '0.3.0+local')

    def test_artifact_identity_rechecked_after_tokenize_eval_and_close(self):
        original_cases = self.manifest['cases']

        def drift(kind):
            if kind == 'replace':
                replacement = self.path + '.replacement'
                with open(replacement, 'wb') as target:
                    target.write(b'operator artifact')
                os.replace(replacement, self.path)
            elif kind == 'remove':
                os.unlink(self.path)
            else:
                with open(self.path, 'r+b') as target:
                    target.seek(0)
                    target.write(b'changed artifact')
                    target.truncate()

        try:
            self.manifest['cases'] = {
                'baseline': [{'prompt': 'first baseline', 'expected_token': 2},
                             {'prompt': 'second baseline', 'expected_token': 1}],
                'dev': [{'prompt': 'dev only', 'expected_token': 3}],
                'confirm-1': [{'prompt': 'confirm only', 'expected_token': 0}],
            }
            tokens = {b'first baseline': [0, 1], b'second baseline': [0, 2],
                      b'dev only': [0, 3], b'confirm only': [1, 0]}
            for use_mmap in (False, True):
                for phase in ('tokenize', 'eval', 'close'):
                    for kind in ('replace', 'remove', 'in_place'):
                        with self.subTest(use_mmap=use_mmap, phase=phase, kind=kind):
                            with open(self.path, 'wb') as target:
                                target.write(b'operator artifact')
                            FakeLlama.instances = []
                            FakeLlama.evaluated = []
                            FakeLlama.phase_mutations = {}

                            if phase == 'eval':
                                FakeLlama.phase_mutations = {
                                    'eval': lambda model, count: drift(kind) if count == 2 else None}
                            elif phase == 'close':
                                FakeLlama.phase_mutations = {'close': lambda model: drift(kind)}

                            config = dict(self.manifest['base'], use_mmap=use_mmap)
                            def tokenize(model, raw, **kwargs):
                                if phase == 'tokenize' and raw == b'second baseline':
                                    drift(kind)
                                return list(tokens[raw])

                            with mock.patch.object(FakeLlama, 'tokenize', autospec=True,
                                                   side_effect=tokenize):
                                with self.assertRaisesRegex(gguf.GGUFError, '^artifact_changed$') as caught:
                                    self.measure(config)
                            self.assertNotIn(self.path, str(caught.exception))
                            self.assertNotIn('baseline', str(caught.exception))
                            self.assertEqual(len(FakeLlama.instances), 1)
                            self.assertTrue(FakeLlama.instances[0].closed)
                            self.assertEqual(FakeLlama.instances[0].close_count, 1)
        finally:
            self.manifest['cases'] = original_cases

    def test_multi_case_control_keeps_digest_stable(self):
        original = self.manifest['cases']
        self.manifest['cases'] = {
            'baseline': [{'prompt': 'first baseline', 'expected_token': 2},
                         {'prompt': 'second baseline', 'expected_token': 1}],
            'dev': [{'prompt': 'dev only', 'expected_token': 3}],
            'confirm-1': [{'prompt': 'confirm only', 'expected_token': 0}],
        }
        tokens = {b'first baseline': [0, 1], b'second baseline': [0, 2],
                  b'dev only': [0, 3], b'confirm only': [1, 0]}
        try:
            digests = []
            for config, seed in ((self.manifest['base'], 1),
                                 (dict(self.manifest['base'], n_threads=1,
                                       use_mmap=False), 99)):
                FakeLlama.evaluated = []
                with mock.patch.object(FakeLlama, 'tokenize', autospec=True,
                                       side_effect=lambda model, raw, **kw: list(tokens[raw])):
                    result = gguf.measure(self.manifest, config, 'baseline', seed)
                digests.append(result['case_digest'])
                self.assertEqual(result['total'], 2)
                self.assertEqual(len(FakeLlama.evaluated), 2)
                self.assertTrue(FakeLlama.instances[-1].closed)
            self.assertEqual(digests[0], digests[1])
        finally:
            self.manifest['cases'] = original

    def test_config_mutations_during_tokenization_and_reset_stop_before_eval(self):
        mutations = (
            ('tokenize', lambda model, prompt: setattr(
                model, 'context_params', types.SimpleNamespace(
                    n_ctx=15, n_batch=8, n_threads=2, n_threads_batch=2))),
            ('reset', lambda model: setattr(
                model, 'model_params', types.SimpleNamespace(n_gpu_layers=0, use_mmap=False))),
        )
        for phase, callback in mutations:
            with self.subTest(phase=phase):
                FakeLlama.instances = []
                FakeLlama.evaluated = []
                FakeLlama.phase_mutations = {phase: callback}
                with self.assertRaisesRegex(gguf.GGUFError, '^unsupported_options$'):
                    self.measure()
                self.assertEqual(FakeLlama.evaluated, [])
                self.assertEqual(len(FakeLlama.instances), 1)
                self.assertTrue(FakeLlama.instances[0].closed)

    def test_last_eval_config_mutation_is_checked_before_result(self):
        original = self.manifest['cases']
        self.manifest['cases'] = {
            'baseline': [{'prompt': 'first baseline', 'expected_token': 2},
                         {'prompt': 'second baseline', 'expected_token': 1}],
            'dev': [{'prompt': 'dev only', 'expected_token': 3}],
            'confirm-1': [{'prompt': 'confirm only', 'expected_token': 0}],
        }
        tokens = {b'first baseline': [0, 1], b'second baseline': [0, 2],
                  b'dev only': [0, 3], b'confirm only': [1, 0]}

        class Unscorable:
            def __getitem__(self, index):
                raise AssertionError('score row was accessed after config drift')

        def alter_context_readback(model, eval_count):
            if eval_count == 2:
                model.n_ctx = lambda: 17
                model.scores = Unscorable()

        try:
            FakeLlama.instances = []
            FakeLlama.evaluated = []
            FakeLlama.phase_mutations = {'eval': alter_context_readback}
            with mock.patch.object(FakeLlama, 'tokenize', autospec=True,
                                   side_effect=lambda model, raw, **kw: list(tokens[raw])):
                with self.assertRaisesRegex(gguf.GGUFError, '^unsupported_options$'):
                    self.measure()
            self.assertEqual(FakeLlama.evaluated, [(0, 1), (0, 2)])
            self.assertEqual(len(FakeLlama.instances), 1)
            self.assertTrue(FakeLlama.instances[0].closed)
        finally:
            self.manifest['cases'] = original

    def test_artifact_identity_rechecked_after_runtime_construction(self):
        original = os.stat(self.path, follow_symlinks=False)

        def replace_with_identical_file(model):
            replacement = self.path + '.replacement'
            with open(replacement, 'wb') as target:
                target.write(b'operator artifact')
            os.replace(replacement, self.path)

        FakeLlama.mutation = staticmethod(replace_with_identical_file)
        with self.assertRaisesRegex(gguf.GGUFError, '^artifact_changed$') as caught:
            self.measure()
        replaced = os.stat(self.path, follow_symlinks=False)
        self.assertNotEqual((original.st_dev, original.st_ino), (replaced.st_dev, replaced.st_ino))
        self.assertNotIn(self.path, str(caught.exception))
        self.assertNotIn('secret prompt', str(caught.exception))
        self.assertEqual(len(FakeLlama.instances), 1)
        self.assertTrue(FakeLlama.instances[0].closed)
        self.assertEqual(FakeLlama.evaluated, [])

        FakeLlama.instances = []
        FakeLlama.evaluated = []

        def grow_file_in_place(model):
            with open(self.path, 'ab') as target:
                target.write(b'changed')

        FakeLlama.mutation = staticmethod(grow_file_in_place)
        with self.assertRaisesRegex(gguf.GGUFError, '^artifact_changed$') as caught:
            self.measure()
        self.assertNotIn(self.path, str(caught.exception))
        self.assertNotIn('secret prompt', str(caught.exception))
        self.assertEqual(len(FakeLlama.instances), 1)
        self.assertTrue(FakeLlama.instances[0].closed)
        self.assertEqual(FakeLlama.evaluated, [])

    def test_artifact_identity_checked_during_verification_before_runtime(self):
        real_stat = os.stat
        replaced = False

        def replace_before_path_stat(path, *args, **kwargs):
            nonlocal replaced
            if path == self.path and not replaced:
                replaced = True
                replacement = self.path + '.replacement'
                with open(replacement, 'wb') as target:
                    target.write(b'operator artifact')
                os.replace(replacement, self.path)
            return real_stat(path, *args, **kwargs)

        with mock.patch.object(gguf.os, 'stat', side_effect=replace_before_path_stat):
            with self.assertRaisesRegex(gguf.GGUFError, '^artifact_changed$') as caught:
                self.measure()
        self.assertTrue(replaced)
        self.assertNotIn(self.path, str(caught.exception))
        self.assertNotIn('secret prompt', str(caught.exception))
        self.assertEqual(FakeLlama.instances, [])
        self.assertEqual(FakeLlama.evaluated, [])

    def test_missing_library_and_no_fallback(self):
        with mock.patch.dict(sys.modules, {'llama_cpp': None}):
            with self.assertRaisesRegex(gguf.GGUFError, '^llama_cpp_unavailable$'):
                self.measure()

    def test_mismatched_metadata_and_unsupported_options_refused(self):
        for mutate, code in (
            (lambda m: setattr(m, 'metadata', {}), 'metadata_mismatch'),
            (lambda m: setattr(m.context_params, 'n_threads', 1), 'unsupported_options'),
            (lambda m: setattr(m.model_params, 'n_gpu_layers', 1), 'unsupported_options'),
        ):
            FakeLlama.mutation = staticmethod(mutate)
            with self.subTest(code=code), self.assertRaisesRegex(gguf.GGUFError, '^' + code + '$'):
                self.measure()

    def test_option_readbacks_reject_wrong_types_and_out_of_range_flags(self):
        def field(target, name, value):
            return lambda model: setattr(getattr(model, target), name, value)

        for mutate in (
            field('model_params', 'use_mmap', 'false'),
            field('model_params', 'use_mmap', 2),
            field('model_params', 'use_mmap', -1),
            field('model_params', 'n_gpu_layers', False),
            field('model_params', 'n_gpu_layers', 1),
            field('context_params', 'n_ctx', True),
            field('context_params', 'n_batch', 8.0),
            field('context_params', 'n_threads', True),
            field('context_params', 'n_threads_batch', '2'),
        ):
            FakeLlama.instances = []
            FakeLlama.mutation = staticmethod(mutate)
            with self.subTest(mutate=mutate), self.assertRaisesRegex(gguf.GGUFError, '^unsupported_options$'):
                self.measure()
            self.assertEqual(len(FakeLlama.instances), 1)
            self.assertTrue(FakeLlama.instances[0].closed)

    def test_binary_integer_mmap_readbacks_are_accepted(self):
        for configured, readback in ((True, 1), (False, 0)):
            def mutate(model):
                model.model_params.use_mmap = readback
            FakeLlama.mutation = staticmethod(mutate)
            result = self.measure(dict(self.manifest['base'], use_mmap=configured))
            self.assertEqual(result['effective']['use_mmap'], configured)

    def test_refuse_context_overflow_and_unplanned_config(self):
        FakeLlama.mutation = staticmethod(lambda m: setattr(m, 'tokenize', lambda *a, **k: [1] * 16))
        with self.assertRaisesRegex(gguf.GGUFError, '^context_exceeded$'):
            self.measure()
        with self.assertRaisesRegex(gguf.GGUFError, '^invalid_config$'):
            self.measure(dict(self.manifest['base'], n_threads=99))


    def test_ties_and_history_reset(self):
        def tie(m):
            m.scores = [[0, 3, 3, 2] for _ in range(16)]
        FakeLlama.mutation = staticmethod(tie)
        self.assertEqual(self.measure()['correct'], 0)
        def broken_reset(m):
            m.n_tokens = 1
            m.reset = lambda: None
        FakeLlama.mutation = staticmethod(broken_reset)
        with self.assertRaisesRegex(gguf.GGUFError, '^unsupported_options$'):
            self.measure()

    def test_score_rows_require_finite_ordered_real_scalars(self):
        class SizedIterable:
            def __len__(self):
                return 4

            def __iter__(self):
                return iter((0, 1, 3, 2))

        malformed_rows = (
            ['0', '1', '9', '2'],       # numeric strings must not win lexicographically
            [0, 1, True, 2],            # bool is not a logit
            [0, 1, float('nan'), 2],
            [0, 1, float('inf'), 2],
            [0, 1, float('-inf'), 2],
            [0, 1, 3],                  # short row
            [0, 1, 3, 2, 9],            # overlong row
            {0: 0, 1: 1, 2: 3, 3: 2},  # mappings are not ordered score rows
            {0, 1, 2, 3},              # sets have no token-index order
            frozenset((0, 1, 2, 3)),   # frozensets have no token-index order
            SizedIterable(),           # length and iteration do not provide positions
            [0, 1, {'score': 3}, 2],    # mappings are not scalars
            [0, 1, [3], 2],             # nested values are not scalars
        )
        for row in malformed_rows:
            def malformed(model, row=row):
                model.scores = [row for _ in range(16)]

            FakeLlama.instances = []
            FakeLlama.mutation = staticmethod(malformed)
            with self.subTest(row=row), self.assertRaisesRegex(
                    gguf.GGUFError, '^unsupported_options$') as caught:
                self.measure()
            self.assertNotIn('secret prompt', str(caught.exception))
            self.assertNotIn(self.path, str(caught.exception))
            self.assertEqual(len(FakeLlama.instances), 1)
            self.assertTrue(FakeLlama.instances[0].closed)

    def test_array_backed_and_negative_score_rows_are_accepted(self):
        def valid_array(model):
            model.scores = [array('d', [-8.0, -4.0, -1.0, -6.0]) for _ in range(16)]

        FakeLlama.mutation = staticmethod(valid_array)
        result = self.measure()
        self.assertEqual((result['correct'], result['total']), (1, 1))
        self.assertTrue(FakeLlama.instances[0].closed)

        def valid_negative(model):
            model.scores = [[-8, -4, -1, -6] for _ in range(16)]

        FakeLlama.mutation = staticmethod(valid_negative)
        result = self.measure()
        self.assertEqual((result['correct'], result['total']), (1, 1))
        self.assertTrue(FakeLlama.instances[1].closed)

    def test_outer_score_container_requires_positional_final_row(self):
        class FailingScores:
            def __len__(self):
                return 16

            def __getitem__(self, index):
                raise RuntimeError('private score accessor detail')

        malformed = (
            {index: [0, 1, 3, 2] for index in range(16)},
            [[0, 1, 3, 2]],
            FailingScores(),
        )
        for scores in malformed:
            with self.subTest(container=type(scores).__name__):
                FakeLlama.instances = []
                FakeLlama.evaluated = []
                FakeLlama.mutation = staticmethod(lambda model, value=scores: setattr(model, 'scores', value))
                with self.assertRaisesRegex(gguf.GGUFError, '^unsupported_options$') as caught:
                    self.measure()
                self.assertNotIn('private', str(caught.exception))
                self.assertNotIn(self.path, str(caught.exception))
                self.assertEqual(FakeLlama.evaluated, [(0, 1)])
                self.assertEqual(len(FakeLlama.instances), 1)
                self.assertTrue(FakeLlama.instances[0].closed)
                self.assertEqual(FakeLlama.instances[0].close_count, 1)

    def test_multi_token_prompt_uses_only_final_position_score_row(self):
        def tokenize(model, raw, **kwargs):
            if raw.startswith(b'a '):
                return [0, 1, 2]
            if raw.startswith(b'dev'):
                return [0, 2]
            return [0, 3]

        def rows_with_distinct_winners(model):
            model.scores = [[0, 8, 1, 2], [0, 1, 2, 9], [0, 1, 7, 2]] + [
                [0, 1, 2, 3] for _ in range(13)]

        FakeLlama.instances = []
        FakeLlama.evaluated = []
        FakeLlama.mutation = staticmethod(rows_with_distinct_winners)
        with mock.patch.object(FakeLlama, 'tokenize', autospec=True, side_effect=tokenize):
            result = self.measure()
        self.assertEqual((result['correct'], result['total']), (1, 1))
        self.assertEqual(FakeLlama.evaluated, [(0, 1, 2)])
        self.assertEqual(FakeLlama.instances[0].close_count, 1)

    def test_later_outer_score_failure_closes_once_and_is_sanitized(self):
        original = self.manifest['cases']
        self.manifest['cases'] = {
            'baseline': [{'prompt': 'a first', 'expected_token': 2},
                         {'prompt': 'a second', 'expected_token': 2}],
            'dev': [{'prompt': 'dev only', 'expected_token': 1}],
            'confirm-1': [{'prompt': 'confirm only', 'expected_token': 2}],
        }

        class FailingScores:
            def __len__(self):
                return 16

            def __getitem__(self, index):
                raise RuntimeError('private later-case score detail')

        def fail_second_eval(model, count):
            if count == 2:
                model.scores = FailingScores()

        try:
            FakeLlama.instances = []
            FakeLlama.evaluated = []
            FakeLlama.phase_mutations = {'eval': fail_second_eval}
            tokens = {b'a first': [0, 1], b'a second': [0, 2],
                      b'dev only': [0, 3], b'confirm only': [1, 0]}
            with mock.patch.object(FakeLlama, 'tokenize', autospec=True,
                                   side_effect=lambda model, raw, **kwargs: list(tokens[raw])):
                with self.assertRaisesRegex(gguf.GGUFError, '^unsupported_options$') as caught:
                    self.measure()
            self.assertNotIn('private', str(caught.exception))
            self.assertNotIn('later-case', str(caught.exception))
            self.assertEqual(FakeLlama.evaluated, [(0, 1), (0, 2)])
            self.assertEqual(len(FakeLlama.instances), 1)
            self.assertTrue(FakeLlama.instances[0].closed)
            self.assertEqual(FakeLlama.instances[0].close_count, 1)
        finally:
            self.manifest['cases'] = original

    def test_reset_failure_and_post_eval_token_mismatch_close_model(self):
        def reset_failure(model):
            def fail():
                raise RuntimeError('private reset detail')
            model.reset = fail

        def wrong_eval_count(model):
            def evaluate(tokens):
                model.n_tokens = len(tokens) + 1
            model.eval = evaluate

        for mutate, code in ((reset_failure, 'inference_failed'),
                             (wrong_eval_count, 'unsupported_options')):
            FakeLlama.instances = []
            FakeLlama.mutation = staticmethod(mutate)
            with self.subTest(mutate=mutate), self.assertRaisesRegex(gguf.GGUFError, '^' + code + '$') as caught:
                self.measure()
            self.assertNotIn('private', str(caught.exception))
            self.assertEqual(len(FakeLlama.instances), 1)
            self.assertTrue(FakeLlama.instances[0].closed)

    def test_oversubscription_close_and_fifo_refused(self):
        config = dict(self.manifest['base'], n_threads=2)
        with mock.patch.object(gguf.os, 'sched_getaffinity', return_value={0}):
            with self.assertRaisesRegex(gguf.GGUFError, '^oversubscribed$'):
                self.measure(config)
        def close_failure(m):
            def fail():
                raise RuntimeError('private')
            m.close = fail
        FakeLlama.mutation = staticmethod(close_failure)
        with self.assertRaisesRegex(gguf.GGUFError, '^close_failed$'):
            self.measure()
        os.unlink(self.path)
        os.mkfifo(self.path)
        with self.assertRaisesRegex(gguf.GGUFError, '^invalid_artifact$'):
            self.measure()

    def test_inference_errors_are_sanitized(self):
        def fail(model):
            raise RuntimeError('private path and prompt')
        FakeLlama.mutation = staticmethod(fail)
        with self.assertRaisesRegex(gguf.GGUFError, '^inference_failed$'):
            self.measure()

    def _assert_reader_rejected(self, responses, expected_code, data=b'operator artifact', pin_bytes=None):
        with open(self.path, 'wb') as f:
            f.write(data)
        digest_source = data if pin_bytes is None else pin_bytes
        self.manifest['model']['variants'][0]['sha256'] = hashlib.sha256(digest_source).hexdigest()

        FakeLlama.instances = []
        FakeLlama.evaluated = []
        requests = []
        closed_fds = []
        real_close = os.close
        real_import = __import__
        seq = iter(responses)

        class ScriptedReader:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self, size=-1):
                requests.append(size)
                item = next(seq)
                if isinstance(item, BaseException):
                    raise item
                return item

        def track_close(fd):
            closed_fds.append(fd)
            return real_close(fd)

        def forbid_runtime_import(name, *args, **kwargs):
            if name == 'llama_cpp':
                raise AssertionError('runtime imported during artifact verification')
            return real_import(name, *args, **kwargs)

        with mock.patch.object(gguf.os, 'fdopen', return_value=ScriptedReader()), \
                mock.patch.object(gguf.os, 'close', side_effect=track_close), \
                mock.patch('builtins.__import__', side_effect=forbid_runtime_import):
            with self.assertRaisesRegex(gguf.GGUFError, '^' + expected_code + '$') as caught:
                self.measure()

        self.assertEqual(str(caught.exception), expected_code)
        self.assertNotIn(self.path, str(caught.exception))
        self.assertNotIn('secret prompt', str(caught.exception))
        self.assertEqual(len(closed_fds), 1)
        self.assertEqual(FakeLlama.instances, [])
        self.assertEqual(FakeLlama.evaluated, [])
        return requests

    def test_verify_file_bounds_requests_across_fragmented_reads(self):
        chunk_size = 1024 * 1024
        fragment_sizes = (500_000, 548_576, 400_000, 648_576, 17)
        data = b'x' * sum(fragment_sizes)
        offset = 0
        fragments = []
        for size in fragment_sizes:
            fragments.append(data[offset:offset + size])
            offset += size
        fragments.append(b'')

        with open(self.path, 'wb') as f:
            f.write(data)
        self.manifest['model']['variants'][0]['sha256'] = hashlib.sha256(data).hexdigest()

        requests = []
        closed_fds = []
        real_close = os.close
        seq = iter(fragments)

        class FragmentedReader:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self, size=-1):
                requests.append(size)
                return next(seq)

        def track_close(fd):
            closed_fds.append(fd)
            return real_close(fd)

        with mock.patch.object(gguf.os, 'fdopen', return_value=FragmentedReader()), \
                mock.patch.object(gguf.os, 'close', side_effect=track_close):
            result = self.measure()

        self.assertEqual((result['correct'], result['total']), (1, 1))
        self.assertEqual(len(closed_fds), 1)
        self.assertEqual(requests, [
            chunk_size,
            chunk_size,
            chunk_size,
            648_576 + 17,
            17,
            1,
        ])
        self.assertTrue(all(1 <= size <= chunk_size for size in requests))

    def test_verify_file_exact_chunk_boundaries(self):
        chunk_size = 1024 * 1024
        cases = (
            (0, [1]),
            (chunk_size, [chunk_size, 1]),
            (chunk_size + 1, [chunk_size, 1, 1]),
            (2 * chunk_size, [chunk_size, chunk_size, 1]),
        )
        for total_size, expected_requests in cases:
            with self.subTest(total_size=total_size):
                data = b'b' * total_size
                with open(self.path, 'wb') as f:
                    f.write(data)
                self.manifest['model']['variants'][0]['sha256'] = hashlib.sha256(data).hexdigest()

                requests = []
                closed_fds = []
                real_close = os.close
                real_fdopen = os.fdopen

                class RecordingReader:
                    def __init__(self, inner):
                        self._inner = inner

                    def __enter__(self):
                        self._inner.__enter__()
                        return self

                    def __exit__(self, exc_type, exc, tb):
                        return self._inner.__exit__(exc_type, exc, tb)

                    def read(self, size=-1):
                        requests.append(size)
                        return self._inner.read(size)

                def wrap_fdopen(fd, *args, **kwargs):
                    return RecordingReader(real_fdopen(fd, *args, **kwargs))

                def track_close(fd):
                    closed_fds.append(fd)
                    return real_close(fd)

                with mock.patch.object(gguf.os, 'fdopen', side_effect=wrap_fdopen), \
                        mock.patch.object(gguf.os, 'close', side_effect=track_close):
                    result = self.measure()

                self.assertEqual((result['correct'], result['total']), (1, 1))
                self.assertEqual(len(closed_fds), 1)
                self.assertEqual(requests, expected_requests)

    def test_verify_file_rejects_short_prefix_matching_pin_with_full_fstat_size(self):
        prefix = b'prefix'
        full = prefix + b'suffix'
        requests = self._assert_reader_rejected(
            [prefix, b''], 'artifact_changed', data=full, pin_bytes=prefix)
        self.assertEqual(requests, [len(full), len(full) - len(prefix)])

    def test_verify_file_rejects_extra_data_and_oversized_reads(self):
        data = b'operator artifact'
        with self.subTest(case='extra_data_after_expected_size'):
            requests = self._assert_reader_rejected([data, b'!'], 'artifact_changed', data=data)
            self.assertEqual(requests, [len(data), 1])

        with self.subTest(case='oversized_chunk'):
            requests = self._assert_reader_rejected([data + b'!'], 'artifact_changed', data=data)
            self.assertEqual(requests, [len(data)])

        with self.subTest(case='growth_between_fstat_checks'):
            with open(self.path, 'wb') as f:
                f.write(data)
            self.manifest['model']['variants'][0]['sha256'] = hashlib.sha256(data).hexdigest()
            real_fstat = os.fstat
            fstat_calls = 0
            closed_fds = []
            real_close = os.close
            real_import = __import__

            def grow_before_second_fstat(fd):
                nonlocal fstat_calls
                fstat_calls += 1
                if fstat_calls == 2:
                    with open(self.path, 'ab') as target:
                        target.write(b'!')
                return real_fstat(fd)

            def track_close(fd):
                closed_fds.append(fd)
                return real_close(fd)

            def forbid_runtime_import(name, *args, **kwargs):
                if name == 'llama_cpp':
                    raise AssertionError('runtime imported during artifact verification')
                return real_import(name, *args, **kwargs)

            FakeLlama.instances = []
            FakeLlama.evaluated = []
            with mock.patch.object(gguf.os, 'fstat', side_effect=grow_before_second_fstat), \
                    mock.patch.object(gguf.os, 'close', side_effect=track_close), \
                    mock.patch('builtins.__import__', side_effect=forbid_runtime_import):
                with self.assertRaisesRegex(gguf.GGUFError, '^artifact_changed$') as caught:
                    self.measure()
            self.assertEqual(str(caught.exception), 'artifact_changed')
            self.assertNotIn(self.path, str(caught.exception))
            self.assertEqual(len(closed_fds), 1)
            self.assertEqual(FakeLlama.instances, [])
            self.assertEqual(FakeLlama.evaluated, [])

    def test_verify_file_rejects_invalid_reader_responses(self):
        data = b'operator artifact'
        for label, responses in (
            ('body_none', [None]),
            ('body_str', ['operator artifact']),
            ('body_bytearray', [bytearray(data)]),
            ('body_memoryview', [memoryview(data)]),
            ('body_int', [42]),
            ('eof_none', [data, None]),
            ('eof_str', [data, '']),
            ('eof_bytearray', [data, bytearray()]),
        ):
            with self.subTest(case=label):
                self._assert_reader_rejected(responses, 'invalid_artifact', data=data)

    def test_verify_file_rejects_read_failures_and_cleans_up_fd(self):
        data = b'operator artifact'
        for label, responses in (
            ('body_oserror', [OSError(f'failed reading {self.path}')]),
            ('body_valueerror', [ValueError(f'bad fd for {self.path}')]),
            ('eof_oserror', [data, OSError(f'eof failed for {self.path}')]),
        ):
            with self.subTest(case=label):
                self._assert_reader_rejected(responses, 'invalid_artifact', data=data)

    def test_verify_file_digest_mismatch_for_complete_read_before_runtime(self):
        data = b'operator artifact'
        self._assert_reader_rejected(
            [data, b''], 'sha256_mismatch', data=data, pin_bytes=b'different content')


if __name__ == '__main__':
    unittest.main()
