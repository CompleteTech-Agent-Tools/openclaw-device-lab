"""Offline routing tests; no device discovery or runtime initialization."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import routing
import profiles
from search import search, validate_plan, verify_report


R = 768 * 1024 * 1024


def probe(name, free=2 * R):
    return {'backend': name, 'device_key': 'a' * 64, 'free_bytes': free,
            'total_bytes': 4 * R, 'reserve_bytes': R}


class ScriptedClock:
    """Deterministic clock for an entirely synthetic search run."""
    def __init__(self):
        self.value = 0

    def __call__(self):
        self.value += 1
        return self.value


class RecordingRunner:
    """Return matched synthetic cohorts and retain every proposed config."""
    def __init__(self):
        self.calls = []

    def __call__(self, config, split, seed, timeout_s):
        self.calls.append((copy.deepcopy(config), split, seed))
        digest = hashlib.sha256(f'{split}:{seed}'.encode()).hexdigest()
        engine_rank = {'dense': 0, 'sparse': 0, 'cuda-64': 1,
                       'cuda-128': 2, 'rocm-64': 1, 'rocm-128': 2}
        elapsed = 100 - engine_rank.get(config.get('engine'), 0) * 20
        elapsed -= 20 if config.get('batch') == 32 else 0
        return {'elapsed_ns': elapsed, 'correct': 4, 'total': 4,
                'peak_bytes': 100, 'effective': copy.deepcopy(config),
                'case_digest': digest, 'restored': True, 'details': {}}


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.base = {'engine': 'dense', 'batch': 1}
        self.space = {'engine': ['dense', 'sparse', 'cuda-64', 'cuda-128',
                                 'rocm-64', 'rocm-128'], 'batch': [1, 32]}

    def test_exact_engine_mapping(self):
        for engine in ('dense', 'sparse', 'onnxruntime', 'openvino', 'gguf'):
            self.assertEqual(routing.backend(engine), 'cpu')
        for engine in ('cuda-64', 'cuda-128', 'onnxruntime-cuda'):
            self.assertEqual(routing.backend(engine), 'cuda')
        for engine in ('rocm-64', 'rocm-128'):
            self.assertEqual(routing.backend(engine), 'rocm')
        for engine in ('CUDA', '', None, 1):
            with self.assertRaisesRegex(routing.RoutingError, '^unsupported_engine$'):
                routing.backend(engine)

    def test_cpu_plan_does_not_mention_gpu_and_does_not_mutate(self):
        before = copy.deepcopy((self.base, self.space))
        base, space, selection = routing.choose(self.base, self.space)
        self.assertEqual(space['engine'], ['dense', 'sparse'])
        self.assertEqual(selection, {'mode': 'cpu', 'provisional': False,
                                    'selected_baseline_backend': 'cpu',
                                    'permitted_backends': ['cpu'], 'reasons': {},
                                    'probe_backends': []})
        self.assertEqual((self.base, self.space), before)
        base['batch'] = 32
        self.assertEqual(self.base['batch'], 1)

    def test_plan_is_provisional_and_gpu_candidates_first(self):
        base, space, selection = routing.choose(self.base, self.space, 'auto')
        self.assertEqual(base['engine'], 'dense')
        self.assertEqual(space['engine'], ['dense', 'cuda-64', 'cuda-128',
                                           'rocm-64', 'rocm-128', 'sparse'])
        self.assertEqual(selection['probe_backends'], ['cuda', 'rocm'])
        self.assertEqual(selection['reasons'], {'cuda': 'planned', 'rocm': 'planned'})
        self.assertTrue(selection['provisional'])
        _, space, sel = routing.choose(self.base, self.space, 'auto-cuda')
        self.assertEqual(sel['probe_backends'], ['cuda'])
        self.assertNotIn('rocm-64', space['engine'])

    def test_runtime_filters_unavailable_without_promotion(self):
        base, space, sel = routing.choose(self.base, self.space, 'auto',
                                         {'cuda': probe('cuda'), 'rocm': {'error': 'device_busy'}})
        self.assertEqual(base['engine'], 'dense')
        self.assertEqual(space['engine'], ['dense', 'cuda-64', 'cuda-128', 'sparse'])
        self.assertEqual(sel['reasons'], {'cuda': 'eligible', 'rocm': 'device_busy'})
        self.assertEqual(sel['permitted_backends'], ['cpu', 'cuda'])
        self.assertFalse(sel['provisional'])
        _, space, sel = routing.choose(self.base, self.space, 'auto-cuda', {'cuda': probe('cuda', R-1)})
        self.assertEqual(space['engine'], ['dense', 'sparse'])
        self.assertEqual(sel['reasons']['cuda'], 'insufficient_memory')

    def test_auto_interleaved_backends_keep_baseline_and_priority_order(self):
        base = {'engine': 'sparse', 'batch': 1}
        space = {'engine': ['cuda-128', 'dense', 'rocm-128', 'sparse',
                            'rocm-64', 'cuda-64'], 'batch': [1, 32]}
        before = copy.deepcopy((base, space))

        selected, filtered, decision = routing.choose(
            base, space, 'auto', {'cuda': probe('cuda'), 'rocm': probe('rocm')})

        self.assertEqual(selected['engine'], 'sparse')
        self.assertEqual(filtered['engine'], ['sparse', 'cuda-128', 'rocm-128',
                                              'rocm-64', 'cuda-64', 'dense'])
        self.assertEqual(decision, {
            'mode': 'auto', 'provisional': False,
            'selected_baseline_backend': 'cpu',
            'permitted_backends': ['cpu', 'cuda', 'rocm'],
            'reasons': {'cuda': 'eligible', 'rocm': 'eligible'},
            'probe_backends': ['cuda', 'rocm'],
        })
        self.assertEqual((base, space), before)
        self.assertIsNot(selected, base)
        self.assertIsNot(filtered, space)
        self.assertIsNot(filtered['engine'], space['engine'])
        selected['batch'] = 32
        filtered['engine'].append('openvino')
        self.assertEqual(base['batch'], 1)
        self.assertEqual(space['engine'], before[1]['engine'])

    def test_auto_cuda_rejects_extra_rocm_observation(self):
        with self.assertRaisesRegex(routing.RoutingError, '^invalid_probes$'):
            routing.choose(self.base, self.space, 'auto-cuda', {
                'cuda': probe('cuda'), 'rocm': probe('rocm')})

    def test_strict_cuda_pin_keeps_multiple_variants_in_input_order(self):
        base = {'engine': 'dense', 'batch': 1}
        space = {'engine': ['cuda-128', 'dense', 'cuda-64', 'sparse'],
                 'batch': [1, 32]}
        selected, filtered, decision = routing.choose(
            base, space, 'cuda', {'cuda': probe('cuda')})
        self.assertEqual(selected['engine'], 'cuda-128')
        self.assertEqual(filtered['engine'], ['cuda-128', 'cuda-64'])
        self.assertEqual(decision['permitted_backends'], ['cuda'])
        self.assertEqual(decision['probe_backends'], ['cuda'])

    def test_onnx_cpu_baseline_with_one_accelerator_option(self):
        base = {'engine': 'onnxruntime', 'batch': 1}
        space = {'engine': ['onnxruntime-cuda', 'onnxruntime'], 'batch': [1, 8]}
        selected, filtered, decision = routing.choose(
            base, space, 'auto-cuda', {'cuda': probe('cuda')})
        self.assertEqual(selected['engine'], 'onnxruntime')
        self.assertEqual(filtered['engine'], ['onnxruntime', 'onnxruntime-cuda'])
        self.assertEqual(decision['probe_backends'], ['cuda'])

    def test_custom_reserve_boundary_is_inclusive(self):
        reserve = 2 * R
        exactly = {**probe('cuda'), 'free_bytes': reserve,
                   'total_bytes': 4 * R, 'reserve_bytes': reserve}
        below = {**exactly, 'free_bytes': reserve - 1}
        _, space, decision = routing.choose(
            self.base, self.space, 'auto-cuda', {'cuda': exactly})
        self.assertIn('cuda-64', space['engine'])
        self.assertEqual(decision['reasons'], {'cuda': 'eligible'})
        _, space, decision = routing.choose(
            self.base, self.space, 'auto-cuda', {'cuda': below})
        self.assertEqual(space['engine'], ['dense', 'sparse'])
        self.assertEqual(decision['reasons'], {'cuda': 'insufficient_memory'})

    def test_error_is_never_admission(self):
        for code in ('eligible', 'planned'):
            with self.assertRaisesRegex(routing.RoutingError, '^invalid_probe$'):
                routing.choose(self.base, self.space, 'cuda', {'cuda': {'error': code}})

    def test_signed_63_bit_probe_limits(self):
        maximum = 2**63 - 1
        at_limit = {'backend': 'cuda', 'device_key': 'a' * 64,
                    'free_bytes': maximum, 'total_bytes': maximum,
                    'reserve_bytes': maximum}
        below_reserve = {**at_limit, 'free_bytes': maximum - 1}

        _, space, decision = routing.choose(
            self.base, self.space, 'auto-cuda', {'cuda': at_limit})
        self.assertIn('cuda-64', space['engine'])
        self.assertEqual(decision['reasons'], {'cuda': 'eligible'})
        _, space, decision = routing.choose(
            self.base, self.space, 'auto-cuda', {'cuda': below_reserve})
        self.assertEqual(space['engine'], ['dense', 'sparse'])
        self.assertEqual(decision['reasons'], {'cuda': 'insufficient_memory'})

    def test_probe_numeric_fields_reject_out_of_range_and_non_integer_values(self):
        maximum = 2**63 - 1
        valid = {'backend': 'cuda', 'device_key': 'a' * 64,
                 'free_bytes': R, 'total_bytes': 4 * R, 'reserve_bytes': R}
        for field in ('free_bytes', 'total_bytes', 'reserve_bytes'):
            for invalid in (maximum + 1, -1, True, 1.0):
                malformed = {**valid, field: invalid}
                with self.subTest(field=field, value=invalid):
                    with self.assertRaisesRegex(routing.RoutingError, '^invalid_probe$'):
                        routing.choose(self.base, self.space, 'auto-cuda',
                                       {'cuda': malformed})

    def test_error_code_boundaries(self):
        longest = 'a' + 'b' * 63
        for code in (longest,):
            _, _, decision = routing.choose(
                self.base, self.space, 'auto-cuda', {'cuda': {'error': code}})
            self.assertEqual(decision['reasons'], {'cuda': code})
        for code in (longest + 'b', 'device_busy\n', 'eligible', 'planned'):
            with self.subTest(code=code), self.assertRaisesRegex(
                    routing.RoutingError, '^invalid_probe$'):
                routing.choose(self.base, self.space, 'auto-cuda',
                               {'cuda': {'error': code}})

    def test_valid_probe_failure_excludes_auto_and_stops_pin_without_mutation(self):
        base = {'engine': 'dense', 'batch': 1}
        space = {'engine': ['dense', 'cuda-64', 'sparse'], 'batch': [1, 32]}
        probes = {'cuda': {'error': 'device_busy'}}
        before = copy.deepcopy((base, space, probes))

        _, filtered, decision = routing.choose(base, space, 'auto-cuda', probes)
        self.assertEqual(filtered['engine'], ['dense', 'sparse'])
        self.assertEqual(decision['reasons'], {'cuda': 'device_busy'})
        self.assertEqual((base, space, probes), before)
        with self.assertRaisesRegex(routing.RoutingError, '^device_busy$'):
            routing.choose(base, space, 'cuda', probes)
        self.assertEqual((base, space, probes), before)

    def test_malformed_auto_probe_does_not_mutate_inputs(self):
        base = {'engine': 'dense', 'batch': 1}
        space = {'engine': ['dense', 'cuda-64', 'sparse'], 'batch': [1, 32]}
        probes = {'cuda': {'backend': 'cuda', 'device_key': 'a' * 64,
                          'free_bytes': True, 'total_bytes': 4 * R,
                          'reserve_bytes': R}}
        before = copy.deepcopy((base, space, probes))
        with self.assertRaisesRegex(routing.RoutingError, '^invalid_probe$'):
            routing.choose(base, space, 'auto-cuda', probes)
        self.assertEqual((base, space, probes), before)

    def test_pinned_baseline_and_failure(self):
        base, space, sel = routing.choose(self.base, self.space, 'rocm', {'rocm': probe('rocm')})
        self.assertEqual(base['engine'], 'rocm-64')
        self.assertEqual(space['engine'], ['rocm-64', 'rocm-128'])
        self.assertEqual(sel['selected_baseline_backend'], 'rocm')
        with self.assertRaisesRegex(routing.RoutingError, '^device_busy$'):
            routing.choose(self.base, self.space, 'cuda', {'cuda': {'error': 'device_busy'}})
        with self.assertRaisesRegex(routing.RoutingError, '^backend_unsupported$'):
            routing.choose({'variant': 'q'}, {'variant': ['q']}, 'cuda')

    def test_engine_less_cpu_profile(self):
        base, space = {'variant': 'q'}, {'variant': ['q']}
        result = routing.choose(base, space, 'auto', {})
        self.assertEqual(result[:2], (base, space))
        self.assertEqual(result[2]['probe_backends'], [])
        self.assertEqual(result[2]['selected_baseline_backend'], 'cpu')

    def test_partial_and_malformed_probes_fail_closed(self):
        invalids = [None, {}, {'cuda': probe('cuda')},
                    {'cuda': probe('cuda'), 'rocm': {'error': 'bad details'}},
                    {'cuda': probe('cuda'), 'rocm': {'error': 'device_busy', 'extra': 1}},
                    {'cuda': probe('rocm'), 'rocm': probe('rocm')},
                    {'cuda': {**probe('cuda'), 'device_key': 'A' * 64}, 'rocm': probe('rocm')},
                    {'cuda': {**probe('cuda'), 'free_bytes': True}, 'rocm': probe('rocm')},
                    {'cuda': {**probe('cuda'), 'reserve_bytes': R - 1}, 'rocm': probe('rocm')},
                    {'cuda': {**probe('cuda'), 'free_bytes': 5 * R}, 'rocm': probe('rocm')}]
        for value in invalids[1:]:
            with self.subTest(value=value), self.assertRaises(routing.RoutingError):
                routing.choose(self.base, self.space, 'auto', value)

    def test_bad_plans_and_modes(self):
        with self.assertRaisesRegex(routing.RoutingError, '^invalid_mode$'):
            routing.choose(self.base, self.space, 'gpu')
        with self.assertRaises(routing.RoutingError):
            routing.choose({'engine': 'dense'}, {'engine': ['dense', 'other']})
        with self.assertRaisesRegex(routing.RoutingError, '^invalid_baseline$'):
            routing.choose({'engine': 'cuda-64'}, {'engine': ['cuda-64']}, 'cuda')

    def assert_replayable_roundtrip(self, report):
        replay = json.loads(json.dumps(report, sort_keys=True))
        self.assertTrue(verify_report(replay))

    def test_auto_selection_with_one_refused_backend_reaches_search(self):
        base, space, selection = routing.choose(
            self.base, self.space, 'auto',
            {'cuda': probe('cuda'), 'rocm': {'error': 'device_busy'}})
        self.assertEqual(base['engine'], 'dense')
        self.assertEqual(space['engine'], ['dense', 'cuda-64', 'cuda-128', 'sparse'])
        self.assertEqual(selection['permitted_backends'], ['cpu', 'cuda'])

        runner = RecordingRunner()
        report = search(base, space, runner, strategy='coverage',
                        clock=ScriptedClock(), max_trials=8, plateau=8)

        # The selected CPU baseline remains first even though GPU variants are
        # available, and every later coordinate change stays within admission.
        self.assertEqual(runner.calls[0][0], base)
        self.assertEqual(runner.calls[0][1], 'baseline')
        self.assertTrue(any(t['decision'] == 'promote' for t in report['trials']))
        admitted = set(space['engine'])
        self.assertTrue(all(call[0]['engine'] in admitted for call in runner.calls))
        self.assertTrue(all(call[0]['engine'] not in ('rocm-64', 'rocm-128')
                            for call in runner.calls))
        reached = {}
        for config, split, _ in runner.calls:
            reached.setdefault(split, set()).add(config['engine'])
        self.assertEqual(reached['baseline'], {'dense'})
        self.assertTrue(reached['dev'])
        self.assertTrue(any(split.startswith('confirm-') for split in reached))
        self.assertTrue(all(engines <= admitted for split, engines in reached.items()
                            if split != 'baseline'))
        self.assertEqual(report['plan']['base'], base)
        self.assertEqual(report['plan']['space'], space)
        self.assert_replayable_roundtrip(report)

    def test_auto_selection_with_both_backends_refused_searches_cpu_only(self):
        base, space, selection = routing.choose(
            self.base, self.space, 'auto',
            {'cuda': {'error': 'device_busy'}, 'rocm': {'error': 'driver_missing'}})
        self.assertEqual(selection['permitted_backends'], ['cpu'])
        self.assertEqual(space['engine'], ['dense', 'sparse'])

        runner = RecordingRunner()
        report = search(base, space, runner, strategy='coverage',
                        clock=ScriptedClock(), max_trials=6, plateau=6)

        self.assertEqual(runner.calls[0][0], base)
        self.assertTrue(all(call[0]['engine'] in ('dense', 'sparse')
                            for call in runner.calls))
        self.assertTrue(all(routing.backend(call[0]['engine']) == 'cpu'
                            for call in runner.calls))
        self.assertEqual(report['plan']['space'], space)
        self.assert_replayable_roundtrip(report)

    def test_strict_pin_search_uses_only_admitted_engine_variants(self):
        offered_base = {'engine': 'dense', 'batch': 1}
        offered_space = {'engine': ['cuda-128', 'dense', 'cuda-64', 'sparse'],
                         'batch': [1, 32]}
        base, space, selection = routing.choose(
            offered_base, offered_space, 'cuda', {'cuda': probe('cuda')})
        self.assertEqual(base['engine'], 'cuda-128')
        self.assertEqual(space['engine'], ['cuda-128', 'cuda-64'])
        self.assertEqual(selection['permitted_backends'], ['cuda'])

        runner = RecordingRunner()
        report = search(base, space, runner, strategy='coverage',
                        clock=ScriptedClock(), max_trials=6, plateau=6)

        self.assertEqual(runner.calls[0][0], base)
        self.assertTrue(all(call[0]['engine'] in ('cuda-128', 'cuda-64')
                            for call in runner.calls))
        self.assertTrue(all(routing.backend(call[0]['engine']) == 'cuda'
                            for call in runner.calls))
        self.assertEqual(report['plan']['base'], base)
        self.assertEqual(report['plan']['space'], space)
        self.assert_replayable_roundtrip(report)


def synthetic_linear():
    weights = [[int(row == label) for row in range(4)] + [0] * 1020
               for label in range(4)]
    cases = {split: [{'tokens': [label, 8 + offset], 'label': label}
                     for label in range(4)]
             for offset, split in enumerate(('baseline', 'dev', 'confirm-1'))}
    return {'schema': profiles.LINEAR, 'weights': weights, 'cases': cases}


def synthetic_onnx():
    return {
        'schema': 'device-lab/onnx-classifier/1', 'pad_id': 0,
        'models': {'full': {'path': '/synthetic/reference.onnx', 'sha256': '0' * 64,
                            'family': 'example', 'precision': 'fp32'}},
        'baseline': {'engine': 'onnxruntime', 'model': 'full', 'context': 8,
                     'padding': 'context', 'memory': 'default'},
        'space': {'engine': ['onnxruntime', 'onnxruntime-cuda'], 'model': ['full'],
                  'context': [8, 16], 'padding': ['context'], 'memory': ['default']},
        'cases': {split: [{'input_ids': [1, token], 'expected': token}
                          for token in (2 + offset,)]
                  for offset, split in enumerate(('baseline', 'dev', 'confirm-1'))},
    }


def synthetic_gguf():
    return {
        'schema': 'device-lab/gguf/1',
        'model': {'family': 'example', 'revision': 'v1', 'tokenizer': 'test',
                  'variants': [{'id': 'control', 'path': '/synthetic/control.gguf',
                                'sha256': '0' * 64, 'file_type': 1}]},
        'base': {'variant': 'control', 'n_ctx': 32, 'n_batch': 8,
                 'n_threads': 1, 'use_mmap': True},
        'space': {'n_ctx': [32, 64], 'use_mmap': [True, False]},
        'cases': {split: [{'prompt': 'synthetic ' + split, 'expected_token': 2}]
                  for split in ('baseline', 'dev', 'confirm-1')},
    }


class BuiltPlanRoutingTests(unittest.TestCase):
    """Route actual offline profile plans without importing native runtimes."""

    def assert_valid_filtered(self, base, space):
        validate_plan(base, space, 1, 30, 1, 5, 1024)

    def test_generated_and_private_linear_plan_flags_route_independently(self):
        generated = profiles.plan(None, cuda=True, rocm=True)
        private = synthetic_linear()
        plans = {
            'generated': generated,
            'private_cuda': profiles.plan(private, cuda=True, rocm=False),
            'private_rocm': profiles.plan(private, cuda=False, rocm=True),
            'private_cpu': profiles.plan(private, cuda=False, rocm=False),
        }
        self.assertEqual(plans['private_cuda'][1]['engine'], ['dense', 'sparse', 'cuda-64', 'cuda-128'])
        self.assertEqual(plans['private_rocm'][1]['engine'], ['dense', 'sparse', 'rocm-64', 'rocm-128'])
        self.assertEqual(plans['private_cpu'][1]['engine'], ['dense', 'sparse'])
        for name, (base, space) in plans.items():
            with self.subTest(plan=name):
                cpu_base, cpu_space, cpu = routing.choose(base, space, 'cpu')
                self.assertEqual(cpu['probe_backends'], [])
                self.assertEqual(cpu_base['engine'], base['engine'])
                self.assertEqual(cpu_space['engine'], [
                    engine for engine in space['engine'] if routing.backend(engine) == 'cpu'])
                self.assert_valid_filtered(cpu_base, cpu_space)

                routed_base, routed_space, decision = routing.choose(base, space, 'auto')
                expected = [b for b in ('cuda', 'rocm')
                            if any(routing.backend(engine) == b for engine in space['engine'])]
                self.assertEqual(decision['probe_backends'], expected)
                self.assertEqual(routed_base['engine'], base['engine'])
                self.assertEqual(routed_space['engine'][0], base['engine'])
                self.assert_valid_filtered(routed_base, routed_space)
                probe_map = {backend: probe(backend) for backend in expected}
                admitted_base, admitted_space, admitted = routing.choose(
                    base, space, 'auto', probe_map)
                self.assertEqual(admitted['probe_backends'], expected)
                self.assertEqual(admitted['reasons'], {b: 'eligible' for b in expected})
                self.assert_valid_filtered(admitted_base, admitted_space)
                for backend in expected:
                    with self.subTest(plan=name, strict=backend):
                        strict_base, strict_space, strict = routing.choose(
                            base, space, backend,
                            {backend: probe(backend)})
                        self.assertEqual(strict['probe_backends'], [backend])
                        self.assertEqual(strict['permitted_backends'], [backend])
                        self.assertEqual(strict_space['engine'], [
                            engine for engine in space['engine']
                            if routing.backend(engine) == backend])
                        self.assert_valid_filtered(strict_base, strict_space)

    def test_onnx_cuda_only_offer_has_no_rocm_probe_and_unavailable_pin_stops(self):
        base, space = profiles.plan(synthetic_onnx(), cuda=False, rocm=False)
        self.assertEqual(base['engine'], 'onnxruntime')
        automatic_base, automatic_space, decision = routing.choose(base, space, 'auto')
        self.assertEqual(decision['probe_backends'], ['cuda'])
        self.assertEqual(decision['selected_baseline_backend'], 'cpu')
        rejected_base, rejected_space, rejected = routing.choose(
            base, space, 'auto', {'cuda': {'error': 'device_busy'}})
        self.assertEqual(rejected['reasons'], {'cuda': 'device_busy'})
        self.assertEqual(rejected['permitted_backends'], ['cpu'])
        self.assertEqual(rejected_space['engine'], ['onnxruntime'])
        self.assertEqual(rejected_base, base)
        self.assert_valid_filtered(automatic_base, automatic_space)
        self.assert_valid_filtered(rejected_base, rejected_space)
        with self.assertRaisesRegex(routing.RoutingError, '^device_busy$'):
            routing.choose(base, space, 'cuda', {'cuda': {'error': 'device_busy'}})
        pinned, pinned_space, pinned_selection = routing.choose(
            base, space, 'cuda', {'cuda': probe('cuda')})
        self.assertEqual(pinned['engine'], 'onnxruntime-cuda')
        self.assertEqual(pinned_space['engine'], ['onnxruntime-cuda'])
        self.assertEqual(pinned_selection['probe_backends'], ['cuda'])
        self.assert_valid_filtered(pinned, pinned_space)

    def test_cpu_only_gguf_plan_survives_cpu_and_automatic_modes(self):
        base, space = profiles.plan(synthetic_gguf(), cuda=False, rocm=False)
        for mode, probes in (('cpu', None), ('auto', {}), ('auto-cuda', {}), ('auto', None)):
            with self.subTest(mode=mode, probes=probes):
                selected, filtered, decision = routing.choose(base, space, mode, probes)
                self.assertEqual(selected, base)
                self.assertEqual(filtered, space)
                self.assertEqual(decision['probe_backends'], [])
                self.assertEqual(decision['selected_baseline_backend'], 'cpu')
                self.assert_valid_filtered(selected, filtered)
        with self.assertRaisesRegex(routing.RoutingError, '^backend_unsupported$'):
            routing.choose(base, space, 'cuda')

    def test_every_non_engine_axis_is_preserved_and_selections_are_independent(self):
        manifest = synthetic_onnx()
        base, space = profiles.plan(manifest, cuda=False, rocm=False)
        original = copy.deepcopy((manifest, base, space))
        first = routing.choose(base, space, 'auto-cuda', {'cuda': probe('cuda')})
        second = routing.choose(base, space, 'auto-cuda', {'cuda': probe('cuda')})
        self.assertEqual(first[0]['model'], base['model'])
        self.assertEqual(first[0]['context'], base['context'])
        for axis in ('model', 'context', 'padding', 'memory'):
            self.assertEqual(first[1][axis], space[axis])
        first[0]['model'] = 'mutated'
        first[1]['context'].append(32)
        first[1]['engine'].append('openvino')
        first[2]['reasons']['cuda'] = 'mutated'
        self.assertEqual(second[0], base)
        self.assertEqual(second[2]['reasons'], {'cuda': 'eligible'})
        self.assertEqual(second[1], routing.choose(base, space, 'auto-cuda',
                                                     {'cuda': probe('cuda')})[1])
        self.assertEqual((manifest, base, space), original)
        self.assert_valid_filtered(second[0], second[1])


if __name__ == '__main__':
    unittest.main()
