"""Offline routing tests; no device discovery or runtime initialization."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import routing
from search import search, verify_report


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

    def test_provisional_plan_finalizes_from_original_with_actual_probe_subset(self):
        original_base = {'engine': 'sparse', 'batch': 7,
                         'options': {'labels': ['x']}, 'temperature': 0.1}
        original_space = {
            'engine': ['cuda-128', 'dense', 'rocm-128', 'sparse',
                       'rocm-64', 'cuda-64'],
            'batch': [7, 19], 'options': [{'labels': ['x']}],
            'temperature': [0.1, 0.2],
        }
        original = copy.deepcopy((original_base, original_space))
        replies = {'cuda': probe('cuda'), 'rocm': {'error': 'device_busy'}}

        for mode, expected_probe_names, expected_engines in (
                ('auto', ['cuda', 'rocm'], ['sparse', 'cuda-128', 'cuda-64', 'dense']),
                ('auto-cuda', ['cuda'], ['sparse', 'cuda-128', 'cuda-64', 'dense']),
                ('cuda', ['cuda'], ['cuda-128', 'cuda-64']),
                ('rocm', ['rocm'], None)):
            with self.subTest(mode=mode):
                provisional_base, provisional_space, provisional = routing.choose(
                    original_base, original_space, mode)
                requests = {name: {'kind': 'probe', 'backend': name}
                            for name in provisional['probe_backends']}
                self.assertEqual(list(requests), expected_probe_names)
                observations = {name: replies[name] for name in requests}
                if mode == 'rocm':
                    with self.assertRaisesRegex(routing.RoutingError, '^device_busy$'):
                        routing.choose(original_base, original_space, mode, observations)
                    self.assertEqual((original_base, original_space), original)
                    continue

                final_base, final_space, final = routing.choose(
                    original_base, original_space, mode, observations)
                self.assertFalse(final['provisional'])
                self.assertEqual(final['probe_backends'], expected_probe_names)
                self.assertEqual(final_space['engine'], expected_engines)
                self.assertEqual(final_base['engine'], 'sparse' if mode != 'cuda' else 'cuda-128')
                self.assertEqual(final_space['batch'], original_space['batch'])
                self.assertEqual(final_space['temperature'], original_space['temperature'])
                self.assertEqual((original_base, original_space), original)
                self.assertEqual(provisional_space['engine'],
                                 ['sparse', 'cuda-128', 'rocm-128', 'rocm-64', 'cuda-64', 'dense']
                                 if mode == 'auto' else
                                 ['sparse', 'cuda-128', 'cuda-64', 'dense'] if mode == 'auto-cuda'
                                 else ['cuda-128', 'cuda-64'])
                self.assertTrue(provisional['provisional'])
                self.assertEqual(json.loads(json.dumps([final_base, final_space, final])),
                                 [final_base, final_space, final])

    def test_finalizations_are_independent_of_probe_insertion_order_and_mutation(self):
        base = {'engine': 'dense', 'batch': 3, 'nested': {'flags': ['keep']}}
        space = {'engine': ['rocm-64', 'dense', 'cuda-128', 'sparse', 'cuda-64'],
                 'batch': [3, 9], 'nested': [{'flags': ['keep']}]}
        snapshot = copy.deepcopy((base, space))
        provisional = routing.choose(base, space, 'auto')[2]
        forward = {'cuda': probe('cuda'), 'rocm': probe('rocm')}
        reverse = dict(reversed(list(forward.items())))
        first = routing.choose(base, space, 'auto', forward)
        second = routing.choose(base, space, 'auto', reverse)
        self.assertEqual(first, second)

        first[0]['nested']['flags'].append('changed')
        first[1]['engine'].clear()
        first[1]['nested'][0]['flags'].append('changed')
        first[2]['permitted_backends'].clear()
        first[2]['reasons']['cuda'] = 'changed'
        forward['cuda']['device_key'] = 'b' * 64

        later = routing.choose(base, space, 'auto', reverse)
        self.assertEqual(later[1]['engine'], ['dense', 'rocm-64', 'cuda-128', 'cuda-64', 'sparse'])
        self.assertEqual(later[2]['permitted_backends'], ['cpu', 'cuda', 'rocm'])
        self.assertEqual(later[2]['reasons'], {'cuda': 'eligible', 'rocm': 'eligible'})
        self.assertEqual(base, snapshot[0])
        self.assertEqual(space, snapshot[1])
        self.assertEqual(provisional['probe_backends'], ['cuda', 'rocm'])

    def test_same_original_plan_finalizes_for_different_backend_availability(self):
        base = {'engine': 'sparse', 'batch': 5}
        space = {'engine': ['cuda-128', 'dense', 'rocm-128', 'sparse',
                            'rocm-64', 'cuda-64'], 'batch': [5, 10]}
        original = copy.deepcopy((base, space))
        provisional = routing.choose(base, space, 'auto')[2]
        self.assertTrue(provisional['provisional'])

        cases = (
            ({'cuda': probe('cuda'), 'rocm': probe('rocm')},
             ['sparse', 'cuda-128', 'rocm-128', 'rocm-64', 'cuda-64', 'dense'],
             {'cuda': 'eligible', 'rocm': 'eligible'}, ['cpu', 'cuda', 'rocm']),
            ({'cuda': probe('cuda'), 'rocm': {'error': 'device_busy'}},
             ['sparse', 'cuda-128', 'cuda-64', 'dense'],
             {'cuda': 'eligible', 'rocm': 'device_busy'}, ['cpu', 'cuda']),
            ({'cuda': {'error': 'driver_missing'}, 'rocm': {'error': 'device_busy'}},
             ['sparse', 'dense'],
             {'cuda': 'driver_missing', 'rocm': 'device_busy'}, ['cpu']),
        )
        for observations, expected_engines, expected_reasons, expected_permitted in cases:
            with self.subTest(reasons=expected_reasons):
                selected, filtered, decision = routing.choose(base, space, 'auto', observations)
                self.assertEqual(selected['engine'], 'sparse')
                self.assertEqual(filtered['engine'], expected_engines)
                self.assertEqual(decision['reasons'], expected_reasons)
                self.assertEqual(decision['permitted_backends'], expected_permitted)
                self.assertFalse(decision['provisional'])
                self.assertEqual((base, space), original)

    def test_both_explicit_pins_finalize_or_refuse_without_mutating_plan(self):
        base = {'engine': 'dense', 'batch': 4}
        space = {'engine': ['rocm-128', 'dense', 'cuda-64', 'sparse', 'rocm-64'],
                 'batch': [4, 8]}
        original = copy.deepcopy((base, space))
        for mode, backend_name, expected in (
                ('cuda', 'cuda', ['cuda-64']),
                ('rocm', 'rocm', ['rocm-128', 'rocm-64'])):
            selected, filtered, decision = routing.choose(
                base, space, mode, {backend_name: probe(backend_name)})
            self.assertEqual(selected['engine'], expected[0])
            self.assertEqual(filtered['engine'], expected)
            self.assertEqual(decision['permitted_backends'], [backend_name])
            self.assertFalse(decision['provisional'])
            self.assertEqual((base, space), original)

        refused = {'cuda': {'error': 'device_busy'}}
        before_refusal = copy.deepcopy((base, space, refused))
        with self.assertRaisesRegex(routing.RoutingError, '^device_busy$'):
            routing.choose(base, space, 'cuda', refused)
        self.assertEqual((base, space, refused), before_refusal)

    def test_cpu_only_and_engine_less_plans_need_no_probe_evidence(self):
        cpu_base = {'engine': 'sparse', 'batch': 2}
        cpu_space = {'engine': ['dense', 'sparse'], 'batch': [2, 4]}
        for mode in ('cpu', 'auto', 'auto-cuda'):
            selected, filtered, decision = routing.choose(cpu_base, cpu_space, mode)
            self.assertFalse(decision['provisional'])
            self.assertEqual(decision['probe_backends'], [])
            self.assertEqual(filtered['engine'], ['sparse', 'dense'])
            self.assertEqual(selected['engine'], 'sparse')

        base, space, decision = routing.choose({'variant': 'q'}, {'variant': ['q']}, 'auto')
        self.assertEqual((base, space), ({'variant': 'q'}, {'variant': ['q']}))
        self.assertFalse(decision['provisional'])
        self.assertEqual(decision['probe_backends'], [])
        self.assertEqual(decision['permitted_backends'], ['cpu'])


if __name__ == '__main__':
    unittest.main()
