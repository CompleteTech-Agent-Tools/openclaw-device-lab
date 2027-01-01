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


def probe(name, free=2 * R, device_key='a' * 64):
    return {'backend': name, 'device_key': device_key, 'free_bytes': free,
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


class ScriptedRunner:
    """In-memory runner assigning deterministic elapsed times by engine and split."""
    def __init__(self, elapsed_by_engine, *, confirm_overrides=None):
        self.elapsed_by_engine = dict(elapsed_by_engine)
        self.confirm_overrides = dict(confirm_overrides or {})
        self.calls = []

    def __call__(self, config, split, seed, timeout_s):
        self.calls.append((copy.deepcopy(config), split, seed))
        digest = hashlib.sha256(f'{split}:{seed}'.encode()).hexdigest()
        engine = config['engine']
        elapsed = self.confirm_overrides.get((split, engine), self.elapsed_by_engine[engine])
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

    def _trace_calls(self, report):
        return [(e['trial'], e['split'], e['seed'], e['lane'], e['config']['engine'])
                for e in report['events'] if e.get('kind') == 'before']

    def test_auto_dual_eligible_families_move_incumbent_and_preserve_on_failed_confirm(self):
        offered_base = {'engine': 'sparse', 'batch': 1}
        offered_space = {'engine': ['cuda-128', 'dense', 'rocm-128', 'sparse',
                                    'rocm-64', 'cuda-64'], 'batch': [1]}
        probes = {
            'cuda': probe('cuda', device_key='1' * 64),
            'rocm': probe('rocm', device_key='2' * 64),
        }
        before = copy.deepcopy((offered_base, offered_space, probes))

        base, space, selection = routing.choose(
            offered_base, offered_space, 'auto', probes)
        self.assertEqual((offered_base, offered_space, probes), before)
        self.assertEqual(base, {'engine': 'sparse', 'batch': 1})
        self.assertEqual(space['engine'], ['sparse', 'cuda-128', 'rocm-128',
                                           'rocm-64', 'cuda-64', 'dense'])
        self.assertEqual(selection['probe_backends'], ['cuda', 'rocm'])
        self.assertEqual(selection['permitted_backends'], ['cpu', 'cuda', 'rocm'])
        self.assertEqual(selection['reasons'], {'cuda': 'eligible', 'rocm': 'eligible'})
        self.assertFalse(selection['provisional'])

        # Synthetic timings: cpu(100) -> cuda-128(80) -> rocm-128(60);
        # rocm-64(40 on dev, 60 on confirm-3) fails confirmation leaving rocm-128;
        # cuda-64(50) then beats rocm-128; dense(110) is rejected against cuda-64.
        runner = ScriptedRunner(
            {'sparse': 100, 'dense': 110, 'cuda-128': 80,
             'rocm-128': 60, 'rocm-64': 40, 'cuda-64': 50},
            confirm_overrides={('confirm-3', 'rocm-64'): 60},
        )
        report = search(base, space, runner, strategy='coverage',
                        clock=ScriptedClock(), max_trials=8, plateau=8)

        expected_trace = [
            (0, 'baseline', 17, 'baseline', 'sparse'),
            # Trial 1: sparse (cpu) -> cuda-128 (cuda), promoted.
            (1, 'dev', 17, 'incumbent', 'sparse'),
            (1, 'dev', 17, 'candidate', 'cuda-128'),
            (1, 'dev', 29, 'candidate', 'cuda-128'),
            (1, 'dev', 29, 'incumbent', 'sparse'),
            (1, 'dev', 43, 'incumbent', 'sparse'),
            (1, 'dev', 43, 'candidate', 'cuda-128'),
            (1, 'confirm-1', 101, 'candidate', 'cuda-128'),
            (1, 'confirm-1', 101, 'incumbent', 'sparse'),
            # Trial 2: cuda-128 (cuda) -> rocm-128 (rocm), promoted.
            (2, 'dev', 17, 'incumbent', 'cuda-128'),
            (2, 'dev', 17, 'candidate', 'rocm-128'),
            (2, 'dev', 29, 'candidate', 'rocm-128'),
            (2, 'dev', 29, 'incumbent', 'cuda-128'),
            (2, 'dev', 43, 'incumbent', 'cuda-128'),
            (2, 'dev', 43, 'candidate', 'rocm-128'),
            (2, 'confirm-2', 101, 'candidate', 'rocm-128'),
            (2, 'confirm-2', 101, 'incumbent', 'cuda-128'),
            # Trial 3: rocm-128 (rocm) -> rocm-64 (rocm), fails reversed confirm.
            (3, 'dev', 17, 'incumbent', 'rocm-128'),
            (3, 'dev', 17, 'candidate', 'rocm-64'),
            (3, 'dev', 29, 'candidate', 'rocm-64'),
            (3, 'dev', 29, 'incumbent', 'rocm-128'),
            (3, 'dev', 43, 'incumbent', 'rocm-128'),
            (3, 'dev', 43, 'candidate', 'rocm-64'),
            (3, 'confirm-3', 101, 'candidate', 'rocm-64'),
            (3, 'confirm-3', 101, 'incumbent', 'rocm-128'),
            # Trial 4: preserved rocm-128 (rocm) -> cuda-64 (cuda), promoted.
            (4, 'dev', 17, 'incumbent', 'rocm-128'),
            (4, 'dev', 17, 'candidate', 'cuda-64'),
            (4, 'dev', 29, 'candidate', 'cuda-64'),
            (4, 'dev', 29, 'incumbent', 'rocm-128'),
            (4, 'dev', 43, 'incumbent', 'rocm-128'),
            (4, 'dev', 43, 'candidate', 'cuda-64'),
            (4, 'confirm-4', 101, 'candidate', 'cuda-64'),
            (4, 'confirm-4', 101, 'incumbent', 'rocm-128'),
            # Trial 5: promoted cuda-64 (cuda) -> dense (cpu), rejected on dev.
            (5, 'dev', 17, 'incumbent', 'cuda-64'),
            (5, 'dev', 17, 'candidate', 'dense'),
        ]
        self.assertEqual(self._trace_calls(report), expected_trace)
        self.assertEqual(
            [(t['before']['engine'], t['candidate']['engine'],
              t['decision'], t['reason'], t['after']['engine'])
             for t in report['trials']],
            [
                ('sparse', 'cuda-128', 'promote', 'confirmed_gain', 'cuda-128'),
                ('cuda-128', 'rocm-128', 'promote', 'confirmed_gain', 'rocm-128'),
                ('rocm-128', 'rocm-64', 'reject', 'insufficient_gain', 'rocm-128'),
                ('rocm-128', 'cuda-64', 'promote', 'confirmed_gain', 'cuda-64'),
                ('cuda-64', 'dense', 'reject', 'insufficient_gain', 'cuda-64'),
            ],
        )
        self.assertEqual(report['incumbent'], {'engine': 'cuda-64', 'batch': 1})
        self.assertEqual(report['stop'], 'space_exhausted')
        self.assertEqual(report['plan']['base'], base)
        self.assertEqual(report['plan']['space'], space)
        self.assertEqual((offered_base, offered_space, probes), before)
        self.assert_replayable_roundtrip(report)

    def test_auto_dual_eligible_families_rocm_wins_when_cuda_does_not_beat_incumbent(self):
        offered_base = {'engine': 'dense', 'batch': 1}
        offered_space = {'engine': ['rocm-128', 'cuda-128', 'sparse',
                                    'cuda-64', 'dense', 'rocm-64'], 'batch': [1]}
        probes = {
            'cuda': probe('cuda', device_key='3' * 64),
            'rocm': probe('rocm', device_key='4' * 64),
        }
        before = copy.deepcopy((offered_base, offered_space, probes))

        base, space, selection = routing.choose(
            offered_base, offered_space, 'auto', probes)
        self.assertEqual((offered_base, offered_space, probes), before)
        self.assertEqual(base, {'engine': 'dense', 'batch': 1})
        self.assertEqual(space['engine'], ['dense', 'rocm-128', 'cuda-128',
                                           'cuda-64', 'rocm-64', 'sparse'])
        self.assertEqual(selection['probe_backends'], ['cuda', 'rocm'])
        self.assertEqual(selection['permitted_backends'], ['cpu', 'cuda', 'rocm'])

        # Synthetic timings make ROCm win and remain incumbent after CUDA fails.
        runner = ScriptedRunner(
            {'dense': 100, 'sparse': 110, 'rocm-128': 70,
             'cuda-128': 90, 'cuda-64': 60, 'rocm-64': 80},
            confirm_overrides={('confirm-3', 'cuda-64'): 70},
        )
        report = search(base, space, runner, strategy='coverage',
                        clock=ScriptedClock(), max_trials=8, plateau=8)

        self.assertEqual(
            self._trace_calls(report)[:10],
            [
                (0, 'baseline', 17, 'baseline', 'dense'),
                (1, 'dev', 17, 'incumbent', 'dense'),
                (1, 'dev', 17, 'candidate', 'rocm-128'),
                (1, 'dev', 29, 'candidate', 'rocm-128'),
                (1, 'dev', 29, 'incumbent', 'dense'),
                (1, 'dev', 43, 'incumbent', 'dense'),
                (1, 'dev', 43, 'candidate', 'rocm-128'),
                (1, 'confirm-1', 101, 'candidate', 'rocm-128'),
                (1, 'confirm-1', 101, 'incumbent', 'dense'),
                (2, 'dev', 17, 'incumbent', 'rocm-128'),
            ],
        )
        self.assertEqual(
            [(t['before']['engine'], t['candidate']['engine'],
              t['decision'], t['reason'], t['after']['engine'])
             for t in report['trials']],
            [
                ('dense', 'rocm-128', 'promote', 'confirmed_gain', 'rocm-128'),
                ('rocm-128', 'cuda-128', 'reject', 'insufficient_gain', 'rocm-128'),
                ('rocm-128', 'cuda-64', 'reject', 'insufficient_gain', 'rocm-128'),
                ('rocm-128', 'rocm-64', 'reject', 'insufficient_gain', 'rocm-128'),
                ('rocm-128', 'sparse', 'reject', 'insufficient_gain', 'rocm-128'),
            ],
        )
        self.assertEqual(report['incumbent'], {'engine': 'rocm-128', 'batch': 1})
        self.assertEqual(report['plan']['base'], base)
        self.assertEqual(report['plan']['space'], space)
        self.assertEqual((offered_base, offered_space, probes), before)
        self.assert_replayable_roundtrip(report)

    def test_auto_cuda_with_eligible_rocm_family_never_requests_or_dispatches_rocm(self):
        offered_base = {'engine': 'sparse', 'batch': 1}
        offered_space = {'engine': ['rocm-128', 'cuda-128', 'dense',
                                    'rocm-64', 'sparse', 'cuda-64'], 'batch': [1]}
        cuda_only_probes = {'cuda': probe('cuda', device_key='5' * 64)}
        both_probes = {
            'cuda': probe('cuda', device_key='5' * 64),
            'rocm': probe('rocm', device_key='6' * 64),
        }
        before = copy.deepcopy((offered_base, offered_space, cuda_only_probes, both_probes))

        # auto-cuda must refuse an unsolicited ROCm probe and leave inputs intact.
        with self.assertRaisesRegex(routing.RoutingError, '^invalid_probes$'):
            routing.choose(offered_base, offered_space, 'auto-cuda', both_probes)
        self.assertEqual((offered_base, offered_space, cuda_only_probes, both_probes), before)

        base, space, selection = routing.choose(
            offered_base, offered_space, 'auto-cuda', cuda_only_probes)
        self.assertEqual(selection['probe_backends'], ['cuda'])
        self.assertEqual(selection['permitted_backends'], ['cpu', 'cuda'])
        self.assertEqual(selection['reasons'], {'cuda': 'eligible'})
        self.assertEqual(base, {'engine': 'sparse', 'batch': 1})
        self.assertEqual(space['engine'], ['sparse', 'cuda-128', 'cuda-64', 'dense'])
        self.assertNotIn('rocm', selection['probe_backends'])
        self.assertNotIn('rocm', selection['permitted_backends'])
        self.assertNotIn('rocm', selection['reasons'])

        runner = ScriptedRunner(
            {'sparse': 100, 'cuda-128': 80, 'cuda-64': 60, 'dense': 110})
        report = search(base, space, runner, strategy='coverage',
                        clock=ScriptedClock(), max_trials=6, plateau=6)

        self.assertEqual(runner.calls[0][0], base)
        self.assertEqual(runner.calls[0][1], 'baseline')
        dispatched_engines = [config['engine'] for config, _, _ in runner.calls]
        self.assertTrue(all(routing.backend(e) in ('cpu', 'cuda') for e in dispatched_engines))
        self.assertTrue(all(routing.backend(e) != 'rocm' for e in dispatched_engines))
        self.assertEqual(
            [(t['before']['engine'], t['candidate']['engine'],
              t['decision'], t['reason'], t['after']['engine'])
             for t in report['trials']],
            [
                ('sparse', 'cuda-128', 'promote', 'confirmed_gain', 'cuda-128'),
                ('cuda-128', 'cuda-64', 'promote', 'confirmed_gain', 'cuda-64'),
                ('cuda-64', 'dense', 'reject', 'insufficient_gain', 'cuda-64'),
            ],
        )
        self.assertEqual(report['plan']['base'], base)
        self.assertEqual(report['plan']['space'], space)
        self.assertEqual((offered_base, offered_space, cuda_only_probes, both_probes), before)
        self.assert_replayable_roundtrip(report)


if __name__ == '__main__':
    unittest.main()
