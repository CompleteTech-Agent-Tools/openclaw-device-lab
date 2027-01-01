"""Environment commitment and drift enforcement tests for retrieval comparisons."""
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import sys
import time
import tracemalloc
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import bench
import core
import protocol
import retrieval


def independent_canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=True,
        allow_nan=False,
    ).encode('ascii')


def independent_sha256(value):
    return sha256(independent_canonical(value)).hexdigest()


def capture_real_runtime():
    clock = time.get_clock_info('monotonic')
    return {
        'interpreter': sys.implementation.name,
        'abi': sys.implementation.cache_tag,
        'version': tuple(sys.version_info),
        'platform': sys.platform,
        'isolated': sys.flags.isolated,
        'no_bytecode': sys.flags.dont_write_bytecode,
        'optimize': sys.flags.optimize,
        'dont_write_bytecode': sys.dont_write_bytecode,
        'clock': clock.implementation,
        'resolution': clock.resolution,
    }


def expected_environment(settings):
    return {
        'interpreter': settings['interpreter'],
        'version': list(settings['version']),
        'abi': settings['abi'],
        'platform': settings['platform'],
        'isolated': settings['isolated'],
        'no_bytecode': settings['no_bytecode'],
        'optimize': settings['optimize'],
        'clock': settings['clock'],
        'tick_ns': max(1, math.ceil(settings['resolution'] * 1_000_000_000)),
        'allocation_frames': 1,
        'workers': 1,
    }


def stepping_clock(step, start=10_000):
    now = start - step

    def read():
        nonlocal now
        now += step
        return now

    return read


class RetrievalEnvironmentTests(unittest.TestCase):
    @contextmanager
    def synthetic_environment(self, **overrides):
        real_before = capture_real_runtime()
        self.assertIs(protocol.sys, sys)
        self.assertIs(protocol.time, time)

        settings = {**real_before, **overrides}
        clock_resolution = settings['resolution']
        clock_implementation = settings['clock']

        def get_clock_info(name):
            if name != 'monotonic':
                raise AssertionError(f'unexpected clock info request: {name!r}')
            return SimpleNamespace(
                implementation=clock_implementation,
                resolution=clock_resolution,
            )

        fake_sys = SimpleNamespace(
            implementation=SimpleNamespace(
                name=settings['interpreter'],
                cache_tag=settings['abi'],
            ),
            version_info=tuple(settings['version']),
            platform=settings['platform'],
            flags=SimpleNamespace(
                isolated=settings['isolated'],
                dont_write_bytecode=settings['no_bytecode'],
                optimize=settings['optimize'],
            ),
        )
        fake_time = SimpleNamespace(get_clock_info=get_clock_info)

        try:
            with patch.object(protocol, 'sys', fake_sys), \
                 patch.object(protocol, 'time', fake_time):
                self.assertIs(protocol.sys, fake_sys)
                self.assertIs(protocol.time, fake_time)
                self.assertIsNot(protocol.sys, sys)
                self.assertIsNot(protocol.time, time)
                self.assertEqual(capture_real_runtime(), real_before)
                yield settings, fake_sys, fake_time
                self.assertEqual(capture_real_runtime(), real_before)
        finally:
            self.assertIs(protocol.sys, sys)
            self.assertIs(protocol.time, time)
            self.assertEqual(capture_real_runtime(), real_before)

    def build_consistent_baseline(self):
        task = protocol.prepare()
        c = task.context
        step = max(1_000, c['environment']['tick_ns'])
        start = 50_000
        samples = [
            {
                'input_sha256': case['input_sha256'],
                'answer_sha256': case['expected_sha256'],
                'latency_ns': step,
            }
            for case in c['cases']
        ]
        phases = {
            'preparation': 2 * step,
            'validation': 2 * step,
            'control_entry': 2 * step,
            'build': 2 * step,
            'inference': len(samples) * step,
            'grading': 2 * step,
            'restoration': 2 * step,
            'bookkeeping': 4 * step,
        }
        occupied = sum(phases.values())
        pairs = retrieval.DOCUMENTS * retrieval.CASES
        result = {
            'samples': samples,
            'phases_ns': phases,
            'occupied_ns': occupied,
            'time_error_ns': protocol.error_ns(c, occupied),
            'peak_bytes': 4096,
            'signal': {
                'document_splits': pairs,
                'documents_examined': pairs,
                'nonzero_matches': task.nonzero,
                'possible_pairs': pairs,
            },
        }
        graded = protocol.grade(c, result)
        control = protocol.expected_control(c)
        bound = protocol.binding(c, 'scan', None)
        record = {
            'kind': 'baseline',
            'context': c,
            'before': {
                'utc': '2025-01-01T00:00:00.000000Z',
                'monotonic_ns': start,
                'bound_at_ns': start + phases['preparation'],
                'binding': bound,
                'binding_sha256': independent_sha256(bound),
            },
            'after': {
                'utc': '2025-01-01T00:00:01.000000Z',
                'monotonic_ns': start + occupied,
                'origin': 'measured_here',
                'outcome': 'completed',
                'result': result,
            },
            'grading': graded,
            'decision': protocol.BASE_DECISION,
            'action': 'local_scan',
            'authority': 'none',
            'restoration': {
                'status': 'match',
                'entry_sha256': control,
                'readback_sha256': control,
            },
            'confirmation': 'not_verified',
            'next_decision': 'stop_or_choose_one',
            'evidence': protocol.EVIDENCE,
            'cleanup': 'released_no_persistence',
            'persistence': 'none',
            'confirmed_frontier': [],
            'baseline_grade': None,
        }
        self.assertEqual(protocol.validate_baseline(record, task), record['grading'])
        raw = protocol.seal(record)
        return task, record, raw

    def assert_drift_denied(self, plan, raw, tick_ns):
        state = bench.initial_state()
        step = max(1_000, tick_ns)
        with patch.object(bench, 'clock', stepping_clock(step)), \
             patch.object(bench, 'Control', side_effect=AssertionError('control activated')), \
             patch.object(retrieval.Scan, '__init__', side_effect=AssertionError('scan constructed')), \
             patch.object(retrieval.Cached, '__init__', side_effect=AssertionError('cached constructed')), \
             patch.object(retrieval.Index, '__init__', side_effect=AssertionError('index constructed')), \
             patch.object(bench, 'decision', side_effect=AssertionError('decision reached')):
            with self.assertRaises(core.Invalid) as raised:
                bench.experiment(plan, BytesIO(raw), state)
        self.assertEqual(str(raised.exception), 'baseline_context_mismatch')
        self.assertEqual(state['action'], 'none')
        self.assertEqual(
            state['restoration'],
            {'status': 'not_activated', 'entry_sha256': None, 'readback_sha256': None},
        )
        self.assertEqual(state['cleanup'], 'released_no_persistence')
        self.assertFalse(tracemalloc.is_tracing())

    def assert_candidate_accepted(self, plan, baseline_record, raw, settings, reference_context):
        expected_env = expected_environment(settings)
        expected_env_sha = independent_sha256(expected_env)
        expected_context = {
            **reference_context,
            'environment': expected_env,
            'environment_sha256': expected_env_sha,
        }
        expected_contract_sha = independent_sha256(expected_context)
        expected_binding = {
            'treatment': plan,
            'implementation_sha256': reference_context['implementations'][plan],
            'contract_sha256': expected_contract_sha,
            'baseline_sha256': sha256(raw).hexdigest(),
            'limits_sha256': independent_sha256(reference_context['limits']),
        }
        expected_binding_sha = independent_sha256(expected_binding)

        state = bench.initial_state()
        step = max(1_000, expected_env['tick_ns'])
        with patch.object(bench, 'clock', stepping_clock(step)):
            record = bench.experiment(plan, BytesIO(raw), state)

        self.assertEqual(record['kind'], 'comparison')
        self.assertEqual(record['context']['environment'], expected_env)
        self.assertEqual(record['context']['environment_sha256'], expected_env_sha)
        self.assertEqual(record['context'], expected_context)
        self.assertEqual(record['before']['binding'], expected_binding)
        self.assertEqual(record['before']['binding']['baseline_sha256'], sha256(raw).hexdigest())
        self.assertEqual(record['before']['binding_sha256'], expected_binding_sha)
        expected_probe = protocol.expected_control(expected_context)
        self.assertEqual(
            record['restoration'],
            {'status': 'match', 'entry_sha256': expected_probe, 'readback_sha256': expected_probe},
        )
        self.assertEqual(record['cleanup'], 'released_no_persistence')
        self.assertEqual(state['cleanup'], 'released_no_persistence')
        self.assertEqual(record['grading']['issues'], [])
        self.assertEqual(record['decision'], core.decision(baseline_record['grading'], record['grading']))
        self.assertFalse(tracemalloc.is_tracing())
        return record

    def single_dimension_variants(self, base):
        v = base['version']
        alt_interpreter = 'pypy' if base['interpreter'] != 'pypy' else 'cpython'
        alt_releaselevel = 'candidate' if v[3] != 'candidate' else 'final'
        alt_platform = 'darwin' if base['platform'] != 'darwin' else 'linux'
        alt_isolated = 0 if base['isolated'] else 1
        alt_no_bytecode = 0 if base['no_bytecode'] else 1
        alt_optimize_first = 1 if base['optimize'] == 0 else 0
        alt_optimize_second = 2 if base['optimize'] != 2 else 1
        alt_clock = f"{base['clock']}-alt"

        if base['abi'] is None:
            abi_cases = [
                ('abi_string', 'abi', {'abi': 'synthetic-abi'}),
                ('abi_alt_string', 'abi', {'abi': 'synthetic-abi-alt'}),
            ]
        else:
            abi_cases = [
                ('abi_string', 'abi', {'abi': f"{base['abi']}-alt"}),
                ('abi_none', 'abi', {'abi': None}),
            ]

        return [
            ('interpreter', 'interpreter', {'interpreter': alt_interpreter}),
            ('version_major', 'version', {'version': (v[0] + 1, v[1], v[2], v[3], v[4])}),
            ('version_minor', 'version', {'version': (v[0], v[1] + 1, v[2], v[3], v[4])}),
            ('version_micro', 'version', {'version': (v[0], v[1], v[2] + 1, v[3], v[4])}),
            ('version_releaselevel', 'version', {'version': (v[0], v[1], v[2], alt_releaselevel, v[4])}),
            ('version_serial', 'version', {'version': (v[0], v[1], v[2], v[3], v[4] + 1)}),
            *abi_cases,
            ('platform', 'platform', {'platform': alt_platform}),
            ('isolated', 'isolated', {'isolated': alt_isolated}),
            ('optimize_first', 'optimize', {'optimize': alt_optimize_first}),
            ('optimize_second', 'optimize', {'optimize': alt_optimize_second}),
            ('no_bytecode', 'no_bytecode', {'no_bytecode': alt_no_bytecode}),
            ('clock', 'clock', {'clock': alt_clock}),
        ]

    def test_stand_in_leaves_real_sys_and_time_untouched(self):
        base = capture_real_runtime()
        v = base['version']
        overrides = {
            'interpreter': 'pypy' if base['interpreter'] != 'pypy' else 'cpython',
            'version': (v[0] + 1, v[1] + 1, v[2] + 1, 'beta' if v[3] != 'beta' else 'final', v[4] + 1),
            'abi': None if base['abi'] is not None else 'synthetic-abi',
            'platform': 'darwin' if base['platform'] != 'darwin' else 'linux',
            'isolated': 0 if base['isolated'] else 1,
            'no_bytecode': 0 if base['no_bytecode'] else 1,
            'optimize': 1 if base['optimize'] == 0 else 0,
            'clock': f"{base['clock']}-synthetic",
        }
        with self.synthetic_environment(**overrides) as (_, fake_sys, fake_time):
            self.assertIsInstance(protocol.sys, SimpleNamespace)
            self.assertIsInstance(protocol.time, SimpleNamespace)
            self.assertIs(protocol.sys, fake_sys)
            self.assertIs(protocol.time, fake_time)
            self.assertIsNot(sys.implementation, fake_sys.implementation)
            self.assertIsNot(sys.flags, fake_sys.flags)

            info = protocol.time.get_clock_info('monotonic')
            self.assertIsInstance(info, SimpleNamespace)
            self.assertEqual(info.implementation, overrides['clock'])
            self.assertEqual(info.resolution, base['resolution'])
            for bad_name in ('realtime', 'perf_counter', 'process_time'):
                with self.assertRaises(AssertionError):
                    protocol.time.get_clock_info(bad_name)

            self.assertEqual(capture_real_runtime(), base)

        self.assertIs(protocol.sys, sys)
        self.assertIs(protocol.time, time)
        self.assertEqual(capture_real_runtime(), base)

        # Restoration also holds when an exception exits the stand-in context.
        with self.assertRaises(RuntimeError):
            with self.synthetic_environment(platform=overrides['platform']):
                raise RuntimeError('exit stand-in')
        self.assertIs(protocol.sys, sys)
        self.assertIs(protocol.time, time)
        self.assertEqual(capture_real_runtime(), base)

    def test_single_dimension_environment_drift_updates_commitments_and_blocks_candidates(self):
        base = capture_real_runtime()
        original_task, original_record, _ = self.build_consistent_baseline()
        original_ctx = original_task.context
        original_env = original_ctx['environment']
        original_binding = original_record['before']['binding']

        expected_base_env = expected_environment(base)
        self.assertEqual(original_env, expected_base_env)
        self.assertEqual(original_ctx['environment_sha256'], independent_sha256(expected_base_env))
        self.assertEqual(original_binding['contract_sha256'], independent_sha256(original_ctx))
        self.assertEqual(original_record['before']['binding_sha256'], independent_sha256(original_binding))

        fixed_context_keys = (
            'build_sha256',
            'implementations',
            'workload_sha256',
            'model_sha256',
            'rubric_sha256',
            'limits',
        )

        for name, target_key, overrides in self.single_dimension_variants(base):
            with self.subTest(variant=name):
                with self.synthetic_environment(**overrides) as (settings, _, _):
                    variant_task, variant_record, variant_raw = self.build_consistent_baseline()

                self.assertIs(protocol.sys, sys)
                self.assertIs(protocol.time, time)

                variant_ctx = variant_task.context
                variant_env = variant_ctx['environment']
                variant_binding = variant_record['before']['binding']

                for int_key in ('isolated', 'optimize', 'no_bytecode'):
                    self.assertIs(type(variant_env[int_key]), int)

                self.assertEqual(set(variant_env), set(original_env))
                diff_keys = [
                    key for key in original_env
                    if not protocol.exact(variant_env[key], original_env[key])
                ]
                self.assertEqual(diff_keys, [target_key])

                if target_key == 'version':
                    changed_indices = [
                        i for i, (a, b) in enumerate(zip(original_env['version'], variant_env['version']))
                        if not protocol.exact(a, b)
                    ]
                    self.assertEqual(len(changed_indices), 1)

                self.assertEqual(variant_env['tick_ns'], original_env['tick_ns'])
                self.assertEqual(variant_env['allocation_frames'], original_env['allocation_frames'])
                self.assertEqual(variant_env['workers'], original_env['workers'])
                for key in fixed_context_keys:
                    self.assertEqual(variant_ctx[key], original_ctx[key])

                exp_env = expected_environment(settings)
                exp_env_sha = independent_sha256(exp_env)
                exp_ctx = {
                    **original_ctx,
                    'environment': exp_env,
                    'environment_sha256': exp_env_sha,
                }
                exp_contract_sha = independent_sha256(exp_ctx)
                exp_binding = {
                    'treatment': 'scan',
                    'implementation_sha256': original_ctx['implementations']['scan'],
                    'contract_sha256': exp_contract_sha,
                    'baseline_sha256': None,
                    'limits_sha256': independent_sha256(original_ctx['limits']),
                }
                exp_binding_sha = independent_sha256(exp_binding)

                self.assertEqual(variant_env, exp_env)
                self.assertEqual(variant_ctx, exp_ctx)
                self.assertEqual(variant_ctx['environment_sha256'], exp_env_sha)
                self.assertNotEqual(variant_ctx['environment_sha256'], original_ctx['environment_sha256'])
                self.assertEqual(variant_binding, exp_binding)
                self.assertEqual(variant_binding['contract_sha256'], exp_contract_sha)
                self.assertNotEqual(variant_binding['contract_sha256'], original_binding['contract_sha256'])
                self.assertEqual(variant_record['before']['binding_sha256'], exp_binding_sha)
                self.assertNotEqual(
                    variant_record['before']['binding_sha256'],
                    original_record['before']['binding_sha256'],
                )
                self.assertEqual(
                    variant_binding['implementation_sha256'],
                    original_binding['implementation_sha256'],
                )
                self.assertEqual(
                    variant_binding['limits_sha256'],
                    original_binding['limits_sha256'],
                )

                for plan in ('cached', 'index'):
                    with self.subTest(variant=name, plan=plan):
                        self.assert_drift_denied(plan, variant_raw, original_env['tick_ns'])

    def test_matching_original_and_synthetic_environments_accept_both_candidates(self):
        base = capture_real_runtime()
        original_task, original_record, original_raw = self.build_consistent_baseline()
        original_ctx = original_task.context

        for plan in ('cached', 'index'):
            with self.subTest(mode='original', plan=plan):
                self.assert_candidate_accepted(plan, original_record, original_raw, base, original_ctx)

        v = base['version']
        drifted_profiles = [
            (
                'synthetic_none_abi',
                {
                    'interpreter': 'pypy' if base['interpreter'] != 'pypy' else 'cpython',
                    'version': (v[0], v[1] + 1, v[2] + 2, 'candidate' if v[3] != 'candidate' else 'final', v[4] + 1),
                    'abi': None if base['abi'] is not None else 'synthetic-abi',
                    'platform': 'darwin' if base['platform'] != 'darwin' else 'linux',
                    'isolated': 0 if base['isolated'] else 1,
                    'optimize': 2 if base['optimize'] != 2 else 1,
                    'no_bytecode': 0 if base['no_bytecode'] else 1,
                    'clock': f"{base['clock']}-synthetic-a",
                },
            ),
            (
                'synthetic_string_abi',
                {
                    'abi': 'synthetic-abi-alt' if base['abi'] != 'synthetic-abi-alt' else 'synthetic-abi-other',
                    'optimize': 1 if base['optimize'] == 0 else 0,
                    'clock': f"{base['clock']}-synthetic-b",
                },
            ),
        ]

        for label, overrides in drifted_profiles:
            with self.synthetic_environment(**overrides) as (settings, _, _):
                _, drifted_record, drifted_raw = self.build_consistent_baseline()
                for plan in ('cached', 'index'):
                    with self.subTest(mode=label, plan=plan):
                        self.assert_candidate_accepted(
                            plan, drifted_record, drifted_raw, settings, original_ctx
                        )

        self.assertIs(protocol.sys, sys)
        self.assertIs(protocol.time, time)
        self.assertEqual(capture_real_runtime(), base)

    def test_return_to_original_settings_succeeds_after_denial_in_both_directions(self):
        base = capture_real_runtime()
        original_task, original_record, original_raw = self.build_consistent_baseline()
        original_ctx = original_task.context
        tick_ns = original_ctx['environment']['tick_ns']

        v = base['version']
        drifted_overrides = {
            'interpreter': 'pypy' if base['interpreter'] != 'pypy' else 'cpython',
            'version': (v[0], v[1] + 1, v[2], v[3], v[4]),
            'abi': None if base['abi'] is not None else 'synthetic-abi',
            'platform': 'darwin' if base['platform'] != 'darwin' else 'linux',
            'isolated': 0 if base['isolated'] else 1,
            'optimize': 1 if base['optimize'] == 0 else 0,
            'no_bytecode': 0 if base['no_bytecode'] else 1,
            'clock': f"{base['clock']}-drifted",
        }

        # Direction (a): deny drifted synthetic baseline under original settings,
        # then accept an original-settings baseline for both candidates.
        with self.synthetic_environment(**drifted_overrides):
            _, _, drifted_raw = self.build_consistent_baseline()

        for plan in ('cached', 'index'):
            with self.subTest(direction='a_deny', plan=plan):
                self.assert_drift_denied(plan, drifted_raw, tick_ns)
        for plan in ('cached', 'index'):
            with self.subTest(direction='a_recover', plan=plan):
                self.assert_candidate_accepted(plan, original_record, original_raw, base, original_ctx)

        # Direction (b): deny the original baseline while evaluator runs under a
        # drifted synthetic environment, then return to original settings and
        # accept that exact same original baseline for both candidates.
        evaluator_drifts = [
            ('multi_dimension', drifted_overrides),
            ('clock_only', {'clock': f"{base['clock']}-eval-only"}),
            ('optimize_only', {'optimize': 2 if base['optimize'] != 2 else 1}),
        ]
        for label, overrides in evaluator_drifts:
            with self.synthetic_environment(**overrides):
                for plan in ('cached', 'index'):
                    with self.subTest(direction='b_deny', drift=label, plan=plan):
                        self.assert_drift_denied(plan, original_raw, tick_ns)

            self.assertIs(protocol.sys, sys)
            self.assertIs(protocol.time, time)
            self.assertEqual(capture_real_runtime(), base)

            for plan in ('cached', 'index'):
                with self.subTest(direction='b_recover', drift=label, plan=plan):
                    self.assert_candidate_accepted(plan, original_record, original_raw, base, original_ctx)


if __name__ == '__main__':
    unittest.main()
