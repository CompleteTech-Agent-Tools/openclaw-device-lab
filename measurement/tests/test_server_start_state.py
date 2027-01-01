"""Tests for synthetic cold-start vs reload classification fixture."""

from copy import deepcopy
import unittest

from measurement.schema import Invalid
from measurement.tests.server_record import MAX_COUNTER, compare
from measurement.tests.server_start_state import (
    classify_startup,
    evaluate_startup,
    reject_non_cold_replacement,
)


EXPECTED_MODEL = 'model-a'


class EqualString(str):
    """String subclass that compares equal but violates strict wire types."""


def event(
    stage,
    *,
    process_id='proc-1',
    start_generation=1,
    model_id=EXPECTED_MODEL,
    model_loaded=True,
    idle=True,
    filesystem_cache=None,
    at_ms=0,
    independent=True,
):
    return {
        'stage': stage,
        'process_id': process_id,
        'start_generation': start_generation,
        'model_id': model_id,
        'model_loaded': model_loaded,
        'idle': idle,
        'filesystem_cache': filesystem_cache,
        'at_ms': at_ms,
        'independent': independent,
    }


def fresh_history(*, filesystem_cache=None):
    return [
        event(
            'before_startup',
            process_id=None,
            start_generation=None,
            model_id=None,
            model_loaded=False,
            idle=None,
            filesystem_cache=filesystem_cache,
            at_ms=10,
        ),
        event(
            'at_readiness',
            process_id='proc-2',
            start_generation=2,
            model_id=EXPECTED_MODEL,
            model_loaded=True,
            idle=True,
            filesystem_cache=filesystem_cache,
            at_ms=1210,
        ),
        event(
            'before_first_request',
            process_id='proc-2',
            start_generation=2,
            model_id=EXPECTED_MODEL,
            model_loaded=True,
            idle=True,
            filesystem_cache=filesystem_cache,
            at_ms=1220,
        ),
    ]


def replaced_process_history(*, prior_model=None, prior_loaded=False, prior_idle=True,
                             filesystem_cache=None):
    return [
        event(
            'before_startup',
            process_id='proc-1',
            start_generation=1,
            model_id=prior_model,
            model_loaded=prior_loaded,
            idle=prior_idle,
            filesystem_cache=filesystem_cache,
            at_ms=10,
        ),
        event(
            'at_readiness',
            process_id='proc-2',
            start_generation=2,
            model_id=EXPECTED_MODEL,
            model_loaded=True,
            idle=True,
            filesystem_cache=filesystem_cache,
            at_ms=1210,
        ),
        event(
            'before_first_request',
            process_id='proc-2',
            start_generation=2,
            model_id=EXPECTED_MODEL,
            model_loaded=True,
            idle=True,
            filesystem_cache=filesystem_cache,
            at_ms=1220,
        ),
    ]


def reload_history(*, prior_model=None, prior_loaded=False, prior_idle=True,
                   filesystem_cache=None):
    return [
        event(
            'before_startup',
            process_id='proc-1',
            start_generation=1,
            model_id=prior_model,
            model_loaded=prior_loaded,
            idle=prior_idle,
            filesystem_cache=filesystem_cache,
            at_ms=10,
        ),
        event(
            'at_readiness',
            process_id='proc-1',
            start_generation=1,
            model_id=EXPECTED_MODEL,
            model_loaded=True,
            idle=True,
            filesystem_cache=filesystem_cache,
            at_ms=120,
        ),
        event(
            'before_first_request',
            process_id='proc-1',
            start_generation=1,
            model_id=EXPECTED_MODEL,
            model_loaded=True,
            idle=True,
            filesystem_cache=filesystem_cache,
            at_ms=130,
        ),
    ]


def reuse_history(*, prior_idle=True, filesystem_cache=None):
    return [
        event(
            'before_startup',
            process_id='proc-1',
            start_generation=1,
            model_id=EXPECTED_MODEL,
            model_loaded=True,
            idle=prior_idle,
            filesystem_cache=filesystem_cache,
            at_ms=10,
        ),
        event(
            'at_readiness',
            process_id='proc-1',
            start_generation=1,
            model_id=EXPECTED_MODEL,
            model_loaded=True,
            idle=True,
            filesystem_cache=filesystem_cache,
            at_ms=20,
        ),
        event(
            'before_first_request',
            process_id='proc-1',
            start_generation=1,
            model_id=EXPECTED_MODEL,
            model_loaded=True,
            idle=True,
            filesystem_cache=filesystem_cache,
            at_ms=25,
        ),
    ]


def server_record(*, duration_ms=1200, steady_ram=7_500_000_000,
                  steady_read=0, steady_write=0, steady_throttling=False):
    return {
        'schema': 'lab/server-record/1.0.0',
        'fixture_id': 'synthetic-candidate',
        'placement': {'configured': 'full', 'observed': 'accelerator'},
        'cold_start': {
            'duration_ms': duration_ms,
            'server_ram_bytes': 8_000_000_000,
            'accelerator_memory_bytes': 6_000_000_000,
            'available_headroom_bytes': 2_000_000_000,
            'storage_read_bytes': 90_000_000,
            'storage_write_bytes': 1_000_000,
            'throttling': False,
        },
        'steady_state': {
            'server_ram_bytes': steady_ram,
            'accelerator_memory_bytes': 5_500_000_000,
            'available_headroom_bytes': 2_500_000_000,
            'storage_read_bytes': steady_read,
            'storage_write_bytes': steady_write,
            'throttling': steady_throttling,
        },
    }


def operator_limits(*, max_cold_start_ms=2000):
    return {
        'max_cold_start_ms': max_cold_start_ms,
        'max_cold_server_ram_bytes': 10_000_000_000,
        'max_cold_accelerator_memory_bytes': 8_000_000_000,
        'min_cold_headroom_bytes': 1_000_000_000,
        'max_cold_storage_read_bytes': 100_000_000,
        'max_cold_storage_write_bytes': 2_000_000,
        'max_steady_server_ram_bytes': 9_000_000_000,
        'max_steady_accelerator_memory_bytes': 7_000_000_000,
        'min_steady_headroom_bytes': 1_000_000_000,
        'max_steady_storage_read_bytes': 10_000_000,
        'max_steady_storage_write_bytes': 10_000_000,
        'allow_throttling': False,
        'required_placement': 'accelerator',
    }


class ServerStartStateTests(unittest.TestCase):
    def test_valid_duration_alone_cannot_qualify_reload_or_reuse_as_cold_start(self):
        rec = server_record(duration_ms=50)
        cap = operator_limits(max_cold_start_ms=2000)
        self.assertEqual(compare(rec, cap)['status'], 'ready')

        fresh = evaluate_startup(fresh_history(), rec, cap, expected_model_id=EXPECTED_MODEL)
        reloaded = evaluate_startup(reload_history(), rec, cap, expected_model_id=EXPECTED_MODEL)
        reused = evaluate_startup(reuse_history(), rec, cap, expected_model_id=EXPECTED_MODEL)

        self.assertEqual(fresh['status'], 'ready')
        self.assertTrue(fresh['cold_start_accepted'])
        self.assertEqual(fresh['hold_reasons'], [])

        self.assertEqual(reloaded['status'], 'hold')
        self.assertFalse(reloaded['cold_start_accepted'])
        self.assertIn('cold_start_reload_in_surviving_process', reloaded['hold_reasons'])
        self.assertEqual(reloaded['record_comparison']['status'], 'ready')

        self.assertEqual(reused['status'], 'hold')
        self.assertFalse(reused['cold_start_accepted'])
        self.assertIn('cold_start_reuse_ready_service', reused['hold_reasons'])
        self.assertEqual(reused['record_comparison']['status'], 'ready')

    def test_fresh_start_from_absent_process_reports_unknown_filesystem_cache(self):
        result = classify_startup(fresh_history(), expected_model_id=EXPECTED_MODEL)
        self.assertEqual(result['classification'], 'fresh_start')
        self.assertTrue(result['cold_start_eligible'])
        self.assertEqual(result['what_is_cold'], {
            'process': True,
            'model_in_process': True,
            'filesystem_cache': 'unknown',
        })
        self.assertEqual(result['observed_stages'],
                         ['before_startup', 'at_readiness', 'before_first_request'])

    def test_fresh_start_after_process_replacement_including_busy_and_wrong_model(self):
        cases = (
            ('unloaded', dict(prior_model=None, prior_loaded=False, prior_idle=True), []),
            ('busy', dict(prior_model='model-a', prior_loaded=True, prior_idle=False), ['prior_busy']),
            ('wrong_model', dict(prior_model='model-b', prior_loaded=True, prior_idle=True),
             ['prior_wrong_model']),
            ('busy_and_wrong_model', dict(prior_model='model-b', prior_loaded=True, prior_idle=False),
             ['prior_busy', 'prior_wrong_model']),
        )
        for name, kwargs, expected_notes in cases:
            with self.subTest(name=name):
                result = classify_startup(
                    replaced_process_history(**kwargs),
                    expected_model_id=EXPECTED_MODEL,
                )
                self.assertEqual(result['classification'], 'fresh_start')
                self.assertTrue(result['cold_start_eligible'])
                self.assertEqual(result['what_is_cold']['process'], True)
                self.assertEqual(result['what_is_cold']['model_in_process'], True)
                self.assertEqual(result['what_is_cold']['filesystem_cache'], 'unknown')
                for note in expected_notes:
                    self.assertIn(note, result['reasons'])

    def test_reload_in_surviving_process_is_not_cold_process(self):
        cases = (
            ('unloaded', dict(prior_model=None, prior_loaded=False, prior_idle=True), []),
            ('wrong_model', dict(prior_model='model-b', prior_loaded=True, prior_idle=True),
             ['prior_wrong_model']),
            ('busy_unloaded', dict(prior_model=None, prior_loaded=False, prior_idle=False),
             ['prior_busy']),
            ('busy_wrong_model', dict(prior_model='model-b', prior_loaded=True, prior_idle=False),
             ['prior_busy', 'prior_wrong_model']),
        )
        for name, kwargs, expected_notes in cases:
            with self.subTest(name=name):
                result = classify_startup(
                    reload_history(**kwargs), expected_model_id=EXPECTED_MODEL)
                self.assertEqual(result['classification'], 'reload_in_surviving_process')
                self.assertFalse(result['cold_start_eligible'])
                self.assertEqual(result['what_is_cold'], {
                    'process': False,
                    'model_in_process': True,
                    'filesystem_cache': 'unknown',
                })
                for note in expected_notes:
                    self.assertIn(note, result['reasons'])

    def test_reuse_ready_service_reports_neither_process_nor_model_cold(self):
        for prior_idle in (True, False):
            with self.subTest(prior_idle=prior_idle):
                result = classify_startup(
                    reuse_history(prior_idle=prior_idle), expected_model_id=EXPECTED_MODEL)
                self.assertEqual(result['classification'], 'reuse_ready_service')
                self.assertFalse(result['cold_start_eligible'])
                self.assertEqual(result['what_is_cold'], {
                    'process': False,
                    'model_in_process': False,
                    'filesystem_cache': 'unknown',
                })
                if not prior_idle:
                    self.assertIn('prior_busy', result['reasons'])

    def test_filesystem_cache_state_honors_supplied_and_flags_conflict(self):
        for supplied in ('cold', 'warm', 'unknown'):
            with self.subTest(supplied=supplied):
                result = classify_startup(
                    fresh_history(filesystem_cache=supplied), expected_model_id=EXPECTED_MODEL)
                self.assertEqual(result['what_is_cold']['filesystem_cache'], supplied)

        conflict = fresh_history(filesystem_cache=None)
        conflict[0]['filesystem_cache'] = 'cold'
        conflict[1]['filesystem_cache'] = 'warm'
        result = classify_startup(conflict, expected_model_id=EXPECTED_MODEL)
        self.assertEqual(result['what_is_cold']['filesystem_cache'], 'unknown')
        self.assertIn('conflicting_filesystem_cache', result['reasons'])

    def test_exact_startup_limit_boundaries_with_unchanged_limits(self):
        cap = operator_limits(max_cold_start_ms=1200)
        original_cap = deepcopy(cap)
        history = fresh_history()
        original_history = deepcopy(history)

        at_limit = evaluate_startup(
            history, server_record(duration_ms=1200), cap, expected_model_id=EXPECTED_MODEL)
        over_limit = evaluate_startup(
            history, server_record(duration_ms=1201), cap, expected_model_id=EXPECTED_MODEL)
        missing_duration = evaluate_startup(
            history, server_record(duration_ms=None), cap, expected_model_id=EXPECTED_MODEL)

        self.assertEqual(at_limit['status'], 'ready')
        self.assertTrue(at_limit['cold_start_accepted'])
        self.assertEqual(at_limit['hold_reasons'], [])

        self.assertEqual(over_limit['status'], 'hold')
        self.assertFalse(over_limit['cold_start_accepted'])
        self.assertEqual(over_limit['hold_reasons'], ['insufficient_cold_start_duration_ms'])

        self.assertEqual(missing_duration['status'], 'hold')
        self.assertFalse(missing_duration['cold_start_accepted'])
        self.assertEqual(missing_duration['hold_reasons'], ['missing_cold_start_duration_ms'])

        self.assertEqual(cap, original_cap)
        self.assertEqual(history, original_history)

    def test_attractive_reload_cannot_replace_failed_or_missing_cold_observation(self):
        cap = operator_limits(max_cold_start_ms=1000)
        failed_cold = evaluate_startup(
            fresh_history(), server_record(duration_ms=1500), cap,
            expected_model_id=EXPECTED_MODEL)
        missing_cold = evaluate_startup(
            fresh_history(), None, cap, expected_model_id=EXPECTED_MODEL)
        null_duration_cold = evaluate_startup(
            fresh_history(), server_record(duration_ms=None), cap,
            expected_model_id=EXPECTED_MODEL)

        attractive_record = server_record(duration_ms=5)
        candidate_histories = (
            ('reload_unloaded', reload_history(prior_model=None, prior_loaded=False)),
            ('reload_after_busy', reload_history(prior_model=None, prior_loaded=False, prior_idle=False)),
            ('reload_after_wrong_model', reload_history(prior_model='model-b', prior_loaded=True)),
            ('reload_after_busy_wrong_model',
             reload_history(prior_model='model-b', prior_loaded=True, prior_idle=False)),
            ('reuse_ready', reuse_history(prior_idle=True)),
            ('reuse_after_busy', reuse_history(prior_idle=False)),
            ('insufficient_non_independent', [
                event('before_startup', process_id=None, start_generation=None,
                      model_id=None, model_loaded=False, idle=None, at_ms=1, independent=False),
                event('at_readiness', process_id='proc-2', start_generation=2, at_ms=5),
                event('before_first_request', process_id='proc-2', start_generation=2, at_ms=6),
            ]),
        )

        for primary_name, primary in (
            ('failed_cold', failed_cold),
            ('missing_cold', missing_cold),
            ('null_duration_cold', null_duration_cold),
        ):
            for cand_name, cand_history in candidate_histories:
                with self.subTest(primary=primary_name, candidate=cand_name):
                    candidate = evaluate_startup(
                        cand_history, attractive_record, cap,
                        expected_model_id=EXPECTED_MODEL)
                    decision = reject_non_cold_replacement(primary, candidate)
                    self.assertFalse(decision['replaced'])
                    self.assertEqual(decision['reason'], 'replacement_not_cold_start')
                    self.assertEqual(decision['selected'], primary)
                    self.assertFalse(decision['selected']['cold_start_accepted'])

        # Even a separate accepted fresh start does not automatically replace.
        second_fresh = evaluate_startup(
            fresh_history(), attractive_record, cap, expected_model_id=EXPECTED_MODEL)
        auto = reject_non_cold_replacement(failed_cold, second_fresh)
        self.assertFalse(auto['replaced'])
        self.assertEqual(auto['reason'], 'automatic_replacement_disabled')
        self.assertEqual(auto['selected'], failed_cold)

    def test_independent_steady_readings_preserved_when_cold_start_is_held(self):
        cap = operator_limits(max_cold_start_ms=1000)
        rec = server_record(
            duration_ms=50,
            steady_ram=7_123_000_000,
            steady_read=0,
            steady_write=None,
            steady_throttling=False,
        )
        before_rec = deepcopy(rec)
        result = evaluate_startup(
            reload_history(prior_model='model-b', prior_loaded=True, prior_idle=False),
            rec,
            cap,
            expected_model_id=EXPECTED_MODEL,
        )
        self.assertEqual(result['status'], 'hold')
        self.assertIn('cold_start_reload_in_surviving_process', result['hold_reasons'])
        self.assertIn('prior_busy', result['hold_reasons'])
        self.assertIn('prior_wrong_model', result['hold_reasons'])
        self.assertIn('missing_steady_state_storage_write_bytes', result['hold_reasons'])
        self.assertEqual(result['steady_state']['server_ram_bytes'], 7_123_000_000)
        self.assertEqual(result['steady_state']['storage_read_bytes'], 0)
        self.assertIsNone(result['steady_state']['storage_write_bytes'])
        self.assertFalse(result['steady_state']['throttling'])
        self.assertEqual(rec, before_rec)

    def test_insufficient_evidence_cases(self):
        # Missing stage
        missing = fresh_history()[:2]
        res = classify_startup(missing, expected_model_id=EXPECTED_MODEL)
        self.assertEqual(res['classification'], 'insufficient_evidence')
        self.assertIn('missing_stage_before_first_request', res['reasons'])

        # Duplicate stage
        dup = fresh_history()
        dup.append(deepcopy(dup[-1]))
        res = classify_startup(dup, expected_model_id=EXPECTED_MODEL)
        self.assertEqual(res['classification'], 'insufficient_evidence')
        self.assertIn('duplicate_stage', res['reasons'])

        # Out-of-order stages
        ooo = fresh_history()
        ooo[0], ooo[1] = ooo[1], ooo[0]
        res = classify_startup(ooo, expected_model_id=EXPECTED_MODEL)
        self.assertEqual(res['classification'], 'insufficient_evidence')
        self.assertIn('out_of_order_stages', res['reasons'])

        # Non-independent observation
        non_indep = fresh_history()
        non_indep[1]['independent'] = False
        res = classify_startup(non_indep, expected_model_id=EXPECTED_MODEL)
        self.assertEqual(res['classification'], 'insufficient_evidence')
        self.assertIn('non_independent_at_readiness', res['reasons'])

        # Non-monotonic timestamps
        bad_ts = fresh_history()
        bad_ts[2]['at_ms'] = bad_ts[1]['at_ms'] - 1
        res = classify_startup(bad_ts, expected_model_id=EXPECTED_MODEL)
        self.assertEqual(res['classification'], 'insufficient_evidence')
        self.assertIn('non_monotonic_timestamps', res['reasons'])

        # Missing timestamp
        no_ts = fresh_history()
        no_ts[0]['at_ms'] = None
        res = classify_startup(no_ts, expected_model_id=EXPECTED_MODEL)
        self.assertEqual(res['classification'], 'insufficient_evidence')
        self.assertIn('missing_timestamp', res['reasons'])

        # Process restarted between readiness and first request
        restarted_mid = fresh_history()
        restarted_mid[2]['process_id'] = 'proc-3'
        restarted_mid[2]['start_generation'] = 3
        res = classify_startup(restarted_mid, expected_model_id=EXPECTED_MODEL)
        self.assertEqual(res['classification'], 'insufficient_evidence')
        self.assertIn('process_changed_before_first_request', res['reasons'])

        # Ambiguous process transition (same pid, different generation)
        ambig = replaced_process_history()
        ambig[1]['process_id'] = 'proc-1'
        ambig[2]['process_id'] = 'proc-1'
        res = classify_startup(ambig, expected_model_id=EXPECTED_MODEL)
        self.assertEqual(res['classification'], 'insufficient_evidence')
        self.assertIn('ambiguous_process_transition', res['reasons'])

        # Generation regressed
        regressed = replaced_process_history()
        regressed[0]['start_generation'] = 5
        res = classify_startup(regressed, expected_model_id=EXPECTED_MODEL)
        self.assertEqual(res['classification'], 'insufficient_evidence')
        self.assertIn('generation_regressed', res['reasons'])

        # Wrong model at readiness
        wrong_ready = fresh_history()
        wrong_ready[1]['model_id'] = 'model-b'
        res = classify_startup(wrong_ready, expected_model_id=EXPECTED_MODEL)
        self.assertEqual(res['classification'], 'insufficient_evidence')
        self.assertIn('at_readiness_wrong_model', res['reasons'])

        # Not idle before first request
        busy_first = fresh_history()
        busy_first[2]['idle'] = False
        res = classify_startup(busy_first, expected_model_id=EXPECTED_MODEL)
        self.assertEqual(res['classification'], 'insufficient_evidence')
        self.assertIn('before_first_request_not_idle', res['reasons'])

    def test_strict_validation_rejects_malformed_inputs(self):
        bad_history = fresh_history()
        bad_history[0]['extra'] = 'x'
        with self.assertRaises(Invalid):
            classify_startup(bad_history, expected_model_id=EXPECTED_MODEL)

        bad_history = fresh_history()
        bad_history[0]['start_generation'] = True
        with self.assertRaises(Invalid):
            classify_startup(bad_history, expected_model_id=EXPECTED_MODEL)

        bad_history = fresh_history()
        bad_history[1]['at_ms'] = MAX_COUNTER + 1
        with self.assertRaises(Invalid):
            classify_startup(bad_history, expected_model_id=EXPECTED_MODEL)

        bad_history = fresh_history()
        bad_history[0]['stage'] = EqualString('before_startup')
        with self.assertRaises(Invalid):
            classify_startup(bad_history, expected_model_id=EXPECTED_MODEL)

        bad_history = fresh_history()
        bad_history[0][EqualString('stage')] = bad_history[0].pop('stage')
        with self.assertRaises(Invalid):
            classify_startup(bad_history, expected_model_id=EXPECTED_MODEL)

        with self.assertRaises(Invalid):
            classify_startup(fresh_history(), expected_model_id=EqualString(EXPECTED_MODEL))

        with self.assertRaises(Invalid):
            classify_startup(tuple(fresh_history()), expected_model_id=EXPECTED_MODEL)

        bad_history = fresh_history()
        bad_history[0]['filesystem_cache'] = 'hot'
        with self.assertRaises(Invalid):
            classify_startup(bad_history, expected_model_id=EXPECTED_MODEL)


if __name__ == '__main__':
    unittest.main()
