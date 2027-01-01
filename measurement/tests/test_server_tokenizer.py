"""Tests for synthetic tokenizer-identity drift outside the server record."""

import json
import unittest

from measurement.tests.server_record import compare
from measurement.tests.server_tokenizer import EXPECTED_TOKENIZER, TokenizerLane, run_tokenizer_pair
from measurement.tests.test_server_recovery import EqualString, ScriptedService, limits, server_record


PRIVATE_TOKENIZER = 'private-tokenizer-id-do-not-leak'
PRIVATE_ALT = 'private-alt-tokenizer-do-not-leak'
SHARED_BUDGET = 16_000_000_000


def make_lane(*, fixture_id='synthetic-control', memory=8_000_000_000,
              expected_tokenizer=EXPECTED_TOKENIZER,
              live_tokenizer=TokenizerLane.MISSING,
              preflight_tokenizer=TokenizerLane.MISSING,
              completion_tokenizer=TokenizerLane.MISSING,
              operator_tokenizer=TokenizerLane.MISSING,
              preflight_observation=ScriptedService.MISSING,
              completion_observation=ScriptedService.MISSING,
              operator_observation=ScriptedService.MISSING,
              operator_limits=ScriptedService.MISSING):
    service = ScriptedService(
        record=server_record(fixture_id=fixture_id, memory=memory),
        operator_limits=limits() if operator_limits is ScriptedService.MISSING else operator_limits,
        preflight_observation=preflight_observation,
        completion_observation=completion_observation,
        operator_observation=operator_observation,
    )
    return TokenizerLane(
        service,
        expected_tokenizer=expected_tokenizer,
        live_tokenizer=live_tokenizer,
        preflight_tokenizer=preflight_tokenizer,
        completion_tokenizer=completion_tokenizer,
        operator_tokenizer=operator_tokenizer,
    )


class TokenizerLaneTests(unittest.TestCase):
    def assert_no_private_ids(self, summary):
        rendered = json.dumps(summary, sort_keys=True)
        for token in (PRIVATE_TOKENIZER, PRIVATE_ALT, EXPECTED_TOKENIZER):
            self.assertNotIn(token, rendered)

    def test_observations_stay_outside_optional_resource_record(self):
        lane = make_lane(expected_tokenizer=PRIVATE_TOKENIZER)
        self.assertEqual(compare(lane.record, lane.operator_limits)['status'], 'ready')
        self.assertNotIn('tokenizer', lane.record)
        self.assertNotIn('tokenizer', lane.record['cold_start'])
        self.assertNotIn('tokenizer', lane.record['steady_state'])
        self.assertNotIn('tokenizer', lane.service.state)
        self.assertNotIn('tokenizer', ScriptedService.EXPECTED)

    def test_unchanged_positive_control_completes_once_and_pairs(self):
        control = make_lane(fixture_id='synthetic-control')
        candidate = make_lane(fixture_id='synthetic-candidate')
        summary = run_tokenizer_pair(control, candidate, SHARED_BUDGET)
        self.assertEqual(summary['decision'], 'paired')
        self.assertIsNone(summary['reason'])
        self.assertEqual(summary['paired_result'], ('complete', 'complete'))
        self.assertEqual(summary['dispatches'], {'control': 1, 'candidate': 1})
        self.assertEqual(summary['retries'], 0)
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 1)
        self.assertTrue(control.operator_recheck())
        self.assertTrue(candidate.operator_recheck())
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 1)
        self.assert_no_private_ids(summary)

    def test_control_preflight_failure_dispatches_zero_requests(self):
        cases = (
            ('wrong_tokenizer', {'live_tokenizer': PRIVATE_ALT}, 'tokenizer_mismatch'),
            ('missing_tokenizer', {'live_tokenizer': None}, 'missing_tokenizer'),
            ('empty_tokenizer', {'live_tokenizer': ''}, 'invalid_tokenizer_evidence'),
            ('subclass_tokenizer', {'live_tokenizer': EqualString(EXPECTED_TOKENIZER)},
             'invalid_tokenizer_evidence'),
            ('wrong_preflight_obs', {'preflight_tokenizer': PRIVATE_ALT},
             'tokenizer_mismatch'),
            ('missing_preflight_obs', {'preflight_tokenizer': None}, 'missing_tokenizer'),
            ('invalid_expected', {'expected_tokenizer': None}, 'invalid_expected_tokenizer'),
        )
        for label, kwargs, expected_reason in cases:
            with self.subTest(case=label):
                control = make_lane(fixture_id='synthetic-control', **kwargs)
                candidate = make_lane(fixture_id='synthetic-candidate')
                self.assertEqual(compare(control.record, control.operator_limits)['status'],
                                 'ready')
                summary = run_tokenizer_pair(control, candidate, SHARED_BUDGET)
                self.assertEqual(summary['decision'], 'hold')
                self.assertEqual(summary['reason'], f'control_not_ready:{expected_reason}')
                self.assertIsNone(summary['paired_result'])
                self.assertEqual(summary['history'], [])
                self.assertEqual(summary['dispatches'], {'control': 0, 'candidate': 0})
                self.assertEqual(summary['retries'], 0)
                self.assertEqual(control.requests, 0)
                self.assertEqual(candidate.requests, 0)
                self.assert_no_private_ids(summary)

    def test_unsuitable_candidate_falls_back_to_baseline_only(self):
        cases = (
            ('wrong_tokenizer', {'live_tokenizer': PRIVATE_ALT}, 'tokenizer_mismatch'),
            ('missing_tokenizer', {'live_tokenizer': None}, 'missing_tokenizer'),
            ('invalid_tokenizer', {'preflight_tokenizer': 123},
             'invalid_tokenizer_evidence'),
            ('preexisting_drift', {}, 'tokenizer_drift_recorded'),
        )
        for label, kwargs, expected_reason in cases:
            with self.subTest(case=label):
                control = make_lane(fixture_id='synthetic-control')
                candidate = make_lane(fixture_id='synthetic-candidate', **kwargs)
                if label == 'preexisting_drift':
                    candidate.record_drift()
                self.assertEqual(compare(candidate.record, candidate.operator_limits)['status'],
                                 'ready')
                summary = run_tokenizer_pair(control, candidate, SHARED_BUDGET)
                self.assertEqual(summary['decision'], 'baseline_only')
                self.assertEqual(summary['reason'], f'candidate_not_ready:{expected_reason}')
                self.assertIsNone(summary['paired_result'])
                self.assertEqual(summary['dispatches'], {'control': 1, 'candidate': 0})
                self.assertEqual(summary['retries'], 0)
                self.assertEqual(control.requests, 1)
                self.assertEqual(candidate.requests, 0)
                self.assert_no_private_ids(summary)

    def test_tokenizer_change_during_control_request_prevents_pair(self):
        control = make_lane(
            fixture_id='synthetic-control',
            expected_tokenizer=PRIVATE_TOKENIZER,
        )
        candidate = make_lane(
            fixture_id='synthetic-candidate',
            expected_tokenizer=PRIVATE_TOKENIZER,
        )
        summary = run_tokenizer_pair(
            control, candidate, SHARED_BUDGET,
            control_kwargs={'tokenizer_change_during': PRIVATE_ALT},
        )
        self.assertEqual(summary['decision'], 'hold')
        self.assertEqual(summary['reason'], 'control_request_held:held_completion_tokenizer')
        self.assertEqual(summary['history'], [
            ('control', {'status': 'held_completion_tokenizer', 'reason': 'tokenizer_mismatch'}),
        ])
        self.assertIsNone(summary['paired_result'])
        self.assertEqual(summary['dispatches'], {'control': 1, 'candidate': 0})
        self.assertEqual(summary['retries'], 0)
        self.assertFalse(control.operator_recheck())
        self.assertEqual(control.requests, 1)
        self.assert_no_private_ids(summary)

    def test_tokenizer_change_during_candidate_request_prevents_pair(self):
        control = make_lane(
            fixture_id='synthetic-control',
            expected_tokenizer=PRIVATE_TOKENIZER,
        )
        candidate = make_lane(
            fixture_id='synthetic-candidate',
            expected_tokenizer=PRIVATE_TOKENIZER,
        )
        summary = run_tokenizer_pair(
            control, candidate, SHARED_BUDGET,
            candidate_kwargs={'tokenizer_change_during': PRIVATE_ALT},
        )
        self.assertEqual(summary['decision'], 'hold')
        self.assertEqual(summary['reason'], 'candidate_request_held:held_completion_tokenizer')
        self.assertEqual(summary['history'], [
            ('control', {'status': 'complete'}),
            ('candidate', {'status': 'held_completion_tokenizer', 'reason': 'tokenizer_mismatch'}),
        ])
        self.assertIsNone(summary['paired_result'])
        self.assertEqual(summary['dispatches'], {'control': 1, 'candidate': 1})
        self.assertEqual(summary['retries'], 0)
        self.assertFalse(candidate.operator_recheck())
        self.assert_no_private_ids(summary)

    def test_restored_tokenizer_name_with_recorded_drift_holds_and_blocks_recheck(self):
        lane = make_lane(
            expected_tokenizer=PRIVATE_TOKENIZER,
            completion_tokenizer=PRIVATE_TOKENIZER,
            operator_tokenizer=PRIVATE_TOKENIZER,
        )
        result = lane.request(
            tokenizer_change_during=PRIVATE_ALT,
            restore_tokenizer=True,
        )
        self.assertEqual(result, {
            'status': 'held_completion_tokenizer',
            'reason': 'tokenizer_drift_recorded',
        })
        self.assertEqual(lane.live_tokenizer, PRIVATE_TOKENIZER)
        self.assertEqual(lane.requests, 1)
        self.assertFalse(lane.operator_recheck())
        self.assertEqual(lane.requests, 1)
        self.assert_no_private_ids(result)

    def test_restored_name_with_intervening_drift_blocks_pair_after_control(self):
        control = make_lane(
            fixture_id='synthetic-control',
            expected_tokenizer=PRIVATE_TOKENIZER,
            operator_tokenizer=PRIVATE_TOKENIZER,
        )
        candidate = make_lane(
            fixture_id='synthetic-candidate',
            expected_tokenizer=PRIVATE_TOKENIZER,
        )
        summary = run_tokenizer_pair(
            control, candidate, SHARED_BUDGET,
            control_kwargs={'intervening_drift': True},
        )
        self.assertEqual(summary['decision'], 'hold')
        self.assertEqual(summary['reason'], 'control_request_held:held_completion_tokenizer')
        self.assertEqual(summary['history'], [
            ('control', {'status': 'held_completion_tokenizer',
                         'reason': 'tokenizer_drift_recorded'}),
        ])
        self.assertEqual(summary['dispatches'], {'control': 1, 'candidate': 0})
        self.assertEqual(summary['retries'], 0)
        self.assertFalse(control.operator_recheck())
        self.assert_no_private_ids(summary)

    def test_missing_completion_tokenizer_holds_single_dispatch(self):
        lane = make_lane(completion_tokenizer=None)
        result = lane.request()
        self.assertEqual(result, {
            'status': 'held_completion_tokenizer',
            'reason': 'missing_tokenizer',
        })
        self.assertEqual(lane.requests, 1)
        self.assertEqual(lane.history, ['dispatch'])

    def test_restart_during_request_blocks_pair_and_operator_recheck(self):
        control = make_lane(
            fixture_id='synthetic-control',
            expected_tokenizer=PRIVATE_TOKENIZER,
            completion_tokenizer=PRIVATE_TOKENIZER,
            operator_tokenizer=PRIVATE_TOKENIZER,
            completion_observation=dict(ScriptedService.EXPECTED),
            operator_observation=dict(ScriptedService.EXPECTED),
        )
        candidate = make_lane(
            fixture_id='synthetic-candidate',
            expected_tokenizer=PRIVATE_TOKENIZER,
        )
        summary = run_tokenizer_pair(
            control, candidate, SHARED_BUDGET,
            control_kwargs={'restart_during': True},
        )
        self.assertEqual(summary['decision'], 'hold')
        self.assertEqual(summary['reason'], 'control_request_held:held_completion_state')
        self.assertEqual(summary['dispatches'], {'control': 1, 'candidate': 0})
        self.assertEqual(summary['retries'], 0)
        self.assertTrue(control.original_lost)
        self.assertTrue(control.drifted)
        self.assertFalse(control.operator_recheck())
        self.assertEqual(control.requests, 1)
        self.assert_no_private_ids(summary)

    def test_stale_idle_evidence_cannot_confirm_recovery_after_interruption(self):
        stale_idle = dict(ScriptedService.EXPECTED)
        lane = make_lane(
            expected_tokenizer=PRIVATE_TOKENIZER,
            operator_observation=stale_idle,
            operator_tokenizer=PRIVATE_TOKENIZER,
        )
        result = lane.request(
            interrupt=True,
            tokenizer_change_during=PRIVATE_ALT,
        )
        self.assertEqual(result, {'status': 'held_interrupted'})
        self.assertEqual(lane.requests, 1)
        # Stale idle service observation and stale clean tokenizer name cannot confirm.
        self.assertFalse(lane.operator_recheck())
        self.assertEqual(lane.requests, 1)

        # Even without tokenizer drift, missing operator tokenizer blocks idle confirmation.
        missing_tok = make_lane(
            expected_tokenizer=PRIVATE_TOKENIZER,
            operator_observation=stale_idle,
            operator_tokenizer=None,
        )
        self.assertEqual(missing_tok.request(interrupt=True), {'status': 'held_interrupted'})
        self.assertFalse(missing_tok.operator_recheck())
        self.assertEqual(missing_tok.requests, 1)

        # Control case: original idle instance with matching tokenizer does confirm.
        clean = make_lane(
            expected_tokenizer=PRIVATE_TOKENIZER,
            operator_observation=dict(ScriptedService.EXPECTED),
            operator_tokenizer=PRIVATE_TOKENIZER,
        )
        self.assertEqual(clean.request(interrupt=True), {'status': 'held_interrupted'})
        self.assertTrue(clean.operator_recheck())
        self.assertEqual(clean.requests, 1)

    def test_control_operator_tokenizer_drift_after_candidate_holds_pair(self):
        control = make_lane(
            fixture_id='synthetic-control',
            expected_tokenizer=PRIVATE_TOKENIZER,
            operator_tokenizer=PRIVATE_ALT,
        )
        candidate = make_lane(
            fixture_id='synthetic-candidate',
            expected_tokenizer=PRIVATE_TOKENIZER,
        )
        summary = run_tokenizer_pair(control, candidate, SHARED_BUDGET)
        self.assertEqual(summary['decision'], 'hold')
        self.assertEqual(
            summary['reason'],
            'control_tokenizer_not_ready_after_candidate:tokenizer_mismatch',
        )
        self.assertIsNone(summary['paired_result'])
        self.assertEqual(summary['dispatches'], {'control': 1, 'candidate': 1})
        self.assertEqual(summary['retries'], 0)
        self.assert_no_private_ids(summary)

    def test_memory_limits_pass_while_tokenizer_prevents_clean_result(self):
        lane = make_lane(
            expected_tokenizer=PRIVATE_TOKENIZER,
            live_tokenizer=PRIVATE_ALT,
        )
        self.assertEqual(compare(lane.record, lane.operator_limits), {
            'status': 'ready',
            'fixture_id': 'synthetic-control',
            'placement': {'configured': 'full', 'observed': 'accelerator'},
            'cold_start': lane.record['cold_start'],
            'steady_state': lane.record['steady_state'],
            'hold_reasons': [],
        })
        result = lane.request()
        self.assertEqual(result, {'status': 'hold', 'reason': 'tokenizer_mismatch'})
        self.assertEqual(lane.requests, 0)
        self.assert_no_private_ids(result)


if __name__ == '__main__':
    unittest.main()
