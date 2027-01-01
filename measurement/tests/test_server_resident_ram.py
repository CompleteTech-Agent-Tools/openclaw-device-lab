"""Synthetic exercise for choosing resident RAM readings over virtual/commit sizes.

Uses one scripted server process with explicit byte units and coverage metadata.
No host sampling, file-size or client-RSS inference, synthetic rates, or closed
schema changes occur here.
"""

from copy import deepcopy
import unittest
from unittest.mock import patch

from measurement.schema import Invalid
from measurement.tests.server_record import PHASE_FIELDS, STEADY_FIELDS, compare
from measurement.tests.test_server_recovery import (
    CandidateService,
    ScriptedService,
    choose_baseline_only,
    choose_control_first,
    limits,
    server_record,
)


def memory_observation(
    *,
    cold_virtual,
    cold_commit,
    cold_resident,
    steady_virtual,
    steady_commit,
    steady_resident,
):
    """Build synthetic per-phase memory readings for one server process."""
    return {
        'process_role': 'server',
        'units': 'bytes',
        'coverage': {
            'cold_start': {
                'virtual_mapping': 'synthetic_observed',
                'committed_allocation': 'synthetic_observed',
                'resident': ('synthetic_observed' if cold_resident is not None
                             else 'missing'),
            },
            'steady_state': {
                'virtual_mapping': 'synthetic_observed',
                'committed_allocation': 'synthetic_observed',
                'resident': ('synthetic_observed' if steady_resident is not None
                             else 'missing'),
            },
        },
        'cold_start': {
            'virtual_mapping_bytes': cold_virtual,
            'committed_allocation_bytes': cold_commit,
            'resident_bytes': cold_resident,
        },
        'steady_state': {
            'virtual_mapping_bytes': steady_virtual,
            'committed_allocation_bytes': steady_commit,
            'resident_bytes': steady_resident,
        },
    }


def record_with_reading(
    observation,
    *,
    reading_field='resident_bytes',
    fixture_id='synthetic-control',
    base=None,
):
    """Copy a closed server record and insert only the selected server RAM reading."""
    source = (server_record(memory=0, headroom=2_000_000_000, fixture_id=fixture_id)
              if base is None else base)
    record = deepcopy(source)
    record['fixture_id'] = fixture_id
    record['cold_start']['server_ram_bytes'] = observation['cold_start'][reading_field]
    record['steady_state']['server_ram_bytes'] = observation['steady_state'][reading_field]
    return record


def ram_limits(cold_max, steady_max, *, base=None):
    """Copy operator limits and set separate cold and steady server RAM ceilings."""
    cap = deepcopy(limits() if base is None else base)
    cap['max_cold_server_ram_bytes'] = cold_max
    cap['max_steady_server_ram_bytes'] = steady_max
    return cap


class ServerResidentRamTests(unittest.TestCase):
    def test_sparse_mapping_low_residency_fits_while_virtual_and_commit_breach(self):
        sparse = memory_observation(
            cold_virtual=12_000_000_000,
            cold_commit=10_000_000_000,
            cold_resident=2_000_000_000,
            steady_virtual=12_000_000_000,
            steady_commit=10_000_000_000,
            steady_resident=1_500_000_000,
        )
        cap = ram_limits(3_000_000_000, 2_000_000_000)

        self.assertEqual(sparse['process_role'], 'server')
        self.assertEqual(sparse['units'], 'bytes')
        self.assertEqual(sparse['coverage']['cold_start']['resident'], 'synthetic_observed')
        self.assertEqual(sparse['coverage']['steady_state']['resident'], 'synthetic_observed')

        base = server_record(memory=500_000_000, headroom=2_000_000_000)
        base_before = deepcopy(base)
        resident_record = record_with_reading(sparse, base=base)
        resident_summary = compare(resident_record, cap)
        self.assertEqual(resident_summary['status'], 'ready')
        self.assertEqual(resident_summary['hold_reasons'], [])
        self.assertEqual(resident_summary['cold_start']['server_ram_bytes'], 2_000_000_000)
        self.assertEqual(resident_summary['steady_state']['server_ram_bytes'], 1_500_000_000)
        self.assertEqual(base, base_before)

        for non_resident_field in ('virtual_mapping_bytes', 'committed_allocation_bytes'):
            with self.subTest(reading=non_resident_field):
                candidate = record_with_reading(sparse, reading_field=non_resident_field)
                summary = compare(candidate, cap)
                self.assertEqual(summary['status'], 'hold')
                self.assertEqual(summary['hold_reasons'], [
                    'insufficient_cold_start_server_ram_bytes',
                    'insufficient_steady_state_server_ram_bytes',
                ])

    def test_same_mapping_after_pages_become_resident_holds(self):
        sparse = memory_observation(
            cold_virtual=12_000_000_000,
            cold_commit=10_000_000_000,
            cold_resident=2_000_000_000,
            steady_virtual=12_000_000_000,
            steady_commit=10_000_000_000,
            steady_resident=1_500_000_000,
        )
        warmed = memory_observation(
            cold_virtual=12_000_000_000,
            cold_commit=10_000_000_000,
            cold_resident=3_500_000_000,
            steady_virtual=12_000_000_000,
            steady_commit=10_000_000_000,
            steady_resident=2_500_000_000,
        )
        cap = ram_limits(3_000_000_000, 2_000_000_000)

        # Mapping length and committed allocation are identical in both snapshots.
        self.assertEqual(sparse['cold_start']['virtual_mapping_bytes'],
                         warmed['cold_start']['virtual_mapping_bytes'])
        self.assertEqual(sparse['cold_start']['committed_allocation_bytes'],
                         warmed['cold_start']['committed_allocation_bytes'])
        self.assertEqual(sparse['steady_state']['virtual_mapping_bytes'],
                         warmed['steady_state']['virtual_mapping_bytes'])
        self.assertEqual(sparse['steady_state']['committed_allocation_bytes'],
                         warmed['steady_state']['committed_allocation_bytes'])

        sparse_record = record_with_reading(sparse)
        sparse_snapshot = deepcopy(sparse_record)
        warmed_record = record_with_reading(warmed)

        self.assertEqual(compare(sparse_record, cap)['status'], 'ready')
        warmed_summary = compare(warmed_record, cap)
        self.assertEqual(warmed_summary['status'], 'hold')
        self.assertEqual(warmed_summary['hold_reasons'], [
            'insufficient_cold_start_server_ram_bytes',
            'insufficient_steady_state_server_ram_bytes',
        ])
        self.assertEqual(warmed_summary['cold_start']['server_ram_bytes'], 3_500_000_000)
        self.assertEqual(warmed_summary['steady_state']['server_ram_bytes'], 2_500_000_000)
        self.assertEqual(sparse_record, sparse_snapshot)

    def test_missing_residency_holds_despite_complete_virtual_and_commit(self):
        cases = (
            ('cold_missing', None, 1_500_000_000,
             ['missing_cold_start_server_ram_bytes']),
            ('steady_missing', 2_000_000_000, None,
             ['missing_steady_state_server_ram_bytes']),
            ('both_missing', None, None,
             ['missing_cold_start_server_ram_bytes',
              'missing_steady_state_server_ram_bytes']),
        )
        cap = ram_limits(3_000_000_000, 2_000_000_000)
        for label, cold_res, steady_res, expected_reasons in cases:
            with self.subTest(case=label):
                obs = memory_observation(
                    cold_virtual=1_000_000_000,
                    cold_commit=500_000_000,
                    cold_resident=cold_res,
                    steady_virtual=1_000_000_000,
                    steady_commit=500_000_000,
                    steady_resident=steady_res,
                )
                self.assertEqual(obs['coverage']['cold_start']['virtual_mapping'],
                                 'synthetic_observed')
                self.assertEqual(obs['coverage']['cold_start']['committed_allocation'],
                                 'synthetic_observed')
                self.assertEqual(obs['coverage']['steady_state']['virtual_mapping'],
                                 'synthetic_observed')
                self.assertEqual(obs['coverage']['steady_state']['committed_allocation'],
                                 'synthetic_observed')
                summary = compare(record_with_reading(obs), cap)
                self.assertEqual(summary['status'], 'hold')
                self.assertEqual(summary['hold_reasons'], expected_reasons)
                self.assertEqual(summary['cold_start']['server_ram_bytes'], cold_res)
                self.assertEqual(summary['steady_state']['server_ram_bytes'], steady_res)

    def test_measured_zero_and_one_byte_overshoot_in_each_phase(self):
        for phase in ('cold_start', 'steady_state'):
            with self.subTest(phase=phase, case='measured_zero_vs_missing'):
                cap = ram_limits(0, 0)
                zero_obs = memory_observation(
                    cold_virtual=12_000_000_000,
                    cold_commit=10_000_000_000,
                    cold_resident=0,
                    steady_virtual=12_000_000_000,
                    steady_commit=10_000_000_000,
                    steady_resident=0,
                )
                zero_summary = compare(record_with_reading(zero_obs), cap)
                self.assertEqual(zero_summary['status'], 'ready')
                self.assertEqual(zero_summary['hold_reasons'], [])
                self.assertEqual(zero_summary[phase]['server_ram_bytes'], 0)

                missing_record = record_with_reading(zero_obs)
                missing_record[phase]['server_ram_bytes'] = None
                missing_summary = compare(missing_record, cap)
                self.assertEqual(missing_summary['status'], 'hold')
                self.assertEqual(missing_summary['hold_reasons'],
                                 [f'missing_{phase}_server_ram_bytes'])
                self.assertIsNone(missing_summary[phase]['server_ram_bytes'])

            with self.subTest(phase=phase, case='exact_fit_and_one_byte_overshoot'):
                limit_bytes = 2_000_000_000
                cap = ram_limits(limit_bytes, limit_bytes)
                fit_obs = memory_observation(
                    cold_virtual=12_000_000_000,
                    cold_commit=10_000_000_000,
                    cold_resident=limit_bytes,
                    steady_virtual=12_000_000_000,
                    steady_commit=10_000_000_000,
                    steady_resident=limit_bytes,
                )
                fit_summary = compare(record_with_reading(fit_obs), cap)
                self.assertEqual(fit_summary['status'], 'ready')
                self.assertEqual(fit_summary['hold_reasons'], [])
                self.assertEqual(fit_summary[phase]['server_ram_bytes'], limit_bytes)

                over_record = record_with_reading(fit_obs)
                over_record[phase]['server_ram_bytes'] = limit_bytes + 1
                over_summary = compare(over_record, cap)
                self.assertEqual(over_summary['status'], 'hold')
                self.assertEqual(over_summary['hold_reasons'],
                                 [f'insufficient_{phase}_server_ram_bytes'])
                self.assertEqual(over_summary[phase]['server_ram_bytes'], limit_bytes + 1)

    def test_closed_schema_rejects_extra_memory_or_proxy_fields(self):
        cap = ram_limits(3_000_000_000, 2_000_000_000)
        summary = compare(server_record(memory=1_000_000_000), cap)
        self.assertEqual(set(summary['cold_start']), PHASE_FIELDS)
        self.assertEqual(set(summary['steady_state']), STEADY_FIELDS)

        extra_fields = (
            'virtual_mapping_bytes',
            'committed_allocation_bytes',
            'resident_bytes',
            'file_size_bytes',
            'client_rss_bytes',
        )
        for target_level in ('record', 'cold_start', 'steady_state'):
            for field in extra_fields:
                with self.subTest(level=target_level, field=field):
                    bad = server_record(memory=1_000_000_000)
                    if target_level == 'record':
                        bad[field] = 1
                    else:
                        bad[target_level][field] = 1
                    with self.assertRaises(Invalid) as raised:
                        compare(bad, cap)
                    self.assertEqual(str(raised.exception), 'invalid_fields')

    def test_only_fitting_control_proceeds_alone_with_scripted_services(self):
        cap = ram_limits(3_000_000_000, 2_000_000_000)
        sparse_fit = memory_observation(
            cold_virtual=12_000_000_000,
            cold_commit=10_000_000_000,
            cold_resident=2_000_000_000,
            steady_virtual=12_000_000_000,
            steady_commit=10_000_000_000,
            steady_resident=1_500_000_000,
        )
        warmed_over = memory_observation(
            cold_virtual=12_000_000_000,
            cold_commit=10_000_000_000,
            cold_resident=3_500_000_000,
            steady_virtual=12_000_000_000,
            steady_commit=10_000_000_000,
            steady_resident=2_500_000_000,
        )
        missing_steady = memory_observation(
            cold_virtual=12_000_000_000,
            cold_commit=10_000_000_000,
            cold_resident=2_000_000_000,
            steady_virtual=12_000_000_000,
            steady_commit=10_000_000_000,
            steady_resident=None,
        )
        shared_budget = 4_000_000_000

        for selector in (choose_baseline_only, choose_control_first):
            # Fitting control with oversized candidate proceeds alone.
            with self.subTest(selector=selector.__name__, case='candidate_warmed_over'):
                control = ScriptedService(
                    record=record_with_reading(sparse_fit, fixture_id='synthetic-control'),
                    operator_limits=cap,
                )
                candidate = CandidateService(
                    record=record_with_reading(warmed_over, fixture_id='synthetic-candidate'),
                    operator_limits=cap,
                )
                result = selector(control, candidate, shared_budget)
                self.assertEqual(result['decision'], 'baseline_only')
                self.assertEqual(result['reason'],
                                 'candidate_not_ready:insufficient_cold_start_server_ram_bytes')
                self.assertIsNone(result['paired_result'])
                self.assertEqual((control.requests, candidate.requests), (1, 0))
                self.assertEqual((control.history, candidate.history), (['dispatch'], []))

            # Fitting control with missing candidate residency proceeds alone.
            with self.subTest(selector=selector.__name__, case='candidate_missing_resident'):
                control = ScriptedService(
                    record=record_with_reading(sparse_fit, fixture_id='synthetic-control'),
                    operator_limits=cap,
                )
                candidate = CandidateService(
                    record=record_with_reading(missing_steady, fixture_id='synthetic-candidate'),
                    operator_limits=cap,
                )
                result = selector(control, candidate, shared_budget)
                self.assertEqual(result['decision'], 'baseline_only')
                self.assertEqual(result['reason'],
                                 'candidate_not_ready:missing_steady_state_server_ram_bytes')
                self.assertIsNone(result['paired_result'])
                self.assertEqual((control.requests, candidate.requests), (1, 0))
                self.assertEqual((control.history, candidate.history), (['dispatch'], []))

            # Oversized or missing control holds without dispatching either service.
            for label, bad_obs, expected_reason in (
                ('control_warmed_over', warmed_over,
                 'control_not_ready:insufficient_cold_start_server_ram_bytes'),
                ('control_missing_resident', missing_steady,
                 'control_not_ready:missing_steady_state_server_ram_bytes'),
            ):
                with self.subTest(selector=selector.__name__, case=label):
                    control = ScriptedService(
                        record=record_with_reading(bad_obs, fixture_id='synthetic-control'),
                        operator_limits=cap,
                    )
                    candidate = CandidateService(
                        record=record_with_reading(sparse_fit, fixture_id='synthetic-candidate'),
                        operator_limits=cap,
                    )
                    result = selector(control, candidate, shared_budget)
                    self.assertEqual(result['decision'], 'hold')
                    self.assertEqual(result['reason'], expected_reason)
                    self.assertIsNone(result['paired_result'])
                    self.assertEqual((control.requests, candidate.requests), (0, 0))
                    self.assertEqual((control.history, candidate.history), ([], []))

            # Both sparse fitting records can complete a paired run.
            with self.subTest(selector=selector.__name__, case='both_sparse_fit'):
                control = ScriptedService(
                    record=record_with_reading(sparse_fit, fixture_id='synthetic-control'),
                    operator_limits=cap,
                )
                candidate = CandidateService(
                    record=record_with_reading(sparse_fit, fixture_id='synthetic-candidate'),
                    operator_limits=cap,
                )
                result = selector(control, candidate, shared_budget)
                self.assertEqual(result['decision'], 'paired')
                self.assertIsNone(result['reason'])
                self.assertEqual(result['paired_result'], ('complete', 'complete'))
                self.assertEqual((control.requests, candidate.requests), (1, 1))
                self.assertEqual((control.history, candidate.history),
                                 (['dispatch'], ['dispatch']))

    def test_post_dispatch_residency_rise_prevents_paired_result(self):
        cap = ram_limits(3_000_000_000, 2_000_000_000)
        shared_budget = 3_000_000_000
        initial = memory_observation(
            cold_virtual=12_000_000_000,
            cold_commit=10_000_000_000,
            cold_resident=1_500_000_000,
            steady_virtual=12_000_000_000,
            steady_commit=10_000_000_000,
            steady_resident=1_500_000_000,
        )
        risen_within_own_limit = memory_observation(
            cold_virtual=12_000_000_000,
            cold_commit=10_000_000_000,
            cold_resident=1_500_000_000,
            steady_virtual=12_000_000_000,
            steady_commit=10_000_000_000,
            steady_resident=1_500_000_001,
        )
        risen_over_own_limit = memory_observation(
            cold_virtual=12_000_000_000,
            cold_commit=10_000_000_000,
            cold_resident=1_500_000_000,
            steady_virtual=12_000_000_000,
            steady_commit=10_000_000_000,
            steady_resident=2_000_000_001,
        )

        # Control rises by 1 byte on completion (within its own limit, over shared budget).
        with self.subTest(case='control_rise_after_control_dispatch'):
            control = ScriptedService(
                record=record_with_reading(initial, fixture_id='synthetic-control'),
                completion_record=record_with_reading(
                    risen_within_own_limit, fixture_id='synthetic-control'),
                operator_limits=cap,
            )
            candidate = CandidateService(
                record=record_with_reading(initial, fixture_id='synthetic-candidate'),
                operator_limits=cap,
            )
            result = choose_baseline_only(control, candidate, shared_budget)
            self.assertEqual(result['decision'], 'hold')
            self.assertEqual(result['reason'],
                             'combined_shared_ram_exceeds_budget_after_control')
            self.assertIsNone(result['paired_result'])
            self.assertEqual((control.requests, candidate.requests), (1, 0))
            self.assertEqual((control.history, candidate.history), (['dispatch'], []))

        # Candidate rises by 1 byte after control completes, before candidate dispatch.
        with self.subTest(case='candidate_rise_after_control_dispatch'):
            control = ScriptedService(
                record=record_with_reading(initial, fixture_id='synthetic-control'),
                operator_limits=cap,
            )
            candidate = CandidateService(
                record=record_with_reading(initial, fixture_id='synthetic-candidate'),
                operator_limits=cap,
            )
            risen_candidate = record_with_reading(
                risen_within_own_limit, fixture_id='synthetic-candidate')
            original_request = control.request

            def complete_then_rise(*, interrupt=False):
                out = original_request(interrupt=interrupt)
                candidate.record = risen_candidate
                return out

            with patch.object(control, 'request', side_effect=complete_then_rise):
                result = choose_baseline_only(control, candidate, shared_budget)
            self.assertEqual(result['decision'], 'hold')
            self.assertEqual(result['reason'],
                             'combined_shared_ram_exceeds_budget_after_control')
            self.assertIsNone(result['paired_result'])
            self.assertEqual((control.requests, candidate.requests), (1, 0))
            self.assertEqual((control.history, candidate.history), (['dispatch'], []))

        # Control rises by 1 byte after candidate dispatch.
        with self.subTest(case='control_rise_after_candidate_dispatch'):
            control = ScriptedService(
                record=record_with_reading(initial, fixture_id='synthetic-control'),
                operator_limits=cap,
            )
            candidate = CandidateService(
                record=record_with_reading(initial, fixture_id='synthetic-candidate'),
                operator_limits=cap,
            )
            risen_control = record_with_reading(
                risen_within_own_limit, fixture_id='synthetic-control')
            original_request = candidate.request

            def candidate_then_rise(*, interrupt=False):
                out = original_request(interrupt=interrupt)
                control.completion_record = risen_control
                return out

            with patch.object(candidate, 'request', side_effect=candidate_then_rise):
                result = choose_baseline_only(control, candidate, shared_budget)
            self.assertEqual(result['decision'], 'hold')
            self.assertEqual(result['reason'],
                             'combined_shared_ram_exceeds_budget_after_candidate')
            self.assertIsNone(result['paired_result'])
            self.assertEqual((control.requests, candidate.requests), (1, 1))
            self.assertEqual((control.history, candidate.history),
                             (['dispatch'], ['dispatch']))

        # Control rises past its own operator limit on completion.
        with self.subTest(case='control_rise_over_own_limit'):
            control = ScriptedService(
                record=record_with_reading(initial, fixture_id='synthetic-control'),
                completion_record=record_with_reading(
                    risen_over_own_limit, fixture_id='synthetic-control'),
                operator_limits=cap,
            )
            candidate = CandidateService(
                record=record_with_reading(initial, fixture_id='synthetic-candidate'),
                operator_limits=cap,
            )
            result = choose_baseline_only(control, candidate, shared_budget)
            self.assertEqual(result['decision'], 'hold')
            self.assertEqual(result['reason'],
                             'control_request_held:held_completion_resources')
            self.assertEqual(result['history'], [(
                'control',
                {
                    'status': 'held_completion_resources',
                    'reason': 'insufficient_steady_state_server_ram_bytes',
                },
            )])
            self.assertIsNone(result['paired_result'])
            self.assertEqual((control.requests, candidate.requests), (1, 0))
            self.assertEqual((control.history, candidate.history), (['dispatch'], []))

        # Candidate rises past its own operator limit on completion.
        with self.subTest(case='candidate_rise_over_own_limit'):
            control = ScriptedService(
                record=record_with_reading(initial, fixture_id='synthetic-control'),
                operator_limits=cap,
            )
            candidate = CandidateService(
                record=record_with_reading(initial, fixture_id='synthetic-candidate'),
                completion_record=record_with_reading(
                    risen_over_own_limit, fixture_id='synthetic-candidate'),
                operator_limits=cap,
            )
            result = choose_baseline_only(control, candidate, shared_budget)
            self.assertEqual(result['decision'], 'hold')
            self.assertEqual(result['reason'],
                             'candidate_request_held:held_completion_resources')
            self.assertEqual(result['history'], [
                ('control', {'status': 'complete'}),
                (
                    'candidate',
                    {
                        'status': 'held_completion_resources',
                        'reason': 'insufficient_steady_state_server_ram_bytes',
                    },
                ),
            ])
            self.assertIsNone(result['paired_result'])
            self.assertEqual((control.requests, candidate.requests), (1, 1))
            self.assertEqual((control.history, candidate.history),
                             (['dispatch'], ['dispatch']))


if __name__ == '__main__':
    unittest.main()
