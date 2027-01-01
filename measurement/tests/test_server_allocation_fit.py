"""Synthetic server allocation-fit fixture; no probes, device calls or schema changes.

Uses measurement.tests.server_record.compare for ordinary resource checks while
modeling separate cold-load and steady-work single-block allocation requirements
and observed outcomes entirely in memory. All inputs and verdicts are synthetic
repository-only test fixtures and make no performance or hardware claims.
"""

from copy import deepcopy
import json
import unittest

from measurement.schema import Invalid, require
from measurement.tests.server_record import MAX_COUNTER, compare


PHASES = ('cold_start', 'steady_state')
OUTCOME_STATUSES = frozenset(('succeeded', 'oom', 'unavailable'))
OUTCOME_FIELDS = frozenset(('status', 'max_allocatable_bytes'))


class EqualString(str):
    """String subclass that compares equal but is outside the closed contract."""


def _closed_dict(value, fields):
    require(type(value) is dict and all(type(key) is str for key in value),
            'invalid_fields')
    require(value.keys() == fields, 'invalid_fields')


def _counter(value, *, nullable=False):
    require((nullable and value is None) or
            (type(value) is int and 0 <= value <= MAX_COUNTER),
            'invalid_counter')


def _validate_requirements(requirements):
    _closed_dict(requirements, frozenset(PHASES))
    for phase in PHASES:
        _counter(requirements[phase], nullable=False)


def _validate_outcomes(outcomes):
    _closed_dict(outcomes, frozenset(PHASES))
    for phase in PHASES:
        outcome = outcomes[phase]
        _closed_dict(outcome, OUTCOME_FIELDS)
        status = outcome['status']
        require(type(status) is str and status in OUTCOME_STATUSES,
                'invalid_allocation_status')
        _counter(outcome['max_allocatable_bytes'], nullable=True)


def evaluate_allocation_fit(record, limits, requirements, outcomes):
    """Combine server_record.compare with per-phase single-block allocation checks.

    All inputs are kept in memory and never mutated. An aggregate 'ready' status
    never erases a failed or missing required allocation. Explicit 'oom' and
    observed max_allocatable_bytes < required are classified as 'failed';
    'unavailable' and null max_allocatable_bytes are classified as
    'missing_evidence'.
    """
    _validate_requirements(requirements)
    _validate_outcomes(outcomes)
    aggregate = compare(record, limits)

    allocation = {}
    allocation_reasons = []
    for phase in PHASES:
        required = requirements[phase]
        outcome = outcomes[phase]
        status = outcome['status']
        max_block = outcome['max_allocatable_bytes']

        if status == 'oom':
            classification = 'failed'
            allocation_reasons.append(f'{phase}_allocation_oom')
        elif status == 'unavailable':
            classification = 'missing_evidence'
            allocation_reasons.append(f'{phase}_allocation_unavailable')
        elif max_block is None:
            classification = 'missing_evidence'
            allocation_reasons.append(f'{phase}_allocation_max_block_missing')
        elif max_block < required:
            classification = 'failed'
            allocation_reasons.append(f'{phase}_allocation_exceeds_max_block')
        else:
            classification = 'fit'

        allocation[phase] = {
            'required_block_bytes': required,
            'status': status,
            'max_allocatable_bytes': max_block,
            'classification': classification,
        }

    hold_reasons = list(aggregate['hold_reasons']) + allocation_reasons
    return {
        'status': 'hold' if hold_reasons else 'ready',
        'fixture_id': aggregate['fixture_id'],
        'aggregate': deepcopy(aggregate),
        'allocation': allocation,
        'hold_reasons': hold_reasons,
    }


def evaluate_pair_fixture(control_arm, candidate_arm):
    """Evaluate a synthetic control-vs-candidate pair without retries or winners on hold.

    Each arm runs at most one scripted evaluation. If either arm is held, no
    paired winner is declared and retries remain zero.
    """
    attempts = {'control': 0, 'candidate': 0}

    def run_arm(name, arm):
        attempts[name] += 1
        return evaluate_allocation_fit(
            arm['record'], arm['limits'], arm['requirements'], arm['outcomes'])

    control = run_arm('control', control_arm)
    candidate = run_arm('candidate', candidate_arm)

    paired_ready = control['status'] == 'ready' and candidate['status'] == 'ready'
    return {
        'control': control,
        'candidate': candidate,
        'attempts': attempts,
        'retries': 0,
        'paired_outcome': 'paired_ready' if paired_ready else 'hold_no_winner',
        'winner': None,
    }


def base_record(fixture_id='synthetic-candidate', *,
                cold_headroom=2_000_000_000, steady_headroom=2_000_000_000):
    return {
        'schema': 'lab/server-record/1.0.0',
        'fixture_id': fixture_id,
        'placement': {'configured': 'full', 'observed': 'accelerator'},
        'cold_start': {
            'duration_ms': 1200,
            'server_ram_bytes': 8_000_000_000,
            'accelerator_memory_bytes': 6_000_000_000,
            'available_headroom_bytes': cold_headroom,
            'storage_read_bytes': 90_000_000,
            'storage_write_bytes': 1_000_000,
            'throttling': False,
        },
        'steady_state': {
            'server_ram_bytes': 7_500_000_000,
            'accelerator_memory_bytes': 5_500_000_000,
            'available_headroom_bytes': steady_headroom,
            'storage_read_bytes': 0,
            'storage_write_bytes': 0,
            'throttling': False,
        },
    }


def base_limits():
    return {
        'max_cold_start_ms': 2000,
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


def base_requirements(*, cold_bytes=1_500_000_000, steady_bytes=1_200_000_000):
    return {
        'cold_start': cold_bytes,
        'steady_state': steady_bytes,
    }


def fitting_outcomes(*, cold_block=1_600_000_000, steady_block=1_400_000_000):
    return {
        'cold_start': {'status': 'succeeded', 'max_allocatable_bytes': cold_block},
        'steady_state': {'status': 'succeeded', 'max_allocatable_bytes': steady_block},
    }


class ServerAllocationFitTests(unittest.TestCase):
    def test_identical_aggregate_readings_across_all_four_outcomes(self):
        # Aggregate headroom is 2_000_000_000 bytes (above min 1_000_000_000) and
        # strictly larger than both required single allocations.
        record = base_record()
        limits = base_limits()
        requirements = base_requirements(cold_bytes=1_500_000_000, steady_bytes=1_200_000_000)

        cases = (
            (
                'succeeded',
                fitting_outcomes(cold_block=1_600_000_000, steady_block=1_400_000_000),
                'ready',
                [],
                'fit',
                'fit',
            ),
            (
                'smaller_max_block',
                {
                    'cold_start': {'status': 'succeeded', 'max_allocatable_bytes': 1_500_000_000},
                    'steady_state': {'status': 'succeeded', 'max_allocatable_bytes': 1_000_000_000},
                },
                'hold',
                ['steady_state_allocation_exceeds_max_block'],
                'fit',
                'failed',
            ),
            (
                'explicit_oom',
                {
                    'cold_start': {'status': 'succeeded', 'max_allocatable_bytes': 1_600_000_000},
                    'steady_state': {'status': 'oom', 'max_allocatable_bytes': None},
                },
                'hold',
                ['steady_state_allocation_oom'],
                'fit',
                'failed',
            ),
            (
                'unavailable',
                {
                    'cold_start': {'status': 'succeeded', 'max_allocatable_bytes': 1_600_000_000},
                    'steady_state': {'status': 'unavailable', 'max_allocatable_bytes': None},
                },
                'hold',
                ['steady_state_allocation_unavailable'],
                'fit',
                'missing_evidence',
            ),
        )

        expected_aggregate = compare(record, limits)
        self.assertEqual(expected_aggregate['status'], 'ready')
        self.assertEqual(expected_aggregate['hold_reasons'], [])

        aggregates = []
        for label, outcomes, exp_status, exp_reasons, exp_cold, exp_steady in cases:
            with self.subTest(case=label):
                result = evaluate_allocation_fit(record, limits, requirements, outcomes)
                aggregates.append(result['aggregate'])
                self.assertEqual(result['aggregate'], expected_aggregate)
                self.assertEqual(result['status'], exp_status)
                self.assertEqual(result['hold_reasons'], exp_reasons)
                self.assertEqual(result['allocation']['cold_start']['classification'], exp_cold)
                self.assertEqual(result['allocation']['steady_state']['classification'], exp_steady)

        self.assertTrue(all(agg == aggregates[0] for agg in aggregates))

    def test_exact_fit_and_one_byte_excess_for_both_phases(self):
        record = base_record()
        limits = base_limits()
        block = 1_500_000_000

        for phase in PHASES:
            with self.subTest(phase=phase, boundary='exact_fit'):
                reqs = base_requirements(cold_bytes=block, steady_bytes=block)
                outs = fitting_outcomes(cold_block=block, steady_block=block)
                result = evaluate_allocation_fit(record, limits, reqs, outs)
                self.assertEqual(result['status'], 'ready')
                self.assertEqual(result['hold_reasons'], [])
                self.assertEqual(result['allocation'][phase]['classification'], 'fit')

            with self.subTest(phase=phase, boundary='one_byte_excess'):
                reqs = base_requirements(cold_bytes=block, steady_bytes=block)
                reqs[phase] = block + 1
                outs = fitting_outcomes(cold_block=block, steady_block=block)
                result = evaluate_allocation_fit(record, limits, reqs, outs)
                self.assertEqual(result['aggregate']['status'], 'ready')
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], [f'{phase}_allocation_exceeds_max_block'])
                self.assertEqual(result['allocation'][phase]['classification'], 'failed')

    def test_zero_and_max_counter_boundaries_stay_distinct_from_null(self):
        record = base_record()
        limits = base_limits()

        zero_fit = evaluate_allocation_fit(
            record, limits,
            base_requirements(cold_bytes=0, steady_bytes=0),
            fitting_outcomes(cold_block=0, steady_block=0),
        )
        self.assertEqual(zero_fit['status'], 'ready')
        self.assertEqual(zero_fit['allocation']['cold_start']['max_allocatable_bytes'], 0)
        self.assertEqual(zero_fit['allocation']['steady_state']['max_allocatable_bytes'], 0)

        null_block = evaluate_allocation_fit(
            record, limits,
            base_requirements(cold_bytes=0, steady_bytes=0),
            {
                'cold_start': {'status': 'succeeded', 'max_allocatable_bytes': None},
                'steady_state': {'status': 'succeeded', 'max_allocatable_bytes': 0},
            },
        )
        self.assertEqual(null_block['status'], 'hold')
        self.assertEqual(null_block['hold_reasons'], ['cold_start_allocation_max_block_missing'])
        self.assertEqual(null_block['allocation']['cold_start']['classification'], 'missing_evidence')
        self.assertEqual(null_block['allocation']['steady_state']['classification'], 'fit')

        max_fit = evaluate_allocation_fit(
            record, limits,
            base_requirements(cold_bytes=MAX_COUNTER, steady_bytes=MAX_COUNTER),
            fitting_outcomes(cold_block=MAX_COUNTER, steady_block=MAX_COUNTER),
        )
        self.assertEqual(max_fit['status'], 'ready')

        max_short = evaluate_allocation_fit(
            record, limits,
            base_requirements(cold_bytes=MAX_COUNTER, steady_bytes=MAX_COUNTER),
            fitting_outcomes(cold_block=MAX_COUNTER - 1, steady_block=MAX_COUNTER),
        )
        self.assertEqual(max_short['status'], 'hold')
        self.assertEqual(max_short['hold_reasons'], ['cold_start_allocation_exceeds_max_block'])

    def test_distinguishes_known_failed_allocation_from_missing_evidence(self):
        record = base_record()
        limits = base_limits()
        reqs = base_requirements(cold_bytes=512, steady_bytes=512)

        oom_result = evaluate_allocation_fit(record, limits, reqs, {
            'cold_start': {'status': 'oom', 'max_allocatable_bytes': 1024},
            'steady_state': {'status': 'succeeded', 'max_allocatable_bytes': 1024},
        })
        self.assertEqual(oom_result['status'], 'hold')
        self.assertEqual(oom_result['hold_reasons'], ['cold_start_allocation_oom'])
        self.assertEqual(oom_result['allocation']['cold_start']['classification'], 'failed')

        small_block = evaluate_allocation_fit(record, limits, reqs, {
            'cold_start': {'status': 'succeeded', 'max_allocatable_bytes': 511},
            'steady_state': {'status': 'succeeded', 'max_allocatable_bytes': 1024},
        })
        self.assertEqual(small_block['status'], 'hold')
        self.assertEqual(small_block['hold_reasons'], ['cold_start_allocation_exceeds_max_block'])
        self.assertEqual(small_block['allocation']['cold_start']['classification'], 'failed')

        unavailable = evaluate_allocation_fit(record, limits, reqs, {
            'cold_start': {'status': 'unavailable', 'max_allocatable_bytes': None},
            'steady_state': {'status': 'succeeded', 'max_allocatable_bytes': 1024},
        })
        self.assertEqual(unavailable['status'], 'hold')
        self.assertEqual(unavailable['hold_reasons'], ['cold_start_allocation_unavailable'])
        self.assertEqual(unavailable['allocation']['cold_start']['classification'], 'missing_evidence')

        missing_block = evaluate_allocation_fit(record, limits, reqs, {
            'cold_start': {'status': 'succeeded', 'max_allocatable_bytes': None},
            'steady_state': {'status': 'succeeded', 'max_allocatable_bytes': 1024},
        })
        self.assertEqual(missing_block['status'], 'hold')
        self.assertEqual(missing_block['hold_reasons'], ['cold_start_allocation_max_block_missing'])
        self.assertEqual(missing_block['allocation']['cold_start']['classification'], 'missing_evidence')

    def test_ready_aggregate_never_erases_failed_allocation_and_holds_compose(self):
        record = base_record()
        limits = base_limits()
        reqs = base_requirements(cold_bytes=1_500_000_000, steady_bytes=1_200_000_000)

        both_failed = evaluate_allocation_fit(record, limits, reqs, {
            'cold_start': {'status': 'oom', 'max_allocatable_bytes': None},
            'steady_state': {'status': 'succeeded', 'max_allocatable_bytes': 1_199_999_999},
        })
        self.assertEqual(both_failed['aggregate']['status'], 'ready')
        self.assertEqual(both_failed['status'], 'hold')
        self.assertEqual(both_failed['hold_reasons'], [
            'cold_start_allocation_oom',
            'steady_state_allocation_exceeds_max_block',
        ])

        throttled = base_record()
        throttled['steady_state']['throttling'] = True
        combined = evaluate_allocation_fit(throttled, limits, reqs, {
            'cold_start': {'status': 'succeeded', 'max_allocatable_bytes': 1_600_000_000},
            'steady_state': {'status': 'oom', 'max_allocatable_bytes': None},
        })
        self.assertEqual(combined['aggregate']['status'], 'hold')
        self.assertEqual(combined['status'], 'hold')
        self.assertEqual(combined['hold_reasons'], [
            'steady_state_throttled',
            'steady_state_allocation_oom',
        ])

        missing_record = evaluate_allocation_fit(None, limits, reqs, {
            'cold_start': {'status': 'unavailable', 'max_allocatable_bytes': None},
            'steady_state': {'status': 'unavailable', 'max_allocatable_bytes': None},
        })
        self.assertEqual(missing_record['status'], 'hold')
        self.assertEqual(missing_record['hold_reasons'], [
            'server_record_missing',
            'cold_start_allocation_unavailable',
            'steady_state_allocation_unavailable',
        ])

    def test_control_fits_alone_and_candidate_fails_after_loading_without_retries(self):
        control_arm = {
            'record': base_record('synthetic-control'),
            'limits': base_limits(),
            'requirements': base_requirements(cold_bytes=800_000_000, steady_bytes=600_000_000),
            'outcomes': fitting_outcomes(cold_block=1_000_000_000, steady_block=900_000_000),
        }
        candidate_arm = {
            'record': base_record('synthetic-candidate'),
            'limits': base_limits(),
            'requirements': base_requirements(cold_bytes=1_500_000_000, steady_bytes=1_500_000_000),
            'outcomes': {
                'cold_start': {'status': 'succeeded', 'max_allocatable_bytes': 1_600_000_000},
                'steady_state': {'status': 'oom', 'max_allocatable_bytes': None},
            },
        }

        control_alone = evaluate_allocation_fit(
            control_arm['record'], control_arm['limits'],
            control_arm['requirements'], control_arm['outcomes'])
        self.assertEqual(control_alone['status'], 'ready')
        self.assertEqual(control_alone['fixture_id'], 'synthetic-control')

        pair = evaluate_pair_fixture(control_arm, candidate_arm)
        self.assertEqual(pair['control']['status'], 'ready')
        self.assertEqual(pair['candidate']['aggregate']['status'], 'ready')
        self.assertEqual(pair['candidate']['allocation']['cold_start']['classification'], 'fit')
        self.assertEqual(pair['candidate']['allocation']['steady_state']['classification'], 'failed')
        self.assertEqual(pair['candidate']['status'], 'hold')
        self.assertEqual(pair['candidate']['hold_reasons'], ['steady_state_allocation_oom'])
        self.assertEqual(pair['attempts'], {'control': 1, 'candidate': 1})
        self.assertEqual(pair['retries'], 0)
        self.assertEqual(pair['paired_outcome'], 'hold_no_winner')
        self.assertIsNone(pair['winner'])

    def test_validation_rejects_invalid_types_fields_and_statuses(self):
        record = base_record()
        limits = base_limits()
        reqs = base_requirements()
        outs = fitting_outcomes()

        bad_reqs = [
            {'cold_start': True, 'steady_state': 1},
            {'cold_start': -1, 'steady_state': 1},
            {'cold_start': MAX_COUNTER + 1, 'steady_state': 1},
            {'cold_start': None, 'steady_state': 1},
            {'cold_start': 1},
            {EqualString('cold_start'): 1, 'steady_state': 1},
        ]
        for bad in bad_reqs:
            with self.subTest(bad_reqs=bad), self.assertRaises(Invalid):
                evaluate_allocation_fit(record, limits, bad, outs)

        bad_outs = [
            {
                'cold_start': {'status': 'maybe', 'max_allocatable_bytes': 1},
                'steady_state': {'status': 'succeeded', 'max_allocatable_bytes': 1},
            },
            {
                'cold_start': {'status': EqualString('succeeded'), 'max_allocatable_bytes': 1},
                'steady_state': {'status': 'succeeded', 'max_allocatable_bytes': 1},
            },
            {
                'cold_start': {'status': 'succeeded', 'max_allocatable_bytes': False},
                'steady_state': {'status': 'succeeded', 'max_allocatable_bytes': 1},
            },
            {
                'cold_start': {'status': 'succeeded', 'max_allocatable_bytes': -1},
                'steady_state': {'status': 'succeeded', 'max_allocatable_bytes': 1},
            },
            {
                'cold_start': {'status': 'succeeded', 'max_allocatable_bytes': 1, 'extra': 0},
                'steady_state': {'status': 'succeeded', 'max_allocatable_bytes': 1},
            },
            {
                'cold_start': {'status': 'succeeded'},
                'steady_state': {'status': 'succeeded', 'max_allocatable_bytes': 1},
            },
        ]
        for bad in bad_outs:
            with self.subTest(bad_outs=bad), self.assertRaises(Invalid):
                evaluate_allocation_fit(record, limits, reqs, bad)

    def test_inputs_not_mutated_and_output_is_json_roundtrippable(self):
        record = base_record()
        limits = base_limits()
        reqs = base_requirements()
        outs = fitting_outcomes()
        snapshots = deepcopy((record, limits, reqs, outs))

        summary = evaluate_allocation_fit(record, limits, reqs, outs)
        restored = json.loads(json.dumps(summary))
        self.assertEqual(restored, summary)

        summary['aggregate']['hold_reasons'].append('sentinel')
        summary['allocation']['cold_start']['max_allocatable_bytes'] = 0
        summary['hold_reasons'].append('sentinel')
        self.assertEqual((record, limits, reqs, outs), snapshots)


if __name__ == '__main__':
    unittest.main()
