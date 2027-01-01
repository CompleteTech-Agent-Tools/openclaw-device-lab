"""Synthetic partial-offload extent fixtures; no telemetry, devices or speed claims."""

from copy import deepcopy
import json
import unittest

from measurement.schema import Invalid
from measurement.tests import server_record
from measurement.tests.server_offload import (
    SCHEMA,
    compare_phases,
    compare_placement,
    compare_with_record,
)


class EqualString(str):
    """String subclass that compares equal but is outside the closed contract."""


PRIVATE_BLOCKS = (
    'private-block-sentinel-00',
    'private-block-sentinel-01',
    'private-block-sentinel-02',
    'private-block-sentinel-03',
    'private-block-sentinel-04',
    'private-block-sentinel-05',
)


def make_plan(cpu_indices, accel_indices, blocks=PRIVATE_BLOCKS):
    return {
        'schema': SCHEMA,
        'blocks': list(blocks),
        'assigned': {
            'cpu': [blocks[i] for i in cpu_indices],
            'accelerator': [blocks[i] for i in accel_indices],
        },
    }


def make_obs(cpu_indices, accel_indices, blocks=PRIVATE_BLOCKS):
    return {
        'cpu': [blocks[i] for i in cpu_indices],
        'accelerator': [blocks[i] for i in accel_indices],
    }


def resource_record(configured='partial', observed='mixed'):
    return {
        'schema': server_record.SCHEMA,
        'fixture_id': 'synthetic-candidate',
        'placement': {'configured': configured, 'observed': observed},
        'cold_start': {
            'duration_ms': 1200,
            'server_ram_bytes': 8_000_000_000,
            'accelerator_memory_bytes': 6_000_000_000,
            'available_headroom_bytes': 2_000_000_000,
            'storage_read_bytes': 90_000_000,
            'storage_write_bytes': 1_000_000,
            'throttling': False,
        },
        'steady_state': {
            'server_ram_bytes': 7_500_000_000,
            'accelerator_memory_bytes': 5_500_000_000,
            'available_headroom_bytes': 2_500_000_000,
            'storage_read_bytes': 0,
            'storage_write_bytes': 0,
            'throttling': False,
        },
    }


def resource_limits(required_placement='mixed'):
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
        'required_placement': required_placement,
    }


class ServerOffloadTests(unittest.TestCase):
    def assert_no_private_block_names(self, value, extra=()):
        rendered = json.dumps(value) if not isinstance(value, str) else value
        for name in (*PRIVATE_BLOCKS, *extra):
            self.assertNotIn(name, rendered)

    def test_matching_partial_cpu_and_full_controls_are_ready(self):
        controls = (
            ('partial', (0, 1, 2), (3, 4, 5), 'mixed'),
            ('cpu', (0, 1, 2, 3, 4, 5), (), 'cpu'),
            ('full', (), (0, 1, 2, 3, 4, 5), 'accelerator'),
        )
        for label, cpu_idx, accel_idx, category in controls:
            with self.subTest(control=label):
                plan = make_plan(cpu_idx, accel_idx)
                obs = make_obs(cpu_idx, accel_idx)
                summary = compare_placement(plan, obs)
                self.assertEqual(summary['status'], 'ready')
                self.assertEqual(summary['configured_category'], category)
                self.assertEqual(summary['observed_category'], category)
                self.assertEqual(summary['block_count'], len(PRIVATE_BLOCKS))
                self.assertEqual(summary['declared_counts'], {
                    'cpu': len(cpu_idx), 'accelerator': len(accel_idx)})
                self.assertEqual(summary['observed_counts'], {
                    'cpu': len(cpu_idx), 'accelerator': len(accel_idx)})
                self.assertEqual(summary['missing_count'], 0)
                self.assertEqual(summary['unexpected_count'], 0)
                self.assertEqual(summary['contradictory_count'], 0)
                self.assertEqual(summary['set_mismatch_count'], 0)
                self.assertEqual(summary['hold_reasons'], [])
                self.assert_no_private_block_names(summary)

    def test_partial_offload_same_category_different_extent_holds(self):
        plan = make_plan((0, 1), (2, 3, 4, 5))
        # Both are broadly 'mixed', but only 2 of 6 blocks ran on the accelerator.
        obs = make_obs((0, 1, 2, 3), (4, 5))
        summary = compare_placement(plan, obs)
        self.assertEqual(summary['status'], 'hold')
        self.assertEqual(summary['configured_category'], 'mixed')
        self.assertEqual(summary['observed_category'], 'mixed')
        self.assertEqual(summary['declared_counts'], {'cpu': 2, 'accelerator': 4})
        self.assertEqual(summary['observed_counts'], {'cpu': 4, 'accelerator': 2})
        self.assertEqual(summary['set_mismatch_count'], 2)
        self.assertEqual(summary['hold_reasons'], [
            'assignment_count_mismatch',
            'assignment_set_mismatch',
        ])
        self.assert_no_private_block_names(summary)

    def test_partial_offload_same_count_different_split_holds(self):
        plan = make_plan((0, 1, 2), (3, 4, 5))
        # Still 3 on CPU and 3 on accelerator, still 'mixed', but blocks 2 and 3 swapped.
        obs = make_obs((0, 1, 3), (2, 4, 5))
        summary = compare_placement(plan, obs)
        self.assertEqual(summary['status'], 'hold')
        self.assertEqual(summary['configured_category'], 'mixed')
        self.assertEqual(summary['observed_category'], 'mixed')
        self.assertEqual(summary['declared_counts'], {'cpu': 3, 'accelerator': 3})
        self.assertEqual(summary['observed_counts'], {'cpu': 3, 'accelerator': 3})
        self.assertEqual(summary['set_mismatch_count'], 2)
        self.assertEqual(summary['hold_reasons'], ['assignment_set_mismatch'])
        self.assert_no_private_block_names(summary)

    def test_missing_coverage_holds_with_unknown_category(self):
        plan = make_plan((0, 1, 2), (3, 4, 5))
        obs = make_obs((0, 1), (3, 4, 5))
        summary = compare_placement(plan, obs)
        self.assertEqual(summary['status'], 'hold')
        self.assertIsNone(summary['observed_category'])
        self.assertEqual(summary['missing_count'], 1)
        self.assertEqual(summary['unexpected_count'], 0)
        self.assertEqual(summary['contradictory_count'], 0)
        self.assertIn('missing_coverage', summary['hold_reasons'])
        self.assertIn('assignment_count_mismatch', summary['hold_reasons'])
        self.assert_no_private_block_names(summary)

    def test_unexpected_block_holds_with_unknown_category(self):
        plan = make_plan((0, 1, 2), (3, 4, 5))
        rogue = 'private-unexpected-sentinel-99'
        obs = {
            'cpu': list(plan['assigned']['cpu']),
            'accelerator': [*plan['assigned']['accelerator'], rogue],
        }
        summary = compare_placement(plan, obs)
        self.assertEqual(summary['status'], 'hold')
        self.assertIsNone(summary['observed_category'])
        self.assertEqual(summary['missing_count'], 0)
        self.assertEqual(summary['unexpected_count'], 1)
        self.assertEqual(summary['contradictory_count'], 0)
        self.assertIn('unexpected_block', summary['hold_reasons'])
        self.assertIn('assignment_count_mismatch', summary['hold_reasons'])
        self.assert_no_private_block_names(summary, extra=(rogue,))

    def test_contradictory_observation_holds_with_unknown_category(self):
        plan = make_plan((0, 1, 2), (3, 4, 5))
        # Block 3 is observed on both CPU and accelerator.
        obs = make_obs((0, 1, 2, 3), (3, 4, 5))
        summary = compare_placement(plan, obs)
        self.assertEqual(summary['status'], 'hold')
        self.assertIsNone(summary['observed_category'])
        self.assertEqual(summary['missing_count'], 0)
        self.assertEqual(summary['unexpected_count'], 0)
        self.assertEqual(summary['contradictory_count'], 1)
        self.assertIn('contradictory_observation', summary['hold_reasons'])
        self.assertIn('assignment_count_mismatch', summary['hold_reasons'])
        self.assert_no_private_block_names(summary)

    def test_category_mismatch_holds(self):
        plan = make_plan((0, 1, 2), (3, 4, 5))
        obs = make_obs((0, 1, 2, 3, 4, 5), ())
        summary = compare_placement(plan, obs)
        self.assertEqual(summary['status'], 'hold')
        self.assertEqual(summary['configured_category'], 'mixed')
        self.assertEqual(summary['observed_category'], 'cpu')
        self.assertEqual(summary['hold_reasons'], [
            'category_mismatch',
            'assignment_count_mismatch',
            'assignment_set_mismatch',
        ])
        self.assert_no_private_block_names(summary)

    def test_phase_shift_leaving_coarse_category_mixed_holds(self):
        plan = make_plan((0, 1, 2), (3, 4, 5))
        phases = {
            'cold_start': make_obs((0, 1, 2), (3, 4, 5)),
            'steady_state': make_obs((0, 1, 2, 3), (4, 5)),
        }
        summary = compare_phases(plan, phases)
        self.assertEqual(summary['status'], 'hold')
        self.assertEqual(summary['cold_start']['observed_category'], 'mixed')
        self.assertEqual(summary['steady_state']['observed_category'], 'mixed')
        self.assertEqual(summary['cold_start']['status'], 'ready')
        self.assertEqual(summary['steady_state']['status'], 'hold')
        self.assertIn('phase_assignment_change', summary['hold_reasons'])
        self.assertNotIn('phase_category_change', summary['hold_reasons'])
        self.assertEqual(summary['hold_reasons'], [
            'steady_state_assignment_count_mismatch',
            'steady_state_assignment_set_mismatch',
            'phase_assignment_change',
        ])
        self.assert_no_private_block_names(summary)

    def test_phase_same_count_swap_leaving_mixed_holds(self):
        plan = make_plan((0, 1, 2), (3, 4, 5))
        phases = {
            'cold_start': make_obs((0, 1, 2), (3, 4, 5)),
            'steady_state': make_obs((0, 1, 3), (2, 4, 5)),
        }
        summary = compare_phases(plan, phases)
        self.assertEqual(summary['status'], 'hold')
        self.assertEqual(summary['cold_start']['observed_category'], 'mixed')
        self.assertEqual(summary['steady_state']['observed_category'], 'mixed')
        self.assertEqual(summary['hold_reasons'], [
            'steady_state_assignment_set_mismatch',
            'phase_assignment_change',
        ])
        self.assert_no_private_block_names(summary)

    def test_phase_category_change_holds_with_both_change_reasons(self):
        plan = make_plan((0, 1, 2), (3, 4, 5))
        phases = {
            'cold_start': make_obs((0, 1, 2), (3, 4, 5)),
            'steady_state': make_obs((0, 1, 2, 3, 4, 5), ()),
        }
        summary = compare_phases(plan, phases)
        self.assertEqual(summary['status'], 'hold')
        self.assertIn('phase_category_change', summary['hold_reasons'])
        self.assertIn('phase_assignment_change', summary['hold_reasons'])
        self.assert_no_private_block_names(summary)

    def test_server_record_memory_and_headroom_holds_cannot_be_cleared_by_agreement(self):
        plan = make_plan((0, 1, 2), (3, 4, 5))
        matching_phases = {
            'cold_start': make_obs((0, 1, 2), (3, 4, 5)),
            'steady_state': make_obs((0, 1, 2), (3, 4, 5)),
        }
        limits = resource_limits(required_placement='mixed')

        # Ready baseline: both exact offload and server record pass.
        ready_rec = resource_record(configured='partial', observed='mixed')
        ready = compare_with_record(plan, matching_phases, ready_rec, limits)
        self.assertEqual(ready['status'], 'ready')
        self.assertEqual(ready['offload']['status'], 'ready')
        self.assertEqual(ready['server_record']['status'], 'ready')
        self.assertEqual(ready['server_record'], server_record.compare(ready_rec, limits))
        self.assertEqual(ready['hold_reasons'], [])
        self.assert_no_private_block_names(ready)

        # Memory hold: exact offload agreement cannot clear it.
        mem_rec = resource_record(configured='partial', observed='mixed')
        mem_rec['steady_state']['server_ram_bytes'] = limits['max_steady_server_ram_bytes'] + 1
        mem_result = compare_with_record(plan, matching_phases, mem_rec, limits)
        self.assertEqual(mem_result['offload']['status'], 'ready')
        self.assertEqual(mem_result['server_record']['status'], 'hold')
        self.assertEqual(mem_result['status'], 'hold')
        self.assertEqual(mem_result['hold_reasons'], ['insufficient_steady_state_server_ram_bytes'])
        self.assertEqual(mem_result['server_record'], server_record.compare(mem_rec, limits))
        self.assert_no_private_block_names(mem_result)

        # Headroom hold: exact offload agreement cannot clear it.
        head_rec = resource_record(configured='partial', observed='mixed')
        head_rec['steady_state']['available_headroom_bytes'] = (
            limits['min_steady_headroom_bytes'] - 1)
        head_result = compare_with_record(plan, matching_phases, head_rec, limits)
        self.assertEqual(head_result['offload']['status'], 'ready')
        self.assertEqual(head_result['server_record']['status'], 'hold')
        self.assertEqual(head_result['status'], 'hold')
        self.assertEqual(
            head_result['hold_reasons'],
            ['insufficient_steady_state_available_headroom_bytes'],
        )
        self.assertEqual(head_result['server_record'], server_record.compare(head_rec, limits))
        self.assert_no_private_block_names(head_result)

    def test_passing_server_record_cannot_clear_partial_offload_hold(self):
        plan = make_plan((0, 1, 2), (3, 4, 5))
        shifted_phases = {
            'cold_start': make_obs((0, 1, 2, 3), (4, 5)),
            'steady_state': make_obs((0, 1, 2, 3), (4, 5)),
        }
        rec = resource_record(configured='partial', observed='mixed')
        limits = resource_limits(required_placement='mixed')
        result = compare_with_record(plan, shifted_phases, rec, limits)
        self.assertEqual(result['server_record']['status'], 'ready')
        self.assertEqual(result['offload']['status'], 'hold')
        self.assertEqual(result['status'], 'hold')
        self.assertIn('cold_start_assignment_count_mismatch', result['hold_reasons'])
        self.assertIn('steady_state_assignment_count_mismatch', result['hold_reasons'])
        self.assert_no_private_block_names(result)

    def test_invalid_inputs_fail_closed_without_leaking_block_names(self):
        base_plan = make_plan((0, 1, 2), (3, 4, 5))
        base_obs = make_obs((0, 1, 2), (3, 4, 5))

        bad_plans = []
        p = deepcopy(base_plan); p['schema'] = EqualString(SCHEMA); bad_plans.append(p)
        p = deepcopy(base_plan); p['extra'] = 1; bad_plans.append(p)
        p = deepcopy(base_plan); p['blocks'] = []; p['assigned'] = {'cpu': [], 'accelerator': []}; bad_plans.append(p)
        p = deepcopy(base_plan); p['assigned']['cpu'].append(PRIVATE_BLOCKS[3]); bad_plans.append(p)
        p = deepcopy(base_plan); p['assigned']['cpu'].pop(); bad_plans.append(p)
        p = deepcopy(base_plan); p['blocks'][0] = EqualString(PRIVATE_BLOCKS[0]); bad_plans.append(p)
        p = deepcopy(base_plan); p['blocks'].append(PRIVATE_BLOCKS[0]); bad_plans.append(p)

        for bad in bad_plans:
            with self.subTest(bad_plan=True), self.assertRaises(Invalid) as raised:
                compare_placement(bad, base_obs)
            self.assert_no_private_block_names(str(raised.exception))

        bad_obs = []
        o = deepcopy(base_obs); o['extra'] = []; bad_obs.append(o)
        o = deepcopy(base_obs); o['cpu'].append(o['cpu'][0]); bad_obs.append(o)
        o = deepcopy(base_obs); o['cpu'] = 'not-a-list'; bad_obs.append(o)
        o = deepcopy(base_obs); o['cpu'][0] = ''; bad_obs.append(o)

        for bad in bad_obs:
            with self.subTest(bad_obs=True), self.assertRaises(Invalid) as raised:
                compare_placement(base_plan, bad)
            self.assert_no_private_block_names(str(raised.exception))

    def test_determinism_and_no_input_mutation(self):
        plan = make_plan((0, 1, 2), (3, 4, 5))
        phases = {
            'cold_start': make_obs((0, 1, 2), (3, 4, 5)),
            'steady_state': make_obs((0, 1, 3), (2, 4, 5)),
        }
        plan_before = deepcopy(plan)
        phases_before = deepcopy(phases)

        first = compare_phases(plan, phases)
        second = compare_phases(deepcopy(plan), deepcopy(phases))
        self.assertEqual(first, second)

        first['hold_reasons'].append('mutated')
        first['cold_start']['observed_counts']['cpu'] = 999
        self.assertEqual(plan, plan_before)
        self.assertEqual(phases, phases_before)
        self.assertEqual(compare_phases(plan, phases), second)


if __name__ == '__main__':
    unittest.main()
