"""Synthetic per-accelerator memory checks; no hardware is involved."""

import unittest

from measurement.tests.server_device_memory import compare
from measurement.tests.test_server_record import limits, record


def accelerator_observations(cold=(10, 10), steady=(10, 10), order=(0, 1)):
    """Build simultaneous snapshots for two synthetic slots."""
    return {
        'declared_slots': [0, 1],
        'ceilings_bytes': {0: 10, 1: 10},
        'cold_start': {
            'simultaneous': True,
            'readings_bytes': dict(zip(order, cold)),
        },
        'steady_state': {
            'simultaneous': True,
            'readings_bytes': dict(zip(order, steady)),
        },
    }


def matching_record(cold=20, steady=20):
    sample = record()
    sample['cold_start']['accelerator_memory_bytes'] = cold
    sample['steady_state']['accelerator_memory_bytes'] = steady
    return sample


class ServerDeviceMemoryTests(unittest.TestCase):
    def test_same_aggregate_can_fit_or_breach_one_slot(self):
        fitting = compare(matching_record(), limits(),
                          accelerator_observations((10, 10), (10, 10)),
                          require_per_slot=True)
        breached = compare(matching_record(), limits(),
                           accelerator_observations((11, 9), (10, 10)),
                           require_per_slot=True)
        self.assertEqual(fitting['status'], 'ready')
        self.assertEqual(fitting['per_slot']['status'], 'ready')
        self.assertEqual(breached['status'], 'hold')
        self.assertEqual(breached['per_slot']['status'], 'hold')
        self.assertIn('accelerator_slot_cold_start_ceiling_exceeded',
                      breached['hold_reasons'])
        self.assertEqual(fitting['cold_start']['accelerator_memory_bytes'],
                         breached['cold_start']['accelerator_memory_bytes'])

    def test_exact_fit_and_one_byte_excess_in_each_phase(self):
        exact = compare(matching_record(), limits(),
                        accelerator_observations((10, 10), (10, 10)),
                        require_per_slot=True)
        cold_excess = compare(matching_record(), limits(),
                              accelerator_observations((11, 9), (10, 10)),
                              require_per_slot=True)
        steady_excess = compare(matching_record(), limits(),
                                accelerator_observations((10, 10), (11, 9)),
                                require_per_slot=True)
        self.assertEqual(exact['status'], 'ready')
        self.assertIn('accelerator_slot_cold_start_ceiling_exceeded',
                      cold_excess['hold_reasons'])
        self.assertIn('accelerator_slot_steady_state_ceiling_exceeded',
                      steady_excess['hold_reasons'])

    def test_slot_order_does_not_change_result(self):
        first = compare(matching_record(), limits(),
                        accelerator_observations((11, 9), (10, 10)),
                        require_per_slot=True)
        reordered = compare(matching_record(), limits(),
                            accelerator_observations((9, 11), (10, 10), order=(1, 0)),
                            require_per_slot=True)
        self.assertEqual(first, reordered)

    def test_missing_or_duplicate_slots_and_unknown_values_hold(self):
        missing = accelerator_observations()
        missing['cold_start']['readings_bytes'].pop(1)
        duplicate = accelerator_observations()
        duplicate['declared_slots'] = [0, 0]
        unknown = accelerator_observations()
        unknown['steady_state']['readings_bytes'][0] = None
        for observations in (missing, duplicate, unknown):
            with self.subTest(observations=observations):
                result = compare(matching_record(), limits(), observations,
                                 require_per_slot=True)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['per_slot']['status'], 'hold')

    def test_totals_must_match_aggregate_and_snapshots_must_be_simultaneous(self):
        inconsistent = accelerator_observations((9, 10), (10, 10))
        nonsimultaneous = accelerator_observations()
        nonsimultaneous['steady_state']['simultaneous'] = False
        for observations in (inconsistent, nonsimultaneous):
            result = compare(matching_record(), limits(), observations,
                             require_per_slot=True)
            self.assertEqual(result['status'], 'hold')

    def test_malformed_counters_are_rejected(self):
        for bad in (True, -1, 2**64, 1.5, '10'):
            observations = accelerator_observations()
            observations['cold_start']['readings_bytes'][0] = bad
            with self.subTest(value=bad):
                result = compare(matching_record(), limits(), observations,
                                 require_per_slot=True)
                self.assertEqual(result['status'], 'hold')
                self.assertIn('accelerator_slot_cold_start_invalid_counter',
                              result['hold_reasons'])

    def test_absent_observations_hold_only_when_requested(self):
        optional = compare(matching_record(), limits())
        required = compare(matching_record(), limits(), require_per_slot=True)
        self.assertEqual(optional['status'], 'ready')
        self.assertEqual(optional['per_slot']['status'], 'not_requested')
        self.assertEqual(required['status'], 'hold')
        self.assertIn('accelerator_slot_evidence_missing', required['hold_reasons'])

    def test_existing_holds_are_preserved_and_placement_stays_separate(self):
        sample = matching_record()
        sample['placement']['configured'] = 'full'
        sample['placement']['observed'] = 'cpu'
        sample['cold_start']['storage_write_bytes'] = None
        result = compare(sample, limits(), accelerator_observations(),
                         require_per_slot=True)
        self.assertEqual(result['placement'], {'configured': 'full', 'observed': 'cpu'})
        self.assertIn('missing_cold_start_storage_write_bytes', result['hold_reasons'])
        self.assertIn('contradictory_placement', result['hold_reasons'])
        self.assertEqual(result['per_slot']['status'], 'ready')

    def test_summary_excludes_slot_keys_ceilings_and_private_inputs(self):
        observations = accelerator_observations()
        observations['private_input'] = 'do-not-copy'
        result = compare(matching_record(), limits(), observations,
                         require_per_slot=True)
        rendered = repr(result)
        self.assertNotIn('private_input', rendered)
        self.assertNotIn('do-not-copy', rendered)
        self.assertNotIn('ceilings_bytes', rendered)
        self.assertNotIn('readings_bytes', rendered)
        self.assertNotIn('device-serial', rendered)
        self.assertEqual(result['per_slot']['status'], 'hold')


if __name__ == '__main__':
    unittest.main()
