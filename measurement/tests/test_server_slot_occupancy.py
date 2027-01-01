"""Synthetic slot-occupancy reconciliation tests around ScriptedService."""

import unittest

from measurement.tests.server_slot_occupancy import SlotOccupancyAdapter
from measurement.tests.test_server_recovery import (
    EqualString,
    ScriptedService,
    choose_baseline_only,
    choose_control_first,
    server_record,
)


PRIVATE_REQ = 'private-req-id-9f8e7d6c'
_UNSET = object()


def owner_obs(*, start_generation=1, slot_count=1, owner_request_id=None):
    return {
        'start_generation': start_generation,
        'slot_count': slot_count,
        'owner_request_id': owner_request_id,
    }


def activity_obs(*, start_generation=1, slot_count=1, active=False):
    return {
        'start_generation': start_generation,
        'slot_count': slot_count,
        'active': active,
    }


def make_adapter(
    *,
    service=None,
    preflight_owner=_UNSET,
    preflight_activity=_UNSET,
    completion_owner=_UNSET,
    completion_activity=_UNSET,
    operator_owner=_UNSET,
    operator_activity=_UNSET,
):
    if service is None:
        service = ScriptedService()
    return SlotOccupancyAdapter(
        service,
        preflight_owner=owner_obs() if preflight_owner is _UNSET else preflight_owner,
        preflight_activity=activity_obs() if preflight_activity is _UNSET else preflight_activity,
        completion_owner=owner_obs() if completion_owner is _UNSET else completion_owner,
        completion_activity=activity_obs() if completion_activity is _UNSET else completion_activity,
        operator_owner=owner_obs() if operator_owner is _UNSET else operator_owner,
        operator_activity=activity_obs() if operator_activity is _UNSET else operator_activity,
    )


def capacity_pair_with_control_adapter(control_adapter):
    candidate = ScriptedService(record=server_record(
        memory=1_000_000_000, fixture_id='synthetic-candidate'))
    return control_adapter, candidate


def control_service(memory=1_000_000_000, **kwargs):
    return ScriptedService(
        record=server_record(memory=memory, fixture_id='synthetic-control'),
        **kwargs,
    )


class ServerSlotOccupancyTests(unittest.TestCase):
    def assert_no_private_id(self, value):
        self.assertNotIn(PRIVATE_REQ, repr(value))

    def test_reconciled_free_inactive_slot_completes_once(self):
        adapter = make_adapter()
        self.assertIsNone(adapter.preflight())
        result = adapter.request()
        self.assertEqual(result, {'status': 'complete'})
        self.assertEqual(adapter.last_result, {'status': 'complete'})
        self.assertEqual(adapter.requests, 1)
        self.assertEqual(adapter.history, ['dispatch'])
        self.assertTrue(adapter.operator_recheck())

    def test_disagreement_cases_hold_at_preflight_with_zero_requests(self):
        busy = dict(ScriptedService.EXPECTED, idle=False)
        cases = (
            ('occupied_while_idle',
             ScriptedService(),
             owner_obs(slot_count=1, owner_request_id=PRIVATE_REQ),
             activity_obs(slot_count=1, active=True),
             'slot_occupied_while_idle'),
            ('reserved_before_execution',
             ScriptedService(),
             owner_obs(slot_count=1, owner_request_id=PRIVATE_REQ),
             activity_obs(slot_count=1, active=False),
             'slot_reserved_while_idle'),
            ('active_without_owner',
             ScriptedService(),
             owner_obs(slot_count=1, owner_request_id=None),
             activity_obs(slot_count=1, active=True),
             'slot_active_without_owner'),
            ('free_while_busy',
             ScriptedService(preflight_observation=busy),
             owner_obs(slot_count=1, owner_request_id=None),
             activity_obs(slot_count=1, active=False),
             'slot_free_while_busy'),
            ('missing_owner',
             ScriptedService(),
             SlotOccupancyAdapter.MISSING,
             activity_obs(slot_count=1, active=False),
             'missing_slot_owner'),
            ('missing_activity',
             ScriptedService(),
             owner_obs(slot_count=1, owner_request_id=None),
             SlotOccupancyAdapter.MISSING,
             'missing_slot_activity'),
            ('replacement_generation_owner',
             ScriptedService(),
             owner_obs(start_generation=2, slot_count=1, owner_request_id=None),
             activity_obs(start_generation=1, slot_count=1, active=False),
             'slot_owner_generation_mismatch'),
            ('replacement_generation_activity',
             ScriptedService(),
             owner_obs(start_generation=1, slot_count=1, owner_request_id=None),
             activity_obs(start_generation=2, slot_count=1, active=False),
             'slot_activity_generation_mismatch'),
            ('owner_slot_count_mismatch',
             ScriptedService(),
             owner_obs(start_generation=1, slot_count=2, owner_request_id=None),
             activity_obs(start_generation=1, slot_count=1, active=False),
             'slot_owner_count_mismatch'),
            ('activity_slot_count_mismatch',
             ScriptedService(),
             owner_obs(start_generation=1, slot_count=1, owner_request_id=None),
             activity_obs(start_generation=1, slot_count=0, active=False),
             'slot_activity_count_mismatch'),
        )
        for name, service, preflight_owner, preflight_activity, expected_reason in cases:
            with self.subTest(case=name):
                adapter = make_adapter(
                    service=service,
                    preflight_owner=preflight_owner,
                    preflight_activity=preflight_activity,
                )
                result = adapter.request()
                self.assertEqual(result, {'status': 'hold', 'reason': expected_reason})
                self.assertEqual(adapter.last_result, result)
                self.assertEqual(adapter.requests, 0)
                self.assertEqual(adapter.history, [])
                self.assert_no_private_id(result)
                self.assert_no_private_id(adapter)
                self.assert_no_private_id(adapter.history)

    def test_disagreement_cases_hold_at_completion_with_one_request(self):
        busy = dict(ScriptedService.EXPECTED, idle=False)
        cases = (
            ('occupied_while_idle',
             ScriptedService(),
             owner_obs(slot_count=1, owner_request_id=PRIVATE_REQ),
             activity_obs(slot_count=1, active=True),
             'slot_occupied_while_idle'),
            ('reserved_before_execution',
             ScriptedService(),
             owner_obs(slot_count=1, owner_request_id=PRIVATE_REQ),
             activity_obs(slot_count=1, active=False),
             'slot_reserved_while_idle'),
            ('active_without_owner',
             ScriptedService(),
             owner_obs(slot_count=1, owner_request_id=None),
             activity_obs(slot_count=1, active=True),
             'slot_active_without_owner'),
            ('free_while_busy',
             ScriptedService(completion_observation=busy),
             owner_obs(slot_count=1, owner_request_id=None),
             activity_obs(slot_count=1, active=False),
             'slot_free_while_busy'),
            ('missing_owner',
             ScriptedService(),
             SlotOccupancyAdapter.MISSING,
             activity_obs(slot_count=1, active=False),
             'missing_slot_owner'),
            ('missing_activity',
             ScriptedService(),
             owner_obs(slot_count=1, owner_request_id=None),
             SlotOccupancyAdapter.MISSING,
             'missing_slot_activity'),
            ('replacement_generation_owner',
             ScriptedService(),
             owner_obs(start_generation=2, slot_count=1, owner_request_id=None),
             activity_obs(start_generation=1, slot_count=1, active=False),
             'slot_owner_generation_mismatch'),
            ('replacement_generation_activity',
             ScriptedService(),
             owner_obs(start_generation=1, slot_count=1, owner_request_id=None),
             activity_obs(start_generation=2, slot_count=1, active=False),
             'slot_activity_generation_mismatch'),
        )
        for name, service, comp_owner, comp_activity, expected_reason in cases:
            with self.subTest(case=name):
                adapter = make_adapter(
                    service=service,
                    completion_owner=comp_owner,
                    completion_activity=comp_activity,
                )
                result = adapter.request()
                self.assertEqual(
                    result,
                    {'status': 'held_completion_slot', 'reason': expected_reason},
                )
                self.assertEqual(adapter.last_result, result)
                self.assertEqual(adapter.requests, 1)
                self.assertEqual(adapter.history, ['dispatch'])
                self.assert_no_private_id(result)
                self.assert_no_private_id(adapter)
                self.assert_no_private_id(adapter.history)

    def test_explicit_none_and_malformed_observations_hold_without_dispatch(self):
        equal_owner_key = owner_obs()
        equal_owner_key[EqualString('owner_request_id')] = equal_owner_key.pop('owner_request_id')
        bad_owners = (
            None,
            'not-a-dict',
            dict(owner_obs(), extra='nope'),
            {'start_generation': 1, 'slot_count': 1},
            equal_owner_key,
            owner_obs(start_generation=True),
            owner_obs(slot_count=True),
            owner_obs(owner_request_id=''),
            owner_obs(owner_request_id='   '),
            owner_obs(owner_request_id=EqualString(PRIVATE_REQ)),
            owner_obs(owner_request_id=123),
        )
        for bad in bad_owners:
            with self.subTest(owner=bad):
                adapter = make_adapter(preflight_owner=bad)
                result = adapter.request()
                expected = 'missing_slot_owner' if bad is None else 'invalid_slot_owner'
                self.assertEqual(result, {'status': 'hold', 'reason': expected})
                self.assertEqual(adapter.requests, 0)
                self.assert_no_private_id(result)
                self.assert_no_private_id(adapter)

        bad_activities = (
            None,
            'not-a-dict',
            dict(activity_obs(), extra='nope'),
            {'start_generation': 1, 'slot_count': 1},
            activity_obs(start_generation=True),
            activity_obs(slot_count=True),
            activity_obs(active=0),
            activity_obs(active=1),
        )
        for bad in bad_activities:
            with self.subTest(activity=bad):
                adapter = make_adapter(preflight_activity=bad)
                result = adapter.request()
                expected = 'missing_slot_activity' if bad is None else 'invalid_slot_activity'
                self.assertEqual(result, {'status': 'hold', 'reason': expected})
                self.assertEqual(adapter.requests, 0)

    def test_matching_slot_count_does_not_resolve_busy_aggregate_disagreement(self):
        busy = dict(ScriptedService.EXPECTED, idle=False)
        adapter = make_adapter(
            service=ScriptedService(preflight_observation=busy),
            preflight_owner=owner_obs(slot_count=1, owner_request_id=None),
            preflight_activity=activity_obs(slot_count=1, active=False),
        )
        self.assertEqual(adapter.preflight(), 'slot_free_while_busy')
        self.assertEqual(adapter.request(), {'status': 'hold', 'reason': 'slot_free_while_busy'})
        self.assertEqual(adapter.requests, 0)

    def test_operator_recheck_rejects_disagreement_and_replacement_generation(self):
        busy = dict(ScriptedService.EXPECTED, idle=False)
        cases = (
            ('occupied_while_idle',
             ScriptedService(),
             owner_obs(owner_request_id=PRIVATE_REQ),
             activity_obs(active=True)),
            ('reserved_before_execution',
             ScriptedService(),
             owner_obs(owner_request_id=PRIVATE_REQ),
             activity_obs(active=False)),
            ('active_without_owner',
             ScriptedService(),
             owner_obs(owner_request_id=None),
             activity_obs(active=True)),
            ('free_while_busy',
             ScriptedService(operator_observation=busy),
             owner_obs(owner_request_id=None),
             activity_obs(active=False)),
            ('missing_owner',
             ScriptedService(),
             SlotOccupancyAdapter.MISSING,
             activity_obs(active=False)),
            ('missing_activity',
             ScriptedService(),
             owner_obs(owner_request_id=None),
             SlotOccupancyAdapter.MISSING),
            ('replacement_generation_owner',
             ScriptedService(),
             owner_obs(start_generation=2, owner_request_id=None),
             activity_obs(start_generation=1, active=False)),
            ('replacement_generation_activity',
             ScriptedService(),
             owner_obs(start_generation=1, owner_request_id=None),
             activity_obs(start_generation=2, active=False)),
        )
        for name, service, op_owner, op_activity in cases:
            with self.subTest(case=name):
                adapter = make_adapter(
                    service=service,
                    operator_owner=op_owner,
                    operator_activity=op_activity,
                )
                self.assertFalse(adapter.operator_recheck())
                self.assertIs(adapter.observe('operator'), service.INVALID)

    def test_held_control_prevents_candidate_work_in_capacity_helpers(self):
        for helper in (choose_baseline_only, choose_control_first):
            with self.subTest(helper=helper.__name__, stage='preflight'):
                control = make_adapter(
                    service=control_service(),
                    preflight_owner=owner_obs(owner_request_id=PRIVATE_REQ),
                    preflight_activity=activity_obs(active=True),
                )
                control, candidate = capacity_pair_with_control_adapter(control)
                decision = helper(control, candidate, budget=4_000_000_000)
                self.assertEqual(decision['decision'], 'hold')
                self.assertEqual(decision['reason'], 'control_not_ready:slot_occupied_while_idle')
                self.assertEqual(control.requests, 0)
                self.assertEqual(candidate.requests, 0)
                self.assertEqual(decision['history'], [])
                self.assert_no_private_id(decision)

            with self.subTest(helper=helper.__name__, stage='completion'):
                control = make_adapter(
                    service=control_service(),
                    completion_owner=owner_obs(owner_request_id=PRIVATE_REQ),
                    completion_activity=activity_obs(active=True),
                )
                control, candidate = capacity_pair_with_control_adapter(control)
                decision = helper(control, candidate, budget=4_000_000_000)
                self.assertEqual(decision['decision'], 'hold')
                self.assertEqual(decision['reason'], 'control_request_held:held_completion_slot')
                self.assertEqual(control.requests, 1)
                self.assertEqual(candidate.requests, 0)
                self.assertEqual(len(decision['history']), 1)
                self.assert_no_private_id(decision)

        # In choose_baseline_only, a conflicting post-candidate operator reading also holds.
        control = make_adapter(
            service=control_service(),
            operator_owner=owner_obs(owner_request_id=PRIVATE_REQ),
            operator_activity=activity_obs(active=True),
        )
        control, candidate = capacity_pair_with_control_adapter(control)
        decision = choose_baseline_only(control, candidate, budget=4_000_000_000)
        self.assertEqual(decision['decision'], 'hold')
        self.assertEqual(decision['reason'], 'control_state_changed_after_candidate')
        self.assertEqual(control.requests, 1)
        self.assertEqual(candidate.requests, 1)
        self.assert_no_private_id(decision)

    def test_operator_confirms_recovery_after_interruption_without_changing_held_result(self):
        # Supply an idle aggregate reading on the original generation for the
        # later operator recheck; the initial operator slot observation is still occupied.
        service = ScriptedService(operator_observation=dict(ScriptedService.EXPECTED))
        adapter = make_adapter(
            service=service,
            operator_owner=owner_obs(owner_request_id=PRIVATE_REQ),
            operator_activity=activity_obs(active=True),
        )
        held = adapter.request(interrupt=True)
        self.assertEqual(held, {'status': 'held_interrupted'})
        self.assertEqual(adapter.last_result, {'status': 'held_interrupted'})
        self.assertEqual(adapter.requests, 1)
        self.assertEqual(adapter.history, ['dispatch'])

        # Still occupied on first operator recheck.
        self.assertFalse(adapter.operator_recheck())
        self.assertEqual(adapter.last_result, {'status': 'held_interrupted'})

        # Later operator observation sees a free, inactive slot on the idle original.
        self.assertTrue(adapter.operator_recheck(
            owner=owner_obs(start_generation=1, slot_count=1, owner_request_id=None),
            activity=activity_obs(start_generation=1, slot_count=1, active=False),
        ))
        # Held result and request count remain unchanged (no retries).
        self.assertEqual(adapter.last_result, {'status': 'held_interrupted'})
        self.assertEqual(adapter.requests, 1)
        self.assertEqual(adapter.history, ['dispatch'])
        self.assert_no_private_id(adapter)

    def test_operator_cannot_confirm_recovery_after_restart_loss(self):
        service = ScriptedService(operator_observation=dict(ScriptedService.EXPECTED))
        adapter = make_adapter(service=service)
        result = adapter.request(restart_during=True)
        self.assertEqual(result, {'status': 'held_completion_state'})
        self.assertTrue(adapter.original_lost)
        self.assertFalse(adapter.operator_recheck(
            owner=owner_obs(start_generation=1, slot_count=1, owner_request_id=None),
            activity=activity_obs(start_generation=1, slot_count=1, active=False),
        ))
        self.assertEqual(adapter.last_result, {'status': 'held_completion_state'})
        self.assertEqual(adapter.requests, 1)

    def test_caller_mutation_after_init_does_not_alter_recorded_observations(self):
        pre_owner = owner_obs(owner_request_id=PRIVATE_REQ)
        pre_activity = activity_obs(active=True)
        adapter = make_adapter(
            preflight_owner=pre_owner,
            preflight_activity=pre_activity,
        )
        pre_owner['owner_request_id'] = None
        pre_activity['active'] = False
        result = adapter.request()
        self.assertEqual(result, {'status': 'hold', 'reason': 'slot_occupied_while_idle'})
        self.assertEqual(adapter.requests, 0)
        self.assert_no_private_id(result)


if __name__ == '__main__':
    unittest.main()
