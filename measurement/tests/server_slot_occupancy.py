"""Fixture-only slot occupancy adapter for ScriptedService; no service or host access.

Reconciles separate synthetic observations of slot ownership and activity with
the wrapped ScriptedService aggregate state at preflight, completion, and
operator recheck. Request identifiers are validated and immediately redacted to
an occupancy boolean so they never appear in returned records, reasons, or
history.
"""

from measurement.tests.test_server_recovery import observation_matches


POINTS = ('preflight', 'completion', 'operator')
OWNER_FIELDS = frozenset(('start_generation', 'slot_count', 'owner_request_id'))
ACTIVITY_FIELDS = frozenset(('start_generation', 'slot_count', 'active'))
EXPECTED_SLOT_COUNT = 1
MISSING = object()


def _parse_owner_observation(observation):
    """Validate and redact an owner observation without retaining request IDs."""
    if observation is MISSING or observation is None:
        return 'missing', None
    if type(observation) is not dict or any(type(key) is not str for key in observation):
        return 'invalid', None
    if observation.keys() != OWNER_FIELDS:
        return 'invalid', None
    generation = observation['start_generation']
    slot_count = observation['slot_count']
    owner_id = observation['owner_request_id']
    if type(generation) is not int or generation < 0:
        return 'invalid', None
    if type(slot_count) is not int or slot_count < 0:
        return 'invalid', None
    if owner_id is not None and (type(owner_id) is not str or not owner_id.strip()):
        return 'invalid', None
    return 'ok', {
        'start_generation': generation,
        'slot_count': slot_count,
        'occupied': owner_id is not None,
    }


def _parse_activity_observation(observation):
    """Validate an activity observation without numeric or string coercion."""
    if observation is MISSING or observation is None:
        return 'missing', None
    if type(observation) is not dict or any(type(key) is not str for key in observation):
        return 'invalid', None
    if observation.keys() != ACTIVITY_FIELDS:
        return 'invalid', None
    generation = observation['start_generation']
    slot_count = observation['slot_count']
    active = observation['active']
    if type(generation) is not int or generation < 0:
        return 'invalid', None
    if type(slot_count) is not int or slot_count < 0:
        return 'invalid', None
    if type(active) is not bool:
        return 'invalid', None
    return 'ok', {
        'start_generation': generation,
        'slot_count': slot_count,
        'active': active,
    }


def _is_busy_only_aggregate(aggregate, expected):
    """Return True only when aggregate matches expected except idle is False."""
    if type(aggregate) is not dict or any(type(key) is not str for key in aggregate):
        return False
    if aggregate.keys() != expected.keys():
        return False
    busy = dict(expected)
    busy['idle'] = False
    return observation_matches(aggregate, busy)


class SlotOccupancyAdapter:
    """Wrap ScriptedService with per-point slot ownership and activity checks.

    A matching slot_count never resolves disagreement between aggregate status
    and slot observations. No retries, host clocks, services, or production
    schema changes are used here.
    """

    MISSING = MISSING

    def __init__(
        self,
        service,
        *,
        preflight_owner=MISSING,
        preflight_activity=MISSING,
        completion_owner=MISSING,
        completion_activity=MISSING,
        operator_owner=MISSING,
        operator_activity=MISSING,
    ):
        self.service = service
        self._owner = {
            'preflight': _parse_owner_observation(preflight_owner),
            'completion': _parse_owner_observation(completion_owner),
            'operator': _parse_owner_observation(operator_owner),
        }
        self._activity = {
            'preflight': _parse_activity_observation(preflight_activity),
            'completion': _parse_activity_observation(completion_activity),
            'operator': _parse_activity_observation(operator_activity),
        }
        self._last_result = None

    def __repr__(self):
        return (
            f'SlotOccupancyAdapter(requests={self.service.requests!r}, '
            f'original_lost={self.service.original_lost!r})'
        )

    @property
    def EXPECTED(self):
        return self.service.EXPECTED

    @property
    def INVALID(self):
        return self.service.INVALID

    @property
    def record(self):
        return self.service.record

    @property
    def completion_record(self):
        return self.service.completion_record

    @property
    def operator_limits(self):
        return self.service.operator_limits

    @property
    def requests(self):
        return self.service.requests

    @property
    def history(self):
        return self.service.history

    @property
    def original_lost(self):
        return self.service.original_lost

    @property
    def last_result(self):
        return None if self._last_result is None else dict(self._last_result)

    def _raw_aggregate(self, point):
        """Return the underlying synthetic aggregate dict when ScriptedService masks it as INVALID."""
        if point not in POINTS:
            return None
        observations = getattr(self.service, 'observations', None)
        if type(observations) is dict and point in observations:
            raw = observations[point]
            if raw is not self.service.MISSING:
                return raw
        return getattr(self.service, 'state', None)

    def _check_slot_parsed(self, point, aggregate, owner_entry, activity_entry):
        expected = self.service.EXPECTED
        expected_gen = expected['start_generation']
        owner_status, owner = owner_entry
        activity_status, activity = activity_entry

        if aggregate is None:
            return 'missing_status'
        if not observation_matches(aggregate, expected):
            candidate = self._raw_aggregate(point) if aggregate is self.service.INVALID else aggregate
            if (
                _is_busy_only_aggregate(candidate, expected)
                and owner_status == 'ok'
                and activity_status == 'ok'
                and owner['start_generation'] == expected_gen
                and activity['start_generation'] == expected_gen
                and owner['slot_count'] == EXPECTED_SLOT_COUNT
                and activity['slot_count'] == EXPECTED_SLOT_COUNT
                and not owner['occupied']
                and not activity['active']
            ):
                return 'slot_free_while_busy'
            return 'state_mismatch'

        if owner_status == 'missing':
            return 'missing_slot_owner'
        if owner_status == 'invalid':
            return 'invalid_slot_owner'
        if owner['start_generation'] != expected_gen:
            return 'slot_owner_generation_mismatch'
        if owner['slot_count'] != EXPECTED_SLOT_COUNT:
            return 'slot_owner_count_mismatch'

        if activity_status == 'missing':
            return 'missing_slot_activity'
        if activity_status == 'invalid':
            return 'invalid_slot_activity'
        if activity['start_generation'] != expected_gen:
            return 'slot_activity_generation_mismatch'
        if activity['slot_count'] != EXPECTED_SLOT_COUNT:
            return 'slot_activity_count_mismatch'

        if owner['occupied'] and activity['active']:
            return 'slot_occupied_while_idle'
        if owner['occupied'] and not activity['active']:
            return 'slot_reserved_while_idle'
        if not owner['occupied'] and activity['active']:
            return 'slot_active_without_owner'
        return None

    def observe(self, point):
        aggregate = self.service.observe(point)
        if aggregate is None:
            return None
        if point not in POINTS:
            return self.service.INVALID
        if self._check_slot_parsed(point, aggregate, self._owner[point], self._activity[point]) is not None:
            return self.service.INVALID
        return dict(aggregate)

    def preflight(self):
        aggregate = self.service.observe('preflight')
        reason = self._check_slot_parsed(
            'preflight', aggregate, self._owner['preflight'], self._activity['preflight'])
        if reason is not None:
            return reason
        return self.service.preflight()

    def request(self, *, interrupt=False, restart_during=False, change_during=None):
        aggregate_before = self.service.observe('preflight')
        reason = self._check_slot_parsed(
            'preflight', aggregate_before, self._owner['preflight'], self._activity['preflight'])
        if reason is not None:
            result = {'status': 'hold', 'reason': reason}
            self._last_result = dict(result)
            return result

        result = self.service.request(
            interrupt=interrupt,
            restart_during=restart_during,
            change_during=change_during,
        )
        if result['status'] != 'complete':
            if result['status'] == 'held_completion_state':
                aggregate_after = self.service.observe('completion')
                completion_reason = self._check_slot_parsed(
                    'completion', aggregate_after, self._owner['completion'], self._activity['completion'])
                if completion_reason == 'slot_free_while_busy':
                    result = {'status': 'held_completion_slot', 'reason': completion_reason}
            self._last_result = dict(result)
            return result

        aggregate_after = self.service.observe('completion')
        completion_reason = self._check_slot_parsed(
            'completion', aggregate_after, self._owner['completion'], self._activity['completion'])
        if completion_reason is not None:
            result = {'status': 'held_completion_slot', 'reason': completion_reason}
        self._last_result = dict(result)
        return result

    def operator_recheck(self, *, owner=MISSING, activity=MISSING):
        """Confirm recovery on the idle original without altering the held result."""
        if self.service.original_lost:
            return False
        owner_entry = (self._owner['operator'] if owner is MISSING
                       else _parse_owner_observation(owner))
        activity_entry = (self._activity['operator'] if activity is MISSING
                          else _parse_activity_observation(activity))
        aggregate = self.service.observe('operator')
        if self._check_slot_parsed('operator', aggregate, owner_entry, activity_entry) is not None:
            return False
        return self.service.operator_recheck()

    def current_role_binding(self):
        return self.service.current_role_binding()
