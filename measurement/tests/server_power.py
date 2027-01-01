"""Optional standalone synthetic power-review fixture for server resource tests.

This module is test-only and never part of the measurement wire schema, journal,
or installed skill. It keeps a configured power ceiling, observed power readings
(average and peak), and an explicit power-throttle indication separate. It reads
no sensors, changes no power settings, and supports no performance conclusions.
"""

from copy import deepcopy

from measurement.schema import require
from measurement.tests import server_record


SCHEMA = 'lab/server-power/1.0.0'
UNIT = 'mw'
FIXTURES = server_record.FIXTURES
PHASES = ('cold_start', 'steady_state')
PHASE_FIELDS = frozenset((
    'configured_ceiling_mw',
    'observed_average_mw',
    'observed_peak_mw',
    'power_throttled',
))
POWER_FIELDS = frozenset(('schema', 'fixture_id', 'cold_start', 'steady_state'))
LIMIT_FIELDS = frozenset(('max_cold_power_mw', 'max_steady_power_mw'))
PHASE_LIMIT = {
    'cold_start': 'max_cold_power_mw',
    'steady_state': 'max_steady_power_mw',
}
MAX_COUNTER = server_record.MAX_COUNTER


def _fields(value, fields):
    require(type(value) is dict and all(type(name) is str for name in value),
            'invalid_fields')
    require(value.keys() == fields, 'invalid_fields')


def _counter(value, nullable=True):
    require((nullable and value is None) or
            (type(value) is int and 0 <= value <= MAX_COUNTER), 'invalid_counter')


def _power_record(power):
    _fields(power, POWER_FIELDS)
    require(type(power['schema']) is str and power['schema'] == SCHEMA,
            'unsupported_schema')
    require(type(power['fixture_id']) is str and power['fixture_id'] in FIXTURES,
            'unexpected_fixture_id')
    for phase in PHASES:
        readings = power[phase]
        _fields(readings, PHASE_FIELDS)
        for name in PHASE_FIELDS - {'power_throttled'}:
            _counter(readings[name])
        require(readings['power_throttled'] is None or
                type(readings['power_throttled']) is bool,
                'invalid_power_throttled')


def _power_limits(power_limits):
    _fields(power_limits, LIMIT_FIELDS)
    for name in LIMIT_FIELDS:
        _counter(power_limits[name], nullable=False)


def _phase_power_reasons(phase, readings, limit):
    reasons = []
    if readings['configured_ceiling_mw'] is None:
        reasons.append(f'missing_{phase}_configured_ceiling_mw')
    average = readings['observed_average_mw']
    if average is None:
        reasons.append(f'missing_{phase}_observed_average_mw')
    peak = readings['observed_peak_mw']
    if peak is None:
        reasons.append(f'missing_{phase}_observed_peak_mw')
    elif peak > limit:
        reasons.append(f'insufficient_{phase}_observed_peak_mw')
    if average is not None and peak is not None and average > peak:
        reasons.append(f'contradictory_{phase}_power_average')
    if readings['power_throttled'] is None:
        reasons.append(f'missing_{phase}_power_throttled')
    return reasons


def _copy_power(power):
    if power is None:
        return None
    return {
        'fixture_id': power['fixture_id'],
        'cold_start': {key: power['cold_start'][key] for key in sorted(PHASE_FIELDS)},
        'steady_state': {key: power['steady_state'][key] for key in sorted(PHASE_FIELDS)},
    }


def _merge_throttling(server_value, power_value):
    if server_value is True or power_value is True:
        return True
    if server_value is False:
        return False
    return None


def compare(record, limits, power, power_limits):
    """Compare synthetic server and power records against operator limits.

    Validates all supplied limits before handling missing records. Feeds explicit
    power-throttle indications through ``server_record.compare`` without erasing
    other throttle observations or unknown readings. Does not mutate inputs.
    """
    server_record._limits(limits)
    _power_limits(power_limits)
    if record is not None:
        server_record._record(record)
    if power is not None:
        _power_record(power)

    if record is None:
        base = server_record.compare(None, limits)
        reasons = list(base['hold_reasons'])
        if power is None:
            reasons.append('power_record_missing')
            causes = None
        else:
            causes = {}
            for phase in PHASES:
                readings = power[phase]
                reasons.extend(_phase_power_reasons(
                    phase, readings, power_limits[PHASE_LIMIT[phase]]))
                if readings['power_throttled'] is True and not limits['allow_throttling']:
                    reasons.append(f'{phase}_throttled')
                causes[phase] = {'server': None, 'power': readings['power_throttled']}
        return {
            'status': 'hold',
            'fixture_id': None,
            'placement': None,
            'cold_start': None,
            'steady_state': None,
            'power': _copy_power(power),
            'throttling_causes': causes,
            'hold_reasons': reasons,
        }

    if power is None:
        base = server_record.compare(record, limits)
        reasons = list(base['hold_reasons'])
        reasons.append('power_record_missing')
        return {
            'status': 'hold',
            'fixture_id': base['fixture_id'],
            'placement': base['placement'],
            'cold_start': base['cold_start'],
            'steady_state': base['steady_state'],
            'power': None,
            'throttling_causes': {
                phase: {'server': record[phase]['throttling'], 'power': None}
                for phase in PHASES
            },
            'hold_reasons': reasons,
        }

    merged = deepcopy(record)
    for phase in PHASES:
        merged[phase]['throttling'] = _merge_throttling(
            record[phase]['throttling'],
            power[phase]['power_throttled'],
        )

    base = server_record.compare(merged, limits)
    reasons = list(base['hold_reasons'])
    if power['fixture_id'] != record['fixture_id']:
        reasons.append('power_fixture_mismatch')
    for phase in PHASES:
        readings = power[phase]
        reasons.extend(_phase_power_reasons(
            phase, readings, power_limits[PHASE_LIMIT[phase]]))
        if record[phase]['throttling'] is None and readings['power_throttled'] is True:
            reasons.append(f'missing_{phase}_throttling')

    return {
        'status': 'hold' if reasons else 'ready',
        'fixture_id': base['fixture_id'],
        'placement': base['placement'],
        'cold_start': base['cold_start'],
        'steady_state': base['steady_state'],
        'power': _copy_power(power),
        'throttling_causes': {
            phase: {
                'server': record[phase]['throttling'],
                'power': power[phase]['power_throttled'],
            }
            for phase in PHASES
        },
        'hold_reasons': reasons,
    }
