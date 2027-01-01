"""Standalone synthetic fixture for interpreting server storage accounting layers.

Selects supplied phase totals for one explicit operator-chosen accounting layer
before calling ``measurement.tests.server_record.compare``. Never adds across
layers, substitutes whole-device totals, derives intervals, mutates inputs, or
performs live I/O, dispatch, or promotion.
"""
from copy import deepcopy

from measurement.schema import Invalid, require
from measurement.tests.server_record import MAX_COUNTER


LAYERS = frozenset(('server_request', 'filesystem_cache', 'device'))
DIRECTIONS = frozenset(('read', 'write'))
PHASES = frozenset(('cold_start', 'steady_state'))
SCOPES = frozenset(('synthetic_server', 'whole_device'))
OBSERVATION_FIELDS = frozenset(('phase', 'layer', 'direction', 'scope', 'bytes'))


def _validate_enum(value, allowed, reason):
    require(type(value) is str and value in allowed, reason)


def _validate_counter(value):
    require(value is None or (type(value) is int and 0 <= value <= MAX_COUNTER),
            'invalid_counter')


def _validate_observation(entry):
    require(type(entry) is dict and all(type(name) is str for name in entry),
            'invalid_fields')
    require(entry.keys() == OBSERVATION_FIELDS, 'invalid_fields')
    _validate_enum(entry['phase'], PHASES, 'invalid_phase')
    _validate_enum(entry['layer'], LAYERS, 'invalid_accounting_layer')
    _validate_enum(entry['direction'], DIRECTIONS, 'invalid_direction')
    _validate_enum(entry['scope'], SCOPES, 'invalid_scope')
    _validate_counter(entry['bytes'])


def select_phase_totals(observations, layer):
    """Return supplied cold and steady storage totals for one explicit layer.

    Only observations with ``scope == 'synthetic_server'`` and the chosen
    ``layer`` are considered. Missing or ambiguous (multiple matching) entries
    yield ``None`` rather than zero, a cross-layer sum, or a whole-device total.
    """
    _validate_enum(layer, LAYERS, 'invalid_accounting_layer')
    require(type(observations) is list, 'invalid_observations')
    for entry in observations:
        _validate_observation(entry)

    totals = {
        'accounting_layer': layer,
        'cold_start': {'storage_read_bytes': None, 'storage_write_bytes': None},
        'steady_state': {'storage_read_bytes': None, 'storage_write_bytes': None},
    }
    for phase in ('cold_start', 'steady_state'):
        for direction, field in (('read', 'storage_read_bytes'),
                                 ('write', 'storage_write_bytes')):
            matches = [
                entry['bytes'] for entry in observations
                if (entry['phase'] == phase
                    and entry['direction'] == direction
                    and entry['layer'] == layer
                    and entry['scope'] == 'synthetic_server')
            ]
            if len(matches) == 1:
                totals[phase][field] = matches[0]
            else:
                totals[phase][field] = None
    return totals


def apply_storage_layer(record, observations, layer):
    """Return a copy of ``record`` with storage totals filled for ``layer``.

    Validates ``layer`` and all ``observations`` before returning. If ``record``
    is ``None``, returns ``None`` so ``server_record.compare`` holds for missing
    server evidence. Never mutates ``record`` or ``observations``.
    """
    totals = select_phase_totals(observations, layer)
    if record is None:
        return None
    require(type(record) is dict, 'invalid_record')
    for phase in ('cold_start', 'steady_state'):
        require(phase in record and type(record[phase]) is dict, 'invalid_record')
    updated = deepcopy(record)
    for phase in ('cold_start', 'steady_state'):
        updated[phase]['storage_read_bytes'] = totals[phase]['storage_read_bytes']
        updated[phase]['storage_write_bytes'] = totals[phase]['storage_write_bytes']
    return updated


def logical_reads_zero_device_fixture():
    """Synthetic observations where logical/cache reads hit with zero device I/O."""
    return [
        {'phase': 'cold_start', 'layer': 'server_request', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 67_108_864},
        {'phase': 'cold_start', 'layer': 'filesystem_cache', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 67_108_864},
        {'phase': 'cold_start', 'layer': 'device', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'cold_start', 'layer': 'device', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'cold_start', 'layer': 'server_request', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'cold_start', 'layer': 'filesystem_cache', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'steady_state', 'layer': 'server_request', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 16_777_216},
        {'phase': 'steady_state', 'layer': 'filesystem_cache', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 16_777_216},
        {'phase': 'steady_state', 'layer': 'device', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'steady_state', 'layer': 'device', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'steady_state', 'layer': 'server_request', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'steady_state', 'layer': 'filesystem_cache', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
    ]


def read_amplification_fixture():
    """Synthetic observations where device reads exceed logical server requests."""
    return [
        {'phase': 'cold_start', 'layer': 'server_request', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 4_096},
        {'phase': 'cold_start', 'layer': 'filesystem_cache', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 4_096},
        {'phase': 'cold_start', 'layer': 'device', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 65_536},
        {'phase': 'cold_start', 'layer': 'server_request', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'cold_start', 'layer': 'filesystem_cache', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'cold_start', 'layer': 'device', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'steady_state', 'layer': 'server_request', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 1_024},
        {'phase': 'steady_state', 'layer': 'filesystem_cache', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 1_024},
        {'phase': 'steady_state', 'layer': 'device', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 8_192},
        {'phase': 'steady_state', 'layer': 'server_request', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'steady_state', 'layer': 'filesystem_cache', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'steady_state', 'layer': 'device', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
    ]


def duplicate_transfer_two_layers_fixture():
    """Synthetic observations where the same transfer appears at two layers."""
    return [
        {'phase': 'cold_start', 'layer': 'server_request', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 8_192},
        {'phase': 'cold_start', 'layer': 'device', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 8_192},
        {'phase': 'cold_start', 'layer': 'server_request', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'cold_start', 'layer': 'device', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'steady_state', 'layer': 'server_request', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 4_096},
        {'phase': 'steady_state', 'layer': 'device', 'direction': 'read',
         'scope': 'synthetic_server', 'bytes': 4_096},
        {'phase': 'steady_state', 'layer': 'server_request', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
        {'phase': 'steady_state', 'layer': 'device', 'direction': 'write',
         'scope': 'synthetic_server', 'bytes': 0},
    ]
