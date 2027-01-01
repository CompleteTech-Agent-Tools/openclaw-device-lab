"""Standalone synthetic execution-observation fixture private to tests.

This module is never part of measurement wire data or a Strata trace format. It
evaluates synthetic per-request execution observations to derive observed model
placement without simulating speedups or initializing any backend.
"""
from copy import deepcopy
import re

from measurement.schema import Invalid, require
from measurement.tests.server_record import _record, compare


CATEGORIES = frozenset(('model', 'support'))
SUPPORT_ACTIVITIES = frozenset((
    'allocation', 'transfer', 'configured_layer_count', 'cpu_orchestration'))
KNOWN_DEVICES = frozenset(('cpu', 'accelerator'))
MODEL_FIELDS = frozenset(('request_id', 'category', 'operation', 'device'))
SUPPORT_FIELDS = frozenset((
    'request_id', 'category', 'activity', 'operation', 'device', 'layer_count'))
MAX_COUNTER = 2**64 - 1
SYNTHETIC_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}')


def _is_synthetic_id(value):
    return type(value) is str and SYNTHETIC_ID.fullmatch(value) is not None


def _require_id(value, code, *, nullable=False):
    require((nullable and value is None) or _is_synthetic_id(value), code)


def _validate_declared_operations(declared_operations):
    require(type(declared_operations) in (list, tuple) and len(declared_operations) > 0,
            'invalid_declared_operations')
    require(all(_is_synthetic_id(operation) for operation in declared_operations),
            'invalid_declared_operations')
    declared_set = frozenset(declared_operations)
    require(len(declared_set) == len(declared_operations),
            'invalid_declared_operations')
    return declared_set


def _validate_observation(observation):
    require(type(observation) is dict, 'invalid_observation')
    require(all(type(key) is str for key in observation)
            and 'category' in observation,
            'invalid_fields')
    category = observation['category']
    require(type(category) is str and category in CATEGORIES, 'invalid_category')
    if category == 'model':
        require(observation.keys() == MODEL_FIELDS, 'invalid_fields')
        _require_id(observation['request_id'], 'invalid_request_id')
        _require_id(observation['operation'], 'invalid_operation')
        _require_id(observation['device'], 'invalid_device', nullable=True)
        return
    require(observation.keys() == SUPPORT_FIELDS, 'invalid_fields')
    _require_id(observation['request_id'], 'invalid_request_id')
    activity = observation['activity']
    require(type(activity) is str and activity in SUPPORT_ACTIVITIES,
            'invalid_support_activity')
    _require_id(observation['operation'], 'invalid_operation', nullable=True)
    _require_id(observation['device'], 'invalid_device', nullable=True)
    layer_count = observation['layer_count']
    if activity == 'configured_layer_count':
        require(type(layer_count) is int and 0 <= layer_count <= MAX_COUNTER,
                'invalid_layer_count')
    else:
        require(layer_count is None, 'invalid_layer_count')


def _with_observed(record, observed):
    _record(record)
    updated = deepcopy(record)
    updated['placement']['observed'] = observed
    return updated


def model_observation(request_id, operation, device):
    """Build and validate one synthetic model-execution observation."""
    observation = {
        'request_id': request_id,
        'category': 'model',
        'operation': operation,
        'device': device,
    }
    _validate_observation(observation)
    return observation


def support_observation(request_id, activity, *, device=None, operation=None,
                        layer_count=None):
    """Build and validate one synthetic support-activity observation."""
    observation = {
        'request_id': request_id,
        'category': 'support',
        'activity': activity,
        'operation': operation,
        'device': device,
        'layer_count': layer_count,
    }
    _validate_observation(observation)
    return observation


def derive_observed_placement(request_id, declared_operations, observations):
    """Derive observed model placement for one request from synthetic observations.

    Support observations and other requests are validated but do not establish
    model placement. Incomplete coverage, undeclared operations, or unknown
    devices yield None.
    """
    _require_id(request_id, 'invalid_request_id')
    declared_set = _validate_declared_operations(declared_operations)
    require(type(observations) in (list, tuple), 'invalid_observations')
    for observation in observations:
        _validate_observation(observation)

    observed_operations = set()
    devices = set()
    for observation in observations:
        if observation['request_id'] != request_id or observation['category'] != 'model':
            continue
        operation = observation['operation']
        device = observation['device']
        if operation not in declared_set or device not in KNOWN_DEVICES:
            return None
        observed_operations.add(operation)
        devices.add(device)

    if observed_operations != declared_set:
        return None
    if devices == {'cpu'}:
        return 'cpu'
    if devices == {'accelerator'}:
        return 'accelerator'
    return 'mixed'


def apply_observed_placement(record, request_id, declared_operations, observations):
    """Return a deep copy of record with placement.observed derived from observations."""
    observed = derive_observed_placement(request_id, declared_operations, observations)
    return _with_observed(record, observed)


def compare_with_execution(record, limits, request_id, declared_operations, observations):
    """Derive observed placement from observations and compare record against limits."""
    observed = derive_observed_placement(request_id, declared_operations, observations)
    if record is None:
        return compare(None, limits)
    return compare(_with_observed(record, observed), limits)
