"""Standalone synthetic cold-start vs reload fixture; never part of wire data.

Checks whether an observed startup belongs in the ``cold_start`` section of the
optional ``measurement.tests.server_record`` fixture. A valid duration alone
cannot distinguish a new serving process loading an absent model from a reload
or a request to an already loaded service. This module performs no collection,
service launch, retries, schema changes, or performance claims.
"""

from copy import deepcopy

from measurement.schema import Invalid, require
from measurement.tests.server_record import MAX_COUNTER, compare


STAGES = ('before_startup', 'at_readiness', 'before_first_request')
FILESYSTEM_CACHE_STATES = frozenset(('cold', 'warm', 'unknown'))
CLASSIFICATIONS = frozenset((
    'fresh_start',
    'reload_in_surviving_process',
    'reuse_ready_service',
    'insufficient_evidence',
))
EVENT_FIELDS = frozenset((
    'stage',
    'process_id',
    'start_generation',
    'model_id',
    'model_loaded',
    'idle',
    'filesystem_cache',
    'at_ms',
    'independent',
))


def _is_exact_str(value, *, non_empty=True):
    if type(value) is not str:
        return False
    return bool(value) if non_empty else True


def _validate_optional_str(value, error):
    require(value is None or _is_exact_str(value), error)


def _validate_optional_bool(value, error):
    require(value is None or type(value) is bool, error)


def _validate_optional_counter(value, error):
    require(value is None or (type(value) is int and 0 <= value <= MAX_COUNTER), error)


def _validate_event(event):
    require(type(event) is dict and all(type(key) is str for key in event),
            'invalid_event_fields')
    require(event.keys() == EVENT_FIELDS, 'invalid_event_fields')
    require(_is_exact_str(event['stage']) and event['stage'] in STAGES,
            'invalid_stage')
    _validate_optional_str(event['process_id'], 'invalid_process_id')
    _validate_optional_counter(event['start_generation'], 'invalid_start_generation')
    _validate_optional_str(event['model_id'], 'invalid_model_id')
    _validate_optional_bool(event['model_loaded'], 'invalid_model_loaded')
    _validate_optional_bool(event['idle'], 'invalid_idle')
    cache = event['filesystem_cache']
    require(cache is None or (_is_exact_str(cache) and cache in FILESYSTEM_CACHE_STATES),
            'invalid_filesystem_cache')
    _validate_optional_counter(event['at_ms'], 'invalid_timestamp')
    require(type(event['independent']) is bool, 'invalid_independent_flag')


def _validate_events(events, expected_model_id):
    require(_is_exact_str(expected_model_id), 'invalid_expected_model_id')
    require(type(events) is list, 'invalid_events')
    for event in events:
        _validate_event(event)


def _resolve_filesystem_cache(stage_map):
    observed = {
        stage_map[stage]['filesystem_cache']
        for stage in STAGES
        if stage in stage_map and stage_map[stage]['filesystem_cache'] in ('cold', 'warm')
    }
    if not observed:
        return 'unknown', []
    if observed == {'cold', 'warm'}:
        return 'unknown', ['conflicting_filesystem_cache']
    return next(iter(observed)), []


def _insufficient(reasons, fs_cache, observed_stages):
    return {
        'classification': 'insufficient_evidence',
        'cold_start_eligible': False,
        'what_is_cold': {
            'process': None,
            'model_in_process': None,
            'filesystem_cache': fs_cache,
        },
        'observed_stages': list(observed_stages),
        'reasons': reasons,
    }


def _dedupe(items):
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def classify_startup(events, *, expected_model_id):
    """Classify a synthetic startup event history without inspecting durations.

    Requires independent observations at ``before_startup``, ``at_readiness``,
    and ``before_first_request`` with monotonically non-decreasing timestamps.
    Filesystem cache state stays ``unknown`` unless explicitly supplied.
    """
    _validate_events(events, expected_model_id)

    stage_map = {}
    observed_stages = [event['stage'] for event in events]
    for event in events:
        stage = event['stage']
        if stage in stage_map:
            fs_cache, cache_reasons = _resolve_filesystem_cache(stage_map)
            return _insufficient(
                _dedupe(['duplicate_stage', *cache_reasons]), fs_cache, observed_stages)
        stage_map[stage] = event

    fs_cache, cache_reasons = _resolve_filesystem_cache(stage_map)
    if tuple(observed_stages) != STAGES:
        missing = [f'missing_stage_{stage}' for stage in STAGES if stage not in stage_map]
        reasons = missing if missing else ['out_of_order_stages']
        return _insufficient(_dedupe([*reasons, *cache_reasons]), fs_cache, observed_stages)

    before = stage_map['before_startup']
    ready = stage_map['at_readiness']
    first = stage_map['before_first_request']

    reasons = list(cache_reasons)
    for event in (before, ready, first):
        if not event['independent']:
            reasons.append(f"non_independent_{event['stage']}")
    if reasons and any(r.startswith('non_independent_') for r in reasons):
        return _insufficient(_dedupe(reasons), fs_cache, observed_stages)

    timestamps = [event['at_ms'] for event in (before, ready, first)]
    if any(ts is None for ts in timestamps):
        reasons.append('missing_timestamp')
        return _insufficient(_dedupe(reasons), fs_cache, observed_stages)
    if timestamps[1] < timestamps[0] or timestamps[2] < timestamps[1]:
        reasons.append('non_monotonic_timestamps')
        return _insufficient(_dedupe(reasons), fs_cache, observed_stages)

    if before['model_loaded'] is None:
        reasons.append('missing_before_startup_model_loaded')
    if (before['process_id'] is None) != (before['start_generation'] is None):
        reasons.append('incomplete_before_startup_process')
    if before['model_loaded'] is True and before['model_id'] is None:
        reasons.append('missing_before_startup_model_id')
    if before['model_loaded'] is False and before['model_id'] is not None:
        reasons.append('unexpected_before_startup_model_id')
    if before['process_id'] is not None and before['idle'] is None:
        reasons.append('missing_before_startup_idle')
    if before['process_id'] is None and before['model_loaded'] is True:
        reasons.append('model_loaded_without_process')

    for stage_name, event in (('at_readiness', ready), ('before_first_request', first)):
        if event['process_id'] is None or event['start_generation'] is None:
            reasons.append(f'missing_{stage_name}_process')
        if event['model_loaded'] is not True:
            reasons.append(f'{stage_name}_model_not_loaded')
        if event['model_id'] is None:
            reasons.append(f'missing_{stage_name}_model_id')
        elif event['model_id'] != expected_model_id:
            reasons.append(f'{stage_name}_wrong_model')
        if event['idle'] is not True:
            reasons.append(f'{stage_name}_not_idle')

    if reasons and any(r != 'conflicting_filesystem_cache' for r in reasons):
        return _insufficient(_dedupe(reasons), fs_cache, observed_stages)

    if (ready['process_id'] != first['process_id']
            or ready['start_generation'] != first['start_generation']):
        return _insufficient(
            _dedupe(['process_changed_before_first_request', *cache_reasons]),
            fs_cache, observed_stages)

    prior_notes = []
    if before['idle'] is False:
        prior_notes.append('prior_busy')
    if before['model_loaded'] is True and before['model_id'] != expected_model_id:
        prior_notes.append('prior_wrong_model')

    if before['process_id'] is None:
        return {
            'classification': 'fresh_start',
            'cold_start_eligible': True,
            'what_is_cold': {
                'process': True,
                'model_in_process': True,
                'filesystem_cache': fs_cache,
            },
            'observed_stages': list(observed_stages),
            'reasons': _dedupe(['new_process_loaded_model', *prior_notes, *cache_reasons]),
        }

    same_pid = before['process_id'] == ready['process_id']
    same_gen = before['start_generation'] == ready['start_generation']

    if same_pid != same_gen:
        return _insufficient(
            _dedupe(['ambiguous_process_transition', *prior_notes, *cache_reasons]),
            fs_cache, observed_stages)

    if not same_pid:
        if ready['start_generation'] < before['start_generation']:
            return _insufficient(
                _dedupe(['generation_regressed', *prior_notes, *cache_reasons]),
                fs_cache, observed_stages)
        return {
            'classification': 'fresh_start',
            'cold_start_eligible': True,
            'what_is_cold': {
                'process': True,
                'model_in_process': True,
                'filesystem_cache': fs_cache,
            },
            'observed_stages': list(observed_stages),
            'reasons': _dedupe(['new_process_replaced_prior', *prior_notes, *cache_reasons]),
        }

    if before['model_loaded'] is False or before['model_id'] != expected_model_id:
        return {
            'classification': 'reload_in_surviving_process',
            'cold_start_eligible': False,
            'what_is_cold': {
                'process': False,
                'model_in_process': True,
                'filesystem_cache': fs_cache,
            },
            'observed_stages': list(observed_stages),
            'reasons': _dedupe(['surviving_process_reload', *prior_notes, *cache_reasons]),
        }

    return {
        'classification': 'reuse_ready_service',
        'cold_start_eligible': False,
        'what_is_cold': {
            'process': False,
            'model_in_process': False,
            'filesystem_cache': fs_cache,
        },
        'observed_stages': list(observed_stages),
        'reasons': _dedupe(['already_loaded_service_reuse', *prior_notes, *cache_reasons]),
    }


def evaluate_startup(events, record, limits, *, expected_model_id):
    """Evaluate a synthetic startup history alongside ``server_record.compare``.

    Passes ``limits`` unchanged to ``server_record.compare`` and preserves
    independent ``steady_state`` readings. An ineligible startup (reload, reuse,
    or insufficient evidence) is always held even if its duration is within the
    cold-start limit.
    """
    startup = classify_startup(events, expected_model_id=expected_model_id)
    record_copy = None if record is None else deepcopy(record)
    limits_copy = deepcopy(limits)
    comparison = compare(record_copy, limits_copy)

    hold_reasons = []
    if not startup['cold_start_eligible']:
        hold_reasons.append(f"cold_start_{startup['classification']}")
        hold_reasons.extend(startup['reasons'])
    hold_reasons.extend(comparison['hold_reasons'])
    hold_reasons = _dedupe(hold_reasons)

    cold_start_accepted = (
        startup['cold_start_eligible'] and comparison['status'] == 'ready'
    )
    status = 'ready' if (not hold_reasons and cold_start_accepted) else 'hold'

    return {
        'status': status,
        'cold_start_accepted': cold_start_accepted,
        'startup': startup,
        'record_comparison': comparison,
        'steady_state': deepcopy(comparison['steady_state']),
        'hold_reasons': hold_reasons,
    }


def reject_non_cold_replacement(primary_eval, candidate_eval):
    """Ensure a reload, reuse, or insufficient candidate cannot replace a hold.

    Never promotes or retries. Always retains the primary outcome when the
    candidate is not an eligible, accepted fresh cold start.
    """
    require(type(primary_eval) is dict and type(candidate_eval) is dict,
            'invalid_evaluation')
    require('cold_start_accepted' in primary_eval and 'cold_start_accepted' in candidate_eval,
            'invalid_evaluation')
    require('startup' in candidate_eval and type(candidate_eval['startup']) is dict,
            'invalid_evaluation')
    if primary_eval['cold_start_accepted']:
        return {
            'replaced': False,
            'selected': deepcopy(primary_eval),
            'reason': 'primary_already_accepted',
        }
    if not candidate_eval['startup'].get('cold_start_eligible'):
        return {
            'replaced': False,
            'selected': deepcopy(primary_eval),
            'reason': 'replacement_not_cold_start',
        }
    if not candidate_eval['cold_start_accepted']:
        return {
            'replaced': False,
            'selected': deepcopy(primary_eval),
            'reason': 'replacement_failed_limits',
        }
    return {
        'replaced': False,
        'selected': deepcopy(primary_eval),
        'reason': 'automatic_replacement_disabled',
    }
