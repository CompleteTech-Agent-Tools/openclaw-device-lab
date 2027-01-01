"""Synthetic per-accelerator memory check; no hardware collection or identifiers.

Call ``compare(record, limits, accelerators=None, require_per_slot=False)``.
The optional accelerator object has declared integer slot indices, an operator
ceiling in bytes for each slot, and simultaneous cold and steady snapshots. A
snapshot is ``{'simultaneous': True, 'readings_bytes': {slot: int_or_none}}``.
When required, every declared slot must have one known reading in both phases,
and each phase total must equal the aggregate accelerator reading in the
corresponding server record. The summary deliberately omits slot indices and
ceilings. This is a standalone synthetic fixture, not wire data or telemetry.
"""
from measurement.tests.server_record import compare as compare_server_record

MAX_COUNTER = 2**64 - 1
_PHASES = ('cold_start', 'steady_state')


def _bad(reason):
    return {'status': 'hold', 'declared_slot_count': None,
            'cold_start_bytes': None, 'steady_state_bytes': None}, [reason]


def _compare_accelerators(record, accelerators):
    """Return sanitized per-slot summary and hold reasons."""
    if type(accelerators) is not dict or set(accelerators) != {
            'declared_slots', 'ceilings_bytes', 'cold_start', 'steady_state'}:
        return _bad('accelerator_slot_invalid_fields')
    slots = accelerators['declared_slots']
    if type(slots) is not list or not slots:
        return _bad('accelerator_slot_missing')
    if any(type(slot) is not int or slot < 0 for slot in slots):
        return _bad('accelerator_slot_invalid_number')
    if len(set(slots)) != len(slots):
        return _bad('accelerator_slot_duplicate')
    ceilings = accelerators['ceilings_bytes']
    if type(ceilings) is not dict or set(ceilings) != set(slots):
        return _bad('accelerator_slot_missing_ceiling')
    if any(type(value) is not int or not 0 <= value <= MAX_COUNTER
           for value in ceilings.values()):
        return _bad('accelerator_slot_invalid_counter')

    reasons = []
    totals = {}
    for phase in _PHASES:
        snapshot = accelerators[phase]
        if type(snapshot) is not dict or set(snapshot) != {
                'simultaneous', 'readings_bytes'}:
            reasons.append(f'accelerator_slot_{phase}_snapshot_invalid')
            totals[phase] = None
            continue
        if snapshot['simultaneous'] is not True:
            reasons.append(f'accelerator_slot_{phase}_not_simultaneous')
        readings = snapshot['readings_bytes']
        if type(readings) is not dict or set(readings) != set(slots):
            reasons.append(f'accelerator_slot_{phase}_missing_or_unknown')
            totals[phase] = None
            continue
        total = 0
        known = True
        for slot in slots:
            value = readings[slot]
            if value is None:
                reasons.append(f'accelerator_slot_{phase}_missing_or_unknown')
                known = False
                continue
            if type(value) is not int or not 0 <= value <= MAX_COUNTER:
                reasons.append(f'accelerator_slot_{phase}_invalid_counter')
                known = False
                continue
            total += value
            if value > ceilings[slot]:
                reasons.append(f'accelerator_slot_{phase}_ceiling_exceeded')
        aggregate = (None if record is None else
                     record[phase]['accelerator_memory_bytes'])
        if not known:
            totals[phase] = None
        else:
            totals[phase] = total
            if aggregate is None or total != aggregate:
                reasons.append(f'accelerator_slot_{phase}_total_mismatch')
    summary = {'status': 'hold' if reasons else 'ready',
               'declared_slot_count': len(slots),
               'cold_start_bytes': totals['cold_start'],
               'steady_state_bytes': totals['steady_state']}
    return summary, reasons


def compare(record, limits, accelerators=None, require_per_slot=False):
    """Compare aggregate server limits and optional synthetic slot evidence.

    ``require_per_slot`` asks for slot evidence. Missing evidence holds, and any
    existing server-record holds remain in the returned summary. Configured
    offload and the server record's observed placement stay untouched.
    """
    result = compare_server_record(record, limits)
    if type(require_per_slot) is not bool:
        raise TypeError('require_per_slot must be a bool')
    if accelerators is None:
        if require_per_slot:
            slot_summary, slot_reasons = _bad('accelerator_slot_evidence_missing')
        else:
            slot_summary = {'status': 'not_requested', 'declared_slot_count': None,
                            'cold_start_bytes': None, 'steady_state_bytes': None}
            slot_reasons = []
    else:
        slot_summary, slot_reasons = _compare_accelerators(record, accelerators)
    result['per_slot'] = slot_summary
    result['hold_reasons'].extend(slot_reasons)
    if slot_reasons:
        result['status'] = 'hold'
    return result
