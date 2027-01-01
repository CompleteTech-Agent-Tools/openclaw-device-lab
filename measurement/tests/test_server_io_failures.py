"""Standalone synthetic storage I/O failure exercise; no live storage or clients.

Reuses measurement.tests.server_record.compare for ordinary byte budgets and
adds independent scripted completion evidence for reads and writes in memory.
Does not touch measurement wire schemas, archive lists, live storage or clients.
"""

from copy import deepcopy
import json
import unittest

from measurement.schema import Invalid
from measurement.tests.server_record import compare


MAX_COUNTER = 2**64 - 1
PHASES = ('cold_start', 'steady_state')
DIRECTIONS = ('read', 'write')
TERMINALS = frozenset(('complete', 'short', 'error', 'unresolved'))
OP_FIELDS = frozenset(('op_id', 'phase', 'direction', 'expected_bytes',
                       'completions', 'terminal'))
COMPLETION_FIELDS = frozenset(('seq', 'bytes'))
IDLE_FIELDS = frozenset((f'{phase}_{direction}'
                         for phase in PHASES for direction in DIRECTIONS))
SERVICE_EXPECTED = {
    'identity': 'fixture-service',
    'version': 'v1',
    'model': 'model-a',
    'context': 'ctx-a',
    'start_generation': 1,
    'loaded': True,
    'idle': True,
}
SUMMARY_KEYS = frozenset(('status', 'fixture_id', 'placement', 'cold_start',
                          'steady_state', 'io_summary', 'hold_reasons'))
SLOT_KEYS = frozenset(('state', 'completed_bytes', 'expected_bytes',
                       'record_bytes', 'operation_count', 'idle_confirmed'))
PAIR_KEYS = frozenset(('status', 'control_status', 'candidate_status',
                       'control_dispatches', 'candidate_dispatches',
                       'operator_recheck_idle', 'identity_matched',
                       'hold_reasons', 'history'))
STATE_PRIORITY = {
    'idle': 0,
    'complete': 1,
    'short': 2,
    'missing': 3,
    'error': 4,
    'unresolved': 5,
    'invalid': 6,
}


class EqualString(str):
    """String subclass equal to a valid literal but outside the closed contract."""


def _is_str(value):
    return type(value) is str


def _is_nonneg_int(value):
    return type(value) is int and 0 <= value <= MAX_COUNTER


def _record_field(direction):
    return 'storage_read_bytes' if direction == 'read' else 'storage_write_bytes'


def make_record(*, fixture_id='synthetic-control',
                cold_read=0, cold_write=0, steady_read=0, steady_write=0):
    return {
        'schema': 'lab/server-record/1.0.0',
        'fixture_id': fixture_id,
        'placement': {'configured': 'full', 'observed': 'accelerator'},
        'cold_start': {
            'duration_ms': 400,
            'server_ram_bytes': 8_000_000_000,
            'accelerator_memory_bytes': 6_000_000_000,
            'available_headroom_bytes': 2_000_000_000,
            'storage_read_bytes': cold_read,
            'storage_write_bytes': cold_write,
            'throttling': False,
        },
        'steady_state': {
            'server_ram_bytes': 7_500_000_000,
            'accelerator_memory_bytes': 5_500_000_000,
            'available_headroom_bytes': 2_500_000_000,
            'storage_read_bytes': steady_read,
            'storage_write_bytes': steady_write,
            'throttling': False,
        },
    }


def make_limits():
    return {
        'max_cold_start_ms': 2000,
        'max_cold_server_ram_bytes': 10_000_000_000,
        'max_cold_accelerator_memory_bytes': 8_000_000_000,
        'min_cold_headroom_bytes': 1_000_000_000,
        'max_cold_storage_read_bytes': 1_000_000,
        'max_cold_storage_write_bytes': 1_000_000,
        'max_steady_server_ram_bytes': 9_000_000_000,
        'max_steady_accelerator_memory_bytes': 7_000_000_000,
        'min_steady_headroom_bytes': 1_000_000_000,
        'max_steady_storage_read_bytes': 100_000,
        'max_steady_storage_write_bytes': 100_000,
        'allow_throttling': False,
        'required_placement': 'accelerator',
    }


def make_confirmed_idle(*, overrides=None):
    idle = {slot: True for slot in IDLE_FIELDS}
    if overrides:
        idle.update(overrides)
    return idle


def make_evidence(operations=(), *, idle_confirmed=None):
    return {
        'operations': list(operations),
        'idle_confirmed': (make_confirmed_idle()
                           if idle_confirmed is None else idle_confirmed),
    }


def make_op(op_id, phase, direction, expected_bytes, completions, terminal):
    return {
        'op_id': op_id,
        'phase': phase,
        'direction': direction,
        'expected_bytes': expected_bytes,
        'completions': [
            {'seq': seq, 'bytes': count} for seq, count in completions
        ],
        'terminal': terminal,
    }


def _observation_matches(observation, expected):
    if type(observation) is not dict:
        return False
    if any(not _is_str(key) for key in observation):
        return False
    if observation.keys() != expected.keys():
        return False
    return all(
        type(observation[key]) is type(value) and observation[key] == value
        for key, value in expected.items()
    )


def _validate_evidence(evidence):
    if type(evidence) is not dict or evidence.keys() != {'operations', 'idle_confirmed'}:
        return None
    if any(not _is_str(key) for key in evidence):
        return None
    idle = evidence['idle_confirmed']
    if type(idle) is not dict or idle.keys() != IDLE_FIELDS:
        return None
    if any(not _is_str(key) or type(value) is not bool for key, value in idle.items()):
        return None
    ops = evidence['operations']
    if type(ops) not in (list, tuple):
        return None
    seen_ops = set()
    validated = []
    for op in ops:
        if type(op) is not dict or op.keys() != OP_FIELDS:
            return None
        if any(not _is_str(key) for key in op):
            return None
        op_id = op['op_id']
        phase = op['phase']
        direction = op['direction']
        expected = op['expected_bytes']
        completions = op['completions']
        terminal = op['terminal']
        if not _is_str(op_id) or not op_id or op_id in seen_ops:
            return None
        seen_ops.add(op_id)
        if not _is_str(phase) or phase not in PHASES:
            return None
        if not _is_str(direction) or direction not in DIRECTIONS:
            return None
        if not _is_nonneg_int(expected):
            return None
        if not _is_str(terminal) or terminal not in TERMINALS:
            return None
        if type(completions) not in (list, tuple):
            return None
        seen_seq = set()
        norm_completions = []
        for entry in completions:
            if type(entry) is not dict or entry.keys() != COMPLETION_FIELDS:
                return None
            if any(not _is_str(key) for key in entry):
                return None
            seq = entry['seq']
            count = entry['bytes']
            if not _is_nonneg_int(seq) or seq in seen_seq:
                return None
            seen_seq.add(seq)
            if count is not None and not _is_nonneg_int(count):
                return None
            norm_completions.append((seq, count))
        validated.append({
            'op_id': op_id,
            'phase': phase,
            'direction': direction,
            'expected_bytes': expected,
            'completions': norm_completions,
            'terminal': terminal,
        })
    return {'operations': validated, 'idle_confirmed': dict(idle)}


def _empty_io_summary(state):
    return {
        phase: {
            direction: {
                'state': state,
                'completed_bytes': None,
                'expected_bytes': None,
                'record_bytes': None,
                'operation_count': 0,
                'idle_confirmed': False,
            }
            for direction in DIRECTIONS
        }
        for phase in PHASES
    }


def _evaluate_slot(phase, direction, ops, idle_confirmed, record_bytes):
    reasons = []
    if not ops:
        if idle_confirmed:
            state = 'idle'
            completed = 0
            expected = 0
        else:
            state = 'missing'
            completed = None
            expected = None
            reasons.append(f'unconfirmed_idle_{phase}_{direction}')
    else:
        slot_state = 'complete'
        completed = 0
        expected = 0
        missing_count = False
        for op in ops:
            op_expected = op['expected_bytes']
            expected += op_expected
            op_total = 0
            op_missing = False
            for _seq, count in op['completions']:
                if count is None:
                    op_missing = True
                    missing_count = True
                else:
                    op_total += count
            if not op_missing:
                if op_total > MAX_COUNTER:
                    reasons.append('io_evidence_invalid')
                    slot_state = 'invalid'
                    completed = None
                    break
                completed += op_total
            terminal = op['terminal']
            if terminal == 'unresolved':
                reasons.append(f'unresolved_{phase}_{direction}_op')
                op_state = 'unresolved'
            elif terminal == 'error':
                reasons.append(f'failed_{phase}_{direction}_op')
                op_state = 'error'
            elif op_missing:
                reasons.append(f'missing_{phase}_{direction}_bytes')
                op_state = 'missing'
            elif terminal == 'short' or op_total < op_expected:
                reasons.append(f'short_{phase}_{direction}_op')
                op_state = 'short'
            elif op_total > op_expected:
                reasons.append(f'unexpected_{phase}_{direction}_bytes')
                op_state = 'invalid'
            else:
                op_state = 'complete'
            if STATE_PRIORITY[op_state] > STATE_PRIORITY[slot_state]:
                slot_state = op_state
        if missing_count or completed is None or completed > MAX_COUNTER:
            if not missing_count and completed is not None and completed > MAX_COUNTER:
                reasons.append('io_evidence_invalid')
                slot_state = 'invalid'
            completed = None
        state = slot_state

    if type(record_bytes) is int and type(completed) is int and completed != record_bytes:
        reasons.append(f'io_count_mismatch_{phase}_{direction}')

    # Deduplicate while preserving deterministic order.
    deduped = list(dict.fromkeys(reasons))
    return {
        'state': state,
        'completed_bytes': completed,
        'expected_bytes': expected if expected is None or expected <= MAX_COUNTER else None,
        'record_bytes': record_bytes if type(record_bytes) is int else None,
        'operation_count': len(ops),
        'idle_confirmed': bool(idle_confirmed),
    }, deduped


def evaluate_server_io(record, limits, evidence):
    """Compare server record with server_record.compare and independent I/O evidence."""
    try:
        base = compare(record, limits)
    except Invalid:
        return {
            'status': 'hold',
            'fixture_id': None,
            'placement': None,
            'cold_start': None,
            'steady_state': None,
            'io_summary': _empty_io_summary('invalid'),
            'hold_reasons': ['server_evidence_invalid'],
        }

    reasons = list(base['hold_reasons'])
    if record is None:
        return {
            'status': 'hold',
            'fixture_id': base['fixture_id'],
            'placement': base['placement'],
            'cold_start': base['cold_start'],
            'steady_state': base['steady_state'],
            'io_summary': _empty_io_summary('missing'),
            'hold_reasons': reasons,
        }

    validated = _validate_evidence(evidence)
    if validated is None:
        reasons.append('io_evidence_invalid')
        return {
            'status': 'hold',
            'fixture_id': base['fixture_id'],
            'placement': base['placement'],
            'cold_start': base['cold_start'],
            'steady_state': base['steady_state'],
            'io_summary': _empty_io_summary('invalid'),
            'hold_reasons': reasons,
        }

    grouped = {(phase, direction): [] for phase in PHASES for direction in DIRECTIONS}
    for op in validated['operations']:
        grouped[(op['phase'], op['direction'])].append(op)

    io_summary = {phase: {} for phase in PHASES}
    for phase in PHASES:
        phase_record = base[phase]
        for direction in DIRECTIONS:
            slot_key = f'{phase}_{direction}'
            slot, slot_reasons = _evaluate_slot(
                phase,
                direction,
                grouped[(phase, direction)],
                validated['idle_confirmed'][slot_key],
                phase_record[_record_field(direction)],
            )
            io_summary[phase][direction] = slot
            reasons.extend(slot_reasons)

    return {
        'status': 'hold' if reasons else 'ready',
        'fixture_id': base['fixture_id'],
        'placement': base['placement'],
        'cold_start': base['cold_start'],
        'steady_state': base['steady_state'],
        'io_summary': io_summary,
        'hold_reasons': reasons,
    }


class ScriptedIOService:
    """In-memory service fixture that tracks dispatch counts without retries."""

    def __init__(self, record, limits, evidence, *,
                 identity=None, operator_idle=True):
        self.record = record
        self.limits = limits
        self.evidence = evidence
        self.identity = dict(SERVICE_EXPECTED) if identity is None else identity
        self.operator_idle = operator_idle
        self.dispatches = 0
        self.last_result = None

    def identity_matches(self):
        return _observation_matches(self.identity, SERVICE_EXPECTED)

    def operator_recheck_idle(self):
        return bool(self.operator_idle)

    def dispatch(self):
        self.dispatches += 1
        self.last_result = evaluate_server_io(
            self.record, self.limits, self.evidence)
        return self.last_result


def run_paired_io_check(control, candidate):
    """Run control then candidate with no resubmission and no candidate after failure."""
    history = []
    control_result = control.dispatch()
    history.append(('control', control_result['status']))
    identity_matched = control.identity_matches()
    recheck_idle = control.operator_recheck_idle()

    if not identity_matched:
        return {
            'status': 'hold',
            'control_status': control_result['status'],
            'candidate_status': 'not_dispatched',
            'control_dispatches': control.dispatches,
            'candidate_dispatches': candidate.dispatches,
            'operator_recheck_idle': recheck_idle,
            'identity_matched': False,
            'hold_reasons': ['control_identity_mismatch'],
            'history': history,
        }

    if control_result['status'] != 'ready':
        return {
            'status': 'hold',
            'control_status': control_result['status'],
            'candidate_status': 'not_dispatched',
            'control_dispatches': control.dispatches,
            'candidate_dispatches': candidate.dispatches,
            'operator_recheck_idle': recheck_idle,
            'identity_matched': True,
            'hold_reasons': ['control_io_failed', *control_result['hold_reasons']],
            'history': history,
        }

    candidate_result = candidate.dispatch()
    history.append(('candidate', candidate_result['status']))
    cand_identity = candidate.identity_matches()
    cand_recheck = candidate.operator_recheck_idle()
    if not cand_identity:
        return {
            'status': 'hold',
            'control_status': control_result['status'],
            'candidate_status': candidate_result['status'],
            'control_dispatches': control.dispatches,
            'candidate_dispatches': candidate.dispatches,
            'operator_recheck_idle': recheck_idle and cand_recheck,
            'identity_matched': False,
            'hold_reasons': ['candidate_identity_mismatch'],
            'history': history,
        }
    if candidate_result['status'] != 'ready':
        return {
            'status': 'hold',
            'control_status': control_result['status'],
            'candidate_status': candidate_result['status'],
            'control_dispatches': control.dispatches,
            'candidate_dispatches': candidate.dispatches,
            'operator_recheck_idle': recheck_idle and cand_recheck,
            'identity_matched': True,
            'hold_reasons': ['candidate_io_failed', *candidate_result['hold_reasons']],
            'history': history,
        }
    return {
        'status': 'complete',
        'control_status': 'ready',
        'candidate_status': 'ready',
        'control_dispatches': control.dispatches,
        'candidate_dispatches': candidate.dispatches,
        'operator_recheck_idle': recheck_idle and cand_recheck,
        'identity_matched': True,
        'hold_reasons': [],
        'history': history,
    }


class ServerIOFailureTests(unittest.TestCase):
    def test_zero_storage_bytes_compares_ready_despite_failed_model_read(self):
        rec = make_record(cold_read=0, cold_write=0, steady_read=0, steady_write=0)
        cap = make_limits()

        # Baseline comparator alone reports ready for zero completed bytes.
        baseline = compare(rec, cap)
        self.assertEqual(baseline['status'], 'ready')
        self.assertEqual(baseline['cold_start']['storage_read_bytes'], 0)
        self.assertEqual(baseline['hold_reasons'], [])

        # Independent scripted evidence reveals the model read failed.
        failed_read = make_op('cold-model-read', 'cold_start', 'read',
                              4096, (), 'error')
        evidence = make_evidence([failed_read])
        result = evaluate_server_io(rec, cap, evidence)
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['failed_cold_start_read_op'])
        self.assertEqual(result['io_summary']['cold_start']['read']['state'], 'error')
        self.assertEqual(result['io_summary']['cold_start']['read']['completed_bytes'], 0)
        self.assertEqual(result['io_summary']['cold_start']['read']['record_bytes'], 0)

    def test_confirmed_idle_interval_compares_ready(self):
        rec = make_record()
        result = evaluate_server_io(rec, make_limits(), make_evidence())
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['hold_reasons'], [])
        for phase in PHASES:
            for direction in DIRECTIONS:
                slot = result['io_summary'][phase][direction]
                self.assertEqual(slot['state'], 'idle')
                self.assertEqual(slot['completed_bytes'], 0)
                self.assertTrue(slot['idle_confirmed'])

    def test_unconfirmed_zero_bytes_holds_without_assuming_idle(self):
        rec = make_record()
        idle = make_confirmed_idle(overrides={'steady_state_write': False})
        result = evaluate_server_io(rec, make_limits(),
                                    make_evidence(idle_confirmed=idle))
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['unconfirmed_idle_steady_state_write'])
        slot = result['io_summary']['steady_state']['write']
        self.assertEqual(slot['state'], 'missing')
        self.assertIsNone(slot['completed_bytes'])
        self.assertEqual(slot['record_bytes'], 0)

    def test_complete_transfer_assembled_from_partial_completions(self):
        rec = make_record(cold_read=1000, steady_write=500)
        ops = [
            make_op('cold-load', 'cold_start', 'read', 1000,
                    [(1, 300), (2, 400), (3, 300)], 'complete'),
            make_op('steady-save', 'steady_state', 'write', 500,
                    [(1, 250), (2, 250)], 'complete'),
        ]
        result = evaluate_server_io(rec, make_limits(), make_evidence(ops))
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['hold_reasons'], [])
        self.assertEqual(result['io_summary']['cold_start']['read']['state'], 'complete')
        self.assertEqual(result['io_summary']['cold_start']['read']['completed_bytes'], 1000)
        self.assertEqual(result['io_summary']['steady_state']['write']['state'], 'complete')
        self.assertEqual(result['io_summary']['steady_state']['write']['completed_bytes'], 500)

    def test_short_final_transfer_holds_and_charges_actual_bytes(self):
        rec = make_record(cold_read=750)
        short_op = make_op('cold-short', 'cold_start', 'read', 1000,
                           [(1, 500), (2, 250)], 'short')
        result = evaluate_server_io(rec, make_limits(), make_evidence([short_op]))
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['short_cold_start_read_op'])
        slot = result['io_summary']['cold_start']['read']
        self.assertEqual(slot['state'], 'short')
        self.assertEqual(slot['completed_bytes'], 750)
        self.assertEqual(slot['expected_bytes'], 1000)

        # Even if marked complete, fewer completed bytes than expected is short.
        mislabeled = make_op('cold-short-claim', 'cold_start', 'read', 1000,
                             [(1, 500), (2, 250)], 'complete')
        result2 = evaluate_server_io(rec, make_limits(), make_evidence([mislabeled]))
        self.assertEqual(result2['status'], 'hold')
        self.assertEqual(result2['hold_reasons'], ['short_cold_start_read_op'])
        self.assertEqual(result2['io_summary']['cold_start']['read']['completed_bytes'], 750)

    def test_error_after_partial_progress_holds_and_charges_completed_bytes(self):
        rec = make_record(cold_read=0)
        op = make_op('cold-err', 'cold_start', 'read', 1000,
                     [(1, 400), (2, 200)], 'error')
        result = evaluate_server_io(rec, make_limits(), make_evidence([op]))
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], [
            'failed_cold_start_read_op',
            'io_count_mismatch_cold_start_read',
        ])
        slot = result['io_summary']['cold_start']['read']
        self.assertEqual(slot['state'], 'error')
        self.assertEqual(slot['completed_bytes'], 600)
        self.assertEqual(slot['record_bytes'], 0)

    def test_unresolved_operation_at_interruption_holds_even_with_full_bytes(self):
        rec = make_record(steady_write=512)
        op = make_op('steady-interrupted', 'steady_state', 'write', 512,
                     [(1, 256), (2, 256)], 'unresolved')
        result = evaluate_server_io(rec, make_limits(), make_evidence([op]))
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['unresolved_steady_state_write_op'])
        slot = result['io_summary']['steady_state']['write']
        self.assertEqual(slot['state'], 'unresolved')
        self.assertEqual(slot['completed_bytes'], 512)

    def test_missing_byte_count_is_never_filled_with_zero(self):
        rec = make_record(cold_read=0)
        op = make_op('cold-missing', 'cold_start', 'read', 1024,
                     [(1, 512), (2, None)], 'complete')
        result = evaluate_server_io(rec, make_limits(), make_evidence([op]))
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], ['missing_cold_start_read_bytes'])
        slot = result['io_summary']['cold_start']['read']
        self.assertEqual(slot['state'], 'missing')
        self.assertIsNone(slot['completed_bytes'])

    def test_cold_loading_and_steady_requests_stay_separate(self):
        # Record claims 900 cold / 50 steady; independent evidence swaps them.
        rec = make_record(cold_read=900, steady_read=50)
        ops = [
            make_op('cold-op', 'cold_start', 'read', 50, [(1, 50)], 'complete'),
            make_op('steady-op', 'steady_state', 'read', 900, [(1, 900)], 'complete'),
        ]
        result = evaluate_server_io(rec, make_limits(), make_evidence(ops))
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'], [
            'io_count_mismatch_cold_start_read',
            'io_count_mismatch_steady_state_read',
        ])
        self.assertEqual(result['io_summary']['cold_start']['read']['completed_bytes'], 50)
        self.assertEqual(result['io_summary']['cold_start']['read']['record_bytes'], 900)
        self.assertEqual(result['io_summary']['steady_state']['read']['completed_bytes'], 900)
        self.assertEqual(result['io_summary']['steady_state']['read']['record_bytes'], 50)

    def test_server_record_compare_reasons_are_preserved(self):
        rec = make_record(cold_read=2_000_000, steady_write=None)
        rec['placement']['observed'] = 'cpu'
        rec['cold_start']['throttling'] = True
        cap = make_limits()
        expected_base = compare(rec, cap)['hold_reasons']
        self.assertTrue(expected_base)

        op = make_op('cold-fail', 'cold_start', 'read', 2_000_000,
                     [(1, 1_000_000)], 'error')
        result = evaluate_server_io(rec, cap, make_evidence([op]))
        self.assertEqual(result['status'], 'hold')
        self.assertEqual(result['hold_reasons'][:len(expected_base)], expected_base)
        self.assertIn('failed_cold_start_read_op', result['hold_reasons'])
        self.assertIn('io_count_mismatch_cold_start_read', result['hold_reasons'])

    def test_missing_or_invalid_server_record_holds_closed(self):
        missing = evaluate_server_io(None, make_limits(), make_evidence())
        self.assertEqual(missing['status'], 'hold')
        self.assertEqual(missing['hold_reasons'], ['server_record_missing'])

        bad = make_record()
        bad['cold_start']['storage_read_bytes'] = True
        invalid = evaluate_server_io(bad, make_limits(), make_evidence())
        self.assertEqual(invalid['status'], 'hold')
        self.assertEqual(invalid['hold_reasons'], ['server_evidence_invalid'])

    def test_duplicate_and_malformed_io_evidence_fail_closed(self):
        rec = make_record(cold_read=100)
        cap = make_limits()
        cases = {
            'non_dict': 'bad',
            'duplicate_op_id': make_evidence([
                make_op('dup', 'cold_start', 'read', 50, [(1, 50)], 'complete'),
                make_op('dup', 'cold_start', 'read', 50, [(1, 50)], 'complete'),
            ]),
            'duplicate_seq': make_evidence([
                make_op('dup-seq', 'cold_start', 'read', 100,
                        [(1, 50), (1, 50)], 'complete'),
            ]),
            'bool_bytes': make_evidence([
                make_op('bool', 'cold_start', 'read', 1, [(1, True)], 'complete'),
            ]),
            'negative_bytes': make_evidence([
                make_op('neg', 'cold_start', 'read', 10, [(1, -1)], 'complete'),
            ]),
            'overflow_bytes': make_evidence([
                make_op('big', 'cold_start', 'read', 10,
                        [(1, MAX_COUNTER + 1)], 'complete'),
            ]),
            'equal_string_terminal': make_evidence([
                make_op('sub', 'cold_start', 'read', 100,
                        [(1, 100)], EqualString('complete')),
            ]),
            'extra_op_key': {
                'operations': [{
                    **make_op('extra', 'cold_start', 'read', 100,
                              [(1, 100)], 'complete'),
                    'error_message': 'raw secret path /var/private',
                }],
                'idle_confirmed': make_confirmed_idle(),
            },
        }
        for name, bad_evidence in cases.items():
            with self.subTest(case=name):
                result = evaluate_server_io(rec, cap, bad_evidence)
                self.assertEqual(result['status'], 'hold')
                self.assertEqual(result['hold_reasons'], ['io_evidence_invalid'])
                self.assertNotIn('/var/private', json.dumps(result))

    def test_matching_identity_and_idle_recheck_cannot_turn_failure_into_pair(self):
        cases = (
            ('short', make_op('c-short', 'cold_start', 'read', 100, [(1, 40)], 'short')),
            ('error', make_op('c-err', 'cold_start', 'read', 100, [(1, 40)], 'error')),
            ('unresolved', make_op('c-unres', 'steady_state', 'write', 100,
                                   [(1, 100)], 'unresolved')),
            ('missing', make_op('c-miss', 'cold_start', 'read', 100,
                                [(1, None)], 'complete')),
        )
        for name, op in cases:
            with self.subTest(case=name):
                control = ScriptedIOService(
                    make_record(fixture_id='synthetic-control', cold_read=0),
                    make_limits(),
                    make_evidence([op]),
                    identity=dict(SERVICE_EXPECTED),
                    operator_idle=True,
                )
                candidate = ScriptedIOService(
                    make_record(fixture_id='synthetic-candidate'),
                    make_limits(),
                    make_evidence(),
                )
                pair = run_paired_io_check(control, candidate)
                self.assertEqual(set(pair), PAIR_KEYS)
                self.assertEqual(pair['status'], 'hold')
                self.assertEqual(pair['control_status'], 'hold')
                self.assertEqual(pair['candidate_status'], 'not_dispatched')
                self.assertEqual(pair['control_dispatches'], 1)
                self.assertEqual(pair['candidate_dispatches'], 0)
                self.assertTrue(pair['identity_matched'])
                self.assertTrue(pair['operator_recheck_idle'])
                self.assertEqual(pair['hold_reasons'][0], 'control_io_failed')
                self.assertEqual(pair['history'], [('control', 'hold')])

    def test_candidate_failure_does_not_retry_and_holds_pair(self):
        control = ScriptedIOService(
            make_record(fixture_id='synthetic-control', cold_read=100),
            make_limits(),
            make_evidence([make_op('ctrl', 'cold_start', 'read', 100,
                                   [(1, 40), (2, 60)], 'complete')]),
        )
        candidate = ScriptedIOService(
            make_record(fixture_id='synthetic-candidate', steady_write=0),
            make_limits(),
            make_evidence([make_op('cand', 'steady_state', 'write', 200,
                                   [(1, 100)], 'error')]),
            identity=dict(SERVICE_EXPECTED),
            operator_idle=True,
        )
        pair = run_paired_io_check(control, candidate)
        self.assertEqual(pair['status'], 'hold')
        self.assertEqual(pair['control_status'], 'ready')
        self.assertEqual(pair['candidate_status'], 'hold')
        self.assertEqual(pair['control_dispatches'], 1)
        self.assertEqual(pair['candidate_dispatches'], 1)
        self.assertTrue(pair['identity_matched'])
        self.assertTrue(pair['operator_recheck_idle'])
        self.assertEqual(pair['hold_reasons'][0], 'candidate_io_failed')
        self.assertEqual(pair['history'], [('control', 'ready'), ('candidate', 'hold')])

    def test_successful_pair_with_partial_completions_and_confirmed_idle(self):
        control = ScriptedIOService(
            make_record(fixture_id='synthetic-control', cold_read=100),
            make_limits(),
            make_evidence([make_op('ctrl', 'cold_start', 'read', 100,
                                   [(1, 30), (2, 70)], 'complete')]),
        )
        candidate = ScriptedIOService(
            make_record(fixture_id='synthetic-candidate', cold_read=120),
            make_limits(),
            make_evidence([make_op('cand', 'cold_start', 'read', 120,
                                   [(1, 60), (2, 60)], 'complete')]),
        )
        pair = run_paired_io_check(control, candidate)
        self.assertEqual(pair['status'], 'complete')
        self.assertEqual(pair['control_dispatches'], 1)
        self.assertEqual(pair['candidate_dispatches'], 1)
        self.assertEqual(pair['hold_reasons'], [])
        self.assertEqual(pair['history'], [('control', 'ready'), ('candidate', 'ready')])

    def test_outputs_are_sanitized_and_do_not_mutate_inputs(self):
        rec = make_record(cold_read=300)
        cap = make_limits()
        evidence = make_evidence([
            make_op('read-1', 'cold_start', 'read', 300,
                    [(1, 100), (2, 200)], 'complete'),
        ])
        rec_before = deepcopy(rec)
        cap_before = deepcopy(cap)
        ev_before = deepcopy(evidence)

        result = evaluate_server_io(rec, cap, evidence)
        self.assertEqual(set(result), SUMMARY_KEYS)
        for phase in PHASES:
            for direction in DIRECTIONS:
                self.assertEqual(set(result['io_summary'][phase][direction]), SLOT_KEYS)
        encoded = json.dumps(result, sort_keys=True)
        for forbidden in ('error_message', 'traceback', 'worker_rss_bytes', '/tmp', '/home'):
            self.assertNotIn(forbidden, encoded)
        self.assertEqual(rec, rec_before)
        self.assertEqual(cap, cap_before)
        self.assertEqual(evidence, ev_before)


if __name__ == '__main__':
    unittest.main()
