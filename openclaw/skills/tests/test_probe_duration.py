"""Probe elapsed_ns bounds across live validation, replay and full verification."""
import copy
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

SKILL = Path(__file__).resolve().parents[1] / 'device-lab'
sys.path.insert(0, str(SKILL / 'scripts'))
import admission
from core import Invalid, digest
import hardware
import profiles
import search
import tune

MAX_ELAPSED_NS = 2**63 - 1
VALID_DURATIONS = (
    ('one', 1),
    ('max', MAX_ELAPSED_NS),
)
INVALID_DURATIONS = (
    ('above_max', MAX_ELAPSED_NS + 1),
    ('zero', 0),
    ('negative', -1),
    ('bool_true', True),
    ('bool_false', False),
    ('float', 5.0),
    ('missing', object()),
)
_MISSING = INVALID_DURATIONS[-1][1]


def good_probe(name, key='a'):
    return {
        'backend': name,
        'device_key': key * 64,
        'free_bytes': 2**30,
        'total_bytes': 2**31,
        'reserve_bytes': 768 * 1024**2,
    }


def make_reply(name, kind, elapsed_ns=5):
    if kind == 'ok':
        reply = {
            'restored': True,
            'probe': good_probe(name, 'a' if name == 'cuda' else 'b'),
        }
    elif kind == 'error':
        reply = {'restored': True, 'error': 'probe_failed'}
    elif kind == 'unsupported_visibility':
        reply = {'started': False, 'error': 'unsupported_visibility'}
    else:
        raise AssertionError(f'unknown probe kind: {kind}')
    if elapsed_ns is not _MISSING:
        reply['elapsed_ns'] = elapsed_ns
    return reply


def set_duration(record, value):
    if value is _MISSING:
        record.pop('elapsed_ns', None)
    else:
        record['elapsed_ns'] = value


def prepare_auto_route(cuda_kind='ok', rocm_kind='ok', elapsed_ns=5):
    base = {'engine': 'dense', 'batch': 1}
    space = {'engine': ['dense', 'cuda-64', 'rocm-64'], 'batch': [1, 8]}
    kinds = {'cuda': cuda_kind, 'rocm': rocm_kind}
    calls, emitted = [], []

    def run(request, timeout):
        backend = request['backend']
        calls.append(backend)
        return make_reply(backend, kinds[backend], elapsed_ns=elapsed_ns)

    with patch.object(admission.time, 'monotonic_ns', return_value=0):
        initial, filtered, route = admission.prepare(
            base, space, 'auto', 1, run=run,
            emit=lambda kind, data: emitted.append((kind, data)),
            deadline=10**12, build='test-build', state={})
    header = {'route': route, 'plan': {'base': initial, 'space': filtered}}
    return header, emitted, calls


def build_offline_log(cuda_kind='ok', rocm_kind='ok'):
    """Build a complete, consistent schema v4 log with no worker launch."""
    base, space = profiles.plan(None, cuda=True, rocm=True)
    defaults, controls = tune.system.control_space()
    base.update(defaults)
    space.update(controls)
    kinds = {'cuda': cuda_kind, 'rocm': rocm_kind}
    probe_records = []

    def run_probe(request, timeout):
        return make_reply(request['backend'], kinds[request['backend']], elapsed_ns=17)

    with patch.object(admission.time, 'monotonic_ns', return_value=0):
        initial, filtered, route = admission.prepare(
            base, space, 'auto', 1, run=run_probe,
            emit=lambda kind, data: probe_records.append((kind, data)),
            deadline=10**12, build='test-build', state={})

    plan = dict(
        base=initial, space=filtered, max_trials=0, plateau=1, seconds=60,
        min_gain_pct=5, max_peak_bytes=512 * 1024 * 1024,
        strategy='coverage', cohort_policy=search.COHORT_POLICY,
    )
    events = []
    now = [1_000]

    def clock():
        now[0] += 10
        return now[0]

    def runner(config, split, seed, remaining_s):
        packed_sizes = {'i16': 4096 * 2, 'int8': 4096, 'int4': 4096 // 2}
        return {
            'restored': True,
            'case_digest': 'c' * 64,
            'elapsed_ns': 100,
            'correct': 256,
            'total': 256,
            'peak_bytes': 1024,
            'effective': dict(config),
            'details': {
                'executed_backend': 'cpu',
                'features': 1024,
                'classes': 4,
                'quantization_verified': True,
                'packed_bytes': packed_sizes[config['precision']],
                'engine': config['engine'],
                'context': config['context'],
                'memory': config['memory'],
                'batch': config['batch'],
                'cache_entries': 0 if config['memory'] == 'stream' else 256,
                'cache_hits': 0,
            },
        }

    report = search.search(
        **plan, runner=runner, on_event=events.append, clock=clock)
    outcome = dict(report)
    outcome.pop('events')
    inventory = hardware.probe()
    header = {
        'schema': tune.SCHEMA,
        'build': tune.build_digest(),
        'workload': 'generated-classifier/1',
        'host': {'state': 'off'},
        'manifest_sha256': None,
        'binding': digest(None),
        'missing_confirmations': [],
        'runtimes': {},
        'hardware': inventory,
        'capability_sha256': hardware.identity(inventory),
        'route': route,
        'controls': digest({}),
        'masks_sha256': digest({}),
        'python': [3, 13, 0],
        'utc': '2027-01-01T00:00:00+00:00',
        'plan': plan,
    }
    records = list(probe_records)
    records.append(('plan', header))
    records.extend(('event', event) for event in events)
    records.append(('outcome', outcome))
    return records


def encode_chain(records):
    prior = '0' * 64
    lines = []
    for seq, (kind, data) in enumerate(records):
        entry = {'seq': seq, 'prior': prior, 'kind': kind, 'data': data}
        raw = json.dumps(entry, sort_keys=True, separators=(',', ':'),
                         ensure_ascii=True, allow_nan=False).encode('ascii')
        prior = sha256(raw).hexdigest()
        entry['sha256'] = prior
        lines.append(json.dumps(entry, sort_keys=True, separators=(',', ':'),
                                ensure_ascii=True, allow_nan=False).encode('ascii') + b'\n')
    return b''.join(lines)


def replay_records(records):
    output = []
    with patch.object(tune, 'emit', side_effect=output.append):
        code = tune.replay(io.BytesIO(encode_chain(records)), None)
    return code, output


class ProbeDurationTests(unittest.TestCase):
    def test_live_probe_result_enforces_duration_bounds(self):
        for target_backend, target_index in (('cuda', 0), ('rocm', 1)):
            for kind in ('ok', 'error', 'unsupported_visibility'):
                for label, duration in VALID_DURATIONS:
                    with self.subTest(backend=target_backend, kind=kind,
                                      case=label, duration=duration):
                        kinds = {'cuda': 'ok', 'rocm': 'ok'}
                        kinds[target_backend] = kind
                        emitted, calls = [], []

                        def run(request, timeout):
                            backend = request['backend']
                            calls.append(backend)
                            elapsed = duration if backend == target_backend else 5
                            return make_reply(backend, kinds[backend], elapsed_ns=elapsed)

                        with patch.object(admission.time, 'monotonic_ns', return_value=0):
                            initial, filtered, route = admission.prepare(
                                {'engine': 'dense', 'batch': 1},
                                {'engine': ['dense', 'cuda-64', 'rocm-64'], 'batch': [1, 8]},
                                'auto', 1, run=run,
                                emit=lambda k, d: emitted.append((k, d)),
                                deadline=10**12, build='test-build', state={})
                        self.assertEqual(calls, ['cuda', 'rocm'])
                        self.assertEqual(emitted[target_index * 2 + 1][1]['elapsed_ns'],
                                         duration)
                        header = {'route': route,
                                  'plan': {'base': initial, 'space': filtered}}
                        admission.validate_route(header, emitted, [])

                for label, duration in INVALID_DURATIONS:
                    with self.subTest(backend=target_backend, kind=kind,
                                      case=label, duration=duration):
                        kinds = {'cuda': 'ok', 'rocm': 'ok'}
                        kinds[target_backend] = kind
                        emitted, calls = [], []

                        def run(request, timeout):
                            backend = request['backend']
                            calls.append(backend)
                            elapsed = duration if backend == target_backend else 5
                            return make_reply(backend, kinds[backend], elapsed_ns=elapsed)

                        with patch.object(admission.time, 'monotonic_ns', return_value=0):
                            with self.assertRaisesRegex(Invalid, '^probe_response$'):
                                admission.prepare(
                                    {'engine': 'dense', 'batch': 1},
                                    {'engine': ['dense', 'cuda-64', 'rocm-64'], 'batch': [1, 8]},
                                    'auto', 1, run=run,
                                    emit=lambda k, d: emitted.append((k, d)),
                                    deadline=10**12, build='test-build', state={})
                        if target_backend == 'cuda':
                            self.assertEqual(calls, ['cuda'])
                            self.assertEqual([k for k, _ in emitted], ['probe_begin'])
                        else:
                            self.assertEqual(calls, ['cuda', 'rocm'])
                            self.assertEqual([k for k, _ in emitted],
                                             ['probe_begin', 'probe_end', 'probe_begin'])

    def test_validate_route_replays_duration_bounds_for_every_outcome_and_backend(self):
        for target_backend, target_index in (('cuda', 0), ('rocm', 1)):
            for kind in ('ok', 'error', 'unsupported_visibility'):
                cuda_kind = kind if target_backend == 'cuda' else 'ok'
                rocm_kind = kind if target_backend == 'rocm' else 'ok'
                header, base_records, calls = prepare_auto_route(
                    cuda_kind=cuda_kind, rocm_kind=rocm_kind, elapsed_ns=5)
                self.assertEqual(calls, ['cuda', 'rocm'])
                # Unmodified capture validates cleanly.
                admission.validate_route(header, base_records, [])

                for label, duration in VALID_DURATIONS:
                    with self.subTest(backend=target_backend, kind=kind,
                                      case=label, duration=duration):
                        records = copy.deepcopy(base_records)
                        set_duration(records[target_index * 2 + 1][1], duration)
                        admission.validate_route(header, records, [])

                for label, duration in INVALID_DURATIONS:
                    with self.subTest(backend=target_backend, kind=kind,
                                      case=label, duration=duration):
                        records = copy.deepcopy(base_records)
                        set_duration(records[target_index * 2 + 1][1], duration)
                        with self.assertRaisesRegex(Invalid, '^probe_mismatch$'):
                            admission.validate_route(header, records, [])

    def test_full_offline_replay_catches_only_probe_duration_mismatch(self):
        for target_backend, target_index in (('cuda', 0), ('rocm', 1)):
            for kind in ('ok', 'error', 'unsupported_visibility'):
                cuda_kind = kind if target_backend == 'cuda' else 'ok'
                rocm_kind = kind if target_backend == 'rocm' else 'ok'
                base_records = build_offline_log(cuda_kind=cuda_kind, rocm_kind=rocm_kind)
                code, output = replay_records(base_records)
                self.assertEqual(code, 0)
                self.assertEqual(len(output), 1)
                self.assertTrue(output[0]['matches_install'])

                for label, duration in VALID_DURATIONS:
                    with self.subTest(backend=target_backend, kind=kind,
                                      case=label, duration=duration):
                        records = copy.deepcopy(base_records)
                        set_duration(records[target_index * 2 + 1][1], duration)
                        code, output = replay_records(records)
                        self.assertEqual(code, 0)
                        self.assertEqual(len(output), 1)

                for label, duration in INVALID_DURATIONS:
                    with self.subTest(backend=target_backend, kind=kind,
                                      case=label, duration=duration):
                        records = copy.deepcopy(base_records)
                        set_duration(records[target_index * 2 + 1][1], duration)
                        expected = '^non-wire value$' if label == 'float' else '^probe_mismatch$'
                        with self.assertRaisesRegex(Invalid, expected):
                            replay_records(records)

    def test_legacy_route_preserves_compatibility_and_bounds_duration(self):
        header, base_records, _ = prepare_auto_route(
            cuda_kind='ok', rocm_kind='unsupported_visibility', elapsed_ns=5)
        legacy_header = copy.deepcopy(header)
        legacy_header['route'].pop('runtime_engine_options')

        # Valid durations keep legacy routes working.
        for label, duration in VALID_DURATIONS:
            with self.subTest(case=label, duration=duration):
                records = copy.deepcopy(base_records)
                set_duration(records[3][1], duration)
                admission.validate_route(legacy_header, records, [], legacy=True)

        # Invalid durations are rejected with probe_mismatch on legacy routes too.
        for label, duration in INVALID_DURATIONS:
            with self.subTest(case=label, duration=duration):
                records = copy.deepcopy(base_records)
                set_duration(records[3][1], duration)
                with self.assertRaisesRegex(Invalid, '^probe_mismatch$'):
                    admission.validate_route(legacy_header, records, [], legacy=True)

    def test_shared_predicate_matches_between_live_and_replay(self):
        self.assertTrue(admission._valid_elapsed_ns(1))
        self.assertTrue(admission._valid_elapsed_ns(MAX_ELAPSED_NS))
        for _, value in INVALID_DURATIONS:
            self.assertFalse(admission._valid_elapsed_ns(None if value is _MISSING else value))


if __name__ == '__main__':
    unittest.main()
