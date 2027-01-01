"""An installed copy with a deterministic fake accelerator and no vendor imports."""
import json
from hashlib import sha256
import copy
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SKILL = Path(__file__).resolve().parents[1] / 'device-lab'
sys.path.insert(0, str(SKILL / 'scripts'))
import admission


def rechain(events):
    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
    prior = '0' * 64
    for event in events:
        event.pop('sha256')
        event['prior'] = prior
        prior = event['sha256'] = sha256(encode(event)).hexdigest()
    return b''.join(encode(e) + b'\n' for e in events)

# Exercise the entire launcher, router, measurement, selection and replay. Fake
# accelerator math runs on CPU. Never import or call a device library here.
FAKE = """
import os
class KernelError(ValueError):
    pass
def probe(name):
    if name != 'cuda':
        raise KernelError('backend_unavailable')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '7':
        raise KernelError('invalid_mask')
    return dict(backend=name, device_key='a'*64, free_bytes=2**30,
                total_bytes=2**31, reserve_bytes=768*1024**2)
def score(weights, inputs, variant):
    matrix = [[sum(a*b for a,b in zip(w,x)) for w in weights] for x in inputs]
    return matrix, dict(backend='cuda', variant=variant, synchronized=True,
                        block_size=int(variant.split('-')[1]), parity_verified=True,
                        dispatches=1, elapsed_ns=1, free_bytes_before=2**30,
                        total_bytes=2**31, workspace_bytes=4096,
                        reserve_bytes=768*1024**2)
"""

FAKE_ROCM = """
import os
class KernelError(ValueError):
    pass
def probe(name):
    if name != 'rocm':
        raise KernelError('backend_unavailable')
    if (os.environ.get('ROCR_VISIBLE_DEVICES') != '7,4' or
            os.environ.get('HIP_VISIBLE_DEVICES') != '0' or
            os.environ.get('GPU_DEVICE_ORDINAL') is not None):
        raise KernelError('invalid_mask')
    return dict(backend=name, device_key='b'*64, free_bytes=2**30,
                total_bytes=2**31, reserve_bytes=768*1024**2)
def score(weights, inputs, variant):
    if (os.environ.get('ROCR_VISIBLE_DEVICES') != '7,4' or
            os.environ.get('HIP_VISIBLE_DEVICES') != '0' or
            os.environ.get('GPU_DEVICE_ORDINAL') is not None):
        raise KernelError('invalid_mask')
    matrix = [[sum(a*b for a,b in zip(w,x)) for w in weights] for x in inputs]
    return matrix, dict(backend='rocm', variant=variant, synchronized=True,
                        block_size=int(variant.split('-')[1]), parity_verified=True,
                        dispatches=1, elapsed_ns=1, free_bytes_before=2**30,
                        total_bytes=2**31, workspace_bytes=4096,
                        reserve_bytes=768*1024**2)
"""


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        dest = self.root / 'installed skill'
        shutil.copytree(SKILL, dest)
        self.script = dest / 'scripts' / 'tune.py'
        self.kernels = self.script.with_name('kernels.py')
        self.kernels.write_text(FAKE)

    def invoke(self, *args, raw=b'', code=0, ambient=None):
        env = {'HOME': str(self.root), 'PATH': '/usr/bin:/bin',
               'CUDA_VISIBLE_DEVICES': '4,7'}
        if ambient is not None:
            env = {'HOME': str(self.root), 'PATH': '/usr/bin:/bin'}
            env.update(ambient)
        p = subprocess.run([sys.executable, '-IB', str(self.script), *args], input=raw,
                           capture_output=True, timeout=30, cwd=self.root,
                           env=env)
        self.assertEqual(p.returncode, code, p.stderr or p.stdout[-512:])
        self.assertNotIn(b'4,7', p.stdout + p.stderr)
        return p.stdout

    def prepared_route(self, mode, engines, result_by_backend=None, index=1):
        base = {'engine': 'dense', 'batch': 1}
        space = {'engine': engines, 'batch': [1, 8]}
        emitted = []
        results = result_by_backend or {}

        def run(request, timeout):
            return copy.deepcopy(results[request['backend']])

        initial, filtered, route = admission.prepare(
            base, space, mode, index, run=run if result_by_backend is not None else None,
            emit=lambda kind, data: emitted.append((kind, data)),
            deadline=10**30, build='test-build', state={})
        header = {'route': route, 'plan': {'base': initial, 'space': filtered}}
        return header, emitted

    @staticmethod
    def good_probe(name):
        return {'restored': True, 'elapsed_ns': 5, 'probe': {
            'backend': name, 'device_key': 'a' * 64, 'free_bytes': 2**30,
            'total_bytes': 2**31, 'reserve_bytes': 768 * 1024**2}}

    def test_validate_route_accepts_prepare_record_shapes(self):
        cases = [
            self.prepared_route('cpu', ['dense', 'sparse'], index=None),
            self.prepared_route('auto-cuda', ['dense', 'cuda-64'],
                                {'cuda': self.good_probe('cuda')}),
            self.prepared_route('auto-cuda', ['dense', 'cuda-64'],
                                {'cuda': {'started': False,
                                          'error': 'unsupported_visibility',
                                          'elapsed_ns': 7}}),
            self.prepared_route('auto', ['dense', 'cuda-64', 'rocm-64'], {
                'cuda': self.good_probe('cuda'), 'rocm': {
                    'restored': True, 'elapsed_ns': 9, 'probe': {
                        'backend': 'rocm', 'device_key': 'b' * 64,
                        'free_bytes': 2**30, 'total_bytes': 2**31,
                        'reserve_bytes': 768 * 1024**2}}}),
        ]
        for header, records in cases:
            with self.subTest(backends=header['route']['selection']['probe_backends']):
                admission.validate_route(header, records, [])

    def test_prepare_uses_remaining_worker_budget_and_replays_completed_probes(self):
        base = {'engine': 'dense', 'batch': 1}
        space = {'engine': ['dense', 'cuda-64'], 'batch': [1, 8]}
        start = 1_000_000_000
        for budget_ns, expected_timeout in ((30_000_000_000, 15.0),
                                            (2_500_000_000, 2.5)):
            now = [start]
            calls, emitted = [], []

            def clock():
                return now[0]

            def run(request, timeout):
                calls.append((copy.deepcopy(request), timeout))
                now[0] += 100_000_000
                return {'restored': True, 'elapsed_ns': 100_000_000,
                        'probe': self.good_probe('cuda')['probe']}

            with patch.object(admission.time, 'monotonic_ns', side_effect=clock):
                initial, filtered, route = admission.prepare(
                    base, space, 'auto-cuda', 1, run=run,
                    emit=lambda kind, data: emitted.append((kind, data)),
                    deadline=start + budget_ns, build='build-x', state={'x': 1})
            self.assertEqual([kind for kind, _ in emitted], ['probe_begin', 'probe_end'])
            self.assertEqual(calls, [({'kind': 'probe', 'backend': 'cuda',
                                       'device_index': 1, 'build': 'build-x',
                                       'controls': {'x': 1}}, expected_timeout)])
            header = {'route': route, 'plan': {'base': initial, 'space': filtered}}
            admission.validate_route(header, emitted, [])

    def test_prepare_deadline_equality_and_expiry_between_backends(self):
        base = {'engine': 'dense', 'batch': 1}
        space = {'engine': ['dense', 'cuda-64', 'rocm-64'], 'batch': [1, 8]}
        start = 100
        for expire_in_callback in (False, True):
            now = [start]
            calls, emitted = [], []

            def clock():
                return now[0]

            def run(request, timeout):
                calls.append((copy.deepcopy(request), timeout))
                if expire_in_callback:
                    now[0] = start + 1_000_000_000
                return {'restored': True, 'elapsed_ns': 1,
                        'probe': self.good_probe(request['backend'])['probe']}

            deadline = start if not expire_in_callback else start + 1_000_000_000
            with patch.object(admission.time, 'monotonic_ns', side_effect=clock):
                with self.assertRaisesRegex(ValueError, '^probe_deadline$'):
                    admission.prepare(base, space, 'auto', 1, run=run,
                                      emit=lambda kind, data: emitted.append((kind, data)),
                                      deadline=deadline, build='build-x', state={})
            self.assertEqual([kind for kind, _ in emitted],
                             ['probe_begin'] if not expire_in_callback else
                             ['probe_begin', 'probe_end', 'probe_begin'])
            self.assertEqual([c[0]['backend'] for c in calls],
                             [] if not expire_in_callback else ['cuda'])
            if expire_in_callback:
                self.assertEqual(calls, [({'kind': 'probe', 'backend': 'cuda',
                                           'device_index': 1, 'build': 'build-x',
                                           'controls': {}}, 1.0)])
                self.assertEqual(emitted[0], ('probe_begin',
                                              {'backend': 'cuda', 'device_index': 1}))
                self.assertEqual(emitted[1], ('probe_end', {
                    'backend': 'cuda', 'observation': self.good_probe('cuda')['probe'],
                    'elapsed_ns': 1, 'started': True}))
                self.assertEqual(emitted[2], ('probe_begin',
                                              {'backend': 'rocm', 'device_index': 1}))

    def test_prepare_refusal_and_quarantine_have_distinct_started_state(self):
        base = {'engine': 'dense', 'batch': 1}
        space = {'engine': ['dense', 'cuda-64', 'rocm-64'], 'batch': [1, 8]}

        def exercise(raw):
            emitted, calls = [], []

            def run(request, timeout):
                calls.append((copy.deepcopy(request), timeout))
                return copy.deepcopy(raw)

            with patch.object(admission.time, 'monotonic_ns', return_value=0):
                try:
                    result = admission.prepare(base, space, 'auto-cuda', 1, run=run,
                                               emit=lambda kind, data: emitted.append((kind, data)),
                                               deadline=10**12, build='b', state={})
                    return result, emitted, calls
                except ValueError as exc:
                    return str(exc), emitted, calls

        result, emitted, calls = exercise({'started': False,
                                           'error': 'unsupported_visibility',
                                           'elapsed_ns': 5})
        self.assertEqual(emitted, [
            ('probe_begin', {'backend': 'cuda', 'device_index': 1}),
            ('probe_end', {'backend': 'cuda', 'observation':
                           {'error': 'unsupported_visibility'}, 'elapsed_ns': 5,
                           'started': False})])
        self.assertEqual(calls, [({'kind': 'probe', 'backend': 'cuda',
                                   'device_index': 1, 'build': 'b', 'controls': {}}, 15.0)])
        # A refusal is recorded as evidence and validation replays the route.
        initial, filtered, route = result
        admission.validate_route({'route': route, 'plan': {'base': initial, 'space': filtered}},
                                 emitted, [])

        for raw in ({'started': True, 'elapsed_ns': 5},
                    {'started': True, 'restored': False, 'elapsed_ns': 5,
                     'probe': self.good_probe('cuda')['probe']}):
            with self.subTest(raw=raw):
                error, failed_events, failed_calls = exercise(raw)
                self.assertIn(error, {'probe_response', 'probe_quarantine'})
                self.assertEqual(failed_events,
                                 [('probe_begin', {'backend': 'cuda', 'device_index': 1})])
                self.assertEqual(failed_calls, [({'kind': 'probe', 'backend': 'cuda',
                                                  'device_index': 1, 'build': 'b',
                                                  'controls': {}}, 15.0)])

    def test_prepare_quarantines_malformed_worker_replies_before_recording_or_dispatch(self):
        base = {'engine': 'dense', 'batch': 1}
        space = {'engine': ['dense', 'cuda-64', 'rocm-64'], 'batch': [1, 8]}
        valid = {'restored': True, 'elapsed_ns': 5,
                 'probe': self.good_probe('cuda')['probe']}
        refusal = {'error': 'unsupported_visibility', 'elapsed_ns': 5}
        secret = 'untrusted-diagnostic-marker'
        malformed = {
            'refusal missing started': refusal,
            'refusal claiming start': dict(refusal, started=True),
            'refusal claiming restoration': dict(refusal, started=False, restored=True),
            'restored refusal missing started': dict(refusal, restored=True),
            'restored refusal claiming start': dict(refusal, started=True, restored=True),
            'ordinary failure denying start': dict(
                started=False, error='probe_failed', elapsed_ns=5, restored=True),
            'refusal inside probe': dict(valid, probe={'error': 'unsupported_visibility'}),
            'ordinary failure inside probe': dict(valid, probe={'error': 'probe_failed'}),
            'missing elapsed': {'restored': True, 'probe': self.good_probe('cuda')['probe']},
            'extra field': dict(valid, diagnostic=secret),
            'mixed outcomes': dict(valid, error='probe_failed'),
            'missing outcome': {'restored': True, 'elapsed_ns': 5},
            'zero duration': dict(valid, elapsed_ns=0),
            'negative duration': dict(valid, elapsed_ns=-1),
            'boolean duration': dict(valid, elapsed_ns=True),
            'float duration': dict(valid, elapsed_ns=5.0),
        }

        for label, reply in malformed.items():
            with self.subTest(reply=label):
                calls, emitted = [], []

                def run(request, timeout):
                    calls.append(copy.deepcopy(request))
                    return copy.deepcopy(reply)

                with patch.object(admission.time, 'monotonic_ns', return_value=0):
                    with self.assertRaises(ValueError) as caught:
                        admission.prepare(
                            base, space, 'auto', 1, run=run,
                            emit=lambda kind, data: emitted.append((kind, data)),
                            deadline=10**12, build='b', state={})
                self.assertIn(str(caught.exception), {'probe_response', 'probe_quarantine'})
                self.assertNotIn(secret, str(caught.exception))
                self.assertEqual([call['backend'] for call in calls], ['cuda'])
                self.assertEqual([kind for kind, _ in emitted], ['probe_begin'])

    def test_prepare_valid_probe_records_round_trip_before_next_backend(self):
        base = {'engine': 'dense', 'batch': 1}
        space = {'engine': ['dense', 'cuda-64', 'rocm-64'], 'batch': [1, 8]}
        now = [100]
        emitted, calls = [], []

        def run(request, timeout):
            calls.append(request['backend'])
            now[0] += 1
            return {'restored': True, 'elapsed_ns': 1,
                    'probe': self.good_probe(request['backend'])['probe']}

        with patch.object(admission.time, 'monotonic_ns', side_effect=lambda: now[0]):
            initial, filtered, route = admission.prepare(
                base, space, 'auto', 1, run=run,
                emit=lambda kind, data: emitted.append((kind, data)),
                deadline=10**12, build='b', state={})
        self.assertEqual(calls, ['cuda', 'rocm'])
        self.assertEqual([kind for kind, _ in emitted],
                         ['probe_begin', 'probe_end', 'probe_begin', 'probe_end'])
        header = {'route': route, 'plan': {'base': initial, 'space': filtered}}
        admission.validate_route(header, emitted, [])

    def test_prepare_planning_does_not_consume_worker_budget(self):
        now = [123]
        emitted = []
        with patch.object(admission.time, 'monotonic_ns', side_effect=lambda: now[0]):
            initial, filtered, route = admission.prepare(
                {'engine': 'dense'}, {'engine': ['dense', 'cuda-64']}, 'auto', 1,
                run=None, emit=lambda kind, data: emitted.append((kind, data)),
                deadline=123, build='b', state={})
        self.assertEqual(now, [123])
        self.assertEqual(emitted, [])
        self.assertEqual(route['probes'], {})
        self.assertTrue(route['selection']['provisional'])
        self.assertEqual(initial['engine'], 'dense')
        self.assertIn('cuda-64', filtered['engine'])

    def test_validate_route_rejects_each_extra_or_missing_probe_record_field(self):
        probe = {'cuda': self.good_probe('cuda')}
        header, records = self.prepared_route('auto-cuda', ['dense', 'cuda-64'], probe)
        begin_fields = ('backend', 'device_index')
        end_fields = ('backend', 'observation', 'elapsed_ns', 'started')
        for kind, expected in (('probe_begin', begin_fields), ('probe_end', end_fields)):
            for field in expected:
                changed = copy.deepcopy(records)
                record = next(data for name, data in changed if name == kind)
                del record[field]
                with self.subTest(kind=kind, operation='remove', field=field):
                    with self.assertRaisesRegex(ValueError, '^probe_mismatch$'):
                        admission.validate_route(header, changed, [])
            changed = copy.deepcopy(records)
            record = next(data for name, data in changed if name == kind)
            injected = 'untrusted-diagnostic-marker'
            record[injected] = 'attacker supplied detail'
            with self.subTest(kind=kind, operation='add'):
                with self.assertRaises(ValueError) as caught:
                    admission.validate_route(header, changed, [])
                self.assertEqual(str(caught.exception), 'probe_mismatch')
                self.assertNotIn(injected, str(caught.exception))

    def test_validate_route_binds_order_identity_and_requested_index(self):
        probes = {
            'cuda': self.good_probe('cuda'),
            'rocm': {'restored': True, 'elapsed_ns': 9, 'probe': {
                'backend': 'rocm', 'device_key': 'b' * 64,
                'free_bytes': 2**30, 'total_bytes': 2**31,
                'reserve_bytes': 768 * 1024**2}},
        }
        header, records = self.prepared_route(
            'auto', ['dense', 'cuda-64', 'rocm-64'], probes)
        baseline = copy.deepcopy(header['plan'])

        mutations = {}
        changed = copy.deepcopy(records)
        changed[0:2], changed[2:4] = changed[2:4], changed[0:2]
        mutations['swapped pairs'] = changed
        changed = copy.deepcopy(records)
        changed[1], changed[2] = changed[2], changed[1]
        mutations['interleaved pairs'] = changed
        changed = copy.deepcopy(records)
        changed[2] = copy.deepcopy(changed[0])
        mutations['repeated backend'] = changed
        changed = copy.deepcopy(records)
        changed[1][1]['observation'], changed[3][1]['observation'] = (
            changed[3][1]['observation'], changed[1][1]['observation'])
        mutations['exchanged observations'] = changed
        changed = copy.deepcopy(records)
        changed[2][1]['device_index'] = 2
        mutations['different requested index'] = changed
        changed = copy.deepcopy(records)
        changed[0][1]['device_index'] = True  # bool compares equal to integer 1
        mutations['boolean requested index'] = changed

        for label, changed in mutations.items():
            with self.subTest(mutation=label):
                self.assertEqual(header['plan'], baseline)
                with self.assertRaisesRegex(ValueError, '^probe_mismatch$'):
                    admission.validate_route(header, changed, [])
                self.assertEqual(header['plan'], baseline)

    def test_validate_route_binds_started_status_and_visibility_refusal(self):
        # A failed probe which started is recorded with started=True.
        failed, failed_records = self.prepared_route(
            'auto', ['dense', 'cuda-64', 'rocm-64'], {
                'cuda': {'restored': True, 'error': 'probe_failed', 'elapsed_ns': 6},
                'rocm': self.good_probe('rocm')})
        baseline = copy.deepcopy(failed['plan'])
        self.assertEqual(failed_records[1][1]['started'], True)
        admission.validate_route(failed, failed_records, [])
        failed_records[1][1]['started'] = False
        with self.assertRaisesRegex(ValueError, '^probe_mismatch$'):
            admission.validate_route(failed, failed_records, [])
        self.assertEqual(failed['plan'], baseline)

        refused, refused_records = self.prepared_route(
            'auto', ['dense', 'cuda-64', 'rocm-64'], {
                'cuda': {'started': False, 'error': 'unsupported_visibility',
                         'elapsed_ns': 7},
                'rocm': self.good_probe('rocm')})
        baseline = copy.deepcopy(refused['plan'])
        self.assertEqual(refused_records[1][1]['started'], False)
        admission.validate_route(refused, refused_records, [])
        refused_records[1][1]['started'] = True
        with self.assertRaisesRegex(ValueError, '^probe_mismatch$'):
            admission.validate_route(refused, refused_records, [])
        self.assertEqual(refused['plan'], baseline)

        # A successful finish from the second backend cannot complete a refusal.
        refused, records = self.prepared_route(
            'auto', ['dense', 'cuda-64', 'rocm-64'], {
                'cuda': {'started': False, 'error': 'unsupported_visibility',
                         'elapsed_ns': 7},
                'rocm': self.good_probe('rocm')})
        records[1] = copy.deepcopy(records[3])
        with self.assertRaisesRegex(ValueError, '^probe_mismatch$'):
            admission.validate_route(refused, records, [])

    def test_validate_route_accepts_probe_identity_and_binds_arm_device_key(self):
        probes = {
            'cuda': self.good_probe('cuda'),
            'rocm': {'restored': True, 'elapsed_ns': 9, 'probe': {
                'backend': 'rocm', 'device_key': 'b' * 64,
                'free_bytes': 2**30, 'total_bytes': 2**31,
                'reserve_bytes': 768 * 1024**2}},
        }
        header, records = self.prepared_route(
            'auto', ['dense', 'cuda-64', 'rocm-64'], probes)
        admission.validate_route(header, records, [])

        for backend, key, other_key in (('cuda', 'a' * 64, 'b' * 64),
                                        ('rocm', 'b' * 64, 'a' * 64)):
            with self.subTest(backend=backend):
                admission.validate_route(header, records, [self.linear_arm(backend, key)])
                with self.assertRaisesRegex(ValueError, '^device_mismatch$'):
                    admission.validate_route(header, records,
                                             [self.linear_arm(backend, other_key)])

    def test_validate_route_binds_backend_when_cuda_and_rocm_share_device_key(self):
        shared_key = 'a' * 64
        probes = {'cuda': self.good_probe('cuda'), 'rocm': self.good_probe('rocm')}
        self.assertEqual(probes['cuda']['probe']['device_key'], shared_key)
        self.assertEqual(probes['rocm']['probe']['device_key'], shared_key)
        header, records = self.prepared_route(
            'auto', ['dense', 'cuda-64', 'rocm-64'], probes)
        self.assertEqual(set(header['route']['selection']['permitted_backends']),
                         {'cpu', 'cuda', 'rocm'})
        admission.validate_route(header, records, [])

        arms = {
            'cuda': self.linear_arm('cuda', shared_key, total=5, batch=3,
                                    elapsed=10, kernel=7),
            'rocm': self.linear_arm('rocm', shared_key, total=5, batch=3,
                                    elapsed=10, kernel=7),
        }
        cpu_arm = {'kind': 'after', 'status': 'ok',
                   'config': {'engine': 'dense', 'batch': 1},
                   'result': {'total': 1, 'elapsed_ns': 10,
                              'details': {'executed_backend': 'cpu'}}}

        # Correct pairs survive either event order, and a CPU baseline stays valid.
        for label, events in (
                ('cuda then rocm', [arms['cuda'], arms['rocm']]),
                ('rocm then cuda', [arms['rocm'], arms['cuda']]),
                ('cpu baseline', [cpu_arm]),
                ('cpu with both accelerators', [cpu_arm, arms['cuda'], arms['rocm']]),
                ('reversed with cpu', [arms['rocm'], arms['cuda'], cpu_arm])):
            with self.subTest(valid=label):
                admission.validate_route(header, records, copy.deepcopy(events))

        snapshot = copy.deepcopy((header, records, arms))
        for target, other in (('cuda', 'rocm'), ('rocm', 'cuda')):
            mutations = (
                ('executed_backend', 'backend_mismatch',
                 lambda a, o: a['result']['details'].__setitem__(
                     'executed_backend', other)),
                ('kernel_backend', 'missing_dispatch',
                 lambda a, o: a['result']['details'].__setitem__(
                     'kernel_backend', other)),
                ('kernel_variant', 'missing_dispatch',
                 lambda a, o: a['result']['details'].__setitem__(
                     'kernel_variant', o['result']['details']['kernel_variant'])),
                ('whole_dispatch_proof', 'backend_mismatch',
                 lambda a, o: a['result'].__setitem__(
                     'details', copy.deepcopy(o['result']['details']))),
            )
            for field, error, mutate in mutations:
                mutated = copy.deepcopy(arms[target])
                mutate(mutated, copy.deepcopy(arms[other]))
                self.assertEqual(mutated['result']['details']['device_key'], shared_key)
                with self.subTest(target=target, swap=field):
                    with self.assertRaisesRegex(ValueError, f'^{error}$'):
                        admission.validate_route(
                            header, records, [mutated, copy.deepcopy(arms[other])])
        self.assertEqual((header, records, arms), snapshot)

    def test_refused_backend_cannot_borrow_admitted_evidence_with_same_device_key(self):
        shared_key = 'a' * 64
        cpu_arm = {'kind': 'after', 'status': 'ok',
                   'config': {'engine': 'dense', 'batch': 1},
                   'result': {'total': 1, 'elapsed_ns': 10,
                              'details': {'executed_backend': 'cpu'}}}
        for refused, admitted in (('cuda', 'rocm'), ('rocm', 'cuda')):
            probes = {
                refused: {'started': False, 'error': 'unsupported_visibility',
                          'elapsed_ns': 7},
                admitted: self.good_probe(admitted),
            }
            header, records = self.prepared_route(
                'auto', ['dense', 'cuda-64', 'rocm-64'], probes)
            self.assertEqual(header['route']['probes'][admitted]['device_key'], shared_key)
            self.assertNotIn(refused, header['route']['selection']['permitted_backends'])
            self.assertIn(admitted, header['route']['selection']['permitted_backends'])
            admitted_arm = self.linear_arm(admitted, shared_key, total=5, batch=3,
                                           elapsed=10, kernel=7)
            admission.validate_route(header, records,
                                     [copy.deepcopy(cpu_arm), copy.deepcopy(admitted_arm)])

            # A refused arm carrying the admitted backend's proof or its own proof fails.
            borrowed = copy.deepcopy(admitted_arm)
            borrowed['config']['engine'] = refused + '-64'
            self.assertEqual(borrowed['result']['details']['device_key'], shared_key)
            with self.subTest(refused=refused, case='borrowed_proof'):
                with self.assertRaisesRegex(ValueError, '^unauthorized_backend$'):
                    admission.validate_route(header, records, [borrowed])

            own = self.linear_arm(refused, shared_key, total=5, batch=3,
                                  elapsed=10, kernel=7)
            with self.subTest(refused=refused, case='refused_own_proof'):
                with self.assertRaisesRegex(ValueError, '^unauthorized_backend$'):
                    admission.validate_route(header, records, [own])

            # An admitted arm cannot borrow the refused backend's identity fields.
            for field, error, mutate in (
                ('executed_backend', 'backend_mismatch',
                 lambda a: a['result']['details'].__setitem__('executed_backend', refused)),
                ('kernel_backend', 'missing_dispatch',
                 lambda a: a['result']['details'].__setitem__('kernel_backend', refused)),
                ('kernel_variant', 'missing_dispatch',
                 lambda a: a['result']['details'].__setitem__(
                     'kernel_variant', refused + '-64')),
                ('whole_dispatch_proof', 'backend_mismatch',
                 lambda a: a['result'].__setitem__(
                     'details', copy.deepcopy(own['result']['details']))),
            ):
                mutated = copy.deepcopy(admitted_arm)
                mutate(mutated)
                self.assertEqual(mutated['result']['details']['device_key'], shared_key)
                with self.subTest(refused=refused, admitted_swap=field):
                    with self.assertRaisesRegex(ValueError, f'^{error}$'):
                        admission.validate_route(header, records, [mutated])

    def test_prepare_fake_callbacks_leave_inputs_unchanged(self):
        base = {'engine': 'dense', 'batch': 1}
        space = {'engine': ['dense', 'cuda-64', 'rocm-64'], 'batch': [1, 8]}
        state = {'control': {'mode': 'safe'}}
        original = copy.deepcopy((base, space, state))
        calls = []
        results = {'cuda': self.good_probe('cuda'), 'rocm': {
            'restored': True, 'elapsed_ns': 9, 'probe': {
                'backend': 'rocm', 'device_key': 'b' * 64,
                'free_bytes': 2**30, 'total_bytes': 2**31,
                'reserve_bytes': 768 * 1024**2}}}

        def run(request, timeout):
            calls.append((copy.deepcopy(request), timeout))
            return copy.deepcopy(results[request['backend']])

        admission.prepare(base, space, 'auto', 1, run=run,
                          emit=lambda kind, data: None, deadline=10**30,
                          build='test-build', state=state)
        self.assertEqual((base, space, state), original)
        self.assertEqual([call[0]['backend'] for call in calls], ['cuda', 'rocm'])

    def test_validate_route_rejects_each_extra_or_missing_route_field(self):
        header, records = self.prepared_route('cpu', ['dense', 'sparse'], index=None)
        route_fields = ('selection', 'probes', 'device_index', 'initial_engine',
                        'engine_options', 'runtime_engine_options')
        for field in route_fields:
            changed = copy.deepcopy(header)
            del changed['route'][field]
            with self.subTest(operation='remove', field=field):
                with self.assertRaisesRegex(ValueError, '^routing_mismatch$'):
                    admission.validate_route(changed, records, [])
        changed = copy.deepcopy(header)
        injected = 'untrusted-diagnostic-marker'
        changed['route'][injected] = 'attacker supplied detail'
        with self.assertRaises(ValueError) as caught:
            admission.validate_route(changed, records, [])
        self.assertEqual(str(caught.exception), 'routing_mismatch')
        self.assertNotIn(injected, str(caught.exception))

    def test_detect_and_plan_never_initialize_gpu(self):
        self.kernels.write_text("raise AssertionError('imported during a passive plan')")
        detected = json.loads(self.invoke('detect'))
        self.assertEqual(detected['hardware']['gpu']['backend_status'], 'not_checked')
        plan = json.loads(self.invoke('plan', '--backend', 'auto'))
        self.assertTrue(plan['route']['selection']['provisional'])
        self.assertEqual(plan['route']['probes'], {})
        self.assertEqual(plan['plan']['base']['engine'], 'dense')
        self.assertIn('rocm-64', plan['plan']['space']['engine'])
        self.assertEqual(self.invoke('plan', '--backend', 'cpu', '--device-index', '1',
                                     code=2), b'')

    def test_strict_pin_narrows_mask_and_replays_dispatch(self):
        trace = self.invoke('baseline', '--backend', 'cuda', '--device-index', '1')
        events = [json.loads(line) for line in trace.splitlines()]
        self.assertEqual([e['kind'] for e in events[:3]], ['probe_begin', 'probe_end', 'plan'])
        base = events[-1]['data']['baseline']
        self.assertEqual(base['effective']['engine'], 'cuda-64')
        self.assertTrue(base['details']['kernel_parity_verified'])
        self.assertEqual(json.loads(self.invoke('verify', raw=trace))['selected_backend'], 'cuda')
        # Even with a recomputed record chain a forged runtime key contradicts the proof.
        original = copy.deepcopy(events)
        events[1]['data']['observation']['device_key'] = 'b' * 64
        self.invoke('verify', raw=rechain(events), code=2)
        events = copy.deepcopy(original)
        events[0]['data']['device_index'] = True
        self.invoke('verify', raw=rechain(events), code=2)
        for index in (-1, 64, True):
            with self.subTest(index=index):
                events = copy.deepcopy(original)
                events[0]['data']['device_index'] = index
                events[2]['data']['route']['device_index'] = index
                self.invoke('verify', raw=rechain(events), code=2)
        events = copy.deepcopy(original)
        events[1]['data']['started'] = False
        self.invoke('verify', raw=rechain(events), code=2)
        events = copy.deepcopy(original)
        after = next(e['data'] for e in events if e['kind'] == 'event'
                     and e['data']['kind'] == 'after' and e['data']['status'] == 'ok')
        after['result']['details']['kernel_dispatches'] = True
        events[-1]['data']['baseline']['details']['kernel_dispatches'] = True
        self.invoke('verify', raw=rechain(events), code=2)

    def test_rocm_strict_pin_uses_reordered_visibility_and_replays_offline(self):
        original_kernels = self.kernels.read_text()
        self.kernels.write_text(FAKE_ROCM)
        ambient = {'ROCR_VISIBLE_DEVICES': '7,4', 'HIP_VISIBLE_DEVICES': '1,0'}
        trace = self.invoke('baseline', '--backend', 'rocm', '--device-index', '1',
                            ambient=ambient)
        events = [json.loads(line) for line in trace.splitlines()]
        self.assertEqual([e['kind'] for e in events[:3]], ['probe_begin', 'probe_end', 'plan'])
        self.assertEqual(events[0]['data'], {'backend': 'rocm', 'device_index': 1})
        observation = events[1]['data']['observation']
        self.assertEqual(observation['backend'], 'rocm')
        self.assertEqual(observation['device_key'], 'b' * 64)
        base = events[-1]['data']['baseline']
        self.assertEqual(base['effective']['engine'], 'rocm-64')
        self.assertEqual(base['details']['kernel_backend'], 'rocm')
        self.assertEqual(events[2]['data']['route']['probes']['rocm']['device_key'],
                         observation['device_key'])
        self.kernels.write_text(original_kernels)
        replay = json.loads(self.invoke('verify', raw=trace,
                                        ambient={'ROCR_VISIBLE_DEVICES': '4',
                                                 'HIP_VISIBLE_DEVICES': '0',
                                                 'GPU_DEVICE_ORDINAL': '2'}, code=3))
        self.assertEqual(replay['status'], 'installation_hold')
        self.assertIsNone(replay['selected_backend'])
        self.assertEqual(replay['selection']['selected_baseline_backend'], 'rocm')
        self.assertNotIn(b'7,4', trace)
        self.assertNotIn(b'1,0', trace)

    def test_rocm_refusal_records_no_started_probe_and_auto_falls_back(self):
        self.kernels.write_text(FAKE_ROCM)
        for backend, index, ambient in (
                ('rocm', 2, {'ROCR_VISIBLE_DEVICES': '7,4', 'HIP_VISIBLE_DEVICES': '1,0'}),
                ('rocm', 0, {'ROCR_VISIBLE_DEVICES': '7,4', 'GPU_DEVICE_ORDINAL': '4'})):
            with self.subTest(backend=backend, index=index, ambient=ambient):
                trace = self.invoke('run', '--backend', backend, '--device-index', str(index),
                                    '--trials', '0', code=3, ambient=ambient)
                events = [json.loads(line) for line in trace.splitlines()]
                self.assertNotIn(b'"kind":"before"', trace)
                end = next(e['data'] for e in events if e['kind'] == 'probe_end')
                self.assertFalse(end['started'])
                self.assertEqual(end['observation'], {'error': 'unsupported_visibility'})
                self.assertNotIn(b'7,4', trace)
                self.assertNotIn(b'1,0', trace)
        ambiguous = {'ROCR_VISIBLE_DEVICES': '17,42', 'HIP_VISIBLE_DEVICES': '1,0',
                     'GPU_DEVICE_ORDINAL': '0'}
        trace = self.invoke('run', '--backend', 'auto', '--device-index', '0', '--trials', '0',
                            ambient=ambiguous)
        replay = json.loads(self.invoke('verify', raw=trace,
                                        ambient={'ROCR_VISIBLE_DEVICES': '9'}))
        self.assertEqual(replay['selected_backend'], 'cpu')
        self.assertEqual(replay['selection']['reasons']['rocm'], 'unsupported_visibility')
        self.assertNotIn(b'7,4', trace)
        self.assertNotIn(b'17,42', trace)

    def test_onnx_dispatch_binds_counts_and_instrumentation(self):
        config = {'engine': 'onnxruntime-cuda'}
        details = {'cases': 2, 'dispatch': {'dispatch_verified': True,
                   'instrumented': True, 'backend': 'CUDAExecutionProvider',
                   'inference_runs': 2, 'cuda_node_events': 2}}
        admission.validate_dispatch(config, details, 2)
        header, records = self.prepared_route(
            'cuda', ['dense', 'onnxruntime-cuda'], {'cuda': self.good_probe('cuda')})
        proof = dict(details, executed_backend='cuda', device_key='a' * 64)
        admission.validate_route(header, records, [
            {'kind': 'after', 'status': 'ok', 'config': config,
             'result': {'total': 2, 'elapsed_ns': 10, 'details': proof}}])
        for field, value in [('cases', True), ('inference_runs', True),
                             ('cuda_node_events', True), ('instrumented', False),
                             ('cases', 3), ('inference_runs', 0), ('cuda_node_events', 1)]:
            with self.subTest(field=field, value=value):
                bad = copy.deepcopy(details)
                (bad if field == 'cases' else bad['dispatch'])[field] = value
                with self.assertRaises(ValueError):
                    admission.validate_dispatch(config, bad, 2)
        for total in (True, None, 0, 3):
            with self.subTest(total=total), self.assertRaises(ValueError):
                admission.validate_dispatch(config, details, total)

    def test_linear_kernel_dispatch_count_matches_batching(self):
        for backend in ('cuda', 'rocm'):
            for total, batch, launches in ((1, 8, 1), (8, 4, 2), (10, 4, 3)):
                variant = backend + '-64'
                details = {'kernel_backend': backend, 'kernel_variant': variant,
                           'batch': batch, 'kernel_dispatches': launches,
                           'kernel_block_size': 64, 'kernel_synchronized': True,
                           'kernel_parity_verified': True, 'kernel_elapsed_ns': 7,
                           'kernel_free_bytes_before': 900 * 1024**2,
                           'kernel_total_bytes': 1200 * 1024**2,
                           'kernel_workspace_bytes': 100 * 1024**2,
                           'kernel_reserve_bytes': 768 * 1024**2}
                with self.subTest(backend=backend, total=total, batch=batch):
                    admission.validate_dispatch({'engine': variant, 'batch': batch}, details, total)
                    for bad_count in (launches - 1, launches + 1):
                        bad = dict(details, kernel_dispatches=bad_count)
                        with self.subTest(kernel_dispatches=bad_count), self.assertRaises(ValueError):
                            admission.validate_dispatch({'engine': variant, 'batch': batch}, bad, total)
                    for key, value in (('batch', batch + 1), ('kernel_block_size', 128)):
                        bad = dict(details, **{key: value})
                        with self.subTest(field=key), self.assertRaises(ValueError):
                            admission.validate_dispatch({'engine': variant, 'batch': batch}, bad, total)
        for total, batch, launches in ((True, 4, 1), (8, True, 2), (8, 4, True)):
            details = {'kernel_backend': 'cuda', 'kernel_variant': 'cuda-64',
                       'batch': batch, 'kernel_dispatches': launches,
                       'kernel_block_size': 64, 'kernel_synchronized': True,
                       'kernel_parity_verified': True}
            with self.subTest(total=total, batch=batch, launches=launches), self.assertRaises(ValueError):
                admission.validate_dispatch({'engine': 'cuda-64', 'batch': batch}, details, total)

    @staticmethod
    def linear_proof(total=5, batch=3, free=900 * 1024**2,
                     capacity=1200 * 1024**2, reserve=768 * 1024**2,
                     workspace=100 * 1024**2, elapsed=7, backend='cuda'):
        return {'kernel_backend': backend, 'kernel_variant': backend + '-64',
                'batch': batch, 'kernel_dispatches': (total + batch - 1) // batch,
                'kernel_block_size': 64, 'kernel_synchronized': True,
                'kernel_parity_verified': True, 'kernel_elapsed_ns': elapsed,
                'kernel_free_bytes_before': free, 'kernel_total_bytes': capacity,
                'kernel_workspace_bytes': workspace, 'kernel_reserve_bytes': reserve}

    def linear_arm(self, backend, key, *, total=1, batch=1, elapsed=10, kernel=7):
        proof = self.linear_proof(total, batch, elapsed=kernel, backend=backend)
        proof.update(executed_backend=backend, device_key=key)
        return {'kind': 'after', 'status': 'ok',
                'config': {'engine': backend + '-64', 'batch': batch},
                'result': {'total': total, 'elapsed_ns': elapsed, 'details': proof}}

    def test_linear_kernel_sum_fits_arm_for_each_batch_shape(self):
        for backend in ('cuda', 'rocm'):
            header, records = self.prepared_route(
                backend, ['dense', backend + '-64'], {backend: self.good_probe(backend)})
            key = header['route']['probes'][backend]['device_key']
            for total in (8, 16, 17):  # One batch, two full batches, short final batch.
                arm = self.linear_arm(backend, key, total=total, batch=8, elapsed=10)
                proof = arm['result']['details']
                for kernel in (0, 7, 10, 11, 2**100):
                    with self.subTest(backend=backend, total=total, kernel=kernel):
                        proof['kernel_elapsed_ns'] = kernel
                        # The worker has no parent interval when it validates dispatch.
                        admission.validate_dispatch(arm['config'], proof, total)
                        if kernel <= 10:
                            admission.validate_route(header, records, [arm])
                        else:
                            with self.assertRaisesRegex(ValueError, '^kernel_elapsed_mismatch$'):
                                admission.validate_route(header, records, [arm])

    def test_linear_kernel_time_is_bound_to_its_own_arm(self):
        for backend in ('cuda', 'rocm'):
            header, records = self.prepared_route(
                backend, ['dense', backend + '-64'], {backend: self.good_probe(backend)})
            key = header['route']['probes'][backend]['device_key']
            short = self.linear_arm(backend, key, elapsed=10, kernel=10)
            long = self.linear_arm(backend, key, elapsed=20, kernel=11)
            admission.validate_route(header, records, [short, long])
            short['result']['details']['kernel_elapsed_ns'] = 11
            for arms in ([short, long], [long, short]):
                with self.subTest(backend=backend, short_first=arms[0] is short):
                    with self.assertRaisesRegex(ValueError, '^kernel_elapsed_mismatch$'):
                        admission.validate_route(header, records, arms)

    def test_linear_dispatch_validates_memory_proof_and_exact_fit(self):
        config = {'engine': 'cuda-64', 'batch': 3}
        proof = self.linear_proof(free=1200 * 1024**2, workspace=432 * 1024**2)
        admission.validate_dispatch(config, proof, 5)
        # One batch can provide min(free) while another provides max(workspace).
        # Each call is feasible, and the aggregate retains enough total capacity
        # even though min(free) is not reserve + max(workspace).
        extrema = self.linear_proof(free=768 * 1024**2, workspace=200 * 1024**2)
        admission.validate_dispatch(config, extrema, 5)

    def test_linear_dispatch_rejects_each_missing_or_invalid_memory_counter(self):
        config = {'engine': 'cuda-64', 'batch': 3}
        counters = ('kernel_dispatches', 'kernel_elapsed_ns', 'kernel_free_bytes_before',
                    'kernel_total_bytes', 'kernel_workspace_bytes',
                    'kernel_reserve_bytes')
        valid = self.linear_proof()
        for field in counters:
            missing = dict(valid)
            del missing[field]
            with self.subTest(field=field, mutation='missing'), self.assertRaises(ValueError):
                admission.validate_dispatch(config, missing, 5)
            for bad in (-1, True):
                changed = dict(valid, **{field: bad})
                with self.subTest(field=field, value=bad), self.assertRaises(ValueError):
                    admission.validate_dispatch(config, changed, 5)

    def test_linear_dispatch_rejects_impossible_capacity_and_reserve(self):
        config = {'engine': 'cuda-64', 'batch': 3}
        valid = self.linear_proof()
        for field, value in (('kernel_free_bytes_before', 1201 * 1024**2),
                             ('kernel_total_bytes', 899 * 1024**2),
                             ('kernel_reserve_bytes', 767 * 1024**2),
                             ('kernel_workspace_bytes', 433 * 1024**2)):
            bad = dict(valid, **{field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                admission.validate_dispatch(config, bad, 5)
        one_dispatch = self.linear_proof(total=3, batch=3,
                                         free=768 * 1024**2,
                                         workspace=200 * 1024**2)
        with self.assertRaises(ValueError):
            admission.validate_dispatch(config, one_dispatch, 3)

    def test_route_rejects_wrong_positive_kernel_count(self):
        trace = self.invoke('baseline', '--backend', 'cuda', '--device-index', '1')
        events = [json.loads(line) for line in trace.splitlines()]
        changed = copy.deepcopy(events)
        after = next(e['data'] for e in changed if e['kind'] == 'event'
                     and e['data']['kind'] == 'after' and e['data']['status'] == 'ok')
        after['result']['details']['kernel_dispatches'] = 2
        with self.assertRaises(ValueError):
            admission.validate_route(events[2]['data'],
                                     [(e['kind'], e['data']) for e in events[:2]],
                                     [e['data'] for e in changed if e['kind'] == 'event'])

    def test_replay_bounds_kernel_time_in_consistent_baseline_evidence(self):
        rocm_env = {'ROCR_VISIBLE_DEVICES': '7,4', 'HIP_VISIBLE_DEVICES': '1,0'}
        for backend, fake, ambient in (('cuda', FAKE, None), ('rocm', FAKE_ROCM, rocm_env)):
            self.kernels.write_text(fake)
            trace = self.invoke('baseline', '--backend', backend, '--device-index', '1',
                                ambient=ambient)
            events = [json.loads(line) for line in trace.splitlines()]
            result = next(e['data']['result'] for e in events if e['kind'] == 'event'
                          and e['data']['kind'] == 'after' and e['data']['status'] == 'ok')
            baseline = events[-1]['data']['baseline']
            self.assertEqual(result, baseline)
            elapsed = result['elapsed_ns']
            for kernel, code in ((0, 0), (elapsed, 0), (elapsed + 1, 2), (2**100, 2)):
                with self.subTest(backend=backend, kernel=kernel):
                    for evidence in (result, baseline):
                        evidence['details']['kernel_elapsed_ns'] = kernel
                    self.invoke('verify', raw=rechain(events), code=code)

    def test_replay_rejects_mutated_memory_proof_after_mocked_arm(self):
        trace = self.invoke('baseline', '--backend', 'cuda', '--device-index', '1')
        events = [json.loads(line) for line in trace.splitlines()]
        # The fixture's mocked arm produced a successful proof and replay accepts it.
        self.assertEqual(json.loads(self.invoke('verify', raw=trace))['selected_backend'], 'cuda')
        for field, value in (('kernel_elapsed_ns', True),
                             ('kernel_free_bytes_before', 2**31 + 1),
                             ('kernel_workspace_bytes', -1),
                             ('kernel_reserve_bytes', 1)):
            changed = copy.deepcopy(events)
            changed_after = next(e['data'] for e in changed if e['kind'] == 'event'
                                 and e['data']['kind'] == 'after' and e['data']['status'] == 'ok')
            changed_after['result']['details'][field] = value
            changed[-1]['data']['baseline']['details'][field] = value
            with self.subTest(field=field, value=value):
                self.invoke('verify', raw=rechain(changed), code=2)

    def test_auto_fallback_and_explicit_refusals(self):
        trace = self.invoke('run', '--backend', 'auto', '--device-index', '9',
                            '--trials', '0')
        replay = json.loads(self.invoke('verify', raw=trace))
        self.assertEqual(replay['selected_backend'], 'cpu')
        self.assertEqual(replay['selection']['reasons']['cuda'], 'unsupported_visibility')
        denied = self.invoke('run', '--backend', 'cuda', '--device-index', '9', code=3)
        self.assertNotIn(b'"kind":"before"', denied)
        self.assertIsNone(json.loads(self.invoke('verify', raw=denied, code=3))['recommendation'])

    def test_cpu_only_skips_accelerators(self):
        self.kernels.write_text(FAKE.replace('if name !=', "raise AssertionError()\n    if name !="))
        trace = self.invoke('baseline')
        self.assertNotIn(b'probe_begin', trace)
        self.assertEqual(json.loads(self.invoke('verify', raw=trace))['selected_backend'], 'cpu')


if __name__ == '__main__':
    unittest.main()
