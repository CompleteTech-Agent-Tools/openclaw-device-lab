"""Run the installed OpenClaw skill from a clean, unrelated directory."""
import json
import importlib.util
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SKILL = Path(__file__).resolve().parents[1] / 'device-lab'


class InstalledTuning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.skill = cls.root / 'private skill'
        shutil.copytree(SKILL, cls.skill)
        cls.script = cls.skill / 'scripts' / 'tune.py'

    def invoke(self, *args, data=b'', code=0):
        result = subprocess.run([sys.executable, '-IB', str(self.script), *args],
                                input=data, cwd=self.root, capture_output=True, timeout=30,
                                env={'HOME': str(self.root), 'PATH': '/usr/bin:/bin'})
        self.assertEqual(result.returncode, code, result.stderr or result.stdout[-1200:])
        return result.stdout

    def test_plan_and_baseline_are_separate(self):
        plan = json.loads(self.invoke('plan', '--axes', 'engine'))
        self.assertEqual(plan['plan']['space']['engine'], ['dense', 'sparse'])
        self.assertEqual(plan['plan']['space']['precision'], ['i16'])
        self.assertNotIn(b'cuda-64', json.dumps(plan).encode())
        self.assertIn(b'cuda-64', self.invoke('plan', '--cuda'))
        raw = self.invoke('baseline')
        events = list(map(json.loads, raw.splitlines()))
        self.assertEqual([e['kind'] for e in events], ['plan', 'event', 'event', 'event', 'outcome'])
        self.assertEqual(events[2]['data']['status'], 'ok')
        self.assertTrue(events[2]['data']['result']['restored'])
        self.assertFalse(json.loads(self.invoke('verify', data=raw))['trials'])

    def test_bounded_real_cpu_search_and_evidence(self):
        raw = self.invoke('run', '--trials', '1', '--axes', 'engine')
        lines = raw.splitlines(keepends=True)
        outcome = json.loads(lines[-1])
        replay = json.loads(self.invoke('verify', '--tip', outcome['sha256'], data=raw))
        self.assertEqual(replay['trials'][0]['change'], {'engine': 'sparse'})
        self.assertIn(replay['trials'][0]['decision'], ['reject', 'promote'])
        first = replay['trials'][0]['pairs'][0]
        self.assertEqual(first['saved_basis_points'],
                         (first['control_ns'] - first['candidate_ns']) * 10000 // first['control_ns'])
        self.assertGreater(first['candidate_peak_bytes'], 0)
        self.assertTrue(replay['matches_install'])
        self.assertFalse(replay['deployed'])
        for sample in outcome['data']['trials'][0]['samples']:
            self.assertEqual(sample['status'], 'ok')
            self.assertTrue(sample['result']['restored'])
        self.invoke('verify', '--tip', 'f' * 64, data=raw, code=2)
        self.invoke('verify', data=raw.replace(b'"sparse"', b'"changed"', 1), code=2)
        self.invoke('verify', data=raw + lines[-1], code=2)
        partial = json.loads(self.invoke('verify', data=b''.join(lines[:2]), code=3))
        self.assertEqual(partial['status'], 'incomplete_hold')
        self.assertIsNone(partial['recommendation'])

    def test_replay_rejects_rechained_contradictions(self):
        raw = self.invoke('baseline')
        records = list(map(json.loads, raw.splitlines()))

        def rechained(mutate):
            lines = json.loads(json.dumps(records))
            mutate(lines)
            tip = '0' * 64
            output = []
            for line in lines:
                body = {k: line[k] for k in ('seq', 'prior', 'kind', 'data')}
                body['prior'] = tip
                canonical = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'),
                                                  ensure_ascii=False).encode()
                tip = sha256(canonical(body)).hexdigest()
                output.append(canonical({**body, 'sha256': tip}) + b'\n')
            return b''.join(output), tip

        mutations = [
            lambda r: r[0]['data'].__setitem__('workload', 'device-lab/gguf/1'),
            lambda r: r[0]['data'].__setitem__('workload', 'device-lab/linear/1'),
            lambda r: r[0]['data'].__setitem__('workload', 'device-lab/onnx-classifier/1'),
            lambda r: r[0]['data'].__setitem__('binding', 'f' * 64),
            lambda r: r[0]['data'].__setitem__('manifest_sha256', 'f' * 64),
            lambda r: r[0]['data'].__setitem__('runtimes', []),
            # available_bytes is intentionally excluded from hardware.identity;
            # replay must still reject a reading that exceeds physical memory.
            lambda r: r[0]['data']['hardware']['memory'].__setitem__(
                'available_bytes', r[0]['data']['hardware']['memory']['total_bytes'] + 1),
            lambda r: r[-1]['data'].__setitem__('events', []),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                evidence, tip = rechained(mutate)
                self.invoke('verify', '--tip', tip, data=evidence, code=2)

        sentinel = 'private-control-sentinel-7f31'
        controls = [
            # The static control space may be restricted: a known option that
            # was not offered cannot become the base value during replay.
            lambda p: p['base'].__setitem__('affinity', None),
            # bool is an int subclass in Python, but is not an emitted choice.
            lambda p: p['base'].__setitem__('nice_delta', True),
            # Validate all offered options, including axes the baseline never
            # visited. These strings must never surface in a replay summary.
            lambda p: p['space']['scheduler'].append(sentinel),
            lambda p: p['base'].__setitem__('address_mib', sentinel),
        ]
        for mutate_plan in controls:
            def mutate_both_plans(lines):
                mutate_plan(lines[0]['data']['plan'])
                mutate_plan(lines[-1]['data']['plan'])

            with self.subTest(control_mutation=mutate_plan):
                evidence, tip = rechained(mutate_both_plans)
                output = self.invoke('verify', '--tip', tip, data=evidence, code=2)
                self.assertEqual(output, b'')
                self.assertNotIn(sentinel.encode(), output)
        # Even if the build digest matches, a plan without a cohort policy
        # may only be replayed for history. Unknown policies fail closed.
        def without_policy(lines):
            for line in (lines[0], lines[-1]):
                self.assertEqual(line['data']['plan'].pop('cohort_policy'), 'run/1')
        evidence, tip = rechained(without_policy)
        archived = json.loads(self.invoke('verify', '--tip', tip, data=evidence, code=3))
        self.assertEqual(archived['status'], 'installation_hold')
        self.assertIsNone(archived['recommendation'])
        self.assertIsNone(archived['selected_backend'])
        def unknown_policy(lines):
            for line in (lines[0], lines[-1]):
                line['data']['plan']['cohort_policy'] = 'unknown'
        evidence, tip = rechained(unknown_policy)
        self.invoke('verify', '--tip', tip, data=evidence, code=2)
        self.invoke('verify', data=raw)

    def test_campaign_header_metadata_is_checked_offline(self):
        raw = self.invoke('baseline')
        records = list(map(json.loads, raw.splitlines()))

        def rechained(mutate):
            lines = json.loads(json.dumps(records))
            mutate(lines[0]['data'])
            tip = '0' * 64
            output = []
            for line in lines:
                body = {k: line[k] for k in ('seq', 'prior', 'kind', 'data')}
                body['prior'] = tip
                canonical = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'),
                                                  ensure_ascii=False).encode()
                tip = sha256(canonical(body)).hexdigest()
                output.append(canonical({**body, 'sha256': tip}) + b'\n')
            return b''.join(output), tip

        # The writer's header verifies successfully as historical evidence.
        self.assertEqual(json.loads(self.invoke('verify', data=raw))['status'], 'replayed')

        # datetime.isoformat() omits fractional seconds when microseconds are zero.
        evidence, tip = rechained(lambda h: h.__setitem__('utc', '2026-12-30T12:00:00+00:00'))
        replay = json.loads(self.invoke('verify', '--tip', tip, data=evidence))
        self.assertEqual(replay['status'], 'replayed')

        mutations = [
            lambda h: h.pop('controls'),
            lambda h: h.pop('masks_sha256'),
            lambda h: h.pop('python'),
            lambda h: h.pop('utc'),
            lambda h: h.__setitem__('controls', 'injected controls'),
            lambda h: h.__setitem__('controls', True),
            lambda h: h.__setitem__('controls', {'affinity': {'nested': True}}),
            lambda h: h.__setitem__('masks_sha256', 'A' * 64),
            lambda h: h.__setitem__('masks_sha256', 'g' * 64),
            lambda h: h.__setitem__('build', 'A' * 64),
            lambda h: h.__setitem__('build', 'g' * 64),
            lambda h: h.__setitem__('binding', 'A' * 64),
            lambda h: h.__setitem__('binding', 'g' * 64),
            lambda h: h.__setitem__('capability_sha256', 'A' * 64),
            lambda h: h.__setitem__('capability_sha256', 'g' * 64),
            lambda h: h.__setitem__('manifest_sha256', 'A' * 64),
            lambda h: h.__setitem__('manifest_sha256', 'g' * 64),
            lambda h: h.__setitem__('python', [3, 13]),
            lambda h: h.__setitem__('python', [3, True, 0]),
            lambda h: h.__setitem__('python', [3, 13, '0']),
            lambda h: h.__setitem__('utc', 'not a timestamp: injected text'),
            lambda h: h.__setitem__('utc', '2026-02-30T12:00:00+00:00'),
            lambda h: h.__setitem__('utc', '2026-12-30T12:00:00'),
            lambda h: h.__setitem__('unexpected', 'injected text'),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                evidence, tip = rechained(mutate)
                output = self.invoke('verify', '--tip', tip, data=evidence, code=2)
                self.assertNotIn(b'injected text', output)
                self.assertEqual(output, b'')

    def test_onnx_workload_axis_bounds_are_checked_offline(self):
        # Exercise the validator replay calls directly with a synthetic header;
        # no manifest or model artifact is opened by this path.
        code = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import tune, admission
h = json.load(sys.stdin)
try:
    admission.validate_route(h, [], [])
    tune.validate_workload(h)
except Exception as exc:
    raise SystemExit(2)
'''

        def header(models, contexts):
            space = {
                'engine': ['onnxruntime'], 'model': models, 'context': contexts,
                'padding': ['context'], 'memory': ['default'],
                'affinity': ['inherit'], 'scheduler': ['inherit'],
                'nice_delta': [0], 'address_mib': [0],
            }
            base = {key: values[0] for key, values in space.items()}
            base.update(affinity='inherit', scheduler='inherit', nice_delta=0, address_mib=0)
            selection = {'mode': 'cpu', 'provisional': False,
                         'selected_baseline_backend': 'cpu',
                         'permitted_backends': ['cpu'], 'reasons': {},
                         'probe_backends': []}
            return {
                'workload': 'device-lab/onnx-classifier/1',
                'plan': {'base': base, 'space': space},
                'route': {'selection': selection, 'probes': {}, 'device_index': None,
                          'initial_engine': 'onnxruntime',
                          'engine_options': ['onnxruntime']},
                'manifest_sha256': 'a' * 64, 'binding': 'b' * 64,
                'runtimes': {'numpy': None, 'onnx': None, 'onnxruntime': None},
                'missing_confirmations': [],
            }

        def validate(value, accepted):
            result = subprocess.run(
                [sys.executable, '-IB', '-c', code, str(self.script.parent)],
                input=json.dumps(value).encode(), cwd=self.root,
                capture_output=True, timeout=30,
                env={'HOME': str(self.root), 'PATH': '/usr/bin:/bin'})
            self.assertEqual(result.returncode, 0 if accepted else 2,
                             result.stderr.decode(errors='replace') +
                             result.stdout.decode(errors='replace'))

        validate(header(['alpha'], [8]), True)
        validate(header(['alpha', 'beta'], list(range(1, 17))), True)
        # The added choice need not have appeared in any trial: shape validity
        # applies to the complete searched axis, not just observed candidates.
        validate(header(['alpha', 'beta', 'gamma'], [8]), False)
        validate(header(['alpha'], list(range(1, 18))), False)

    def test_gguf_replay_binds_successful_arm_artifacts(self):
        # Validate the replay projection directly: it uses only recorded arm
        # evidence and never reads a model or imports the inference runtime.
        spec = importlib.util.spec_from_file_location('installed_tune_gguf_test', self.script)
        tune = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tune)

        def arm(variant, context, digest, file_type, split='dev', status='ok', **details):
            evidence = {'cpu_only': True, 'greedy': True, 'runtime_version': '0.4.2',
                        'model_sha256': digest, 'file_type': file_type}
            evidence.update(details)
            return {'kind': 'after', 'status': status, 'split': split,
                    'config': {'variant': variant, 'n_ctx': context},
                    'result': {'details': evidence}}

        a = 'a' * 64
        b = 'b' * 64
        c = 'c' * 64
        # A variant may appear at multiple contexts. A second observed variant
        # must have its own stable digest and type. Unvisited variants add no
        # evidence and are therefore not required here.
        valid = [arm('alpha', 128, a, 2, 'baseline'),
                 arm('alpha', 256, a, 2, 'dev'),
                 arm('beta', 128, b, 3, 'dev'),
                 arm('beta', 256, b, 3, 'confirm-1')]
        tune.validate_gguf_evidence(valid)

        contradictions = [
            # Each phase is independently checked, including baseline and
            # confirmation rather than only development samples.
            [arm('alpha', 128, a, 2, 'baseline'), arm('alpha', 256, c, 2, 'dev')],
            [arm('alpha', 128, a, 2, 'baseline'), arm('alpha', 256, a, 2, 'dev'),
             arm('alpha', 256, c, 2, 'confirm-1')],
            [arm('alpha', 128, a, 2, 'baseline'), arm('alpha', 256, a, 2, 'dev'),
             arm('beta', 128, b, 3, 'dev'), arm('beta', 256, b, 4, 'confirm-1')],
            [arm('alpha', 128, a, 2), arm('beta', 128, a, 3)],
            [arm('alpha', 128, a, 2), arm('beta', 128, b, 2)],
            [arm('alpha', 128, 'A' * 64, 2, 'baseline')],
            [arm('alpha', 128, a, True)],
            [arm('alpha', 128, a, 2, 'baseline', cpu_only=1)],
            [arm('alpha', 128, a, 2, 'dev', greedy=False)],
            [arm('alpha', 128, a, 2, 'baseline'),
             arm('alpha', 128, a, 2, 'confirm-1', runtime_version='0.4.3')],
        ]
        for events in contradictions:
            with self.subTest(events=events):
                with self.assertRaises(tune.Invalid):
                    tune.validate_gguf_evidence(events)

        # Failed arms and records for variants that were never observed as
        # successful do not establish artifact identities.
        tune.validate_gguf_evidence([
            arm('alpha', 128, a, 2),
            arm('alpha', 256, c, 7, status='failed'),
            arm('unvisited', 128, 'malformed', -1, status='failed'),
        ])

    def test_onnx_replay_binds_successful_arm_evidence(self):
        spec = importlib.util.spec_from_file_location('installed_tune_onnx_test', self.script)
        tune = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tune)

        def arm(model, engine='onnxruntime', context=8, padding='context', split='dev',
                status='ok', artifact=None, cases=2, padded=(8, 8), total=None):
            return {'kind': 'after', 'status': status, 'split': split,
                    'config': {'model': model, 'engine': engine, 'context': context,
                               'padding': padding, 'memory': 'default'},
                    'result': {'total': cases if total is None else total, 'details': {
                        'cases': cases,
                        'artifact_sha256': artifact or ('a' * 64 if model == 'alpha' else 'b' * 64),
                        'runtime': engine, 'padded_min': padded[0], 'padded_max': padded[1]}}}

        def header(options=('onnxruntime',), runtimes=None):
            packages = runtimes or {'numpy': None, 'onnx': None,
                                    **({'onnxruntime': None} if 'onnxruntime' in options else {}),
                                    **({'openvino': None} if 'openvino' in options else {}),
                                    **({'onnxruntime-gpu': None} if 'onnxruntime-cuda' in options else {})}
            space = {'engine': list(options), 'model': ['alpha', 'beta'],
                     'context': [8, 10], 'padding': ['context', 'bucket'],
                     'memory': ['default']}
            return {'workload': 'device-lab/onnx-classifier/1', 'runtimes': packages,
                    'route': {'engine_options': list(options), 'engines': [options[0]]},
                    'plan': {'space': space}}

        good = [arm('alpha', split='baseline'), arm('alpha', split='dev'),
                arm('alpha', split='confirm-1')]
        tune.validate_onnx_evidence(header(), good)
        tune.validate_onnx_evidence(header(), [
            arm('alpha', context=10, padding='bucket', split='baseline', padded=(8, 10)),
            arm('alpha', context=10, padding='bucket', split='dev', padded=(10, 10))])
        tune.validate_onnx_evidence(header(), good + [
            arm('alpha', split='confirm-2', status='failed', artifact='bad', cases=True,
                padded=(-1, 999))])

        contradictions = [
            [arm('alpha', split='baseline'), arm('alpha', split='dev', artifact='c' * 64)],
            [arm('alpha', split='baseline'), arm('beta', split='dev', artifact='a' * 64)],
            [arm('alpha', split='baseline', cases=True)],
            [arm('alpha', split='dev', cases=3, total=2)],
            [arm('alpha', split='dev', engine='openvino')],
            [arm('alpha', split='dev', padded=(7, 8))],
            [arm('alpha', split='dev', padded=(8, 16))],
            [arm('alpha', context=10, padding='bucket', split='dev', padded=(6, 10))],
        ]
        for events in contradictions:
            with self.subTest(events=events):
                with self.assertRaises(tune.Invalid):
                    tune.validate_onnx_evidence(header(), events)

        filtered = header(('onnxruntime', 'openvino'),
                          {'numpy': 'unknown-numpy', 'onnx': 'unknown-onnx',
                           'onnxruntime': 'unknown-ort', 'openvino': 'unknown-ov'})
        tune.validate_onnx_evidence(filtered, [arm('alpha', split='baseline')])

    def test_onnx_replay_rechecks_rechained_synthetic_campaign(self):
        # Start with a real baseline stream so the record framing and chain
        # are authentic. The synthetic report keeps replay's ONNX header and
        # arm validation active while isolating unrelated hardware/search checks.
        spec = importlib.util.spec_from_file_location('installed_tune_onnx_chain_test', self.script)
        tune = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tune)
        source = list(map(json.loads, self.invoke('baseline').splitlines()))

        def chain(mutate):
            lines = json.loads(json.dumps(source))
            mutate(lines)
            tip = '0' * 64
            output = []
            for index, line in enumerate(lines):
                body = {'seq': index, 'prior': tip, 'kind': line['kind'],
                        'data': line['data']}
                raw = json.dumps(body, sort_keys=True, separators=(',', ':')).encode()
                tip = sha256(raw).hexdigest()
                output.append(json.dumps({**body, 'sha256': tip}, sort_keys=True,
                                         separators=(',', ':')).encode() + b'\n')
            return b''.join(output), tip

        def adapt(lines, bad=None):
            header = lines[0]['data']
            outcome = lines[-1]['data']
            plan = {'base': {'engine': 'onnxruntime', 'model': 'alpha', 'context': 8,
                             'padding': 'context', 'memory': 'default', 'affinity': None,
                             'scheduler': 'other', 'nice_delta': 0, 'address_mib': 0},
                    'space': {'engine': ['onnxruntime', 'openvino'], 'model': ['alpha', 'beta'],
                              'context': [8], 'padding': ['context'], 'memory': ['default'],
                              'affinity': [None], 'scheduler': ['other'], 'nice_delta': [0],
                              'address_mib': [0]},
                    'strategy': 'coverage', 'cohort_policy': 'run/1', 'max_trials': 0,
                    'seconds': 60, 'plateau': 1, 'min_gain_pct': 5,
                    'max_peak_bytes': 536870912}
            header.update(workload='device-lab/onnx-classifier/1',
                          manifest_sha256='c' * 64, binding='d' * 64,
                          runtimes={'numpy': None, 'onnx': None, 'onnxruntime': 'future-ort',
                                    'openvino': 'future-ov'},
                          route={**header['route'], 'initial_engine': 'onnxruntime',
                                 'engine_options': ['onnxruntime', 'openvino'],
                                 'engines': ['onnxruntime']}, plan=plan)
            if bad == 'packages':
                header['runtimes'].pop('openvino')
            outcome.update(plan=plan, stop='trial_limit', trials=[])
            lines[0]['data'] = header
            lines[-1]['data'] = outcome
            # Replace baseline's generated-workload events with replayable
            # ONNX arm evidence for all three campaign phases.
            lines[1:-1] = []
            artifact = 'a' * 64
            arm_events = []
            for split in ('baseline', 'dev', 'confirm-1'):
                details = {'runtime': 'onnxruntime', 'cases': 2, 'artifact_sha256': artifact,
                           'padded_min': 8, 'padded_max': 8}
                config = dict(model='alpha', engine='onnxruntime', context=8,
                              padding='context', memory='default')
                if bad == 'padding' and split == 'dev':
                    details['padded_min'] = 7
                if bad == 'identity' and split == 'confirm-1':
                    details['artifact_sha256'] = 'b' * 64
                arm_events.append({'kind': 'event', 'data': {'kind': 'after', 'status': 'ok',
                                     'split': split, 'config': config,
                                     'result': {'total': 2, 'details': details}}})
            lines[1:1] = arm_events

        for bad in (None, 'padding', 'identity', 'packages'):
            with self.subTest(bad=bad):
                evidence, tip = chain(lambda rows: adapt(rows, bad))
                with patch.object(tune.admission, 'validate_route'), \
                     patch.object(tune.hardware, 'validate_inventory'), \
                     patch.object(tune.hardware, 'identity', return_value=source[0]['data']['capability_sha256']), \
                     patch.object(tune.search, 'verify_report', return_value=True), \
                     patch.object(tune.host_trials, 'verify'), \
                     patch.object(tune, 'emit'):
                    stream = __import__('io').BytesIO(evidence)
                    if bad is None:
                        self.assertEqual(tune.replay(stream, tip), 0)
                    else:
                        with self.assertRaises(tune.Invalid):
                            tune.replay(stream, tip)

    def test_prior_schema_completed_streams_are_safe_holds(self):
        source = list(map(json.loads, self.invoke('baseline').splitlines()))
        sentinel = 'unchecked-archive-sentinel-7b21'

        def archived(schema):
            records = json.loads(json.dumps(source))
            records[0]['data']['schema'] = schema
            # These fields were copied into the old replay output without
            # validation. Keep route and search material intact for their
            # version-specific checks.
            records[0]['data']['workload'] = sentinel + '-workload'
            records[0]['data']['host'] = sentinel + '-host'
            tip = '0' * 64
            output = []
            for line in records:
                body = {k: line[k] for k in ('seq', 'prior', 'kind', 'data')}
                body['prior'] = tip
                canonical = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'),
                                                  ensure_ascii=False).encode()
                tip = sha256(canonical(body)).hexdigest()
                output.append(canonical({**body, 'sha256': tip}) + b'\n')
            return b''.join(output), tip

        for schema in ('device-lab/tuning/1', 'device-lab/tuning/2'):
            with self.subTest(schema=schema):
                raw, tip = archived(schema)
                worker = self.script.with_name('worker.py')
                marker = self.root / 'worker-called'
                original = worker.read_bytes()
                try:
                    worker.write_text("from pathlib import Path\nPath(" + repr(str(marker)) +
                                      ").write_text('called')\n")
                    result = self.invoke('verify', '--tip', tip, data=raw, code=3)
                    replay = json.loads(result)
                    self.assertFalse(marker.exists())
                finally:
                    worker.write_bytes(original)
                self.assertEqual(replay['status'], 'historical_hold')
                self.assertEqual(replay['records'], len(source))
                self.assertEqual(replay['tip'], tip)
                self.assertIsNone(replay['recommendation'])
                self.assertNotIn(sentinel.encode(), result)
                self.assertEqual(replay['host'], 'withheld')
                self.assertEqual(replay['workload'], 'historical')
                self.assertEqual(replay['selection'], 'withheld')

                # The independent tip and the record chain remain mandatory.
                self.invoke('verify', '--tip', 'f' * 64, data=raw, code=2)
                self.invoke('verify', data=raw[:-2], code=2)

                # Rechaining does not make a broken search report valid.
                records = json.loads(json.dumps(list(map(json.loads, raw.splitlines()))))
                records[-1]['data']['stop'] = sentinel
                tip2 = '0' * 64
                broken = []
                for line in records:
                    body = {k: line[k] for k in ('seq', 'prior', 'kind', 'data')}
                    body['prior'] = tip2
                    canonical = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'),
                                                      ensure_ascii=False).encode()
                    tip2 = sha256(canonical(body)).hexdigest()
                    broken.append(canonical({**body, 'sha256': tip2}) + b'\n')
                invalid = self.invoke('verify', '--tip', tip2, data=b''.join(broken), code=2)
                self.assertNotIn(sentinel.encode(), invalid)

    def test_refusal_and_resource_hold(self):
        for args in (('run', '--trials', '129'), ('baseline', '--cuda'),
                     ('run', '--axes', 'engine,unknown'), ('run', '--seconds', '0')):
            self.assertEqual(self.invoke(*args, code=2), b'')
        raw = self.invoke('run', '--peak-mib', '1', code=3)
        replay = json.loads(self.invoke('verify', data=raw, code=3))
        self.assertEqual(replay['stop'], 'peak_limit')
        self.assertIsNone(replay['recommendation'])
        self.assertFalse(replay['trials'])

    def test_installation_change_withholds_recommendation(self):
        raw = self.invoke('baseline')
        implementation = self.script.with_name('model.py')
        original = implementation.read_bytes()
        try:
            implementation.write_bytes(original + b'\n# updated\n')
            replay = json.loads(self.invoke('verify', data=raw, code=3))
            self.assertFalse(replay['matches_install'])
            self.assertIsNone(replay['recommendation'])
        finally:
            implementation.write_bytes(original)

    def test_change_during_last_arm_prevents_outcome(self):
        # Inject drift in a disposable installed copy, never in the source tree.
        implementation = self.script.with_name('system_tuning.py')
        original = implementation.read_bytes()
        try:
            implementation.write_bytes(original + b"""
_real_runner = run_worker
def run_worker(*args):
    result = _real_runner(*args)
    with Path(__file__).open('a') as out:
        out.write('# drift')
    return result
""")
            raw = self.invoke('baseline', code=3)
            self.assertEqual(json.loads(raw.splitlines()[-1])['data']['kind'], 'drift_hold')
            self.assertIsNone(json.loads(self.invoke('verify', data=raw, code=3))['recommendation'])
        finally:
            implementation.write_bytes(original)

    def test_incomplete_install_refused_before_trial(self):
        worker = self.script.with_name('worker.py')
        hidden = self.root / 'worker.py'
        worker.rename(hidden)
        try:
            self.assertEqual(self.invoke('run', code=2), b'')
        finally:
            hidden.rename(worker)

    def test_incomplete_replay_holds_with_valid_last_search_kind(self):
        def evidence(records):
            tip = '0' * 64
            output = []
            for seq, (kind, data) in enumerate(records):
                body = dict(seq=seq, prior=tip, kind=kind, data=data)
                canonical = json.dumps(body, sort_keys=True, separators=(',', ':'),
                                       ensure_ascii=False).encode()
                tip = sha256(canonical).hexdigest()
                output.append(json.dumps({**body, 'sha256': tip}, sort_keys=True,
                                         separators=(',', ':'), ensure_ascii=False).encode() + b'\n')
            return b''.join(output), tip

        plan = ('plan', {'schema': 'device-lab/tuning/3'})
        cases = [
            [plan],
            [('probe_begin', {'phase': 'probe'})],
            *[[plan, ('event', {'kind': kind})] for kind in ('before', 'after', 'decision')],
            *[[plan, ('event', {'kind': kind})]
              for kind in ('deadline_hold', 'drift_hold', 'recovery_hold')],
        ]
        for records in cases:
            with self.subTest(records=records):
                raw, tip = evidence(records)
                result = json.loads(self.invoke('verify', '--tip', tip, data=raw, code=3))
                self.assertEqual(result, {
                    'status': 'incomplete_hold', 'records': len(records), 'tip': tip,
                    'last_event': records[-1][1]['kind'] if records[-1][0] == 'event' else None,
                    'recommendation': None, 'deployed': False,
                })

    def test_incomplete_replay_rejects_malformed_search_kind_safely(self):
        sentinel = 'private-kind-sentinel-9f4c'
        cases = [
            ('missing', {'private': sentinel}),
            ('unknown', {'kind': sentinel}),
            ('object', {'kind': {'private': sentinel}}),
            ('list', {'kind': [sentinel]}),
        ]
        for label, event_data in cases:
            with self.subTest(kind=label):
                tip = '0' * 64
                rows = []
                for seq, (kind, data) in enumerate((
                        ('plan', {'schema': 'device-lab/tuning/3'}),
                        ('event', event_data))):
                    body = dict(seq=seq, prior=tip, kind=kind, data=data)
                    canonical = json.dumps(body, sort_keys=True, separators=(',', ':'),
                                           ensure_ascii=False).encode()
                    tip = sha256(canonical).hexdigest()
                    rows.append(json.dumps({**body, 'sha256': tip}, sort_keys=True,
                                           separators=(',', ':'), ensure_ascii=False).encode() + b'\n')
                raw = b''.join(rows)
                result = subprocess.run([sys.executable, '-IB', str(self.script), 'verify'],
                                        input=raw, cwd=self.root, capture_output=True, timeout=30,
                                        env={'HOME': str(self.root), 'PATH': '/usr/bin:/bin'})
                self.assertEqual(result.returncode, 2)
                self.assertNotIn(sentinel.encode(), result.stdout)
                self.assertNotIn(sentinel.encode(), result.stderr)

    def test_replay_aggregate_log_limit_and_framing(self):
        spec = importlib.util.spec_from_file_location('installed_tune_replay_test', self.script)
        tune = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tune)

        chain = tune.Evidence()
        rows = [chain.add('plan', {'schema': tune.SCHEMA, 'padding': 'x' * 80}),
                chain.add('event', {'kind': 'before'})]
        plan = b''.join(tune.canonical(row) + b'\n' for row in rows)
        tip = chain.tip

        class RecordingStream:
            def __init__(self, data):
                self.data = data
                self.offset = 0
                self.requests = []
                self.reads = []

            def readline(self, size=-1):
                self.requests.append(size)
                if self.offset == len(self.data):
                    self.reads.append(b'')
                    return b''
                end = self.data.find(b'\n', self.offset)
                if end < 0:
                    end = len(self.data)
                else:
                    end += 1
                if size >= 0:
                    end = min(end, self.offset + size)
                row = self.data[self.offset:end]
                self.offset = end
                self.reads.append(row)
                return row

        stream = RecordingStream(plan)
        output = []
        with patch.object(tune, 'MAX_LOG', len(plan)), patch.object(tune, 'emit', output.append):
            self.assertEqual(tune.replay(stream, tip), 3)
        self.assertEqual(stream.offset, len(plan))
        self.assertEqual(sum(map(len, stream.reads)), len(plan))
        self.assertEqual([item['status'] for item in output], ['incomplete_hold'])
        self.assertEqual(output[0]['tip'], tip)
        self.assertEqual(stream.requests[0], len(plan) + 1)
        self.assertTrue(all(a > b for a, b in zip(stream.requests, stream.requests[1:])))

        sentinel = b'replay-framing-sentinel-542c'
        oversized = RecordingStream(plan + sentinel)
        with patch.object(tune, 'MAX_LOG', len(plan)), patch.object(tune, 'emit'):
            with self.assertRaises(tune.Invalid) as caught:
                tune.replay(oversized, tip)
        self.assertNotIn(sentinel.decode(), str(caught.exception))
        self.assertEqual(oversized.offset, len(plan) + 1)
        self.assertNotEqual(oversized.offset, len(oversized.data))

        unterminated = RecordingStream(plan[:-1] + sentinel)
        with patch.object(tune, 'MAX_LOG', len(plan) - 2), patch.object(tune, 'emit'):
            with self.assertRaises(tune.Invalid) as caught:
                tune.replay(unterminated, tip)
        self.assertNotIn(sentinel.decode(), str(caught.exception))
        self.assertEqual(unterminated.offset, len(plan) - 1)
        self.assertNotEqual(unterminated.offset, len(unterminated.data))

        # These single-record variants retain the original chain bytes, so
        # replay's canonical-record check rejects each before any output.
        malformed = (
            ('missing final newline', plan[:-1]),
            ('noncanonical whitespace', plan.replace(b',"schema":', b', "schema":', 1)),
            ('duplicate member', plan.replace(b',"schema":', b',"schema":"duplicate","schema":', 1)),
        )
        for label, evidence in malformed:
            with self.subTest(case=label):
                recorder = RecordingStream(evidence)
                output = []
                with patch.object(tune, 'MAX_LOG', len(evidence) + 1), \
                        patch.object(tune, 'emit', output.append):
                    with self.assertRaises((tune.Invalid, ValueError)) as caught:
                        tune.replay(recorder, None)
                self.assertNotIn(sentinel.decode(), str(caught.exception))
                self.assertEqual(output, [])

        # A canonical completed outcome followed by data is rejected before
        # replay can inspect or disclose the trailing sentinel payload.
        completed = tune.Evidence()
        rows = [completed.add('plan', {'schema': tune.SCHEMA, 'padding': 'x' * 80}),
                completed.add('outcome', {}),
                completed.add('event', {'payload': sentinel.decode()})]
        evidence = b''.join(tune.canonical(row) + b'\n' for row in rows)
        recorder = RecordingStream(evidence)
        output = []
        with patch.object(tune, 'MAX_LOG', len(evidence) + 1), \
                patch.object(tune, 'emit', output.append):
            with self.assertRaises(tune.Invalid) as caught:
                tune.replay(recorder, None)
        self.assertNotIn(sentinel.decode(), str(caught.exception))
        self.assertEqual(output, [])


if __name__ == '__main__':
    unittest.main()
