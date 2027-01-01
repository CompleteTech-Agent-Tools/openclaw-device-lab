"""Run the installed OpenClaw skill from a clean, unrelated directory."""
import json
import io
import importlib.util
import io
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from io import BytesIO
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

    @staticmethod
    def rechained(records):
        tip = '0' * 64
        output = []
        for seq, row in enumerate(records):
            body = dict(seq=seq, prior=tip, kind=row['kind'], data=row['data'])
            canonical = json.dumps(body, sort_keys=True, separators=(',', ':'),
                                   ensure_ascii=False).encode()
            tip = sha256(canonical).hexdigest()
            output.append(json.dumps({**body, 'sha256': tip}, sort_keys=True,
                                     separators=(',', ':'), ensure_ascii=False).encode() + b'\n')
        return b''.join(output), tip

    def synthetic_deadline_log(self, raw, elapsed_ns):
        records = list(map(json.loads, raw.splitlines()))
        header, report = records[0]['data'], records[-1]['data']
        header['plan']['seconds'] = report['plan']['seconds'] = 1
        report['elapsed_ns'] = elapsed_ns
        report['clock_trace'][-1] = report['clock_trace'][0] + elapsed_ns
        return self.rechained(records)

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

    def test_current_baseline_replay_enforces_exact_campaign_deadline(self):
        raw = self.invoke('baseline')
        for elapsed_ns, expired in ((999_999_999, False),
                                    (1_000_000_000, True),
                                    (1_000_000_001, True)):
            with self.subTest(elapsed_ns=elapsed_ns):
                evidence, tip = self.synthetic_deadline_log(raw, elapsed_ns)
                replay = json.loads(self.invoke('verify', '--tip', tip, data=evidence,
                                                code=3 if expired else 0))
                if expired:
                    self.assertNotEqual(replay['status'], 'replayed')
                    self.assertIsNone(replay['selected_backend'])
                    self.assertIsNone(replay['recommendation'])
                else:
                    self.assertEqual(replay['status'], 'replayed')
                    self.assertIsNotNone(replay['recommendation'])

    def test_current_promoted_replay_withholds_expired_incumbent(self):
        spec = importlib.util.spec_from_file_location('installed_tune_deadline_test', self.script)
        tune = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tune)

        def runner(config, split, seed, _timeout):
            return {'elapsed_ns': 10 if config['engine'] == 'sparse' else 1000,
                    'correct': 4, 'total': 4, 'peak_bytes': 1024,
                    'effective': dict(config),
                    'case_digest': sha256(f'{split}:{seed}'.encode()).hexdigest(),
                    'restored': True, 'details': {}}

        tick = iter(range(100, 10000, 100))
        report = tune.search.search(
            {'engine': 'dense'}, {'engine': ['dense', 'sparse']}, runner,
            max_trials=1, seconds=1, plateau=1, min_gain_pct=5,
            max_peak_bytes=4096, strategy='coverage', clock=lambda: next(tick))
        self.assertEqual(report['stop'], 'trial_limit')
        self.assertEqual(report['incumbent'], {'engine': 'sparse'})
        report['elapsed_ns'] = 1_000_000_000
        report['clock_trace'][-1] = report['clock_trace'][0] + report['elapsed_ns']

        header = {'schema': tune.SCHEMA, 'plan': report['plan'],
                  'hardware': {}, 'capability_sha256': 'a' * 64,
                  'build': 'b' * 64, 'workload': 'generated-classifier/1',
                  'route': {'selection': 'cpu'}, 'host': {'state': 'off'}}
        outcome = {key: value for key, value in report.items() if key != 'events'}
        rows = [{'kind': 'plan', 'data': header}]
        rows.extend({'kind': 'event', 'data': event} for event in report['events'])
        rows.append({'kind': 'outcome', 'data': outcome})
        evidence, tip = self.rechained(rows)
        output = BytesIO()
        with (patch.object(tune, 'validate_campaign_header'),
              patch.object(tune.admission, 'validate_route'),
              patch.object(tune.hardware, 'validate_inventory'),
              patch.object(tune.hardware, 'identity', return_value=header['capability_sha256']),
              patch.object(tune, 'validate_workload'),
              patch.object(tune, 'validate_linear_evidence'),
              patch.object(tune.host_trials, 'verify'),
              patch.object(tune, 'build_digest', return_value=header['build']),
              patch.object(tune.admission, 'engine', return_value='cpu'),
              patch.object(tune.sys, 'stdout', type('Stdout', (), {'buffer': output})())):
            self.assertEqual(tune.replay(BytesIO(evidence), tip), 3)
        replay = json.loads(output.getvalue())
        self.assertEqual(replay['status'], 'deadline_hold')
        self.assertIsNone(replay['selected_backend'])
        self.assertIsNone(replay['recommendation'])
    def test_evidence_write_completes_canonical_line_before_success(self):
        spec = importlib.util.spec_from_file_location('installed_tune_write_test', self.script)
        tune = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tune)

        class SplitStream:
            def __init__(self, counts):
                self.counts = iter(counts)
                self.data = bytearray()
                self.flushes = 0

            def write(self, data):
                count = min(next(self.counts), len(data))
                self.data.extend(data[:count])
                return count

            def flush(self):
                self.flushes += 1

        evidence = tune.Evidence()
        stream = SplitStream([3, 2, 1000])
        with patch.object(tune.sys, 'stdout', type('Stdout', (), {'buffer': stream})()):
            evidence.send('plan', {'schema': tune.SCHEMA, 'padding': 'x' * 40})
        expected = tune.canonical({
            'seq': 0, 'prior': '0' * 64, 'kind': 'plan',
            'data': {'schema': tune.SCHEMA, 'padding': 'x' * 40},
            'sha256': evidence.tip,
        }) + b'\n'
        self.assertEqual(bytes(stream.data), expected)
        self.assertEqual(stream.flushes, 1)
        replayed = []
        with patch.object(tune, 'emit', replayed.append):
            self.assertEqual(tune.replay(io.BytesIO(expected), evidence.tip), 3)
        self.assertEqual(replayed[0]['tip'], evidence.tip)

    def test_evidence_write_failures_are_sanitized_and_stop_output(self):
        spec = importlib.util.spec_from_file_location('installed_tune_write_failure_test', self.script)
        tune = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tune)

        class BoundedStream:
            def __init__(self, mode):
                self.mode = mode
                self.data = bytearray()
                self.calls = 0

            def write(self, data):
                self.calls += 1
                if self.mode == 'raise':
                    raise OSError('private stream detail')
                if self.mode == 'stall':
                    if self.calls == 1:
                        self.data.extend(data[:2])
                        return 2
                    return 0
                if self.mode == 'invalid':
                    return len(data) + 1
                self.data.extend(data)
                return len(data)

            def flush(self):
                if self.mode == 'flush':
                    raise OSError('private flush detail')

        for mode in ('stall', 'invalid', 'raise', 'flush'):
            with self.subTest(mode=mode):
                stream = BoundedStream(mode)
                visible = []
                with patch.object(tune.sys, 'stdout', type('Stdout', (), {'buffer': stream})()), \
                        patch('builtins.print', side_effect=lambda *a, **k: visible.append((a, k))):
                    with self.assertRaises((OSError, ValueError, TypeError)):
                        tune.emit({'ok': True})
                self.assertFalse(visible)
                if mode == 'stall':
                    self.assertEqual(bytes(stream.data), tune.canonical({'ok': True})[:2])

    def test_interrupted_evidence_stops_campaign_before_dispatch_or_outcome(self):
        spec = importlib.util.spec_from_file_location('installed_tune_campaign_write_test', self.script)
        tune = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tune)

        class FailingStream:
            def __init__(self):
                self.data = bytearray()
                self.calls = 0

            def write(self, data):
                self.calls += 1
                if self.calls == 1:
                    self.data.extend(data[:4])
                    return 4
                raise OSError('private stream detail')

            def flush(self):
                raise AssertionError('incomplete line must not flush')

        stream = FailingStream()
        dispatches = []

        def interrupted_execute(*args):
            evidence = args[10]
            evidence.send('plan', {'synthetic': True})
            dispatches.append('worker')
            return {'stop': 'trial_limit', 'events': []}

        class Stdout:
            buffer = stream

        with patch.object(tune.sys, 'argv', ['tune.py', 'run']), \
                patch.object(tune.sys, 'stdout', Stdout()), \
                patch.object(tune.sys, 'stdin', type('Stdin', (), {'buffer': io.BytesIO()})()), \
                patch.object(tune.os, 'geteuid', return_value=1000), \
                patch.object(tune.profiles, 'read', return_value=None), \
                patch.object(tune.profiles, 'plan', return_value=({'engine': 'dense'}, {'engine': ['dense']})), \
                patch.object(tune.system, 'control_space', return_value=({}, {})), \
                patch.object(tune.system, 'parent_state', return_value={}), \
                patch.object(tune.system, 'visibility_digest', return_value='masks'), \
                patch.object(tune.hardware, 'probe', return_value={}), \
                patch.object(tune.hardware, 'identity', return_value='capability'), \
                patch.object(tune.host_trials, 'requested', return_value=[]), \
                patch.object(tune.search, 'validate_plan'), \
                patch.object(tune.admission, 'prepare', return_value=None), \
                patch.object(tune, 'build_digest', return_value='build'), \
                patch.object(tune, 'execute', side_effect=interrupted_execute), \
                patch('builtins.print') as printed:
            result = tune.main()

        self.assertEqual(result, 2)
        self.assertEqual(dispatches, [])
        self.assertEqual(bytes(stream.data), b'{"da')
        self.assertEqual(printed.call_count, 1)
        self.assertEqual(printed.call_args.kwargs.get('file'), __import__('sys').stderr)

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
        # Even if the build digest matches, a plan without a cohort policy
        # may only be replayed for history. Unknown policies fail closed.
        def without_policy(lines):
            for line in (lines[0], lines[-1]):
                self.assertEqual(line['data']['plan'].pop('cohort_policy'), 'run/2')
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

    def test_tuning3_replay_accepts_five_key_route_as_historical(self):
        records = list(map(json.loads, self.invoke('baseline').splitlines()))
        header = records[0]['data']
        header['schema'] = 'device-lab/tuning/3'
        header['route'].pop('runtime_engine_options')
        tip = '0' * 64
        output = []
        for line in records:
            body = {key: line[key] for key in ('seq', 'prior', 'kind', 'data')}
            body['prior'] = tip
            canonical = lambda value: json.dumps(value, sort_keys=True, separators=(',', ':'),
                                                  ensure_ascii=False).encode()
            tip = sha256(canonical(body)).hexdigest()
            output.append(canonical({**body, 'sha256': tip}) + b'\n')

        replay = json.loads(self.invoke('verify', '--tip', tip, data=b''.join(output), code=3))
        self.assertEqual(replay['status'], 'historical_hold')
        self.assertEqual(replay['schema'], 'device-lab/tuning/3')
        self.assertIsNone(replay['recommendation'])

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
                'affinity': [None], 'scheduler': ['other'],
                'nice_delta': [0], 'address_mib': [0],
            }
            base = {key: values[0] for key, values in space.items()}
            base.update(affinity=None, scheduler='other', nice_delta=0, address_mib=0)
            selection = {'mode': 'cpu', 'provisional': False,
                         'selected_baseline_backend': 'cpu',
                         'permitted_backends': ['cpu'], 'reasons': {},
                         'probe_backends': []}
            return {
                'workload': 'device-lab/onnx-classifier/1',
                'plan': {'base': base, 'space': space},
                'route': {'selection': selection, 'probes': {}, 'device_index': None,
                          'initial_engine': 'onnxruntime',
                          'engine_options': ['onnxruntime'],
                          'runtime_engine_options': ['onnxruntime']},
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

    def test_onnx_runtime_commitment_matches_profile_writer(self):
        # Replay checks the exact distributions the writer records from the
        # original route options, even when backend admission filters options.
        spec = importlib.util.spec_from_file_location('installed_tune_onnx_test', self.script)
        tune = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tune)

        def header(options, selected, runtimes, runtime_options=None):
            if runtime_options is None:
                runtime_options = options
            space = {
                'engine': selected, 'model': ['alpha'], 'context': [8],
                'padding': ['context'], 'memory': ['default'],
                'affinity': [None], 'scheduler': ['other'],
                'nice_delta': [0], 'address_mib': [0],
            }
            base = {key: values[0] for key, values in space.items()}
            return {
                'workload': 'device-lab/onnx-classifier/1',
                'plan': {'base': base, 'space': space},
                'route': {'selection': {}, 'probes': {}, 'device_index': None,
                          'initial_engine': options[0], 'engine_options': options,
                          'runtime_engine_options': runtime_options},
                'manifest_sha256': 'a' * 64, 'binding': 'b' * 64,
                'runtimes': runtimes,
                'missing_confirmations': [],
            }

        def writer_runtimes(options):
            profile = {
                'schema': 'device-lab/onnx-classifier/1',
                'space': {'engine': options},
            }

            def mocked_version(package):
                # Exercise the writer's recorded null for an unavailable
                # distribution without importing or probing any runtime.
                if package == 'onnx':
                    raise tune.profiles.PackageNotFoundError(package)
                return '1.2.3'

            with patch.object(tune.profiles, 'version', side_effect=mocked_version):
                return tune.profiles.versions(profile)

        def accepts(value, accepted):
            if accepted:
                tune.validate_workload(value)
            else:
                with self.assertRaises(tune.Invalid):
                    tune.validate_workload(value)

        cases = [
            (['onnxruntime'], ['onnxruntime']),
            (['openvino'], ['openvino']),
            (['onnxruntime', 'onnxruntime-cuda', 'openvino'],
             ['onnxruntime', 'onnxruntime-cuda', 'openvino']),
            # The route preserves the original list; backend filtering left
            # only the CUDA engine in the searched axis.
            (['onnxruntime', 'onnxruntime-cuda', 'openvino'], ['onnxruntime-cuda']),
        ]
        for options, selected in cases:
            with self.subTest(options=options, selected=selected):
                expected = writer_runtimes(options)
                value = header(options, selected, expected)
                self.assertIsNone(expected['onnx'])
                accepts(value, True)

        # --axes model narrows the searched route to the baseline engine,
        # while profiles.versions still records every manifest engine.
        full_options = ['onnxruntime', 'onnxruntime-cuda', 'openvino']
        narrowed = ['onnxruntime']
        full_runtimes = writer_runtimes(full_options)
        accepts(header(narrowed, narrowed, full_runtimes,
                       runtime_options=full_options), True)

        options = ['onnxruntime', 'onnxruntime-cuda', 'openvino']
        selected = ['onnxruntime-cuda']
        expected = writer_runtimes(options)
        invalid = []
        cpu_options = ['onnxruntime']
        cpu_expected = writer_runtimes(cpu_options)
        extra = dict(cpu_expected)
        extra['openvino'] = '1.2.3'
        invalid.append((cpu_options, ['onnxruntime'], extra))
        missing = dict(expected)
        missing.pop('numpy')
        invalid.append((options, selected, missing))
        swapped = dict(expected)
        swapped['onnxruntime'] = swapped.pop('onnxruntime-gpu')
        invalid.append((options, selected, swapped))
        # A replay header cannot omit packages for engines that were recorded
        # in the original route merely because only one engine was selected.
        selected_only = writer_runtimes(selected)
        invalid.append((options, selected, selected_only))
        for bad_options, bad_selected, runtimes in invalid:
            with self.subTest(runtimes=runtimes):
                accepts(header(bad_options, bad_selected, runtimes), False)

    def test_runtime_engine_options_match_writer_for_all_workloads(self):
        spec = importlib.util.spec_from_file_location('installed_tune_rt_opts_test', self.script)
        tune = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tune)
        sys.path.insert(0, str(self.script.parent))
        try:
            import search
        finally:
            sys.path.pop(0)

        sentinel = 'injected-runtime-opt-9c42'
        inv = tune.hardware.probe()
        cap = tune.hardware.identity(inv)
        build = tune.build_digest()

        def make_chain(workload, base, space, route, runtimes, manifest_sha256, binding,
                       schema=tune.SCHEMA, engine_details=None):
            clock_value = [0]

            def clock():
                clock_value[0] += 1
                return clock_value[0]

            def runner(config, split, _seed, _timeout):
                details = {'executed_backend': 'cpu'}
                if engine_details is not None:
                    details.update(engine_details(config, split))
                return dict(elapsed_ns=1_000_000, correct=256, total=256, peak_bytes=1024,
                            effective=dict(config), case_digest='0' * 64, restored=True,
                            details=details)

            report = search.search(base, space, runner, max_trials=0, seconds=60,
                                   plateau=1, min_gain_pct=5, max_peak_bytes=1_000_000,
                                   strategy='coverage', clock=clock)
            header = {
                'schema': schema, 'build': build, 'workload': workload,
                'host': {'state': 'off'}, 'manifest_sha256': manifest_sha256,
                'binding': binding, 'missing_confirmations': [],
                'runtimes': runtimes, 'hardware': inv, 'capability_sha256': cap,
                'route': route, 'controls': 'e' * 64, 'masks_sha256': 'f' * 64,
                'python': [3, 13, 0], 'utc': '2026-12-30T00:00:00+00:00',
                'plan': report['plan'],
            }
            tip = '0' * 64
            rows = []

            def add(kind, data):
                nonlocal tip
                body = {'seq': len(rows), 'prior': tip, 'kind': kind, 'data': data}
                tip = tune.digest(body)
                rows.append(tune.canonical({**body, 'sha256': tip}) + b'\n')

            add('plan', header)
            for event in report['events']:
                add('event', event)
            add('outcome', {k: v for k, v in report.items() if k != 'events'})
            return b''.join(rows), tip

        def route_for(initial_engine, engine_options, runtime_engine_options):
            permitted = ['cpu']
            selection = {
                'mode': 'cpu', 'provisional': False,
                'selected_baseline_backend': 'cpu',
                'permitted_backends': permitted, 'reasons': {},
                'probe_backends': [],
            }
            return {
                'selection': selection, 'probes': {}, 'device_index': None,
                'initial_engine': initial_engine, 'engine_options': engine_options,
                'runtime_engine_options': runtime_engine_options,
            }

        def assert_accepted(raw, tip, expected_status='replayed'):
            emitted = []
            with patch.object(tune, 'emit', side_effect=emitted.append):
                code = tune.replay(io.BytesIO(raw), tip)
            self.assertEqual(len(emitted), 1)
            self.assertEqual(emitted[0]['status'], expected_status)
            return code, emitted[0]

        def assert_refused(raw, tip):
            emitted = []
            with patch.object(tune, 'emit', side_effect=emitted.append):
                with self.assertRaises(tune.Invalid):
                    tune.replay(io.BytesIO(raw), tip)
            self.assertEqual(emitted, [])

        # 1. Generated workload via subprocess verify (recomputed chain)
        raw_gen = self.invoke('baseline')
        gen_records = list(map(json.loads, raw_gen.splitlines()))

        def rechain_gen(mutate):
            lines = json.loads(json.dumps(gen_records))
            mutate(lines[0]['data']['route'])
            tip = '0' * 64
            out = []
            for line in lines:
                body = {k: line[k] for k in ('seq', 'prior', 'kind', 'data')}
                body['prior'] = tip
                canonical = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'),
                                                  ensure_ascii=False).encode()
                tip = sha256(canonical(body)).hexdigest()
                out.append(canonical({**body, 'sha256': tip}) + b'\n')
            return b''.join(out), tip

        gen_bad = [
            sentinel,
            {'injected': sentinel},
            [],
            ['dense', sentinel],
            ['sparse', 'dense'],
        ]
        for bad in gen_bad:
            with self.subTest(workload='generated-classifier/1', bad=bad):
                ev, tip = rechain_gen(lambda r, b=bad: r.__setitem__('runtime_engine_options', b))
                out = self.invoke('verify', '--tip', tip, data=ev, code=2)
                self.assertEqual(out, b'')
                self.assertNotIn(sentinel.encode(), out)

        # Historical hold with injected runtime_engine_options still holds safely
        # and does not emit the injected data or any recommendation.
        lines = json.loads(json.dumps(gen_records))
        lines[0]['data']['schema'] = 'device-lab/tuning/3'
        lines[0]['data']['route']['runtime_engine_options'] = [sentinel]
        tip_h = '0' * 64
        hist_out = []
        for line in lines:
            body = {k: line[k] for k in ('seq', 'prior', 'kind', 'data')}
            body['prior'] = tip_h
            canonical = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'),
                                              ensure_ascii=False).encode()
            tip_h = sha256(canonical(body)).hexdigest()
            hist_out.append(canonical({**body, 'sha256': tip_h}) + b'\n')
        hist_raw = b''.join(hist_out)
        hist_res = self.invoke('verify', '--tip', tip_h, data=hist_raw, code=3)
        hist_json = json.loads(hist_res)
        self.assertEqual(hist_json['status'], 'historical_hold')
        self.assertIsNone(hist_json['recommendation'])
        self.assertNotIn(sentinel.encode(), hist_res)

        # Generated multi-option route: exact order required; reordered/missing refused.
        def lin_details(config, _split):
            return dict(features=1024, classes=4, quantization_verified=True,
                        packed_bytes=8192, engine=config['engine'],
                        context=config['context'], memory=config['memory'],
                        batch=config['batch'], cache_entries=0, cache_hits=0)

        controls = {'affinity': 'inherit', 'scheduler': 'inherit', 'nice_delta': 0, 'address_mib': 0}
        gen_base = {'engine': 'dense', 'precision': 'i16', 'context': 32,
                    'memory': 'stream', 'batch': 32, **controls}
        gen_space = {**{k: [v] for k, v in gen_base.items()},
                     'engine': ['dense', 'sparse']}
        raw, tip = make_chain(
            'generated-classifier/1', gen_base, gen_space,
            route_for('dense', ['dense', 'sparse'], ['dense', 'sparse']),
            {}, None, tune.digest(None), engine_details=lin_details,
        )
        assert_accepted(raw, tip)
        for bad in (['sparse', 'dense'], ['dense'], ['dense', 'sparse', sentinel],
                    sentinel, {'k': sentinel}):
            with self.subTest(workload='generated-multi', bad=bad):
                raw, tip = make_chain(
                    'generated-classifier/1', gen_base, gen_space,
                    route_for('dense', ['dense', 'sparse'], bad),
                    {}, None, tune.digest(None), engine_details=lin_details,
                )
                assert_refused(raw, tip)

        # 2. Private linear workload: exact order required; reordered/missing/injected refused.
        lin_base = {'engine': 'dense', 'precision': 'i16', 'context': 64,
                    'memory': 'stream', 'batch': 32, **controls}
        lin_space = {**{k: [v] for k, v in lin_base.items()},
                     'engine': ['dense', 'sparse']}

        raw, tip = make_chain(
            'device-lab/linear/1', lin_base, lin_space,
            route_for('dense', ['dense', 'sparse'], ['dense', 'sparse']),
            {}, 'a' * 64, 'b' * 64, engine_details=lin_details,
        )
        assert_accepted(raw, tip)
        for bad in (['sparse', 'dense'], ['dense'], [], sentinel, {'k': sentinel},
                    ['dense', 'sparse', sentinel]):
            with self.subTest(workload='device-lab/linear/1', bad=bad):
                raw, tip = make_chain(
                    'device-lab/linear/1', lin_base, lin_space,
                    route_for('dense', ['dense', 'sparse'], bad),
                    {}, 'a' * 64, 'b' * 64, engine_details=lin_details,
                )
                assert_refused(raw, tip)

        # 3. GGUF workload: must be exact empty list [].
        gguf_base = {'variant': 'alpha', 'n_ctx': 128, 'n_batch': 32,
                     'n_threads': 1, 'use_mmap': True, **controls}
        gguf_space = {k: [v] for k, v in gguf_base.items()}

        def gguf_details(_config, _split):
            return dict(cpu_only=True, greedy=True, runtime_version='0.4.2',
                        model_sha256='c' * 64, file_type=2)

        raw, tip = make_chain(
            'device-lab/gguf/1', gguf_base, gguf_space,
            route_for(None, None, []),
            {'llama-cpp-python': '0.4.2'}, 'a' * 64, 'b' * 64,
            engine_details=gguf_details,
        )
        assert_accepted(raw, tip)
        for bad in ([sentinel], ['llama-cpp-python'], sentinel, {'k': sentinel}, None):
            with self.subTest(workload='device-lab/gguf/1', bad=bad):
                raw, tip = make_chain(
                    'device-lab/gguf/1', gguf_base, gguf_space,
                    route_for(None, None, bad),
                    {'llama-cpp-python': '0.4.2'}, 'a' * 64, 'b' * 64,
                    engine_details=gguf_details,
                )
                assert_refused(raw, tip)

        # 4. ONNX workload: valid CPU and narrowed routes accepted; duplicates with
        # unchanged package keys, missing alternatives, and injections refused.
        onnx_base = {'engine': 'onnxruntime', 'model': 'alpha', 'context': 8,
                     'padding': 'context', 'memory': 'default', **controls}
        onnx_space = {k: [v] for k, v in onnx_base.items()}
        cpu_rt = {'numpy': None, 'onnx': None, 'onnxruntime': None}
        full_rt = {'numpy': None, 'onnx': None, 'onnxruntime': None,
                   'onnxruntime-gpu': None, 'openvino': None}

        # Valid CPU route
        raw, tip = make_chain(
            'device-lab/onnx-classifier/1', onnx_base, onnx_space,
            route_for('onnxruntime', ['onnxruntime'], ['onnxruntime']),
            cpu_rt, 'a' * 64, 'b' * 64,
        )
        assert_accepted(raw, tip)

        # Valid narrowed route where routed engine_options < manifest runtime_engine_options
        raw, tip = make_chain(
            'device-lab/onnx-classifier/1', onnx_base, onnx_space,
            route_for('onnxruntime', ['onnxruntime'],
                      ['onnxruntime', 'onnxruntime-cuda', 'openvino']),
            full_rt, 'a' * 64, 'b' * 64,
        )
        assert_accepted(raw, tip)

        onnx_bad = [
            (['onnxruntime', 'onnxruntime'], cpu_rt),
            (['onnxruntime', 'onnxruntime', 'onnxruntime-cuda', 'openvino'], full_rt),
            ([], cpu_rt),
            ([sentinel], cpu_rt),
            (sentinel, cpu_rt),
            ({'k': sentinel}, cpu_rt),
            (['openvino'], full_rt),
        ]
        for bad_opts, rt in onnx_bad:
            with self.subTest(workload='device-lab/onnx-classifier/1', bad=bad_opts):
                raw, tip = make_chain(
                    'device-lab/onnx-classifier/1', onnx_base, onnx_space,
                    route_for('onnxruntime', ['onnxruntime'], bad_opts),
                    rt, 'a' * 64, 'b' * 64,
                )
                assert_refused(raw, tip)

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

    def test_linear_replay_reconciles_successful_arm_details(self):
        spec = importlib.util.spec_from_file_location('installed_tune_linear_test', self.script)
        tune = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tune)

        def event(phase, *, total=19, precision='i16', memory='stream',
                  engine='dense', context=64, batch=32, features=1024,
                  classes=4, quantized=True, packed_bytes=None, entries=0, hits=0,
                  detail_context=None, detail_memory=None, detail_batch=None,
                  detail_engine=None, case_digest=None, trial=1, seed=17, lane='incumbent'):
            packed_bytes = packed_bytes if packed_bytes is not None else {
                'i16': 8192, 'int8': 4096, 'int4': 2048,
            }[precision]
            config = dict(engine=engine, precision=precision, context=context,
                          memory=memory, batch=batch)
            details = dict(features=features, classes=classes,
                           packed_bytes=packed_bytes,
                           quantization_verified=quantized,
                           memory=memory if detail_memory is None else detail_memory,
                           cache_entries=entries, cache_hits=hits,
                           batch=batch if detail_batch is None else detail_batch,
                           context=context if detail_context is None else detail_context,
                           engine=engine if detail_engine is None else detail_engine)
            if case_digest is None:
                case_digest = ('0' * 64 if phase == 'baseline' else
                               '1' * 64 if phase == 'dev' else '2' * 64)
            return {'kind': 'after', 'status': 'ok', 'split': phase,
                    'trial': trial, 'seed': seed, 'lane': lane, 'config': config,
                    'result': {'total': total, 'case_digest': case_digest,
                               'effective': dict(config),
                               'details': details}}

        # All three phases are successful evidence, and private case counts
        # may differ from the generated fixture's fixed count.
        valid = [event('baseline'), event('dev', precision='int8', memory='cached',
                                          entries=19, hits=0),
                 event('confirm-1', precision='int4', memory='cached',
                       entries=12, hits=7)]
        tune.validate_linear_evidence(valid, 'device-lab/linear/1')
        tune.validate_linear_evidence([event('baseline', total=256)],
                                      'generated-classifier/1')

        invalid = [
            [event('baseline', features=True)], [event('baseline', classes=4.0)],
            [event('baseline', quantized=1)], [event('baseline', packed_bytes=8191)],
            [event('baseline', detail_engine='sparse')],
            [event('baseline', detail_context=32)],
            [event('baseline', detail_memory='cached')],
            [event('baseline', detail_batch=1)],
            [event('baseline', entries=1)],
            [event('baseline', memory='cached', entries=20, hits=0)],
            [event('baseline', memory='cached', entries=12, hits=6)],
            [event('baseline', total=True)], [event('baseline', features=None)],
            [event('baseline', context=True)], [event('baseline', entries=True)],
        ]
        missing = event('baseline')
        del missing['result']['details']['classes']
        invalid.append([missing])
        missing = event('baseline')
        del missing['result']['details']['cache_hits']
        invalid.append([missing])
        missing = event('baseline')
        del missing['result']['effective']
        invalid.append([missing])
        for events in invalid:
            with self.subTest(events=events):
                with self.assertRaises(tune.Invalid):
                    tune.validate_linear_evidence(events, 'device-lab/linear/1')
        with self.assertRaises(tune.Invalid):
            tune.validate_linear_evidence([event('baseline', total=255)],
                                          'generated-classifier/1')

        # Private linear evidence can repeat the same development cohort across
        # the three seeds and after a candidate promotion. Confirmation groups
        # remain separate, and the baseline cohort never becomes development.
        repeated = [
            event('baseline', case_digest='0' * 64, trial=0, seed=17),
            event('dev', case_digest='1' * 64, trial=1, seed=17, lane='incumbent'),
            event('dev', case_digest='1' * 64, trial=1, seed=17, lane='candidate'),
            event('dev', case_digest='1' * 64, trial=1, seed=29, lane='candidate'),
            event('dev', case_digest='1' * 64, trial=1, seed=29, lane='incumbent'),
            event('dev', case_digest='1' * 64, trial=1, seed=43, lane='incumbent'),
            event('dev', case_digest='1' * 64, trial=1, seed=43, lane='candidate'),
            event('confirm-1', case_digest='2' * 64, trial=1, seed=101, lane='candidate'),
            event('confirm-1', case_digest='2' * 64, trial=1, seed=101, lane='incumbent'),
            event('dev', case_digest='1' * 64, trial=2, seed=17, lane='incumbent'),
            event('dev', case_digest='1' * 64, trial=2, seed=17, lane='candidate'),
            event('confirm-2', case_digest='3' * 64, trial=2, seed=101, lane='candidate'),
            event('confirm-2', case_digest='3' * 64, trial=2, seed=101, lane='incumbent'),
        ]
        tune.validate_linear_evidence(repeated, 'device-lab/linear/1')

        contradictory = [
            # Both arms of a later pair drift together, so pairwise checking
            # alone would accept this stream.
            [*repeated[:3], event('dev', case_digest='4' * 64, trial=1,
                                  seed=29, lane='candidate'),
             event('dev', case_digest='4' * 64, trial=1, seed=29, lane='incumbent')],
            # Same digest with a different total is still a different workload.
            [event('dev', total=19, case_digest='1' * 64, seed=17),
             event('dev', total=20, case_digest='1' * 64, seed=29)],
            # A promoted incumbent must retain the same dev workload in later
            # trials even though both arms of that later pair agree.
            [event('dev', case_digest='1' * 64, trial=1, seed=17),
             event('dev', case_digest='1' * 64, trial=1, seed=17, lane='candidate'),
             event('dev', case_digest='4' * 64, trial=2, seed=17),
             event('dev', case_digest='4' * 64, trial=2, seed=17, lane='candidate')],
            # The baseline split must not be reused as development.
            [event('baseline', case_digest='0' * 64, trial=0),
             event('dev', case_digest='0' * 64, trial=1, seed=17),
             event('dev', case_digest='0' * 64, trial=1, seed=17, lane='candidate')],
            # Confirmation cohorts are fresh and mutually distinct.
            [event('dev', case_digest='1' * 64),
             event('confirm-1', case_digest='2' * 64, seed=101),
             event('confirm-2', case_digest='2' * 64, trial=2, seed=101)],
        ]
        for events in contradictory:
            with self.subTest(events=events):
                with self.assertRaises(tune.Invalid):
                    tune.validate_linear_evidence(events, 'device-lab/linear/1')

        # Rebuild every digest after changing all successful generated arms in
        # the same way. The stream is chain-consistent, but arm evidence is not.
        raw = self.invoke('baseline')
        records = list(map(json.loads, raw.splitlines()))
        changed = 0
        for row in records:
            data = row['data']
            if data.get('kind') == 'after' and data.get('status') == 'ok':
                data['result']['details']['features'] += 1
                changed += 1
        self.assertGreater(changed, 0)
        tip = '0' * 64
        output = []
        for row in records:
            body = {k: row[k] for k in ('seq', 'prior', 'kind', 'data')}
            body['prior'] = tip
            canonical = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'),
                                              ensure_ascii=False).encode()
            tip = sha256(canonical(body)).hexdigest()
            output.append(canonical({**body, 'sha256': tip}) + b'\n')
        self.invoke('verify', '--tip', tip, data=b''.join(output), code=2)

    def test_private_linear_replay_rejects_rechained_cohort_drift(self):
        spec = importlib.util.spec_from_file_location('installed_tune_linear_chain_test', self.script)
        tune = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tune)
        sys.path.insert(0, str(self.script.parent))
        try:
            import search
        finally:
            sys.path.pop(0)

        base = dict(engine='dense', precision='i16', context=64, memory='stream', batch=32)
        space = {**{key: [value] for key, value in base.items()},
                 'engine': ['dense', 'sparse', 'cuda-64']}

        def evidence(config, split, seed, trial, scenario):
            cohort = '0' * 64 if split == 'baseline' else (
                ('4' * 64 if ((scenario == 'pair_drift' and trial == 1 and seed == 29) or
                              (scenario == 'promotion_drift' and trial == 2 and split == 'dev'))
                 else (('2' if split == 'confirm-1' else '3') * 64
                      if split.startswith('confirm-') else '1' * 64)))
            total = 20 if scenario == 'total_drift' and split == 'dev' and seed == 29 else 19
            details = dict(features=1024, classes=4, quantization_verified=True,
                           packed_bytes=8192, engine=config['engine'],
                           context=config['context'], memory=config['memory'], batch=config['batch'],
                           cache_entries=0, cache_hits=0)
            return dict(elapsed_ns=1_000_000 if config['engine'] == 'dense' else 500_000,
                        correct=total, total=total, peak_bytes=1024,
                        effective=dict(config), case_digest=cohort, restored=True,
                        details=details)

        # Use the generated events to bind each synthetic result to its real
        # trial number. The fake clock and runner are deterministic.
        def make_stream(scenario):
            active_trial = [0]
            clock_value = [0]
            def clock():
                clock_value[0] += 1
                return clock_value[0]
            def runner(config, split, seed, _timeout):
                if split == 'baseline':
                    active_trial[0] = 0
                # Search runs each pair sequentially. The first arm has a new
                # trial number when its seed resets to the first dev seed.
                elif split == 'dev' and seed == 17 and active_trial[0] > 0:
                    # This assignment is updated by the event callback below.
                    pass
                return evidence(config, split, seed, active_trial[0], scenario)
            def on_event(event):
                if event['kind'] == 'before':
                    active_trial[0] = event['trial']
            report = search.search(base, space, runner, max_trials=2, seconds=60,
                                   plateau=2, min_gain_pct=5, max_peak_bytes=1_000_000,
                                   strategy='coverage', clock=clock, on_event=on_event)
            header = {
                'schema': tune.SCHEMA, 'build': 'a' * 64,
                'workload': 'device-lab/linear/1', 'host': 'test-host',
                'manifest_sha256': 'b' * 64, 'binding': 'c' * 64,
                'missing_confirmations': [], 'runtimes': {}, 'hardware': {},
                'capability_sha256': 'd' * 64, 'route': {}, 'controls': 'e' * 64,
                'masks_sha256': 'f' * 64, 'python': [3, 13, 0],
                'utc': '2026-12-30T00:00:00+00:00', 'plan': report['plan'],
            }
            tip = '0' * 64
            rows = []
            def add(kind, data):
                nonlocal tip
                body = {'seq': len(rows), 'prior': tip, 'kind': kind, 'data': data}
                tip = tune.digest(body)
                rows.append(tune.canonical({**body, 'sha256': tip}) + b'\n')
            add('plan', header)
            for event in report['events']:
                add('event', event)
            outcome = {key: value for key, value in report.items() if key != 'events'}
            add('outcome', outcome)
            return b''.join(rows), tip

        for scenario in ('pair_drift', 'total_drift', 'promotion_drift'):
            with self.subTest(scenario=scenario):
                raw, tip = make_stream(scenario)
                events = []
                patches = (
                    patch.object(tune, 'validate_campaign_header'),
                    patch.object(tune.admission, 'validate_route'),
                    patch.object(tune, 'validate_workload'),
                    patch.object(tune.hardware, 'validate_inventory'),
                    patch.object(tune.hardware, 'identity', return_value='d' * 64),
                    patch.object(tune.host_trials, 'verify'),
                    patch.object(tune, 'build_digest', return_value='a' * 64),
                    patch.object(tune, 'emit', side_effect=events.append),
                )
                with (patches[0], patches[1], patches[2], patches[3], patches[4],
                      patches[5], patches[6], patches[7]):
                    with self.assertRaises(tune.Invalid):
                        tune.replay(io.BytesIO(raw), tip)
                self.assertEqual(events, [])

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
