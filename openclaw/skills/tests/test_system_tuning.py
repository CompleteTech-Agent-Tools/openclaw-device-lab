import json
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import system_tuning as tuning
import worker
from core import canonical


@unittest.skipUnless(sys.platform == 'linux', 'Linux controls')
class Controls(unittest.TestCase):
    class ScriptedSink:
        def __init__(self, script=(), flush_error=None):
            self.script = iter(script)
            self.data = bytearray()
            self.flush_error = flush_error

        def write(self, value):
            action = next(self.script, None)
            if isinstance(action, BaseException):
                raise action
            if action is None:
                self.data.extend(value)
                return len(value)
            if action == 'absent':
                self.data.extend(value)
                return None
            if action == 'zero':
                return 0
            if action == 'impossible':
                return len(value) + 1
            amount = min(action, len(value))
            self.data.extend(value[:amount])
            return amount

        def flush(self):
            if self.flush_error:
                raise self.flush_error

    def invoke_worker_main(self, raw, measure, sink=None):
        stdin = SimpleNamespace(buffer=io.BytesIO(raw))
        sink = sink or io.BytesIO()
        stdout = SimpleNamespace(buffer=sink)
        fake_sys = SimpleNamespace(platform='linux',
                                   flags=SimpleNamespace(isolated=1, dont_write_bytecode=1),
                                   argv=['worker.py'], stdin=stdin, stdout=stdout)
        with patch.object(worker.os, 'geteuid', return_value=1000), \
             patch.object(worker, 'sys', fake_sys), \
             patch.object(worker.system, 'guard_parent') as guard, \
             patch.object(worker, 'measure', side_effect=measure) as measured:
            code = worker.main()
        return code, bytes(sink.data) if hasattr(sink, 'data') else sink.getvalue(), guard, measured

    def test_worker_main_retries_short_output_writes_and_flushes(self):
        payload = {'sample': 'complete'}
        expected = canonical(payload) + b'\n'
        sink = self.ScriptedSink([1, 2, 3])
        code, output, _guard, measured = self.invoke_worker_main(
            b'{}', lambda _payload: payload, sink)
        self.assertEqual(code, 0)
        self.assertEqual(output, expected)
        measured.assert_called_once()

    def test_worker_main_output_failures_never_append_an_error_reply(self):
        cases = [
            ('last_byte', [len(canonical({'ok': True}) + b'\n') - 1,
                           BrokenPipeError('private pipe detail')],
             canonical({'ok': True})),
            ('zero', ['zero'], b''),
            ('absent', ['absent'], canonical({'ok': True}) + b'\n'),
            ('impossible', ['impossible'], b''),
            ('broken_pipe', [BrokenPipeError('private pipe detail')], b''),
        ]
        raw = b'{}'
        for name, script, prefix in cases:
            with self.subTest(name=name):
                sink = self.ScriptedSink(script)
                code, output, _guard, measured = self.invoke_worker_main(
                    raw, lambda _payload: {'ok': True}, sink)
                self.assertNotEqual(code, 0)
                self.assertEqual(output, prefix)
                self.assertEqual(measured.call_count, 1)
                self.assertNotIn(b'private pipe detail', output)

    def test_worker_main_flush_failure_after_success_and_error_envelopes(self):
        for result in ({'ok': True}, {'error': 'measurement_failed'}):
            with self.subTest(result=result):
                expected = canonical(result) + b'\n'
                sink = self.ScriptedSink(flush_error=OSError('private flush detail'))
                code, output, _guard, measured = self.invoke_worker_main(
                    b'{}', lambda _payload: result, sink)
                self.assertNotEqual(code, 0)
                self.assertEqual(output, expected)
                self.assertEqual(measured.call_count, 1)
                self.assertNotIn(b'private flush detail', output)

    def test_worker_main_short_writes_for_existing_error_envelope(self):
        envelope = {'error': 'measurement_failed'}
        expected = canonical(envelope) + b'\n'
        sink = self.ScriptedSink([1, 1, 2, 3])
        code, output, _guard, measured = self.invoke_worker_main(
            b'{}', lambda _payload: (_ for _ in ()).throw(RuntimeError('private detail')), sink)
        self.assertEqual(code, 0)
        self.assertEqual(output, expected)
        self.assertEqual(measured.call_count, 1)
        self.assertNotIn(b'private detail', output)

    def test_worker_main_uses_strict_request_decoder(self):
        invalid = [
            b'{"score":1,"score":2,"private":"private-marker"}',
            b'{"outer":{"name":1,"name":2,"private":"private-marker"}}',
            b'{"outer":{"name":1,"na\\u006de":2,"private":"private-marker"}}',
            b'{"value":1.25,"private":"private-marker"}',
            b'{"value":NaN,"private":"private-marker"}',
            b'{"value":Infinity,"private":"private-marker"}',
            b'{"value":-Infinity,"private":"private-marker"}',
            b'{"value":"\xff","private":"private-marker"}',
            b'{"value":' + b'[' * (tuning._MAX_JSON_DEPTH + 2) + b'0' + b']' * (tuning._MAX_JSON_DEPTH + 2) + b'}',
            b'{"value":-9223372036854775809,"private":"private-marker"}',
            b'{"value":340282366920938463463374607431768211456,"private":"private-marker"}',
        ]
        for raw in invalid:
            with self.subTest(raw=raw[:80]):
                code, output, guard, measured = self.invoke_worker_main(
                    raw, lambda _payload: self.fail('measure called'))
                self.assertEqual(code, 0)
                self.assertEqual(json.loads(output), {'error': 'measurement_failed'})
                self.assertNotIn(b'private-marker', output)
                guard.assert_called_once_with()
                measured.assert_not_called()

    def test_worker_main_passes_valid_nested_request_unchanged(self):
        payload = {
            'build': 'build-id', 'controls': 'controls-id', 'backend': 'cpu',
            'device_index': None, 'kind': 'arm',
            'config': {'affinity': 'inherit', 'scheduler': 'inherit',
                       'nice_delta': 0, 'address_mib': 0, 'batch': 8},
            'split': {'train': [0, 2], 'validation': [1]}, 'seed': 17,
            'device_key': None,
            'profile': {'format': 'operator', 'manifest': {'model': 'local.gguf',
                        'parameters': {'context': 128, 'threads': 2}}},
            'binding': 'binding-id', 'runtimes': {'runtime': '1.2.3'},
        }
        calls = []
        def record(value):
            calls.append(value)
            return {'ok': True}
        code, output, guard, measured = self.invoke_worker_main(json.dumps(payload).encode(), record)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output), {'ok': True})
        self.assertEqual(calls, [payload])
        guard.assert_called_once_with()
        measured.assert_called_once_with(payload)

    def test_real_child_applies_and_verifies_available_controls(self):
        before = tuning.parent_state()
        base, choices = tuning.control_space()
        selected = {k: v[-1] for k, v in choices.items()}
        code = ("import json,sys;sys.path.insert(0,sys.argv[1]);import system_tuning as t;t.guard_parent();"
                "print(json.dumps(t.apply_controls(json.loads(sys.argv[2]))))")
        p = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(SCRIPTS), json.dumps(selected)],
                           capture_output=True, text=True, timeout=10,
                           env={**os.environ, 'DEVICE_LAB_PARENT': str(os.getpid())})
        self.assertEqual(p.returncode, 0, p.stderr)
        observed = json.loads(p.stdout)
        self.assertEqual({k: observed[k] for k in selected}, selected)
        self.assertEqual(observed['affinity_cpus'], before['affinity_cpus'][:1] if selected['affinity'] == 'single' else before['affinity_cpus'])
        self.assertEqual(tuning.parent_state(), before)
        self.assertEqual(base, {'affinity': 'inherit', 'scheduler': 'inherit', 'nice_delta': 0, 'address_mib': 0})

    def test_rejects_invalid_without_changing_process(self):
        base, _ = tuning.control_space()
        before = tuning.parent_state()
        with self.assertRaises(RuntimeError):
            tuning.apply_controls(base)
        with patch.object(tuning, '_guarded_pid', os.getpid()):
            for config in ({**base, 'nice_delta': True}, {**base, 'affinity': 'all'}, {**base, 'extra': 1}):
                with self.assertRaises(ValueError):
                    tuning.apply_controls(config)
        self.assertEqual(before, tuning.parent_state())

    def test_parent_guard_rejects_missing(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                tuning.guard_parent()

    def invoke_fake(self, code, timeout=3, payload=None):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / 'worker.py').write_text(code)
            with patch.object(tuning, '__file__', str(path / 'system_tuning.py')):
                return tuning.run_worker(payload or {}, timeout)

    def test_worker_uses_private_environment_and_reaps(self):
        code = '''import json, os, sys
payload=json.load(sys.stdin)
print(json.dumps({'received':len(payload['v']), 'private':os.getcwd()==os.environ['HOME'], 'secret':os.environ.get('SECRET_MARKER'), 'parent':int(os.environ['DEVICE_LAB_PARENT'])==os.getppid()}))
'''
        before = tuning.parent_state()
        with patch.dict(os.environ, {'SECRET_MARKER': 'secret'}):
            r = self.invoke_fake(code, payload={'v': 'x' * 524288})
        self.assertTrue(r['restored'], r)
        self.assertEqual((r['received'], r['private'], r['secret'], r['parent']), (524288, True, None, True))
        self.assertGreater(r['elapsed_ns'], 0)
        self.assertEqual(tuning.parent_state(), before)

    def test_worker_requires_complete_input_before_accepting_reply(self):
        """A convincing response cannot make a failed request transmission succeed."""
        code = "import json; print(json.dumps({'candidate': 'must-not-escape'}))"
        real_popen = subprocess.Popen
        real_write = os.write

        for mode in ('broken_pipe_after_prefix', 'zero_progress'):
            with self.subTest(mode=mode):
                created = []
                input_fds = set()
                write_counts = {}
                def spawn(*args, **kwargs):
                    proc = real_popen(*args, **kwargs)
                    created.append(proc)
                    input_fds.add(proc.stdin.fileno())
                    return proc

                def injected_write(fd, data):
                    if fd not in input_fds:
                        return real_write(fd, data)
                    count = write_counts.get(fd, 0)
                    write_counts[fd] = count + 1
                    if mode == 'zero_progress':
                        return 0
                    if count == 0:
                        return real_write(fd, data[:1])
                    raise BrokenPipeError('private pipe detail')

                before = tuning.parent_state()
                with patch.object(tuning.subprocess, 'Popen', side_effect=spawn), \
                     patch.object(tuning.os, 'write', side_effect=injected_write):
                    result = self.invoke_fake(code, payload={'request': 'complete me'})
                self.assertTrue(result['restored'], result)
                self.assertNotIn('candidate', result)
                self.assertEqual(result['error'], 'input_incomplete')
                self.assertNotIn('private pipe detail', str(result))
                self.assertEqual(tuning.parent_state(), before)
                self.assertEqual(len(created), 1)
                self.assertIsNotNone(created[0].returncode)
                with self.assertRaises(ProcessLookupError):
                    os.killpg(created[0].pid, 0)

    def test_worker_retries_backpressure_and_short_writes(self):
        code = "import json,sys; payload=json.load(sys.stdin); print(json.dumps({'received': payload['request']}))"
        real_popen = subprocess.Popen
        real_write = os.write
        created = []
        input_fds = set()
        calls = {}
        transmitted = bytearray()

        def spawn(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            created.append(proc)
            input_fds.add(proc.stdin.fileno())
            return proc

        def injected_write(fd, data):
            if fd not in input_fds:
                return real_write(fd, data)
            count = calls.get(fd, 0)
            calls[fd] = count + 1
            if count == 0:
                raise BlockingIOError()
            amount = min(3, len(data))
            written = real_write(fd, data[:amount])
            transmitted.extend(data[:written])
            return written

        payload = {'request': 'short writes must preserve offsets'}
        expected_input = json.dumps(payload, separators=(',', ':')).encode()
        before = tuning.parent_state()
        with patch.object(tuning.subprocess, 'Popen', side_effect=spawn), \
             patch.object(tuning.os, 'write', side_effect=injected_write):
            result = self.invoke_fake(code, payload=payload)
        self.assertTrue(result['restored'], result)
        self.assertEqual(result['received'], payload['request'])
        self.assertEqual(bytes(transmitted), expected_input)
        self.assertGreater(calls[next(iter(input_fds))], 2)
        self.assertEqual(tuning.parent_state(), before)
        self.assertEqual(len(created), 1)
        self.assertIsNotNone(created[0].returncode)
        with self.assertRaises(ProcessLookupError):
            os.killpg(created[0].pid, 0)

    def test_timeout_and_malformed_output(self):
        r = self.invoke_fake('import time; time.sleep(10)', timeout=0.15)
        self.assertTrue(r['restored'], r)
        self.assertEqual(r['error'], 'timeout')
        r = self.invoke_fake("print('not json')")
        self.assertTrue(r['restored'], r)
        self.assertEqual(r['error'], 'invalid_response')
        r = self.invoke_fake("import sys; sys.stderr.write('private'); print('{}')")
        self.assertTrue(r['restored'], r)
        self.assertEqual(r['error'], 'unexpected_stderr')
        self.assertNotIn('private', str(r))

    def test_worker_rejects_ambiguous_or_out_of_contract_json(self):
        outputs = [
            # Conflicting top-level score values must not silently select one.
            '{"score":1,"score":999,"private":"private-score"}',
            # Duplicate names are rejected at every nesting level.
            '{"details":{"score":1,"score":2,"private":"private-details"}}',
            '{"value":1.0}',
            '{"value":1e999}',
            '{"value":NaN}',
            '{"value":Infinity}',
            '{"value":-Infinity}',
            '[' * 1100 + '0' + ']' * 1100,
        ]
        for output in outputs:
            with self.subTest(output=output[:80]):
                r = self.invoke_fake(f"print({output!r})")
                self.assertTrue(r['restored'], r)
                self.assertEqual(r, {
                    'error': 'invalid_response', 'restored': True,
                    'elapsed_ns': r['elapsed_ns']})
                self.assertNotIn('private', str(r))

    def test_worker_accepts_valid_nested_integer_json(self):
        r = self.invoke_fake("print('{\\\"score\\\":7,\\\"details\\\":{\\\"counts\\\":[0,2,5],\\\"ok\\\":true,\\\"note\\\":null}}')")
        self.assertTrue(r['restored'], r)
        self.assertEqual(r['score'], 7)
        self.assertEqual(r['details'], {'counts': [0, 2, 5], 'ok': True, 'note': None})

    def test_invalid_response_stays_sanitized_when_restoration_fails(self):
        original = tuning.parent_state()
        with patch.object(tuning, 'parent_state', side_effect=[original, OSError('private restore detail')]):
            r = self.invoke_fake("print('{\\\"score\\\":1,\\\"score\\\":2,\\\"private\\\":\\\"private-output\\\"}')")
        self.assertEqual(r['error'], 'cleanup_unverified')
        self.assertFalse(r['restored'])
        self.assertNotIn('private', str(r))

    def test_parent_state_mismatch_is_not_restored(self):
        original = tuning.parent_state()
        changed = {**original, 'nice': original['nice'] + 1}
        with patch.object(tuning, 'parent_state', side_effect=[original, changed]):
            r = self.invoke_fake("print('{}')")
        self.assertFalse(r['restored'])
        self.assertEqual(r['error'], 'cleanup_unverified')

    def test_interrupt_reaps_worker(self):
        selector_type = tuning.selectors.DefaultSelector
        created = []
        real_popen = subprocess.Popen
        class InterruptSelector(selector_type):
            def select(self, timeout=None):
                raise KeyboardInterrupt
        def spawn(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            created.append(proc)
            return proc
        with patch.object(tuning.selectors, 'DefaultSelector', InterruptSelector), \
             patch.object(tuning.subprocess, 'Popen', side_effect=spawn):
            with self.assertRaises(KeyboardInterrupt):
                self.invoke_fake('import time; time.sleep(10)')
        self.assertEqual(len(created), 1)
        self.assertIsNotNone(created[0].returncode)
        with self.assertRaises(ProcessLookupError):
            os.killpg(created[0].pid, 0)

    def test_visibility_masks_and_relative_selection(self):
        c = tuning._visibility
        self.assertEqual(c({'backend': 'cpu'}, {'CUDA_VISIBLE_DEVICES': 'bad'}), {
            'CUDA_VISIBLE_DEVICES': '-1', 'HIP_VISIBLE_DEVICES': '-1',
            'ROCR_VISIBLE_DEVICES': '', 'GPU_DEVICE_ORDINAL': ''})
        self.assertEqual(c({'backend': 'cuda', 'device_index': 1},
                           {'CUDA_VISIBLE_DEVICES': '7,3'})['CUDA_VISIBLE_DEVICES'], '3')
        self.assertEqual(c({'backend': 'cuda'},
                           {'CUDA_VISIBLE_DEVICES': ''})['CUDA_VISIBLE_DEVICES'], '')
        self.assertEqual(c({'backend': 'cuda', 'device_index': 2}, {})['CUDA_VISIBLE_DEVICES'], '2')
        result = c({'backend': 'rocm', 'device_index': 0},
                   {'ROCR_VISIBLE_DEVICES': '4,7', 'HIP_VISIBLE_DEVICES': '1,0'})
        self.assertEqual(result['ROCR_VISIBLE_DEVICES'], '4,7')
        self.assertEqual(result['HIP_VISIBLE_DEVICES'], '1')
        self.assertEqual(c({'backend': 'rocm', 'device_index': 1},
                           {'GPU_DEVICE_ORDINAL': '9,5'})['GPU_DEVICE_ORDINAL'], '5')
        self.assertEqual(c({'backend': 'rocm', 'device_index': 4}, {})['ROCR_VISIBLE_DEVICES'], '4')
        self.assertNotIn('CUDA_VISIBLE_DEVICES', c({'backend': 'rocm'}, {}))
        result = c({'backend': 'rocm'}, {'CUDA_VISIBLE_DEVICES': '7,5', 'HIP_VISIBLE_DEVICES': '1,0'})
        self.assertEqual(result['CUDA_VISIBLE_DEVICES'], '7,5')
        self.assertEqual(result['HIP_VISIBLE_DEVICES'], '1,0')

    def test_visibility_refuses_ambiguous_or_invalid_before_spawn(self):
        bad = [({'backend': 'cuda', 'device_index': 2}, {'CUDA_VISIBLE_DEVICES': '7,3'}),
               ({'backend': 'cuda'}, {'CUDA_VISIBLE_DEVICES': '0,0'}),
               ({'backend': 'cuda'}, {'CUDA_VISIBLE_DEVICES': '0, 1'}),
               ({'backend': 'cuda'}, {'CUDA_VISIBLE_DEVICES': 'MIG-something'}),
               ({'backend': 'cuda', 'device_index': True}, {}),
               ({'backend': 'cpu', 'device_index': 0}, {}),
               ({'backend': 'unknown'}, {}),
               ({'backend': 'rocm'}, {'CUDA_VISIBLE_DEVICES': '1,0'}),
               ({'backend': 'rocm'}, {'CUDA_VISIBLE_DEVICES': '-1', 'ROCR_VISIBLE_DEVICES': '0'}),
               ({'backend': 'rocm'}, {'HIP_VISIBLE_DEVICES': '0', 'GPU_DEVICE_ORDINAL': '0'}),
               ({'backend': 'rocm'}, {'ROCR_VISIBLE_DEVICES': '0', 'GPU_DEVICE_ORDINAL': '0'}),
               ({'backend': 'rocm'}, {'ROCR_VISIBLE_DEVICES': '2', 'HIP_VISIBLE_DEVICES': '1'}),
               ({'backend': 'rocm'}, {'HIP_VISIBLE_DEVICES': '0,0'}),
               ({'backend': 'rocm', 'device_index': 0}, {'ROCR_VISIBLE_DEVICES': ''})]
        for payload, source in bad:
            with self.subTest(payload=payload, source=source):
                with patch.dict(os.environ, source, clear=True), \
                     patch.object(tuning.subprocess, 'Popen', side_effect=AssertionError('spawned')):
                    result = tuning.run_worker(payload, 1)
                self.assertEqual(result['error'], 'unsupported_visibility')
                self.assertIsNone(result['restored'])
                self.assertFalse(result['started'])

    def test_visibility_digest_binds_presence_and_order_without_plaintext(self):
        with patch.dict(os.environ, {}, clear=True):
            absent = tuning.visibility_digest()
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}, clear=True):
            empty = tuning.visibility_digest()
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '4,7'}, clear=True):
            a = tuning.visibility_digest()
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '7,4'}, clear=True):
            b = tuning.visibility_digest()
        self.assertEqual(len({absent, empty, a, b}), 4)
        self.assertEqual(len(a), 64)
        self.assertNotIn('4,7', a)

    def test_worker_receives_narrowed_masks(self):
        code = "import os,json;print(json.dumps({n:os.environ.get(n) for n in ('CUDA_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL')}))"
        with patch.dict(os.environ, {'ROCR_VISIBLE_DEVICES':'4,7', 'HIP_VISIBLE_DEVICES':'1,0'}, clear=True):
            r = self.invoke_fake(code, payload={'backend': 'rocm', 'device_index': 1})
        self.assertTrue(r['restored'], r)
        self.assertEqual((r['CUDA_VISIBLE_DEVICES'], r['ROCR_VISIBLE_DEVICES'], r['HIP_VISIBLE_DEVICES']), (None, '4,7', '0'))
        self.assertIsNone(r['GPU_DEVICE_ORDINAL'])

    def test_output_cap(self):
        r = self.invoke_fake("print('x' * 2000000)")
        self.assertTrue(r['restored'], r)
        self.assertEqual(r['error'], 'output_limit')

    def _run_with_mocked_launcher(self, payload, timeout=1):
        captured = bytearray()
        response = b'{"ok":true}'
        read_done = {'out': False, 'err': False}
        state = {'affinity_cpus': [0], 'scheduler_policy': 0, 'nice': 0,
                 'address_soft_bytes': -1, 'address_hard_bytes': -1}

        class FakeStream:
            def __init__(self, fd):
                self._fd = fd
                self.closed = False

            def fileno(self):
                return self._fd

            def close(self):
                self.closed = True

        class FakeProc:
            def __init__(self, args, **_kwargs):
                self.args = args
                self.pid = 424242
                self.stdin = FakeStream(101)
                self.stdout = FakeStream(102)
                self.stderr = FakeStream(103)

            def wait(self, timeout=None):
                return 0

        class FakeScratch:
            name = '/nonexistent/device-lab-worker'

            def cleanup(self):
                pass

        class FakeSelector:
            def __init__(self):
                self._map = {}

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def register(self, fileobj, events, data=None):
                self._map[fileobj.fileno()] = SimpleNamespace(
                    fileobj=fileobj, events=events, data=data)

            def unregister(self, fileobj):
                self._map.pop(fileobj.fileno(), None)

            def get_map(self):
                return self._map

            def select(self, timeout=None):
                return [(key, key.events) for key in list(self._map.values())]

        def fake_write(fd, data):
            if fd == 101:
                captured.extend(data)
                return len(data)
            raise AssertionError(f'unexpected fd write: {fd}')

        def fake_read(fd, _size):
            if fd == 102 and not read_done['out']:
                read_done['out'] = True
                return response
            if fd == 102:
                return b''
            if fd == 103:
                read_done['err'] = True
                return b''
            raise AssertionError(f'unexpected fd read: {fd}')

        wait_info = SimpleNamespace(si_code=os.CLD_EXITED, si_status=0)
        with patch.object(tuning, 'parent_state', return_value=state), \
             patch.object(tuning.tempfile, 'TemporaryDirectory', return_value=FakeScratch()) as tempdir, \
             patch.object(tuning.subprocess, 'Popen', side_effect=FakeProc) as popen, \
             patch.object(tuning.selectors, 'DefaultSelector', FakeSelector), \
             patch.object(tuning.os, 'set_blocking'), \
             patch.object(tuning.os, 'write', side_effect=fake_write), \
             patch.object(tuning.os, 'read', side_effect=fake_read), \
             patch.object(tuning.os, 'waitid', return_value=wait_info), \
             patch.object(tuning, '_kill_group'), \
             patch.object(tuning, '_group_gone', return_value=True):
            result = tuning.run_worker(payload, timeout)
        return result, bytes(captured), tempdir, popen

    def test_run_worker_rejects_invalid_request_payloads_before_launch(self):
        class DictSubclass(dict):
            pass

        class ListSubclass(list):
            pass

        class IntSubclass(int):
            pass

        class StrSubclass(str):
            pass

        deep_list = 'private-marker'
        for _ in range(1200):
            deep_list = [deep_list]

        deep_dict = 'private-marker'
        for _ in range(1200):
            deep_dict = {'n': deep_dict}

        just_too_deep = 'private-marker'
        for _ in range(tuning._MAX_JSON_DEPTH + 1):
            just_too_deep = [just_too_deep]

        cyclic_list = ['private-marker']
        cyclic_list.append(cyclic_list)

        cyclic_dict = {'private': 'private-marker'}
        cyclic_dict['self'] = cyclic_dict

        oversized_payload = {'v': 'x' * tuning._MAX_INPUT}

        cases = [
            ('deep_list', {'v': deep_list}),
            ('deep_dict', {'v': deep_dict}),
            ('depth_limit_plus_one', {'v': just_too_deep}),
            ('cyclic_list', {'v': cyclic_list}),
            ('cyclic_dict', {'v': cyclic_dict}),
            ('int_str_key_collision', {1: 'private-marker', '1': 'other'}),
            ('bool_str_key_collision', {True: 'private-marker', 'true': 'other'}),
            ('none_str_key_collision', {None: 'private-marker', 'null': 'other'}),
            ('float_str_key_collision', {1.5: 'private-marker', '1.5': 'other'}),
            ('nested_key_collision', {'nested': {1: 'private-marker', '1': 'other'}}),
            ('non_string_key', {1: 'private-marker'}),
            ('str_subclass_key', {StrSubclass('k'): 'private-marker'}),
            ('float_value', {'v': 1.25, 'private': 'private-marker'}),
            ('float_zero', {'v': 0.0, 'private': 'private-marker'}),
            ('nan_value', {'v': float('nan'), 'private': 'private-marker'}),
            ('inf_value', {'v': float('inf'), 'private': 'private-marker'}),
            ('neg_inf_value', {'v': float('-inf'), 'private': 'private-marker'}),
            ('int_below_min', {'v': -(2**63) - 1, 'private': 'private-marker'}),
            ('int_above_max', {'v': 2**128, 'private': 'private-marker'}),
            ('tuple_value', {'v': ('private-marker',)}),
            ('set_value', {'v': {'private-marker'}}),
            ('bytes_value', {'v': b'private-marker'}),
            ('dict_subclass', {'v': DictSubclass(a='private-marker')}),
            ('list_subclass', {'v': ListSubclass(['private-marker'])}),
            ('int_subclass', {'v': IntSubclass(1), 'private': 'private-marker'}),
            ('str_subclass_value', {'v': StrSubclass('private-marker')}),
            ('input_too_large', oversized_payload),
        ]
        for name, payload in cases:
            with self.subTest(name=name):
                with patch.object(tuning, 'parent_state', side_effect=AssertionError('parent_state called')), \
                     patch.object(tuning.tempfile, 'TemporaryDirectory', side_effect=AssertionError('scratch created')) as tempdir, \
                     patch.object(tuning.subprocess, 'Popen', side_effect=AssertionError('spawned')) as popen:
                    result = tuning.run_worker(payload, 1)
                self.assertEqual(set(result), {'error', 'restored', 'elapsed_ns'})
                self.assertEqual(result['error'], 'cleanup_unverified')
                self.assertFalse(result['restored'])
                self.assertNotIn('private-marker', repr(result))
                self.assertNotIn('ok', result)
                tempdir.assert_not_called()
                popen.assert_not_called()

    def test_run_worker_preserves_visibility_refusal_for_non_dict_and_invalid_backend(self):
        cases = [
            ('non_dict_list', ['private-marker']),
            ('invalid_backend', {'backend': 'unknown', 1: 'private-marker'}),
        ]
        for name, payload in cases:
            with self.subTest(name=name):
                with patch.object(tuning.tempfile, 'TemporaryDirectory', side_effect=AssertionError('scratch created')) as tempdir, \
                     patch.object(tuning.subprocess, 'Popen', side_effect=AssertionError('spawned')) as popen:
                    result = tuning.run_worker(payload, 1)
                self.assertEqual(set(result), {'error', 'restored', 'started', 'elapsed_ns'})
                self.assertEqual(result['error'], 'unsupported_visibility')
                self.assertIsNone(result['restored'])
                self.assertFalse(result['started'])
                self.assertNotIn('private-marker', repr(result))
                tempdir.assert_not_called()
                popen.assert_not_called()

    def test_run_worker_accepts_boundary_valid_requests(self):
        nested_scalar = 42
        for _ in range(tuning._MAX_JSON_DEPTH - 1):
            nested_scalar = [nested_scalar]

        nested_empty = {}
        for _ in range(tuning._MAX_JSON_DEPTH - 1):
            nested_empty = [nested_empty]

        exact_limit_prefix = '{"v":"'
        exact_limit_suffix = '"}'
        exact_limit_payload = {
            'v': 'x' * (tuning._MAX_INPUT - len(exact_limit_prefix) - len(exact_limit_suffix))
        }

        cases = [
            ('max_depth_scalar', {'v': nested_scalar}),
            ('max_depth_empty_container', {'v': nested_empty}),
            ('int_min', {'v': -(2**63)}),
            ('int_max', {'v': 2**128 - 1}),
            ('scalars', {'n': None, 't': True, 'f': False, 'z': 0, 's': 'ok', 'u': 'caf\u00e9',
                         'l': [], 'd': {}}),
            ('exact_input_limit', exact_limit_payload),
        ]
        for name, payload in cases:
            with self.subTest(name=name):
                expected = json.dumps(payload, allow_nan=False, separators=(',', ':')).encode('utf-8')
                result, captured, tempdir, popen = self._run_with_mocked_launcher(payload)
                self.assertEqual(result['error'] if 'error' in result else None, None)
                self.assertTrue(result['restored'])
                self.assertTrue(result['ok'])
                self.assertEqual(captured, expected)
                tempdir.assert_called_once()
                popen.assert_called_once()



if __name__ == '__main__':
    unittest.main()
