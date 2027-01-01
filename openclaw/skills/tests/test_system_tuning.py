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

    def _run_with_fake_proc(self, *, fail_closes=(), already_closed=(),
                            scratch_error=None, register_fail_label=None,
                            select_interrupt=None, payload_bytes=b'{"candidate":"secret-output"}'):
        events = []
        state = tuning.parent_state()

        class FakeStream:
            def __init__(self, name, fd):
                self.name = name
                self._fd = fd
                self.closed = name in already_closed
                self.close_calls = 0

            def fileno(self):
                return self._fd

            def close(self):
                self.close_calls += 1
                events.append(f'close:{self.name}')
                if self.name in already_closed:
                    raise AssertionError(f'closed already-closed stream {self.name}')
                if self.name in fail_closes:
                    raise OSError(f'private-{self.name}-close-error')
                self.closed = True

        streams = {
            'stdin': FakeStream('stdin', 101),
            'stdout': FakeStream('stdout', 102),
            'stderr': FakeStream('stderr', 103),
        }

        class FakeProc:
            def __init__(self, *args, **kwargs):
                self.args = args[0] if args else []
                self.pid = 424242
                self.stdin = streams['stdin']
                self.stdout = streams['stdout']
                self.stderr = streams['stderr']
                self.returncode = None

            def wait(self, timeout=None):
                events.append('wait')
                self.returncode = 0
                return 0

        class FakeScratch:
            def __init__(self, prefix=None):
                self.name = '/nonexistent-fake-scratch'

            def cleanup(self):
                events.append('scratch_cleanup')
                if scratch_error is not None:
                    raise scratch_error

        class FakeSelector:
            def __init__(self):
                self._map = {}
                self._delivered = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def register(self, fileobj, event, data=None):
                events.append(f'register:{data}')
                if data == register_fail_label:
                    raise OSError(f'private-register-{data}')
                self._map[fileobj] = SimpleNamespace(fileobj=fileobj, data=data)

            def unregister(self, fileobj):
                self._map.pop(fileobj, None)

            def get_map(self):
                return self._map

            def select(self, timeout=None):
                if select_interrupt is not None:
                    raise select_interrupt
                if not self._delivered:
                    self._delivered = True
                    return [(self._map[streams['stdin']], 0),
                            (self._map[streams['stdout']], 0),
                            (self._map[streams['stderr']], 0)]
                return [(key, 0) for key in list(self._map.values())]

        out_chunks = [payload_bytes, b'']

        def fake_write(_fd, data):
            return len(data)

        def fake_read(fd, _n):
            if fd == streams['stdout'].fileno():
                return out_chunks.pop(0) if out_chunks else b''
            return b''

        def fake_waitid(_idtype, _pid, _options):
            return SimpleNamespace(si_code=os.CLD_EXITED, si_status=0)

        def fake_parent_state():
            events.append('parent_state')
            return state

        def fake_kill_group(_pid):
            events.append('kill_group')

        def fake_group_gone(_pid):
            events.append('group_gone')
            return True

        with patch.object(tuning, 'parent_state', side_effect=fake_parent_state), \
             patch.object(tuning.tempfile, 'TemporaryDirectory', FakeScratch), \
             patch.object(tuning.subprocess, 'Popen', FakeProc), \
             patch.object(tuning.selectors, 'DefaultSelector', FakeSelector), \
             patch.object(tuning.os, 'set_blocking'), \
             patch.object(tuning.os, 'write', side_effect=fake_write), \
             patch.object(tuning.os, 'read', side_effect=fake_read), \
             patch.object(tuning.os, 'waitid', side_effect=fake_waitid), \
             patch.object(tuning, '_kill_group', side_effect=fake_kill_group), \
             patch.object(tuning, '_group_gone', side_effect=fake_group_gone):
            result = tuning.run_worker({'backend': 'cpu'}, 1)
        return result, events, streams

    def _assert_unverified_bounded(self, result, forbidden=()):
        self.assertEqual(set(result.keys()), {'error', 'restored', 'elapsed_ns'})
        self.assertEqual(result['error'], 'cleanup_unverified')
        self.assertFalse(result['restored'])
        self.assertIs(type(result['elapsed_ns']), int)
        self.assertGreaterEqual(result['elapsed_ns'], 0)
        text = str(result)
        self.assertNotIn('candidate', text)
        self.assertNotIn('secret-output', text)
        self.assertNotIn('private-', text)
        for token in forbidden:
            self.assertNotIn(token, text)

    def test_cleanup_finishes_when_each_pipe_or_multiple_pipes_fail(self):
        cases = [
            ('stdin', ('stdin',)),
            ('stdout', ('stdout',)),
            ('stderr', ('stderr',)),
            ('stdin_stdout', ('stdin', 'stdout')),
            ('all_three', ('stdin', 'stdout', 'stderr')),
        ]
        for name, fail_closes in cases:
            with self.subTest(case=name):
                result, events, streams = self._run_with_fake_proc(fail_closes=fail_closes)
                self._assert_unverified_bounded(result)
                self.assertIn('kill_group', events)
                self.assertIn('wait', events)
                self.assertIn('group_gone', events)
                self.assertIn('scratch_cleanup', events)
                self.assertEqual(events.count('parent_state'), 2)
                for pipe in ('stdin', 'stdout', 'stderr'):
                    self.assertGreaterEqual(streams[pipe].close_calls, 1)

    def test_cleanup_finishes_with_partial_registration_and_pipe_close_error(self):
        result, events, streams = self._run_with_fake_proc(
            fail_closes=('stdin',),
            register_fail_label='out',
        )
        self._assert_unverified_bounded(result, forbidden=('private-register-out',))
        self.assertIn('kill_group', events)
        self.assertIn('wait', events)
        self.assertIn('group_gone', events)
        self.assertIn('scratch_cleanup', events)
        self.assertEqual(events.count('parent_state'), 2)
        for pipe in ('stdin', 'stdout', 'stderr'):
            self.assertEqual(streams[pipe].close_calls, 1)

    def test_interrupt_propagates_without_masking_from_close_error(self):
        with self.assertRaises(KeyboardInterrupt):
            self._run_with_fake_proc(
                fail_closes=('stdin', 'stdout'),
                select_interrupt=KeyboardInterrupt('original-interrupt'),
            )

        orig_parent_state = tuning.parent_state
        state = orig_parent_state()
        recorded = []
        streams = {}

        class FakeStream:
            def __init__(self, name, fd):
                self.name = name
                self._fd = fd
                self.closed = False

            def fileno(self):
                return self._fd

            def close(self):
                recorded.append(f'close:{self.name}')
                if self.name == 'stdin':
                    raise OSError('private-interrupt-close')
                self.closed = True

        for name, fd in (('stdin', 201), ('stdout', 202), ('stderr', 203)):
            streams[name] = FakeStream(name, fd)

        class FakeProc:
            def __init__(self, *args, **kwargs):
                self.pid = 424243
                self.stdin = streams['stdin']
                self.stdout = streams['stdout']
                self.stderr = streams['stderr']

            def wait(self, timeout=None):
                recorded.append('wait')
                return 0

        class FakeScratch:
            def __init__(self, prefix=None):
                self.name = '/nonexistent-fake-scratch'

            def cleanup(self):
                recorded.append('scratch_cleanup')

        class InterruptSelector:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def register(self, fileobj, event, data=None):
                pass

            def get_map(self):
                return {'x': 1}

            def select(self, timeout=None):
                raise KeyboardInterrupt

        with patch.object(tuning, 'parent_state', side_effect=lambda: (recorded.append('parent_state'), state)[1]), \
             patch.object(tuning.tempfile, 'TemporaryDirectory', FakeScratch), \
             patch.object(tuning.subprocess, 'Popen', FakeProc), \
             patch.object(tuning.selectors, 'DefaultSelector', InterruptSelector), \
             patch.object(tuning.os, 'set_blocking'), \
             patch.object(tuning, '_kill_group', side_effect=lambda _pid: recorded.append('kill_group')), \
             patch.object(tuning, '_group_gone', side_effect=lambda _pid: (recorded.append('group_gone'), True)[1]):
            with self.assertRaises(KeyboardInterrupt):
                tuning.run_worker({'backend': 'cpu'}, 1)

        self.assertIn('kill_group', recorded)
        self.assertIn('wait', recorded)
        self.assertIn('group_gone', recorded)
        self.assertIn('close:stdin', recorded)
        self.assertIn('close:stdout', recorded)
        self.assertIn('close:stderr', recorded)
        self.assertIn('scratch_cleanup', recorded)
        self.assertEqual(recorded.count('parent_state'), 2)

    def test_cleanup_skips_already_closed_pipe_and_handles_scratch_error(self):
        result, events, streams = self._run_with_fake_proc(
            fail_closes=('stdout',),
            already_closed=('stdin',),
            register_fail_label='in',
            scratch_error=OSError('private-scratch-error'),
        )
        self._assert_unverified_bounded(result, forbidden=('private-scratch-error',))
        self.assertEqual(streams['stdin'].close_calls, 0)
        self.assertGreaterEqual(streams['stdout'].close_calls, 1)
        self.assertGreaterEqual(streams['stderr'].close_calls, 1)
        self.assertIn('kill_group', events)
        self.assertIn('wait', events)
        self.assertIn('group_gone', events)
        self.assertIn('scratch_cleanup', events)
        self.assertEqual(events.count('parent_state'), 2)

    def test_cleanup_failure_suppresses_decoded_success(self):
        result, events, _streams = self._run_with_fake_proc(
            scratch_error=OSError('private-scratch-error'),
        )
        self._assert_unverified_bounded(result, forbidden=('private-scratch-error',))
        self.assertIn('kill_group', events)
        self.assertIn('wait', events)
        self.assertIn('group_gone', events)
        self.assertIn('scratch_cleanup', events)
        self.assertEqual(events.count('parent_state'), 2)

        ok_result, ok_events, _ok_streams = self._run_with_fake_proc()
        self.assertTrue(ok_result['restored'], ok_result)
        self.assertEqual(ok_result['candidate'], 'secret-output')
        self.assertEqual(ok_events.count('parent_state'), 2)


if __name__ == '__main__':
    unittest.main()
