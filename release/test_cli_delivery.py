"""Exercise checked CLI JSON response delivery and failure diagnostics."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import common

HOLD_GENERIC = 'HOLD: invalid input, storage or tool failure'
MULTIBYTE = {'message': 'café 雪 ok', 'note': 'private-marker'}
_UNSET = object()


class FaultBinaryStream:
    """In-memory binary stream with configurable write limits and failures."""

    def __init__(self, *, limit=None, fail_write=_UNSET, fail_flush=None, fail_after=0):
        self.limit = limit
        self.fail_write = fail_write
        self.fail_flush = fail_flush
        self.fail_after = fail_after
        self.buf = bytearray()
        self.writes = 0
        self.flushes = 0
        self.events = []

    def write(self, data):
        self.writes += 1
        self.events.append('write')
        raw = bytes(data)
        if self.fail_write is not _UNSET and self.writes > self.fail_after:
            if isinstance(self.fail_write, BaseException):
                raise self.fail_write
            return self.fail_write
        chunk = raw if self.limit is None else raw[:self.limit]
        self.buf.extend(chunk)
        return len(chunk)

    def flush(self):
        self.flushes += 1
        self.events.append('flush')
        if self.fail_flush is not None:
            raise self.fail_flush

    def getvalue(self):
        return bytes(self.buf)


class BufferedStdoutWrapper:
    """Minimal stdout proxy exposing only .buffer."""

    def __init__(self, buffer):
        self.buffer = buffer


class FaultTextStream:
    """In-memory text stream without .buffer, matching redirect_stdout."""

    def __init__(self, *, limit=None, fail_write=_UNSET, fail_flush=None, fail_after=0):
        self.limit = limit
        self.fail_write = fail_write
        self.fail_flush = fail_flush
        self.fail_after = fail_after
        self.parts = []
        self.writes = 0
        self.flushes = 0
        self.events = []

    def write(self, text):
        self.writes += 1
        self.events.append('write')
        if self.fail_write is not _UNSET and self.writes > self.fail_after:
            if isinstance(self.fail_write, BaseException):
                raise self.fail_write
            return self.fail_write
        chunk = text if self.limit is None else text[:self.limit]
        self.parts.append(chunk)
        return len(chunk)

    def flush(self):
        self.flushes += 1
        self.events.append('flush')
        if self.fail_flush is not None:
            raise self.fail_flush

    def getvalue(self):
        return ''.join(self.parts)


class CliDeliveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='cli-delivery-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_binary_stream_complete_and_partial_multibyte_writes_flush_once(self):
        expected = common.encode(MULTIBYTE) + b'\n'
        for limit in (None, len(expected), len(expected) - 1, 3, 1):
            with self.subTest(limit=limit):
                sink = FaultBinaryStream(limit=limit)
                stderr = io.StringIO()
                with patch.object(common.sys, 'stdout', BufferedStdoutWrapper(sink)), \
                        patch.object(common, 'encode', wraps=common.encode) as encode_spy, \
                        contextlib.redirect_stderr(stderr):
                    common.cli(lambda: MULTIBYTE)
                self.assertEqual(encode_spy.call_count, 1)
                self.assertEqual(sink.getvalue(), expected)
                self.assertEqual(json.loads(sink.getvalue().decode('utf-8')), MULTIBYTE)
                self.assertEqual(sink.flushes, 1)
                self.assertEqual(sink.events[-1], 'flush')
                self.assertEqual(stderr.getvalue(), '')

    def test_binary_stream_rejects_stalled_or_impossible_write_counts(self):
        expected = common.encode(MULTIBYTE) + b'\n'
        bad_counts = (
            (0, 0), (0, None), (1, 0), (1, None), (1, -1), (1, True), (1, False),
            (1, 1.5), (1, '1'), (1, len(expected)), (1, len(expected) + 1),
        )
        for fail_after, bad_count in bad_counts:
            with self.subTest(fail_after=fail_after, bad_count=bad_count):
                sink = FaultBinaryStream(limit=4, fail_write=bad_count, fail_after=fail_after)
                calls = 0

                def op():
                    nonlocal calls
                    calls += 1
                    return MULTIBYTE

                stderr = io.StringIO()
                with patch.object(common.sys, 'stdout', BufferedStdoutWrapper(sink)), \
                        contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as raised:
                        common.cli(op)
                self.assertEqual(calls, 1)
                self.assertEqual(raised.exception.code, HOLD_GENERIC)
                self.assertEqual(stderr.getvalue(), '')
                self.assertEqual(sink.getvalue(), expected[:4 * fail_after])
                self.assertEqual(sink.flushes, 0)

    def test_binary_stream_write_and_flush_exceptions_hold_safely(self):
        expected = common.encode(MULTIBYTE) + b'\n'
        cases = (
            ('broken pipe on write', {'fail_write': BrokenPipeError('private-pipe-detail')}, b''),
            ('oserror after partial write', {
                'limit': 5, 'fail_after': 1, 'fail_write': OSError('private-disk-detail'),
            }, expected[:5]),
            ('broken pipe on flush', {'fail_flush': BrokenPipeError('private-flush-detail')}, expected),
            ('oserror on flush', {'fail_flush': OSError('private-enospc-detail')}, expected),
            ('closed stream on flush', {'fail_flush': ValueError('private-closed-detail')}, expected),
        )
        for label, kwargs, expected_written in cases:
            with self.subTest(case=label):
                sink = FaultBinaryStream(**kwargs)
                stderr = io.StringIO()
                with patch.object(common.sys, 'stdout', BufferedStdoutWrapper(sink)), \
                        contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as raised:
                        common.cli(lambda: MULTIBYTE)
                self.assertEqual(raised.exception.code, HOLD_GENERIC)
                self.assertNotIn('private-', str(raised.exception.code))
                self.assertEqual(sink.getvalue(), expected_written)
                self.assertEqual(stderr.getvalue(), '')

    def test_redirected_text_stream_and_partial_text_writes(self):
        expected = common.encode(MULTIBYTE).decode('utf-8') + '\n'
        plain = io.StringIO()
        with contextlib.redirect_stdout(plain):
            common.cli(lambda: MULTIBYTE)
        self.assertEqual(plain.getvalue(), expected)

        sink = FaultTextStream(limit=2)
        with contextlib.redirect_stdout(sink):
            common.cli(lambda: MULTIBYTE)
        self.assertEqual(sink.getvalue(), expected)
        self.assertEqual(sink.flushes, 1)
        self.assertEqual(sink.events[-1], 'flush')

        failing = FaultTextStream(limit=3, fail_after=1, fail_write=0)
        with contextlib.redirect_stdout(failing):
            with self.assertRaises(SystemExit) as raised:
                common.cli(lambda: MULTIBYTE)
        self.assertEqual(raised.exception.code, HOLD_GENERIC)
        self.assertEqual(failing.getvalue(), expected[:3])

    def test_none_stdout_holds_safely(self):
        with patch.object(common.sys, 'stdout', None):
            with self.assertRaises(SystemExit) as raised:
                common.cli(lambda: MULTIBYTE)
        self.assertEqual(raised.exception.code, HOLD_GENERIC)

    def test_durable_operation_is_not_repeated_after_output_failure(self):
        effect_log = self.root / 'effects.log'
        invocations = 0

        def commit():
            nonlocal invocations
            invocations += 1
            with effect_log.open('a', encoding='utf-8') as f:
                f.write('committed\n')
            return MULTIBYTE

        expected = common.encode(MULTIBYTE) + b'\n'
        sink = FaultBinaryStream(limit=6, fail_after=1, fail_flush=BrokenPipeError('private'))
        with patch.object(common.sys, 'stdout', BufferedStdoutWrapper(sink)), \
                patch.object(common, 'encode', wraps=common.encode) as encode_spy:
            with self.assertRaises(SystemExit) as raised:
                common.cli(commit)
        self.assertEqual(raised.exception.code, HOLD_GENERIC)
        self.assertEqual(invocations, 1)
        self.assertEqual(encode_spy.call_count, 1)
        self.assertEqual(effect_log.read_text(encoding='utf-8').splitlines(), ['committed'])
        self.assertEqual(sink.getvalue(), expected)
        self.assertEqual(sink.getvalue().count(b'\n'), 1)

    def test_normal_hold_and_operation_errors_do_not_write_stdout(self):
        sink = FaultBinaryStream()
        with patch.object(common.sys, 'stdout', BufferedStdoutWrapper(sink)):
            with self.assertRaises(SystemExit) as held:
                common.cli(lambda: (_ for _ in ()).throw(common.Hold('expected hold')))
        self.assertEqual(held.exception.code, 'HOLD: expected hold')
        self.assertEqual(sink.getvalue(), b'')
        self.assertEqual(sink.writes, 0)

        with patch.object(common.sys, 'stdout', BufferedStdoutWrapper(sink)):
            with self.assertRaises(SystemExit) as failed:
                common.cli(lambda: (_ for _ in ()).throw(OSError('private-op-detail')))
        self.assertEqual(failed.exception.code, HOLD_GENERIC)
        self.assertEqual(sink.getvalue(), b'')
        self.assertEqual(sink.writes, 0)

    def test_closed_pipe_subprocess_reports_fixed_diagnostic_and_runs_once(self):
        effect_log = self.root / 'subprocess-effects.log'
        release_dir = str(Path(__file__).resolve().parent)
        script = (
            'import pathlib, sys\n'
            'sys.path.insert(0, sys.argv[1])\n'
            'import common\n'
            'log = pathlib.Path(sys.argv[2])\n'
            'def op():\n'
            '    with log.open("a", encoding="utf-8") as f:\n'
            '        f.write("committed\\n")\n'
            '    return {"message": "café 雪 ok", "pad": "x" * 2048}\n'
            'common.cli(op)\n'
        )
        proc = subprocess.Popen(
            [sys.executable, '-BEs', '-c', script, release_dir, str(effect_log)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        proc.stdout.close()
        stderr = proc.stderr.read().decode('utf-8', errors='replace')
        proc.stderr.close()
        returncode = proc.wait(timeout=15)
        self.assertNotEqual(returncode, 0)
        self.assertEqual(stderr, HOLD_GENERIC + '\n')
        self.assertEqual(effect_log.read_text(encoding='utf-8').splitlines(), ['committed'])


if __name__ == '__main__':
    unittest.main()
