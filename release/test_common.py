"""Exercise CLI acknowledgements, private JSON exports and fail-closed decoding."""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, call, patch

import common
import control


class CliAcknowledgementTests(unittest.TestCase):
    result = {'text': 'café 雪\n', 'head': 7}
    line = '{"head":7,"text":"café 雪\\n"}\n'.encode('utf-8')
    diagnostic = 'HOLD: acknowledgement failed. Operation may have completed. Reconcile before retrying.'

    def invoke(self, output, *, failure=False):
        main = Mock(return_value=self.result)
        errors = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            if failure:
                with self.assertRaises(SystemExit) as raised:
                    common.cli(main)
                self.assertEqual(raised.exception.code, self.diagnostic)
            else:
                common.cli(main)
        main.assert_called_once_with()
        self.assertEqual(errors.getvalue(), '')

    def test_operation_hold_keeps_its_reason_without_touching_stdout(self):
        main = Mock(side_effect=common.Hold('external fingerprint mismatch'))
        output, errors = Mock(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            with self.assertRaises(SystemExit) as raised:
                common.cli(main)
        main.assert_called_once_with()
        self.assertEqual(raised.exception.code, 'HOLD: external fingerprint mismatch')
        self.assertEqual(output.mock_calls, [])
        self.assertEqual(errors.getvalue(), '')

    def test_encoding_failure_after_return_does_not_repeat_the_operation(self):
        output = Mock()
        with patch.object(common, 'encode', side_effect=ValueError('private result detail')):
            self.invoke(output, failure=True)
        self.assertEqual(output.mock_calls, [])

    def test_complete_and_short_writes_flush_one_utf8_line(self):
        for width in (len(self.line), len(self.line) - 1, 1):
            with self.subTest(width=width):
                output = Mock()
                received = io.BytesIO()
                output.buffer.write.side_effect = lambda data: received.write(data[:width])
                self.invoke(output)
                self.assertEqual(received.getvalue(), self.line)
                writes = [call.buffer.write(self.line[i:]) for i in range(0, len(self.line), width)]
                self.assertEqual(output.mock_calls, writes + [call.buffer.flush()])

    def test_text_only_redirection_counts_characters(self):
        output = io.StringIO()
        write = output.write
        with patch.object(output, 'write', lambda text: write(text[:1])), \
                patch.object(output, 'flush', wraps=output.flush) as flush:
            self.invoke(output)
            flush.assert_called_once_with()
        self.assertEqual(output.getvalue().encode('utf-8'), self.line)

    def test_invalid_progress_and_write_errors_stop_without_another_reply(self):
        for prefix in (0, 3, len(self.line) - 1):
            remaining = self.line[prefix:]
            for failure in (0, -1, None, True, 1.5, '1', len(remaining) + 1,
                            BrokenPipeError('private pipe detail'), RuntimeError('private stream detail'),
                            common.Hold('private output detail')):
                with self.subTest(prefix=prefix, failure=failure):
                    output = Mock()
                    output.buffer.write.side_effect = [prefix, failure] if prefix else [failure]
                    self.invoke(output, failure=True)
                    writes = [call.buffer.write(self.line)] if prefix else []
                    self.assertEqual(output.mock_calls, writes + [call.buffer.write(remaining)])

    def test_flush_failure_does_not_repeat_the_operation_or_reply(self):
        output = Mock()
        output.buffer.write.return_value = len(self.line)
        output.buffer.flush.side_effect = OSError('private flush detail')
        self.invoke(output, failure=True)
        self.assertEqual(output.mock_calls, [call.buffer.write(self.line), call.buffer.flush()])

    def test_closed_pipe_reports_only_the_fixed_diagnostic_at_exit(self):
        read_fd, write_fd = os.pipe()
        os.close(read_fd)
        try:
            child = subprocess.run(
                [sys.executable, '-BEs', '-c', 'import common; common.cli(lambda: {"head": 7})'],
                cwd=Path(__file__).resolve().parent, stdout=write_fd, stderr=subprocess.PIPE, timeout=10)
        finally:
            os.close(write_fd)
        self.assertEqual(child.returncode, 1)
        self.assertEqual(child.stderr, (self.diagnostic + '\n').encode('ascii'))


class PrivateExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_exact_fit_round_trips_multibyte_and_escaped_text(self):
        cases = (
            {'text': 'café 雪'},
            {'text': 'quote " slash \\ newline\n tab\t'},
        )
        for index, value in enumerate(cases):
            with self.subTest(value=value):
                path = self.root / f'exact-{index}.json'
                expected = common.encode(value) + b'\n'
                with patch.object(common, 'MAX_FILE_BYTES', len(expected)):
                    fingerprint = common.save(path, value)
                    self.assertEqual(path.read_bytes(), expected)
                    self.assertEqual(fingerprint, common.sha(expected))
                    self.assertEqual(common.load(path, fingerprint), value)

    def test_save_syncs_file_then_closes_it_then_syncs_parent(self):
        path = self.root / 'ordered.json'
        real_open = os.open
        events = []
        descriptors = {}

        def tracked_open(target, flags, mode=0o777):
            fd = real_open(target, flags, mode)
            descriptors[fd] = Path(target)
            events.append(('open', Path(target)))
            return fd

        def tracked_fsync(fd):
            events.append(('fsync', descriptors[fd]))

        real_fdopen = os.fdopen

        class TrackedFile:
            def __init__(self, raw):
                self.raw = raw

            def __enter__(self):
                self.raw.__enter__()
                return self

            def __exit__(self, *exc):
                result = self.raw.__exit__(*exc)
                events.append(('close', path))
                return result

            def write(self, data):
                events.append(('write', path))
                return self.raw.write(data)

            def flush(self):
                events.append(('flush', path))
                return self.raw.flush()

            def fileno(self):
                return self.raw.fileno()

        def tracked_fdopen(fd, *args, **kwargs):
            return TrackedFile(real_fdopen(fd, *args, **kwargs))

        with patch.object(common.os, 'open', side_effect=tracked_open), \
                patch.object(common.os, 'fdopen', side_effect=tracked_fdopen), \
                patch.object(common.os, 'fsync', side_effect=tracked_fsync):
            pin = common.save(path, {'value': 'durable'})

        self.assertEqual(events, [
            ('open', path), ('write', path), ('flush', path), ('fsync', path), ('close', path),
            ('open', self.root), ('fsync', self.root),
        ])
        self.assertEqual(common.load(path, pin), {'value': 'durable'})

    def test_directory_open_failure_leaves_visible_file_unacknowledged_and_retry_fails(self):
        path = self.root / 'open-failure.json'
        value = {'value': 'written'}
        expected = common.encode(value) + b'\n'
        real_open = os.open
        file_descriptors = []

        def fail_parent(target, flags, mode=0o777):
            if Path(target) == self.root:
                raise OSError('simulated parent open failure')
            fd = real_open(target, flags, mode)
            file_descriptors.append(fd)
            return fd

        with patch.object(common.os, 'open', side_effect=fail_parent):
            with self.assertRaisesRegex(OSError, 'simulated parent open failure'):
                common.save(path, value)
        self.assertEqual(path.read_bytes(), expected)
        for fd in file_descriptors:
            with self.assertRaises(OSError):
                os.fstat(fd)
        with self.assertRaises(FileExistsError):
            common.save(path, {'value': 'replacement'})
        self.assertEqual(path.read_bytes(), expected)

    def test_directory_sync_failure_closes_directory_and_does_not_acknowledge(self):
        path = self.root / 'sync-failure.json'
        value = {'value': 'written'}
        expected = common.encode(value) + b'\n'
        real_open = os.open
        opened = []
        closed = []

        def tracked_open(target, flags, mode=0o777):
            fd = real_open(target, flags, mode)
            opened.append((Path(target), fd))
            return fd

        real_close = os.close

        def tracked_close(fd):
            closed.append(fd)
            return real_close(fd)

        def fail_parent_sync(fd):
            if any(target == self.root and opened_fd == fd for target, opened_fd in opened):
                raise OSError('simulated parent sync failure')

        with patch.object(common.os, 'open', side_effect=tracked_open), \
                patch.object(common.os, 'close', side_effect=tracked_close), \
                patch.object(common.os, 'fsync', side_effect=fail_parent_sync):
            with self.assertRaisesRegex(OSError, 'simulated parent sync failure'):
                common.save(path, value)
        directory_fd = next(fd for target, fd in opened if target == self.root)
        self.assertIn(directory_fd, closed)
        self.assertEqual(path.read_bytes(), expected)
        with self.assertRaises(FileExistsError):
            common.save(path, {'value': 'replacement'})
        self.assertEqual(path.read_bytes(), expected)

    def test_successful_save_pin_loads_independently(self):
        path = self.root / 'independent.json'
        value = {'text': 'private café 雪'}
        pin = common.save(path, value)
        independently_read = path.read_bytes()
        self.assertEqual(pin, common.sha(independently_read))
        self.assertEqual(common.load(path, pin), value)

    @contextlib.contextmanager
    def wrapped_writes(self, write):
        real_fdopen = os.fdopen
        opened = []

        @contextlib.contextmanager
        def wrap(fd, mode):
            with real_fdopen(fd, mode) as stream:
                opened.append(fd)
                original = stream.write
                with patch.object(stream, 'write', lambda data: write(original, data)):
                    yield stream

        with patch.object(common.os, 'fdopen', wrap):
            yield
        self.assertEqual(len(opened), 1)
        with self.assertRaises(OSError):
            os.fstat(opened[0])

    def test_complete_and_short_writes_acknowledge_exact_bytes(self):
        value = {'text': 'private café 雪'}
        expected = common.encode(value) + b'\n'
        for limit in (len(expected), len(expected) - 1, 1):
            with self.subTest(limit=limit):
                path = self.root / f'write-{limit}.json'
                remaining = expected

                def write(original, data):
                    nonlocal remaining
                    self.assertTrue(remaining)
                    self.assertEqual(data, remaining)
                    count = original(data[:limit])
                    remaining = remaining[count:]
                    return count

                with self.wrapped_writes(write):
                    pin = common.save(path, value)
                self.assertEqual(remaining, b'')
                self.assertEqual(path.read_bytes(), expected)
                self.assertEqual(pin, common.sha(expected))
                self.assertEqual(common.load(path, pin), value)

    def test_failed_writes_leave_unacknowledged_private_file_and_block_retry(self):
        value = {'text': 'private café 雪'}
        expected = common.encode(value) + b'\n'
        cases = (
            (0, 0), (0, None), (3, 0), (3, None), (3, -1), (3, True),
            (3, 1.5), (3, '1'), (3, len(expected)), (len(expected) - 1, 0),
            (3, OSError('private storage detail')),
        )
        for index, (prefix, failure) in enumerate(cases):
            with self.subTest(prefix=prefix, failure=failure):
                path = self.root / f'failed-{index}.json'
                calls = 0

                def write(original, data):
                    nonlocal calls
                    calls += 1
                    if prefix and calls == 1:
                        return original(data[:prefix])
                    self.assertEqual(calls, 2 if prefix else 1)
                    self.assertEqual(data, expected[prefix:])
                    if isinstance(failure, OSError):
                        raise failure
                    return failure

                stdout, stderr = io.StringIO(), io.StringIO()
                with self.wrapped_writes(write), patch.object(common, 'sha', wraps=common.sha) as sha, \
                        contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as raised:
                        common.cli(lambda: common.save(path, value))
                    sha.assert_not_called()
                self.assertEqual(raised.exception.code, 'HOLD: invalid input, storage or tool failure')
                self.assertEqual(stdout.getvalue(), '')
                self.assertEqual(stderr.getvalue(), '')
                self.assertEqual(path.read_bytes(), expected[:prefix])
                with self.assertRaises(FileExistsError):
                    common.save(path, {'value': 'replacement'})
                self.assertEqual(path.read_bytes(), expected[:prefix])

    def test_one_byte_over_limit_is_rejected_before_creation(self):
        value = {'text': 'abc'}
        encoded = common.encode(value) + b'\n'
        path = self.root / 'too-large.json'
        with patch.object(common, 'MAX_FILE_BYTES', len(encoded) - 1):
            with self.assertRaises(common.Hold):
                common.save(path, value)
        self.assertFalse(path.exists())

    def test_rejected_write_does_not_change_existing_destination(self):
        value = {'text': 'abc'}
        encoded = common.encode(value) + b'\n'
        path = self.root / 'existing.json'
        original = b'original private bytes\n'
        path.write_bytes(original)
        with patch.object(common, 'MAX_FILE_BYTES', len(encoded) - 1):
            with self.assertRaises(common.Hold):
                common.save(path, value)
        self.assertEqual(path.read_bytes(), original)

    def test_reader_rejects_oversize_input_independently(self):
        path = self.root / 'oversize-input.json'
        raw = b'{"value":"long"}\n'
        path.write_bytes(raw)
        with patch.object(common, 'MAX_FILE_BYTES', len(raw) - 1):
            with self.assertRaises(common.Hold):
                common.load(path, common.sha(raw))

    def test_raw_file_bounds_read_and_rejects_growth_from_exact_limit(self):
        path = self.root / 'growing-input.json'
        original = b'12345'
        path.write_bytes(original)
        real_path_open = Path.open
        real_fdopen = os.fdopen
        reads = []
        closed = []

        class GrowingFile:
            def __init__(self, raw):
                self.raw = raw

            def __enter__(self):
                self.raw.__enter__()
                return self

            def __exit__(self, *exc):
                try:
                    return self.raw.__exit__(*exc)
                finally:
                    closed.append(self.raw.closed)

            def fileno(self):
                return self.raw.fileno()

            def read(self, size=-1):
                reads.append(size)
                # Grow after raw_file's initial size check but before its read.
                with real_path_open(path, 'wb') as changed:
                    changed.write(original + b'oversize')
                return self.raw.read(size)

        def fdopen_with_growth(fd, *args, **kwargs):
            return GrowingFile(real_fdopen(fd, *args, **kwargs))

        with patch.object(common, 'MAX_FILE_BYTES', len(original)), \
                patch.object(common.os, 'fdopen', side_effect=fdopen_with_growth):
            with self.assertRaises(common.Hold):
                common.raw_file(path)
        self.assertEqual(reads, [len(original) + 1])
        self.assertEqual(closed, [True])

    def test_raw_file_rejects_truncation_during_bounded_read_and_closes(self):
        path = self.root / 'shrinking-input.json'
        original = b'12345'
        path.write_bytes(original)
        real_path_open = Path.open
        real_fdopen = os.fdopen
        closed = []

        class TruncatingFile:
            def __init__(self, raw):
                self.raw = raw

            def __enter__(self):
                self.raw.__enter__()
                return self

            def __exit__(self, *exc):
                try:
                    return self.raw.__exit__(*exc)
                finally:
                    closed.append(self.raw.closed)

            def fileno(self):
                return self.raw.fileno()

            def read(self, size=-1):
                with real_path_open(path, 'wb') as changed:
                    changed.write(original[:2])
                return self.raw.read(size)

        def fdopen_with_truncation(fd, *args, **kwargs):
            return TruncatingFile(real_fdopen(fd, *args, **kwargs))

        with patch.object(common, 'MAX_FILE_BYTES', len(original)), \
                patch.object(common.os, 'fdopen', side_effect=fdopen_with_truncation):
            with self.assertRaises(common.Hold):
                common.raw_file(path)
        self.assertEqual(closed, [True])

    def test_raw_file_accepts_empty_and_unchanged_multibyte_files(self):
        for name, raw in (('empty.json', b''), ('multibyte.json', 'café 雪'.encode('utf-8'))):
            with self.subTest(name=name):
                path = self.root / name
                path.write_bytes(raw)
                with patch.object(common, 'MAX_FILE_BYTES', max(1, len(raw))):
                    self.assertEqual(common.raw_file(path), raw)

    def test_load_rejects_equal_size_path_replacement_before_decoding_and_closes(self):
        path = self.root / 'identity-input.json'
        replacement_path = self.root / 'replacement.json'
        original = b'{"value":1}'
        changed = b'{"value":2}'
        self.assertEqual(len(original), len(changed))
        real_open = os.open

        for label, replacement in (('same-bytes', original), ('different-bytes', changed)):
            with self.subTest(replacement=label):
                path.write_bytes(original)
                replacement_path.write_bytes(replacement)
                before = path.stat()
                opened = []

                def replace_before_open(target, flags, mode=0o777):
                    if Path(target) == path and not opened:
                        os.replace(replacement_path, path)
                    fd = real_open(target, flags, mode)
                    if Path(target) == path:
                        opened.append(fd)
                    return fd

                with patch.object(common.os, 'open', side_effect=replace_before_open), \
                        patch.object(common, 'decode', side_effect=AssertionError('decoder was called')):
                    with self.assertRaises(common.Hold):
                        common.load(path, common.sha(replacement))
                self.assertNotEqual((path.stat().st_dev, path.stat().st_ino),
                                    (before.st_dev, before.st_ino))
                self.assertEqual(len(opened), 1)
                with self.assertRaises(OSError):
                    os.fstat(opened[0])
                path.write_bytes(original)
                self.assertEqual(common.load(path, common.sha(original)), {'value': 1})

    def test_raw_file_rejects_link_added_after_initial_check_and_closes(self):
        path = self.root / 'link-before-open.json'
        linked = self.root / 'link-before-open-alias.json'
        raw = b'{"value":1}'
        path.write_bytes(raw)
        real_open = os.open
        opened = []

        def link_before_open(target, flags, mode=0o777):
            if Path(target) == path and not linked.exists():
                os.link(path, linked)
            fd = real_open(target, flags, mode)
            if Path(target) == path:
                opened.append(fd)
            return fd

        with patch.object(common.os, 'open', side_effect=link_before_open), \
                patch.object(common, 'decode', side_effect=AssertionError('decoder was called')):
            with self.assertRaises(common.Hold):
                common.load(path, common.sha(raw))
        self.assertEqual(linked.read_bytes(), raw)
        self.assertEqual(len(opened), 1)
        with self.assertRaises(OSError):
            os.fstat(opened[0])
        linked.unlink()
        self.assertEqual(common.load(path, common.sha(raw)), {'value': 1})

    def test_raw_file_rejects_link_added_during_bounded_read_and_closes(self):
        path = self.root / 'link-during-read.json'
        linked = self.root / 'link-during-read-alias.json'
        raw = b'{"value":1}'
        path.write_bytes(raw)
        real_fdopen = os.fdopen
        opened = []

        class LinkedFile:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                self.stream.__enter__()
                return self

            def __exit__(self, *exc):
                return self.stream.__exit__(*exc)

            def fileno(self):
                return self.stream.fileno()

            def read(self, size=-1):
                os.link(path, linked)
                return self.stream.read(size)

        def fdopen_with_link(fd, *args, **kwargs):
            opened.append(fd)
            return LinkedFile(real_fdopen(fd, *args, **kwargs))

        with patch.object(common.os, 'fdopen', side_effect=fdopen_with_link), \
                patch.object(common, 'decode', side_effect=AssertionError('decoder was called')):
            with self.assertRaises(common.Hold):
                common.load(path, common.sha(raw))
        self.assertEqual(linked.read_bytes(), raw)
        self.assertEqual(len(opened), 1)
        with self.assertRaises(OSError):
            os.fstat(opened[0])
        linked.unlink()
        self.assertEqual(common.load(path, common.sha(raw)), {'value': 1})

    def test_cli_holds_safely_when_input_grows_past_limit_before_read(self):
        path = self.root / 'growing-private.json'
        original = b'{"value":1}'
        path.write_bytes(original)
        real_path_open = Path.open
        real_fdopen = os.fdopen
        closed = []

        class GrowingFile:
            def __init__(self, raw):
                self.raw = raw

            def __enter__(self):
                self.raw.__enter__()
                return self

            def __exit__(self, *exc):
                try:
                    return self.raw.__exit__(*exc)
                finally:
                    closed.append(self.raw.closed)

            def fileno(self):
                return self.raw.fileno()

            def read(self, size=-1):
                with real_path_open(path, 'wb') as changed:
                    changed.write(original + b' private-secret-content')
                return self.raw.read(size)

        def fdopen_with_growth(fd, *args, **kwargs):
            return GrowingFile(real_fdopen(fd, *args, **kwargs))

        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch.object(common, 'MAX_FILE_BYTES', len(original)), \
                patch.object(common.os, 'fdopen', side_effect=fdopen_with_growth), \
                patch.object(common, 'decode', side_effect=AssertionError('decoder was called')), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as raised:
                common.cli(lambda: common.load(path, common.sha(original)))
        message = str(raised.exception.code)
        self.assertTrue(message.startswith('HOLD: '), message)
        self.assertNotIn('private-secret-content', message)
        self.assertNotIn(str(path), message)
        self.assertEqual(stdout.getvalue(), '')
        self.assertEqual(stderr.getvalue(), '')
        self.assertEqual(closed, [True])

    def test_decoder_rejects_malformed_json_with_independent_pins(self):
        malformed = (
            ('duplicate root key', b'{"a":1,"a":2}', common.Hold),
            ('escaped duplicate root key', b'{"a":1,"\\u0061":2}', common.Hold),
            ('duplicate receipt key', b'{"receipt":{"id":1,"id":2}}', common.Hold),
            ('escaped duplicate receipt key', b'{"receipt":{"id":1,"\\u0069d":2}}', common.Hold),
            ('invalid UTF-8', b'{"value":"private-\xff"}', UnicodeError),
            ('unpaired surrogate', b'{"value":"\\ud800"}', UnicodeError),
            ('NaN', b'{"value":NaN}', common.Hold),
            ('positive infinity', b'{"value":Infinity}', common.Hold),
            ('negative infinity', b'{"value":-Infinity}', common.Hold),
            ('numeric overflow', b'{"value":1e9999}', common.Hold),
        )
        for label, raw, exception in malformed:
            with self.subTest(case=label):
                path = self.root / f'{label.replace(" ", "-")}.json'
                path.write_bytes(raw)
                with self.assertRaises(exception):
                    common.load(path, common.sha(raw))

    def test_wrong_pin_stops_before_decoding(self):
        path = self.root / 'wrong-pin.json'
        raw = b'{"value":"private-\\ud800"}'
        path.write_bytes(raw)
        with patch.object(common, 'decode', side_effect=AssertionError('decoder was called')):
            with self.assertRaisesRegex(common.Hold, 'external fingerprint mismatch'):
                common.load(path, '0' * 64)

    def test_whitespace_and_newline_changes_need_new_pins(self):
        original = b'{"value":1}'
        variants = (b'{ "value":1}', b'{"value":1}\n')
        path = self.root / 'pin-bytes.json'
        original_pin = common.sha(original)
        for index, raw in enumerate(variants):
            with self.subTest(raw=raw):
                path.write_bytes(raw)
                self.assertNotEqual(common.sha(raw), original_pin)
                with self.assertRaisesRegex(common.Hold, 'external fingerprint mismatch'):
                    common.load(path, original_pin)
                self.assertEqual(common.load(path, common.sha(raw)), {'value': 1})

    def test_valid_multilingual_escaped_text_and_finite_number(self):
        raw = (b'{"escaped":"quote: \\\" slash: \\\\ newline: \\n tab: \\t",'
               b'"number":1.25,"text":"caf\xc3\xa9 \xe9\x9b\xaa"}')
        path = self.root / 'valid.json'
        path.write_bytes(raw)
        self.assertEqual(common.load(path, common.sha(raw)), {
            'escaped': 'quote: " slash: \\ newline: \n tab: \t',
            'number': 1.25,
            'text': 'café 雪',
        })

    def test_private_paths_reject_git_layouts_but_accept_nearby_storage(self):
        worktree = self.root / 'worktree'
        (worktree / '.git').mkdir(parents=True)
        nested = worktree / 'nested'
        nested.mkdir()

        bare = self.root / 'bare'
        (bare / 'objects').mkdir(parents=True)
        (bare / 'HEAD').write_text('ref: refs/heads/main\n', encoding='ascii')
        bare_nested = bare / 'nested'
        bare_nested.mkdir()

        git_named = self.root / '.git'
        git_named.mkdir()
        git_nested = git_named / 'nested'
        git_nested.mkdir()

        real = self.root / 'real-private'
        real.mkdir()
        alias = self.root / 'private-alias'
        alias.symlink_to(real, target_is_directory=True)

        denied_parents = (nested, bare_nested, git_nested, alias)
        valid_temp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='valid-')
        self.addCleanup(valid_temp.cleanup)
        valid_root = Path(valid_temp.name)
        good_parents = tuple(valid_root / f'good-{index}' for index in range(len(denied_parents)))
        for parent in good_parents:
            parent.mkdir(mode=0o700)

        payload = {'purpose': 'private fixture'}
        raw = common.encode(payload) + b'\n'
        for index, (denied_parent, good_parent) in enumerate(zip(denied_parents, good_parents)):
            with self.subTest(layout=denied_parent):
                denied_read = denied_parent / 'existing.json'
                denied_read.write_bytes(raw)
                before = denied_read.read_bytes()
                with self.assertRaises(common.Hold):
                    common.load(denied_read, common.sha(raw))
                self.assertEqual(denied_read.read_bytes(), before)

                denied_save = denied_parent / 'new.json'
                with self.assertRaises(common.Hold):
                    common.save(denied_save, payload)
                self.assertFalse(denied_save.exists())

                valid_path = good_parent / f'fresh-{index}.json'
                pin = common.save(valid_path, payload)
                self.assertEqual(valid_path.read_bytes(), raw)
                self.assertEqual(common.load(valid_path, pin), payload)

    def test_cli_private_path_refusal_does_not_disclose_synthetic_name(self):
        repo = self.root / 'synthetic-private-repository'
        (repo / '.git').mkdir(parents=True)
        destination = repo / 'nested' / 'private-secret-name.json'
        destination.parent.mkdir()
        output = io.StringIO()
        errors = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            with self.assertRaises(SystemExit) as raised:
                common.cli(lambda: common.save(destination, {'value': 1}))
        message = str(raised.exception.code)
        self.assertTrue(message.startswith('HOLD: '), message)
        self.assertNotIn('synthetic-private-repository', message)
        self.assertNotIn('private-secret-name', message)
        self.assertFalse(destination.exists())
        self.assertEqual(output.getvalue(), '')
        self.assertEqual(errors.getvalue(), '')

    def test_read_permission_stays_distinct_from_write_permission(self):
        parent = self.root / 'readable-shared-directory'
        parent.mkdir(mode=0o755)
        parent.chmod(0o755)
        path = parent / 'existing.json'
        raw = common.encode({'read': 'allowed'}) + b'\n'
        path.write_bytes(raw)
        self.assertEqual(common.load(path, common.sha(raw)), {'read': 'allowed'})
        denied = parent / 'new.json'
        with self.assertRaisesRegex(common.Hold, 'owner-only directory required'):
            common.save(denied, {'write': 'denied'})
        self.assertFalse(denied.exists())

    def test_cli_holds_on_malformed_private_data_without_disclosure(self):
        cases = (
            ('duplicate', b'{"secret-value":"hidden","x":1,"x":2}'),
            ('utf8', b'{"secret-value":"hidden-\xff"}'),
            ('surrogate', b'{"secret-value":"\\ud800"}'),
        )
        for label, raw in cases:
            with self.subTest(case=label):
                path = self.root / f'private-{label}.json'
                path.write_bytes(raw)
                stdout = io.StringIO()
                stderr = io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as raised:
                        common.cli(lambda: common.load(path, common.sha(raw)))
                self.assertEqual(stdout.getvalue(), '')
                message = str(raised.exception.code)
                self.assertTrue(message.startswith('HOLD: '), message)
                self.assertNotIn('Traceback', message)
                self.assertNotIn('hidden', message)
                self.assertNotIn(str(path), message)
                self.assertEqual(stderr.getvalue(), '')


class UtcTimestampTests(unittest.TestCase):
    def test_utc_parser_accepts_documented_spellings_and_fractional_precision(self):
        cases = (
            ('2024-01-02T03:04:05Z', datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC)),
            ('2024-01-02T03:04:05+00:00', datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC)),
        )
        for digits in range(1, 7):
            value = '1' * digits
            micros = int(value.ljust(6, '0'))
            expected = datetime(2024, 1, 2, 3, 4, 5, micros, tzinfo=UTC)
            cases += ((f'2024-01-02T03:04:05.{value}Z', expected),
                      (f'2024-01-02T03:04:05.{value}+00:00', expected))
        for spelling, expected in cases:
            with self.subTest(spelling=spelling):
                parsed = common.utc(spelling)
                self.assertEqual(parsed, expected)
                self.assertEqual(parsed.utcoffset(), timedelta(0))

    def test_utc_parser_handles_leap_days_and_date_rollover(self):
        cases = (
            ('2024-02-29T23:59:59.123456Z', datetime(2024, 2, 29, 23, 59, 59, 123456, tzinfo=UTC)),
            ('2024-12-31T23:59:59.9+00:00', datetime(2024, 12, 31, 23, 59, 59, 900000, tzinfo=UTC)),
            ('2025-01-01T00:00:00.000001Z', datetime(2025, 1, 1, 0, 0, 0, 1, tzinfo=UTC)),
        )
        for spelling, expected in cases:
            with self.subTest(spelling=spelling):
                self.assertEqual(common.utc(spelling), expected)

    def test_utc_parser_rejects_invalid_or_unsupported_forms(self):
        cases = (
            '2023-02-29T12:00:00Z',
            '2024-02-30T12:00:00Z',
            '2024-13-01T12:00:00Z',
            '2024-01-01T24:00:00Z',
            '2024-01-01T12:00:60Z',
            '2024-01-01T12:00:00',
            '2024-01-01T12:00:00+01:00',
            '2024-01-01T12:00:00-00:00',
            '2024-01-01T12:00:00+00',
            '2024-01-01T12:00:00+0000',
            '2024-01-01T12:00:00.1234567Z',
            ' 2024-01-01T12:00:00Z',
            '2024-01-01T12:00:00Z ',
            '',
            None,
            0,
            datetime(2024, 1, 1, tzinfo=UTC),
        )
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                common.utc(value)

    def test_proof_freshness_uses_fixed_clock_across_midnight(self):
        issued_z = '2024-12-31T23:59:00Z'
        expires_offset = '2025-01-01T00:01:00+00:00'
        equivalent = (
            (issued_z, expires_offset),
            ('2024-12-31T23:59:00+00:00', '2025-01-01T00:01:00Z'),
        )
        at_issuance = datetime(2024, 12, 31, 23, 59, 0, tzinfo=UTC)
        before_expiry = datetime(2025, 1, 1, 0, 0, 59, 999999, tzinfo=UTC)
        at_expiry = datetime(2025, 1, 1, 0, 1, 0, tzinfo=UTC)
        for issued, expires in equivalent:
            proof = {'issued': issued, 'expires': expires}
            with self.subTest(issued=issued, expires=expires):
                with patch.object(control, 'now', return_value=at_issuance):
                    control.current(proof)
                with patch.object(control, 'now', return_value=before_expiry):
                    control.current(proof)
                with patch.object(control, 'now', return_value=at_expiry):
                    with self.assertRaisesRegex(common.Hold, 'stale parent verification'):
                        control.current(proof)

    def test_proof_lifetime_accepts_120_seconds_and_rejects_more(self):
        issued = '2024-12-31T23:59:00Z'
        accepted = {'issued': issued, 'expires': '2025-01-01T00:01:00+00:00'}
        rejected = {'issued': issued, 'expires': '2025-01-01T00:01:00.000001Z'}
        fixed = datetime(2024, 12, 31, 23, 59, 30, tzinfo=UTC)
        with patch.object(control, 'now', return_value=fixed):
            control.current(accepted)
            with self.assertRaisesRegex(common.Hold, 'stale parent verification'):
                control.current(rejected)

    def test_cli_hides_malformed_private_timestamp(self):
        supplied = 'private timestamp 2024-02-30T12:00:00Z and private detail'
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as raised:
                common.cli(lambda: common.utc(supplied))
        message = str(raised.exception.code)
        self.assertTrue(message.startswith('HOLD: '), message)
        self.assertNotIn(supplied, message)
        self.assertNotIn('private detail', message)
        self.assertEqual(stdout.getvalue(), '')
        self.assertEqual(stderr.getvalue(), '')


if __name__ == '__main__':
    unittest.main()
