"""Small, fail-closed primitives shared by the offline release tools."""
import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

MAX_FILE_BYTES = 32 << 20


class Hold(ValueError):
    pass


def require(ok, reason='invalid evidence'):
    if not ok:
        raise Hold(reason)


def fields(obj, names, optional=''):
    required = set(names.split())
    require(type(obj) is dict and required <= obj.keys() <= required.union(optional.split()),
            'missing or unexpected field')


def text(s):
    return type(s) is str and 0 < len(s) <= 4096 and s.isprintable() and bool(s.strip())


def digest(s):
    return type(s) is str and re.fullmatch('[a-f0-9]{64}', s) is not None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def utc(s):
    require(text(s) and re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|\+00:00)', s),
            'UTC timestamp required')
    return datetime.fromisoformat(s)


def now():
    return datetime.now(UTC)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def decode(raw):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), 'duplicate JSON key')
        return obj

    def finite(s):
        n = float(s)
        require(math.isfinite(n))
        return n

    value = json.loads(raw.decode('utf-8'), object_pairs_hook=unique,
                       parse_constant=finite, parse_float=finite)
    encode(value)  # reject unpaired surrogates
    return value


def private(path, *, write=False):
    """Operator owns the directory. Never resolve a redirect into a checkout."""
    p = Path(path).absolute()
    require(p.resolve() == p and p.parent.is_dir(), 'unsafe private path')
    for root in p.parents:
        require(not os.path.lexists(root / '.git') and root.name != '.git'
                and not ((root / 'HEAD').exists() and (root / 'objects').exists()),
                'private storage must be outside Git')
    if write:
        st = p.parent.stat()
        require(st.st_uid == os.getuid() and not st.st_mode & 0o077, 'owner-only directory required')
    return p


def raw_file(path):
    p = Path(path)
    st = p.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size <= MAX_FILE_BYTES,
            'unsafe file')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    fd = os.open(p, flags)
    with os.fdopen(fd, 'rb') as f:
        opened = os.fstat(f.fileno())
        require(stat.S_ISREG(opened.st_mode) and opened.st_nlink == 1 and
                (opened.st_dev, opened.st_ino) == (st.st_dev, st.st_ino) and
                opened.st_size <= MAX_FILE_BYTES, 'unsafe file')
        data = f.read(MAX_FILE_BYTES + 1)
        finished = os.fstat(f.fileno())
        require(stat.S_ISREG(finished.st_mode) and finished.st_nlink == 1 and
                (finished.st_dev, finished.st_ino) == (opened.st_dev, opened.st_ino) and
                finished.st_size == opened.st_size == st.st_size and
                len(data) == finished.st_size and len(data) <= MAX_FILE_BYTES,
                'unsafe file')
        return data


def load(path, pin):
    data = raw_file(private(path))
    require(digest(pin) and sha(data) == pin, 'external fingerprint mismatch')
    return decode(data)


def _write_all(stream, data):
    remaining = memoryview(data) if isinstance(data, bytes) else data
    while remaining:
        count = stream.write(remaining)
        if type(count) is not int or not 0 < count <= len(remaining):
            raise OSError('invalid write count')
        remaining = remaining[count:]
    stream.flush()


def save(path, value):
    data = encode(value) + b'\n'
    require(len(data) <= MAX_FILE_BYTES, 'unsafe file')
    p = private(path, write=True)
    with os.fdopen(os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600), 'wb') as f:
        _write_all(f, data)
        os.fsync(f.fileno())
    directory_fd = os.open(p.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return sha(data)


def cli(main):
    os.umask(0o077)
    try:
        result = main()
    except Hold as e:
        sys.exit('HOLD: ' + str(e))  # only fixed, non-sensitive messages
    except (ValueError, TypeError, AttributeError, KeyError, IndexError, OSError, OverflowError, RecursionError,
            sqlite3.Error, subprocess.SubprocessError):
        sys.exit('HOLD: invalid input, storage or tool failure')

    # The operation may already have committed. Only advance within this reply.
    try:
        line = encode(result) + b'\n'
        buffer = getattr(sys.stdout, 'buffer', None)
        if buffer is None:  # Text-only redirection counts characters.
            _write_all(sys.stdout, line.decode('utf-8'))
        else:
            _write_all(buffer, line)
    except Exception:
        # Python retries buffered stdout at shutdown, potentially printing a second error.
        if sys.stdout is sys.__stdout__ and sys.stdout is not None:
            try:
                with open(os.devnull, 'wb') as sink:
                    os.dup2(sink.fileno(), sys.stdout.fileno())
            except (OSError, ValueError):
                pass
        raise SystemExit('HOLD: acknowledgement failed. Operation may have completed. '
                         'Reconcile before retrying.') from None
