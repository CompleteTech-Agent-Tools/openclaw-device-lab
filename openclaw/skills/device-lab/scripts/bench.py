"""One bounded scan or one comparison. No services, files of results or tuning state."""
import sys
sys.dont_write_bytecode = True
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import signal
import time
import tracemalloc

# -I deliberately omits the script directory. Use only the installed siblings.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import Invalid, canonical, decision, digest, require
from protocol import (BASE_DECISION, EVIDENCE, LIMITS, PHASES, PROBES, binding,
                      error_ns, expected_control, grade, open_wire, prepare, seal, validate_baseline, validate_timing)
from retrieval import CASES, DOCUMENTS, PLANS, Scan

clock = time.monotonic_ns
HELP = """Local synthetic CPU retrieval demo (Linux, Python 3.11+, -I -B).
  bench.py baseline                          scan only; one JSON line on stdout
  bench.py compare --candidate cached|index  exact baseline on stdin; one candidate
  bench.py --help                            show this help and do no work
Stop after baseline if you wish. No automatic search, settings, devices or files.
Invalid requests return a nonzero status and a short JSON error on stderr.
"""


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds').replace('+00:00', 'Z')


def initial_state():
    return {'action': 'none', 'cleanup': 'no_state_created',
            'restoration': {'status': 'not_activated', 'entry_sha256': None, 'readback_sha256': None}}


class Control:
    def __init__(self, task):
        self.active = Scan(task.docs)

    def readback(self, task):
        require(type(self.active) is Scan, 'incumbent_not_scan')
        return digest({'implementation_sha256': task.context['implementations']['scan'],
                       'answers': [digest(self.active.predict(task.queries[i][1])) for i in PROBES]})


def limits_since(start, read_clock=None):
    if (read_clock or clock)() - start >= LIMITS['max_occupied_ns']:
        raise TimeoutError('occupied_limit')
    if tracemalloc.get_traced_memory()[1] > LIMITS['max_peak_bytes']:
        raise MemoryError('peak_allocation_limit')


def read_evidence(stream):
    """Read through EOF, retaining at most the wire limit plus one byte."""
    limit = LIMITS['max_wire_bytes'] + 1
    chunks = []
    size = 0
    while size < limit:
        chunk = stream.read(limit - size)
        if not isinstance(chunk, bytes):
            raise Invalid('invalid_evidence_input')
        if not chunk:
            return b''.join(chunks)
        chunks.append(chunk)
        size += len(chunk)
        if size > limit:
            # A stream must honor its requested bound. Do not retain or parse
            # data beyond the explicit sentinel byte.
            raise Invalid('invalid_evidence_input')
    # The extra byte is the overflow sentinel. A valid record is accepted
    # only after EOF, so delayed trailing input cannot hide behind its seal.
    raise Invalid('invalid_evidence_input')


def write_all(stream, data):
    view = memoryview(data)
    offset = 0
    while offset < len(view):
        count = stream.write(view[offset:])
        if type(count) is not int or count <= 0 or count > len(view) - offset:
            raise OSError('output_write_failed')
        offset += count
    stream.flush()


def write_diagnostic(stream, data):
    """Best effort error reporting; a broken diagnostic pipe stays bounded."""
    try:
        write_all(stream, data)
    except BaseException:
        pass


def experiment(plan, stream, state):
    require(plan in PLANS, 'unsupported_plan')
    require(not tracemalloc.is_tracing(), 'allocation_tracer_already_active')
    start_utc, start = utc(), clock()
    last_clock = start
    clock_fault = False

    def read_clock(defer=False):
        nonlocal last_clock, clock_fault
        current = clock()
        regressed = type(current) is not int or current < last_clock
        if regressed:
            if not (defer or clock_fault):
                require(False, 'clock_regressed')
            clock_fault = True
        last_clock = current
        return current

    phases = dict.fromkeys(PHASES, 0)
    base_sha = old = None
    try:
        tracemalloc.start(1)
        t = read_clock()
        if plan == 'scan':
            require(stream.isatty() or not stream.read(1), 'baseline_takes_no_input')
        else:
            raw = read_evidence(stream)
            baseline = open_wire(raw)
            base_sha = sha256(raw).hexdigest()  # binds the exact line, including its LF
            del raw
        phases['validation'] = read_clock() - t
        t = read_clock()
        task = prepare()
        c = task.context
        phases['preparation'] = read_clock() - t
        t = read_clock()
        if plan != 'scan':
            old = validate_baseline(baseline, task)
            del baseline
        bound = binding(c, plan, base_sha)
        before = {'utc': start_utc, 'monotonic_ns': start, 'bound_at_ns': read_clock(),
                  'binding': bound, 'binding_sha256': digest(bound)}
        limits_since(start, read_clock)
        phases['validation'] += read_clock() - t

        t = read_clock()
        control = Control(task)
        incumbent = control.active
        entry = control.readback(task)
        require(entry == expected_control(c), 'entry_probe_failed')
        state['restoration'] = {'status': 'unknown', 'entry_sha256': entry, 'readback_sha256': None}
        phases['control_entry'] = read_clock() - t
        try:
            limits_since(start, read_clock)
            state['action'] = 'local_' + plan
            t = read_clock()
            control.active = PLANS[plan](task.docs)  # build/cache/index is inside the span and peak
            phases['build'] = read_clock() - t
            samples = []
            for (_, query), case in zip(task.queries, c['cases']):
                limits_since(start, read_clock)
                t = read_clock()
                answer = control.active.predict(query)
                end = read_clock(defer=True)
                latency = end - t
                phases['inference'] += latency
                samples.append({'input_sha256': case['input_sha256'], 'answer_sha256': digest(answer),
                                'latency_ns': latency})
                phases['grading'] += read_clock(defer=True) - end
            signal_counts = {'document_splits': control.active.splits, 'documents_examined': control.active.visits,
                             'nonzero_matches': control.active.hits, 'possible_pairs': DOCUMENTS * CASES}
            # Do the complete oracle regrade before closing the occupied interval. Reproject
            # afterward so resource/rate denominators also charge this work and restoration.
            t = read_clock()
            span = t - start
            if not clock_fault:
                grade(c, {'samples': samples, 'occupied_ns': span, 'time_error_ns': error_ns(c, span),
                          'peak_bytes': tracemalloc.get_traced_memory()[1]})
            phases['grading'] += read_clock(defer=True) - t
        finally:
            pending_error = sys.exc_info()[1]
            t = read_clock(defer=True)
            control.active = incumbent  # drop the trial engine before verifying real semantics
            readback = control.readback(task)
            status = 'match' if readback == entry else 'mismatch'
            state['restoration'].update(status=status, readback_sha256=readback)
            if pending_error is None and not clock_fault:
                phases['restoration'] = read_clock() - t
            require(status == 'match', 'control_readback_failed')
            if clock_fault and pending_error is None:
                raise Invalid('clock_regressed')
        limits_since(start, read_clock)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
        state['cleanup'] = ('released_readback_unverified' if state['restoration']['status'] in ('unknown', 'mismatch')
                            else 'released_no_persistence')
    end, end_utc = read_clock(), utc()
    occupied = end - start
    phases['bookkeeping'] = occupied - sum(phases.values())
    result = {'samples': samples, 'phases_ns': phases, 'occupied_ns': occupied, 'peak_bytes': peak,
              'time_error_ns': error_ns(c, occupied), 'signal': signal_counts}
    validate_timing(c, result, start, end)
    graded = grade(c, result)
    if old is not None:
        verdict = decision(old, graded)
    elif graded['issues']:
        verdict = {'choice': 'stop', 'reason': graded['issues'][0]}
    else:
        verdict = BASE_DECISION
    return {'kind': 'baseline' if plan == 'scan' else 'comparison', 'context': c, 'before': before,
            'after': {'utc': end_utc, 'monotonic_ns': end, 'origin': 'measured_here',
                      'outcome': 'completed', 'result': result}, 'grading': graded, 'decision': verdict,
            **state, 'authority': 'none', 'confirmation': 'not_verified', 'persistence': 'none',
            'confirmed_frontier': [], 'evidence': EVIDENCE, 'baseline_grade': old,
            'next_decision': 'stop_or_choose_one' if verdict == BASE_DECISION else 'stop'}


def deadline(*_):
    raise TimeoutError('invocation_deadline')


def write_record(stream, line):
    """Write one complete sealed line, failing if the stream stops progressing."""
    offset = 0
    while offset < len(line):
        count = stream.write(line[offset:])
        if type(count) is not int or count <= 0 or count > len(line) - offset:
            raise OSError('record_write_failed')
        offset += count
    stream.flush()


def main(args):
    state = initial_state()
    if args in (['--help'], ['-h'], ['baseline', '--help'], ['compare', '--help']):
        print(HELP, end='')
        return 0
    try:
        require(sys.platform == 'linux' and sys.version_info >= (3, 11) and sys.flags.isolated and
                sys.flags.dont_write_bytecode and not sys.flags.optimize, 'use_linux_python3_-I_-B')
        if args == ['baseline']:
            plan = 'scan'
        elif len(args) == 3 and args[:2] == ['compare', '--candidate'] and args[2] in ('cached', 'index'):
            plan = args[2]
        else:
            raise Invalid('use_baseline_or_compare_--candidate_cached_or_index')
        handler = signal.signal(signal.SIGALRM, deadline)
        try:
            signal.setitimer(signal.ITIMER_REAL, LIMITS['wall_seconds'])
            record = experiment(plan, sys.stdin.buffer, state)
            write_all(sys.stdout.buffer, seal(record))
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, handler)
        return 0
    except (Exception, KeyboardInterrupt) as e:
        interrupted = isinstance(e, (TimeoutError, KeyboardInterrupt))
        outcome = 'interrupted' if interrupted else ('denied' if state['action'] == 'none' else 'failed')
        reason = str(e) if type(e) is Invalid else ('budget_or_stop' if interrupted else
                 'allocation_limit' if isinstance(e, MemoryError) else 'local_check_failed')
        error = {'schema': 'device-lab/error/1', 'outcome': outcome, 'reason': reason,
                 'origin': 'unknown', 'result': None, 'grading': None, 'decision': 'stop',
                 'authority': 'none', 'confirmation': 'not_verified', 'confirmed_frontier': [],
                 'persistence': 'none', **state}
        write_diagnostic(sys.stderr.buffer, canonical(error) + b'\n')
        return 130 if isinstance(e, KeyboardInterrupt) else (2 if outcome == 'denied' else 1)


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
