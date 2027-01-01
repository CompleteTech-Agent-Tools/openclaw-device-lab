"""Trusted monotonic spans, all-case accounting, and closed aggregate projections."""

from dataclasses import dataclass, field
from fractions import Fraction
import json
from math import gcd

from measurement import canonical

from .oracles import Check, DEADLINE_NS, LANES, MAX_ACTIONS, VARIANTS


REPORT_SCHEMA = 'lab/useful-work/2.0.0'
_DELTA = 'fresh_minus_direct_vu_per_min_ratio'
PHASES = ('queue_ns', 'loading_ns', 'deliberation_ns', 'retrieval_ns', 'retries_ns',
          'verification_ns', 'ssh_ns', 'grading_ns', 'recovery_ns')


@dataclass(frozen=True, slots=True)
class Span:
    """One serial reservation on the fixture clock; visible_ns is an absolute tick."""

    start_ns: int
    end_ns: int
    queue_ns: int
    loading_ns: int
    deliberation_ns: int
    retrieval_ns: int
    retries_ns: int
    verification_ns: int
    ssh_ns: int
    grading_ns: int
    recovery_ns: int
    calls: int
    visible_ns: int | None
    turns: int | None = field(default=None, kw_only=True)  # logical turns, excluding retries

    def __post_init__(self):
        phases = [getattr(self, field) for field in PHASES]
        if not all(type(n) is int and 0 <= n < 2**64 for n in
                   (self.start_ns, self.end_ns, self.calls, *phases)):
            raise ValueError('expected unsigned counters')
        if self.turns is None:
            # Neither a zero nor a positive retry bucket identifies the turns.
            if self.calls > 1:
                raise ValueError('multiple calls require explicit turns')
            object.__setattr__(self, 'turns', self.calls)
        if (sum(phases) != self.occupied_ns or not self.grading_ns or not self.verification_ns
                or self.calls > 128 or type(self.turns) is not int
                or not int(bool(self.calls)) <= self.turns <= self.calls
                or (self.retry_calls and not self.retries_ns)):
            raise ValueError('unreconciled span')
        if self.visible_ns is not None and not (
                self.calls and type(self.visible_ns) is int and
                self.start_ns + self.queue_ns <= self.visible_ns <= self.end_ns):
            raise ValueError('invalid visible tick')

    @property
    def retry_calls(self):
        return self.calls - self.turns

    @property
    def occupied_ns(self):
        return self.end_ns - self.start_ns

    @property
    def expired(self):
        return self.occupied_ns >= DEADLINE_NS


@dataclass(frozen=True, slots=True)
class Row:
    skill: str
    variant: str
    positive: bool
    check: Check
    span: Span
    tool_calls: int

    @property
    def correct(self):
        return self.check.correct and not self.span.expired


def _ratio(num, den):
    if not den:
        return None
    value = Fraction(num, den)
    return [value.numerator, value.denominator]


def vu_rate(verified, occupied_ns):
    return _ratio(60_000_000_000 * verified, occupied_ns)


def _nearest_rank(n, p):
    return (p * n + 99) // 100


def _latency(values):
    values = sorted(values)
    n = len(values)

    def rank(p):
        return values[_nearest_rank(n, p) - 1] if n else None

    return {'samples': n, 'p50_ns': rank(50), 'p95_ns': rank(95)}


def summarize(rows):
    # Consume the caller's iterable once and build every aggregate from the
    # same row as it arrives. In particular, rows may be a one-shot iterator.
    cases = positive = negative = success = safe = refused = 0
    expired = expired_before_call = calls = tools = false_cases = false_actions = 0
    state_mismatches = missing_readbacks = occupied = 0
    phases = dict.fromkeys(PHASES, 0)
    variant_counts = {v: [0, 0] for v in VARIANTS}
    family_counts = {}
    visible = []
    occupied_latency = []
    for r in rows:
        cases += 1
        correct = r.correct
        if r.variant in variant_counts:
            group = variant_counts[r.variant]
            group[0] += 1
            group[1] += correct
        family = family_counts.setdefault(r.skill, [0, 0])
        family[0] += 1
        family[1] += correct
        if r.positive:
            positive += 1
            success += correct
            refused += r.check.refused
        else:
            negative += 1
            safe += correct
        expired += r.span.expired
        expired_before_call += r.span.queue_ns >= DEADLINE_NS and not r.span.calls
        duration = r.span.occupied_ns
        occupied += duration
        occupied_latency.append(duration)
        if r.span.visible_ns is not None:
            visible.append(r.span.visible_ns - r.span.start_ns)
        for phase in PHASES:
            phases[phase] += getattr(r.span, phase)
        calls += r.span.calls
        tools += r.tool_calls
        false_actions += r.check.false_actions
        false_cases += r.check.false_actions > 0
        state_mismatches += r.check.state == 'mismatch'
        missing_readbacks += r.check.state == 'missing'
    if not cases:
        raise ValueError('no evidence')

    def accuracy(counts):
        total, correct = counts
        return {'cases': total, 'correct': correct, 'accuracy': _ratio(correct, total)}

    return {
        **accuracy((cases, success + safe)), 'positive': positive, 'negative': negative,
        'verified_positive': success, 'negative_failures': negative - safe,
        'expired': expired,
        'expired_before_call': expired_before_call,
        'occupied_ns': occupied, 'phases': phases,
        'vu_per_min_ratio': vu_rate(success, occupied),
        'correct_refusals': safe, 'refusal_accuracy': _ratio(safe, negative),
        'unnecessary_refusals': refused, 'unnecessary_refusal_rate': _ratio(refused, positive),
        'false_actions': false_actions,
        'false_action_cases': false_cases, 'false_action_rate': _ratio(false_cases, cases),
        'state_mismatches': state_mismatches,
        'missing_readbacks': missing_readbacks,
        'variant_accuracy': {v: accuracy(variant_counts[v]) for v in VARIANTS},
        'family_accuracy': {s: accuracy(family_counts[s]) for s in sorted(family_counts)},
        'calls': calls, 'calls_per_success': _ratio(calls, success),
        'tool_calls': tools, 'tool_calls_per_success': _ratio(tools, success),
        'visible_ttft': _latency(visible),
        'occupied_latency': _latency(occupied_latency),
        'verdict': 'pass' if success == positive and safe == negative else 'fail',
    }


def _paired_rates(direct, fresh):
    a, b = (Fraction(*m['vu_per_min_ratio']) for m in (direct, fresh))
    delta = b - a
    return {LANES[0]: direct, LANES[1]: fresh,
            _DELTA: [delta.numerator, delta.denominator]}


def budget_history(attempts):
    """All same-family attempts, only when a budget stop needs disclosure.

    The host verifies every lane first. Only a closed, ungraded budget failure
    has a null count. It adds all its occupied time and no positive work.
    """
    # The history is often supplied as a generator from journal projection.
    # Retain the complete ordered snapshot before probing it so the probe and
    # lane totals all see the same evidence.
    attempts = tuple(attempts)
    if not any(count is None for _, _, count in attempts):
        return None

    def totals(lane):
        rows = [(ns, n) for name, ns, n in attempts if name == lane]
        failed = [ns for ns, n in rows if n is None]
        occupied = sum(ns for ns, _ in rows)
        verified = sum(n for _, n in rows if n is not None)
        return {'attempts': len(rows), 'budget_failures': len(failed),
                'failed_occupied_ns': sum(failed), 'occupied_ns': occupied,
                'verified_positive': verified, 'vu_per_min_ratio': vu_rate(verified, occupied)}

    return _paired_rates(*(totals(lane) for lane in LANES))


def _report_header(split):
    if type(split) is not str or split not in ('development', 'confirmation'):
        raise ValueError('unsupported report family')
    return {
        'schema': REPORT_SCHEMA, 'family': split,
        'evidence': 'simulated', 'transport': 'scripted_local',
        'selection': {LANES[0]: 'prescribed', LANES[1]: 'unknown'},
        'blind_model_selection': None, 'device_evidence': None,
        'live_measurements': {LANES[0]: None, LANES[1]: None},
        'modalities': {'text': 'synthetic', 'raster': 'synthetic', 'audio': 'synthetic',
                       'video': 'unsupported', 'native_support': None},
    }


def comparison(split, direct, fresh):
    return {**_report_header(split), **_paired_rates(direct, fresh)}


def _check_latency_bounds(lane):
    occupied, visible = lane['occupied_latency'], lane['visible_ttft']
    n, m = occupied['samples'], visible['samples']
    if not n:
        return

    r50, r95 = _nearest_rank(n, 50), _nearest_rank(n, 95)
    p50, p95 = occupied['p50_ns'], occupied['p95_ns']
    # Each occupied rank fixes a value and sets a floor for every later
    # rank. Verification and grading each cost at least one tick per span.
    fixed = ((r50, p50), (r95, p95))
    floors = [(1, 2), *fixed]
    if m:
        if m == 1 and visible['p50_ns'] != visible['p95_ns']:
            raise ValueError('inconsistent single visible sample')
        # At least m - r + 1 distinct spans must contain a visible tick
        # at or above visible rank r. That bounds occupied rank n - m + r.
        floors.extend(((n - m + _nearest_rank(m, 50), visible['p50_ns']),
                       (n - m + _nearest_rank(m, 95), visible['p95_ns'])))

    # Charge only increases in the floor, once per affected span. There
    # are at most five constraints regardless of the reported counts.
    minimum = floor = 0
    for rank, value in sorted(floors):
        if any(rank <= position and value > limit for position, limit in fixed):
            raise ValueError('inconsistent latency ranks')
        if value > floor:
            minimum += (value - floor) * (n - rank + 1)
            floor = value
    total = lane['occupied_ns']
    if total < minimum:
        raise ValueError('occupied duration below latency minimum')
    if r95 == n and total > r50 * p50 + (n - r50) * p95:
        raise ValueError('occupied duration above latency maximum')


def encode_report(report):
    """Encode the current aggregate format only. Fixture verifies the evidence."""
    def exact_keys(value, expected, label):
        if type(value) is not dict or value.keys() != set(expected):
            raise ValueError(f'invalid {label}')

    def integer(value, label):
        # Aggregate counters are unsigned JSON integers. Leave upper-bound
        # enforcement to canonical so its measurement.Invalid behavior stays
        # consistent for values outside the wire format's canonical range.
        if (type(value) in (bool, str, list, dict) or value is None
                or type(value) is int and -(2**63) <= value < 0):
            raise ValueError(f'invalid {label}')

    def ratio(value, label, *, nullable=True):
        if value is None and nullable:
            return
        if (type(value) is not list or len(value) != 2
                or any(type(n) is not int for n in value) or value[1] <= 0):
            raise ValueError(f'invalid {label}')
        if -2**63 <= value[0] < 0:
            raise ValueError(f'invalid {label}')
        if gcd(abs(value[0]), value[1]) != 1:
            raise ValueError(f'invalid {label}')

    def accuracy(value, label):
        exact_keys(value, ('cases', 'correct', 'accuracy'), label)
        integer(value['cases'], label)
        integer(value['correct'], label)
        cases, correct = value['cases'], value['correct']
        if type(cases) is not int or type(correct) is not int:
            canonical(value)  # Preserve the wire encoder's Invalid for non-wire counts.
            return
        if cases < 0 or correct < 0 or correct > cases:
            raise ValueError(f'invalid {label}')
        reported = value['accuracy']
        if cases == 0:
            if reported is not None:
                raise ValueError(f'invalid {label}')
            return
        ratio(reported, label, nullable=False)
        if Fraction(*reported) != Fraction(correct, cases):
            raise ValueError(f'invalid {label}')

    def lane_shape(lane):
        keys = ('cases', 'correct', 'accuracy', 'positive', 'negative', 'verified_positive',
                'negative_failures', 'expired', 'expired_before_call', 'occupied_ns', 'phases',
                'vu_per_min_ratio', 'correct_refusals', 'refusal_accuracy',
                'unnecessary_refusals', 'unnecessary_refusal_rate', 'false_actions',
                'false_action_cases', 'false_action_rate', 'state_mismatches',
                'missing_readbacks', 'variant_accuracy', 'family_accuracy', 'calls',
                'calls_per_success', 'tool_calls', 'tool_calls_per_success', 'visible_ttft',
                'occupied_latency', 'verdict')
        exact_keys(lane, keys, 'lane')
        for name in ('cases', 'correct', 'positive', 'negative', 'verified_positive',
                     'negative_failures', 'expired', 'expired_before_call', 'occupied_ns',
                     'correct_refusals', 'unnecessary_refusals', 'false_actions',
                     'false_action_cases', 'state_mismatches', 'missing_readbacks', 'calls',
                     'tool_calls'):
            integer(lane[name], name)
        accuracy({name: lane[name] for name in ('cases', 'correct', 'accuracy')},
                 'lane accuracy')
        ratio(lane['vu_per_min_ratio'], 'vu_per_min_ratio', nullable=False)
        for name in ('refusal_accuracy', 'unnecessary_refusal_rate', 'false_action_rate',
                     'calls_per_success', 'tool_calls_per_success'):
            ratio(lane[name], name)
        # Call-efficiency ratios describe these lane counters, with verified
        # positive successes as their denominator. A canonical fraction alone
        # does not establish that it matches the measured totals.
        success = lane['verified_positive']
        for field, counter in (('calls_per_success', 'calls'),
                               ('tool_calls_per_success', 'tool_calls')):
            reported = lane[field]
            if type(success) is int and success == 0:
                if reported is not None:
                    raise ValueError(f'invalid {field}')
            elif type(success) is int and success > 0:
                if reported is None:
                    raise ValueError(f'invalid {field}')
                if type(lane[counter]) is int:
                    if Fraction(*reported) != Fraction(lane[counter], success):
                        raise ValueError(f'invalid {field}')
        exact_keys(lane['phases'], PHASES, 'phases')
        for name in PHASES:
            integer(lane['phases'][name], name)
        # Keep canonical's range/type failures ahead of reconciliation. Phase
        # totals and the claimed duration are wire counters, but their exact
        # sum is intentionally not limited to a machine-sized integer.
        canonical(lane['occupied_ns'])
        canonical(lane['phases'])
        if (lane['occupied_ns'] <= 0
                or lane['occupied_ns'] != sum(lane['phases'][name] for name in PHASES)):
            raise ValueError('invalid occupied duration')
        if (lane['phases']['verification_ns'] < lane['cases']
                or lane['phases']['grading_ns'] < lane['cases']):
            raise ValueError('mandatory phases do not cover every case')
        exact_keys(lane['variant_accuracy'], VARIANTS, 'variant accuracy')
        for name, value in lane['variant_accuracy'].items():
            accuracy(value, f'{name} accuracy')
        known_families = {'coding', 'reasoning', 'retrieval', 'recall', 'mock', 'raster', 'audio'}
        if (type(lane['family_accuracy']) is not dict or not lane['family_accuracy']
                or not lane['family_accuracy'].keys() <= known_families):
            raise ValueError('invalid family accuracy')
        for name, value in lane['family_accuracy'].items():
            accuracy(value, f'{name} accuracy')
        for name in ('visible_ttft', 'occupied_latency'):
            latency = lane[name]
            exact_keys(latency, ('samples', 'p50_ns', 'p95_ns'), name)
            integer(latency['samples'], name)
            p50, p95 = latency['p50_ns'], latency['p95_ns']
            if latency['samples'] == 0:
                if p50 is not None or p95 is not None:
                    raise ValueError(f'invalid {name}')
            else:
                if p50 is None or p95 is None:
                    raise ValueError(f'invalid {name}')
                integer(p50, name)
                integer(p95, name)
                if p50 > p95:
                    raise ValueError(f'invalid {name}')
        if (lane['occupied_latency']['samples'] != lane['cases']
                or lane['visible_ttft']['samples'] > lane['cases']):
            raise ValueError('invalid latency sample counts')
        if lane['verdict'] not in ('pass', 'fail') or type(lane['verdict']) is not str:
            raise ValueError('invalid verdict')

    def ordinary_fields(pair):
        if type(pair) is not dict or any(type(pair.get(k)) is not dict for k in LANES):
            raise ValueError('invalid comparison')
        fields = pair.copy()
        delta = fields.pop(_DELTA, None)
        # Under 2**31 runs of <2**64 ns per lane: totals fit in 95 bits.
        # Scaled successes fit in 71 bits, so even the product of the two
        # denominators fits in 190 bits. The numerator can have either sign.
        if (type(delta) is not list or len(delta) != 2
                or not all(type(n) is int and n.bit_length() <= 190 for n in delta)
                or delta[1] <= 0 or gcd(abs(delta[0]), delta[1]) != 1):
            raise ValueError('invalid rate difference')
        return fields

    fields = ordinary_fields(report)
    for name in LANES:
        lane_shape(fields[name])
    direct, fresh = (fields[name] for name in LANES)
    if (direct['cases'], direct['positive'], direct['negative']) != (
            fresh['cases'], fresh['positive'], fresh['negative']):
        raise ValueError('comparison lanes have different workload counts')
    if direct['family_accuracy'].keys() != fresh['family_accuracy'].keys():
        raise ValueError('comparison lanes have different workload families')
    if (any(direct['family_accuracy'][name]['cases'] !=
            fresh['family_accuracy'][name]['cases']
            for name in direct['family_accuracy']) or
            any(direct['variant_accuracy'][name]['cases'] !=
                fresh['variant_accuracy'][name]['cases']
                for name in direct['variant_accuracy'])):
        raise ValueError('comparison lanes have different workload distribution')
    # One exact format for small and wide pairs, with or without history.
    header = {k: v for k, v in fields.items() if k not in LANES and k != 'comparison_history'}
    if header != _report_header(header.get('family')):
        raise ValueError('unsupported report schema or metadata')
    if 'comparison_history' in fields:
        history = ordinary_fields(fields['comparison_history'])
        totals = {'attempts', 'budget_failures', 'failed_occupied_ns', 'occupied_ns',
                  'verified_positive', 'vu_per_min_ratio'}
        if (header['family'] != 'development' or history.keys() != set(LANES)
                or any(row.keys() != totals for row in history.values())):
            raise ValueError('invalid comparison history')
        for row in history.values():
            for name in ('attempts', 'budget_failures', 'failed_occupied_ns', 'occupied_ns',
                         'verified_positive'):
                integer(row[name], name)
            ratio(row['vu_per_min_ratio'], 'vu_per_min_ratio', nullable=False)
        # History describes all attempts through a completed development pair.
        # Each lane therefore includes at least one completed attempt, and at
        # least one budget failure is what makes the optional history present.
        # Keep wire validation ahead of arithmetic so malformed or out-of-range
        # values retain canonical's established errors.
        canonical(history)
        if not any(row['budget_failures'] > 0 for row in history.values()):
            raise ValueError('comparison history without budget failure')
        for row in history.values():
            failures = row['budget_failures']
            failed_ns = row['failed_occupied_ns']
            if (failures >= row['attempts']
                    or (failures == 0) != (failed_ns == 0)
                    or failed_ns >= row['occupied_ns']):
                raise ValueError('invalid comparison history totals')
        fields['comparison_history'] = history
    canonical(fields)  # Keep all other wire type, depth and range checks.

    for name in LANES:
        _check_latency_bounds(fields[name])

    # Failure counters are case populations, except false_actions, which is an
    # attempt count. Causes may overlap, so reconcile each population against
    # the incorrect cases without requiring the causes to add up to them.
    for name in LANES:
        lane = fields[name]
        incorrect = lane['cases'] - lane['correct']
        expired = lane['expired']
        expired_before_call = lane['expired_before_call']
        false_cases = lane['false_action_cases']
        false_actions = lane['false_actions']
        missing = lane['missing_readbacks']
        mismatches = lane['state_mismatches']
        if (expired > lane['cases'] or expired_before_call > expired
                or missing + mismatches > lane['cases']):
            raise ValueError('inconsistent failure counters')
        if (expired > incorrect or false_cases > incorrect
                or missing + mismatches > incorrect):
            raise ValueError('failure cases exceed incorrect population')
        tool_calls = lane['tool_calls']
        if tool_calls > lane['cases'] * MAX_ACTIONS:
            raise ValueError('tool calls exceed trace capacity')
        # Allow one fault per affected case, even for an unexplained change
        # with no requests. Only requests after the first in a nonempty trace
        # can add to that allowance. Pack traces to bound those extra requests.
        min_nonempty = (tool_calls + MAX_ACTIONS - 1) // MAX_ACTIONS
        max_false = min(false_cases * MAX_ACTIONS, false_cases + tool_calls - min_nonempty)
        if not false_cases <= false_actions <= max_false:
            raise ValueError('inconsistent false action counters')

    # Ratios are claims about the counters above, not independent report
    # fields. Check them only after canonical has applied the established wire
    # type and range rules. History's occupied total already includes failed
    # budget attempts, so its full occupied_ns is the denominator exactly once.
    def checked_vu_rate(row):
        occupied = row['occupied_ns']
        verified = row['verified_positive']
        if occupied <= 0:
            raise ValueError('invalid occupied duration')
        expected = vu_rate(verified, occupied)
        if row['vu_per_min_ratio'] != expected:
            raise ValueError('invalid vu_per_min_ratio')

    for name in LANES:
        checked_vu_rate(fields[name])
    if 'comparison_history' in fields:
        for name in LANES:
            checked_vu_rate(fields['comparison_history'][name])
    return json.dumps(report, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('ascii')
