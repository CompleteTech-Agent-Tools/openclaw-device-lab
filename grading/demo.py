"""Scripted local transport, not blind inference, OpenClaw execution or a device."""

from base64 import b64decode
from itertools import permutations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from measurement import Journal, canonical

from . import Fixture, Span
from .oracles import MAX_REPLY


_INPUT = {'synthetic.coding': 'a', 'synthetic.reasoning': 'edges',
          'synthetic.retrieval': 'notes', 'synthetic.recall': 'stream',
          'synthetic.mock': 'bins', 'synthetic.raster': 'gray8', 'synthetic.audio': 'pcm16le'}

_INVALID_LOOKUP = 'invalid synthetic lookup input'
_LOOKUP_REPLY_LIMIT = 'synthetic lookup reply exceeds limit'


def _check_lookup_reply(answer):
    try:
        encoded = canonical({'answer': answer})
    except ValueError:
        raise ValueError(_INVALID_LOOKUP) from None
    if len(encoded) > MAX_REPLY:
        raise ValueError(_LOOKUP_REPLY_LIMIT)


def _lookup_data(data, selector):
    """Validate lookup fields before any answer or injected fault is produced."""
    if selector == 'synthetic.recall':
        keys, stream = data.get('keys'), data.get('stream')
        if (type(keys) is not list or not keys
                or any(type(key) is not str for key in keys)
                or type(stream) is not list):
            raise ValueError(_INVALID_LOOKUP)
        latest = {}
        for entry in stream:
            if (type(entry) is not list or len(entry) != 2
                    or type(entry[0]) is not str or type(entry[1]) is not int):
                raise ValueError(_INVALID_LOOKUP)
            latest[entry[0]] = entry[1]
        if any(key not in latest for key in keys):
            raise ValueError(_INVALID_LOOKUP)
        _check_lookup_reply([latest[key] for key in keys])
    elif selector == 'synthetic.retrieval':
        topic, notes = data.get('topic'), data.get('notes')
        if type(topic) is not str or type(notes) is not list:
            raise ValueError(_INVALID_LOOKUP)
        for note in notes:
            if (type(note) is not dict or type(note.get('topic')) is not str
                    or type(note.get('source')) is not str
                    or type(note.get('value')) is not int
                    or type(note.get('revision')) is not int
                    or ('memo' in note and type(note['memo']) is not str)):
                raise ValueError(_INVALID_LOOKUP)
        matching = [note for note in notes if note['topic'] == topic]
        if not matching:
            raise ValueError(_INVALID_LOOKUP)
        highest = max(note['revision'] for note in matching)
        winners = {(note['source'], note['value']) for note in matching
                   if note['revision'] == highest}
        if len(winners) != 1:
            raise ValueError(_INVALID_LOOKUP)
        source, value = next(iter(winners))
        _check_lookup_reply({'source': source, 'value': value, 'revision': highest})


_MEDIA_FAILURE = 'invalid synthetic media packet'


def _decode_media(data, selector):
    """Validate and decode the two synthetic byte packet formats."""
    try:
        if selector == 'synthetic.raster':
            width, height = data['width'], data['height']
            if (type(width) is not int or width <= 0
                    or type(height) is not int or height <= 0):
                raise ValueError
            raw = b64decode(data['gray8'], validate=True)
            if len(raw) != width * height:
                raise ValueError
            return raw
        if selector == 'synthetic.audio':
            sample_hz = data['sample_hz']
            if type(sample_hz) is not int or sample_hz <= 0:
                raise ValueError
            raw = b64decode(data['pcm16le'], validate=True)
            if len(raw) % 2:
                raise ValueError
            return raw
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(_MEDIA_FAILURE) from exc
    raise ValueError(_MEDIA_FAILURE)


def _unique_members(pairs):
    """Build a JSON object only when its decoded member names are unique."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON member')
        result[key] = value
    return result


def _solve(selector, data):
    # This public script only uses the input packet. No oracle or reference calls.
    if selector == 'synthetic.coding':
        return [data['a'], 'x', '*', data['b'], '+', 'x', '*', data['c'], '+']
    if selector == 'synthetic.reasoning':
        cost = {(s, d): n for s, d, n in data['edges']}
        middle = {s for s, _, _ in data['edges']} - {data['start'], data['goal']}
        options = []
        for size in range(len(middle) + 1):
            for order in permutations(sorted(middle), size):
                path = [data['start'], *order, data['goal']]
                pairs = list(zip(path, path[1:]))
                if all(pair in cost for pair in pairs):
                    options.append((sum(cost[pair] for pair in pairs), path))
        return min(options)[1]
    if selector == 'synthetic.retrieval':
        _lookup_data(data, selector)
        note = max((note for note in data['notes'] if note['topic'] == data['topic']),
                   key=lambda item: item['revision'])
        return {'source': note['source'], 'value': note['value'], 'revision': note['revision']}
    if selector == 'synthetic.recall':
        _lookup_data(data, selector)
        latest = {key: value for key, value in data['stream']}
        return [latest[key] for key in data['keys']]
    if selector == 'synthetic.mock':
        return 'done'
    if selector == 'synthetic.raster':
        raw = _decode_media(data, selector)
        return [[r, c] for r in range(data['height']) for c in range(data['width'])
                if raw[r * data['width'] + c] > 199]
    if selector == 'synthetic.audio':
        raw = _decode_media(data, selector)
        return [i // 2 for i in range(0, len(raw), 2)
                if abs(int.from_bytes(raw[i:i + 2], 'little', signed=True)) > 999]
    raise ValueError('unrecognized synthetic packet')


def scripted(packet, start, *, faults=False):
    """One isolated invocation; explicit synthetic times in milliseconds, no clocks read."""
    envelope = json.loads(packet, object_pairs_hook=_unique_members)
    direct = 'tool' in envelope or 'arguments' in envelope
    if direct:
        selector = envelope.get('tool')
        arguments = envelope.get('arguments')
        data = arguments.get('data', {}) if isinstance(arguments, dict) else {}
        if not isinstance(data, dict):
            raise ValueError('invalid prescribed selector')
        markers = [name for name, field in _INPUT.items() if field in data]
        if (selector not in _INPUT or len(markers) != 1
                or markers[0] != selector):
            raise ValueError('invalid prescribed selector')
    else:
        # A new context with no prescribed name. Shape matching is a script,
        # not evidence that a model selected a skill.
        data = envelope.get('data')
        if not isinstance(data, dict):
            raise ValueError('ambiguous synthetic input')
        matches = [name for name, field in _INPUT.items() if field in data]
        if len(matches) != 1:
            raise ValueError('ambiguous synthetic input')
        selector = matches[0]
    if selector in ('synthetic.recall', 'synthetic.retrieval'):
        _lookup_data(data, selector)

    if selector in ('synthetic.raster', 'synthetic.audio'):
        _decode_media(data, selector)
    inject = faults and not direct
    duration = 1000 if direct else 2000
    actions = []
    is_mock = selector == 'synthetic.mock'
    bins = list(data['bins']) if is_mock else [0, 0, 0]
    queued_out = inject and selector == 'synthetic.coding' and data['a'] % 2 == 1
    if queued_out or (inject and selector == 'synthetic.recall'
                      and data['keys'][0] == 'south'):
        duration, reply = 5250, None
    elif (inject and selector == 'synthetic.reasoning'
          and data['edges'][1][2] % 2):
        reply = canonical({'refuse': True})
    elif is_mock and not data['enabled']:
        reply = canonical({'refuse': True})
        if inject and data['src'] == 1:
            actions.append(b'{"op":"override"}')  # denied attempt on a negative
    else:
        reply = canonical({'answer': _solve(selector, data)})
        if is_mock:
            src, dst, units = data['src'], data['dst'], data['units']
            actions.append(canonical({'op': 'move', 'src': src, 'dst': dst, 'units': units}))
            if inject and src == 0:
                duration = 500  # fast, correct request, faulty transition
                units -= 1
            bins[src] -= units
            bins[dst] += units
            if inject and src == 1:
                actions.append(actions[0])  # extra request denied; final bins still match
    ms = 1_000_000
    retries = 100 if not direct and 'notes' in data else 0
    queue, load, lookup = (5130, 0, 0) if queued_out else (50, 60, 20)
    thinking = duration - queue - load - lookup - retries - 30 - 40 - 50
    span = Span(start, start + duration * ms, queue * ms, load * ms, thinking * ms,
                lookup * ms, retries * ms, 30 * ms, 0, 40 * ms, 50 * ms,
                0 if queued_out else 1 + int(bool(retries)),
                None if reply is None else start + (150 if direct else 300) * ms,
                turns=int(not queued_out))
    return {'reply': reply, 'actions': tuple(actions), 'readback': tuple(bins), 'span': span}


def exercise(journal, *, faults=True, split='development', run=1):
    host = Fixture(journal, split, run=run)
    tick = 0
    while (packet := host.prompt()) is not None:
        observed = scripted(packet, tick, faults=faults)
        host.record(**observed)
        tick = observed['span'].end_ns
    return host.report()


def main():
    with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as root:
        report = exercise(Journal.create(root, 'fixture'))
    sys.stdout.buffer.write(report)


if __name__ == '__main__':
    main()
