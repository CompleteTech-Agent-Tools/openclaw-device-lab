"""Reproduce the original blank-candidate prerequisite audit, not a delivery check."""
import argparse
import re
import sys
from pathlib import Path

from common import cli, encode, fields, load, now, require, text, utc
from ledger import complete, journal
from routes import Routes, ordered


class ExactParser(argparse.ArgumentParser):
    """Keep the operator CLI unambiguous and errors free of argument values."""
    def __init__(self, *args, **kwargs):
        kwargs['allow_abbrev'] = False
        super().__init__(*args, **kwargs)

    def error(self, message):
        # argparse includes unrecognized tokens in its default diagnostic.
        raise ValueError('invalid command line')

    def parse_args(self, args=None, namespace=None):
        tokens = sys.argv[1:] if args is None else list(args)
        known = {option for action in self._actions for option in action.option_strings}
        seen = set()
        for token in tokens:
            if not token.startswith('--'):
                continue
            option = token.partition('=')[0]
            if option not in known:
                continue
            if option in seen:
                self.error('duplicate option')
            seen.add(option)
        return super().parse_args(tokens, namespace)


_GITDIR_CONFLICTS = frozenset({
    'not', 'no', 'non', 'never', 'false', 'unabsent', 'nonabsent',
    'present', 'exists', 'existing', 'found', 'located', 'detected',
    'initialized', 'configured', 'enabled', 'active', 'real', 'valid',
})


def _local_gitdir_absent(value):
    if not (text(value) and '\\' not in value and
            not any(c.isspace() or c in '?#;,' for c in value)):
        return False
    parts = value.split('/')
    if 'absent' not in parts or any(not part for part in parts[1:]):
        return False
    return not any(token in _GITDIR_CONFLICTS for token in re.findall(r'[a-z0-9]+', value.lower()))


def identity(dest, ready, intent, turn, accepted):
    require(encode(ready) == encode(intent['recheck']) and ready['oc'] == turn['id'] == intent['oc'] and
            text(ready.get('scope')) and text(intent.get('scope')) and text(turn.get('scope')) and
            ready['scope'] == intent['scope'] == turn['scope'] and ready['emptyLocal'] is True and
            type(ready.get('remoteRefs')) is list and ready['remoteRefs'] == [])
    current, old, local = dest['current'], dest['preserved'], dest['local']
    full_name = current.get('full_name') if type(current) is dict else None
    organization = dest.get('organization') if type(dest) is dict else None
    require(type(organization) is str and organization.isprintable() and organization.strip() and
            organization == organization.strip() and '/' not in organization and
            '\\' not in organization and not any(c in organization for c in '?#') and
            organization not in ('.', '..'), 'invalid evidence')
    require(type(full_name) is str and full_name.isprintable() and full_name == full_name.strip() and
            '\\' not in full_name and not any(c in full_name for c in '?#'),
            'invalid evidence')
    components = full_name.split('/')
    require(len(components) == 2 and all(part and part == part.strip() and
            part not in ('.', '..') for part in components), 'invalid evidence')
    require(encode(current) == encode(ready['destination']) and
            all(type(value) is int and value > 0 for value in
                (old['id'], ready['original'], current['id'])) and
            old['id'] == ready['original'] != current['id'] and
            old['full_name'] == current['full_name'] + '-2' and
            old['private'] is True and old['verifiedByNameAndId'] is True)
    require(all(type(value) is int and value > 0 for value in (dest['orgID'], intent['owner'])) and
            dest['orgID'] == intent['owner'] and
            components[0] == organization and
            type(current['id']) is int and current['verifiedByNameAndId'] is True and
            current['private'] is True and current['visibility'] == 'private' and
            current['permissions']['admin'] is True and current['default_branch'] == 'main')
    require(all(current[k] is False for k in ('archived', 'disabled', 'fork')) and
            all(type(current[k]) is int and current[k] == 0 for k in (
                'size', 'branches', 'tags', 'remoteRefCount', 'keys', 'hooks', 'rulesets', 'forks',
                'actions/workflows', 'actions/runs?status=queued', 'actions/runs?status=in_progress')))
    require(current['matchingRefs'] == 'Git Repository is empty.' and
            current['clone_url'] == current['intendedFetch'] == current['intendedPush'] ==
            'https://github.com/' + current['full_name'] + '.git')
    require(local['ownerMatches'] is True and type(local['existingEntries']) is int and
            local['existingEntries'] == 0 and
            _local_gitdir_absent(local.get('gitdir')) and
            type(local.get('remoteResolution')) is str and
            local['remoteResolution'] == 'No local origin')
    seen, started = utc(ready['observed']), utc(intent['recorded'])
    require(accepted <= utc(dest['start']) <= utc(dest['end']) <= seen <= started <= now()
            and (started - seen).total_seconds() <= 120, 'invalid first-write recheck')


def bootstrap(routes, data, intent, reserved_kinds):
    records = {r['id']: r for r in data['records']}
    turn = records[data['current']]
    require(turn['id'] == intent['oc'] and turn['plan'] == intent['plan'] and
            turn.get('status') == 'reserved' and intent['parent'] is None and
            'parentOC' in turn and turn['parentOC'] == intent['parent'] and
            turn['model'] == intent['model'] and turn['remainingUSD'] > 0 and
            turn['concurrency'] == 1 and utc(turn['utc']) <= utc(intent['recorded']))
    graph, accepted = routes.graph, data['prerequisites']
    tasks = ordered(graph, graph[turn['plan']])
    require(set(tasks) == accepted.keys() and set(tasks) & routes.conditions.keys() ==
            {routes.roles['identity']}, 'wrong bootstrap closure')
    previous, latest, decision_instants, reviewers = None, {}, {}, set()
    for row in data['records']:
        require(row['plan'] in graph and row['base_revision'] is None)
        if previous:
            require(utc(previous['native']['end']) <= utc(row['utc']))
        if row is not turn:
            require(not row['paths'] and row['scope'] == data['records'][0]['scope'])
        if row.get('verdict'):
            v = row['verdict']
            decided = utc(v['time'])
            require(complete(row) and utc(row['native']['end']) <= decided,
                    'invalid review decision time')
            plan = v['appliesTo']
            instants = decision_instants.setdefault(plan, set())
            require(decided not in instants, 'ambiguous review decisions')
            instants.add(decided)
            prior = latest.get(plan)
            if prior is None or utc(prior['time']) < decided:
                latest[plan] = v
            reviewers.add((row['actor'], row['model'], row['effort']))
        else:
            require(all(row[k] == turn[k] for k in ('actor', 'model', 'effort')))
        previous = row
    require(len(reviewers) == 1 and next(iter(reviewers))[1] != turn['model'])
    for plan in tasks:
        v = accepted[plan]
        require(latest.get(plan) == v and v['verdict'] == 'ACCEPT' and v['appliesTo'] == plan)
        target = records[v['target']]
        require(complete(target) and utc(v['time']) <= utc(turn['utc']))
        while reserved_kinds[target['id']] == 'correction':
            rejected = records[target['parentOC']]
            require(rejected['verdict']['verdict'] == 'CHANGES REQUIRED' and
                    rejected['verdict']['appliesTo'] == plan)
            target = records[rejected['parentOC']]
        require(target['plan'] == plan and complete(target))
        for parent in graph[plan]:
            require(utc(accepted[parent]['time']) <= utc(target['utc']), 'late parent acceptance')
    return len(tasks)


def main():
    parser = ExactParser(description=__doc__)
    for name in ('db', 'head', 'handoff', 'intent', 'pin', 'bindings', 'bindings-pin'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    root = Path(args.handoff)
    intent = load(args.intent, args.pin)
    hashes = load(root / 'metadata-hashes.json', intent['metadata'])
    fields(hashes, 'register.json routes.json destination.json')
    require(hashes == intent['inputs'])
    entries = {k: load(root / k, pin) for k, pin in hashes.items()}
    ready = load(root / 'ready.json', intent['ready'])
    routes = Routes(entries['routes.json'], load(args.bindings, args.bindings_pin))
    data = entries['register.json']
    with journal(args.db, head=args.head) as log:
        log.compare(data, hashes['register.json'])
        require(len(log.records) == len(data['records']) and
                'native' not in log.records[data['current']] and
                'interruption' not in log.records[data['current']],
                'bootstrap is historical only')
        reservation_kinds = {key: value['_reserved_kind'] for key, value in log.records.items()}
        count = bootstrap(routes, data, intent, reservation_kinds)
        v = data['prerequisites'][routes.roles['identity']]
        identity(entries['destination.json'], ready, intent, data['records'][-1], utc(v['time']))
        return dict(dependencies=count, routes=len(routes.graph), conditions=len(routes.conditions),
                    candidate='unborn', current='reserved', authority='NONE')


if __name__ == '__main__':
    cli(main)
