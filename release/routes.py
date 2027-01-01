"""Offline evidence checks, never a dispatcher, signer or source of authority."""
import argparse
from copy import deepcopy
from datetime import UTC, datetime

from common import (cli, decode, digest, encode, fields, load, now, private, raw_file,
                    require, sha, text, utc)

# Semantic adapters, not plan numbers. Bindings and human-reviewed route text are
# supplied separately and pinned together. Never execute or parse policy prose.
SIMPLE = {
    'identity': 'distinct-identity administrator-receipts writers-fenced',
    'runtime': 'policy-delta profile-grant effective-runtime',
    'enrollment': 'installation-grant enrolled signed-worker independent-status',
    'provision': 'provision-grant cache-staged independent-readback closed',
    'baselineCheck': 'one-use-grant exact-baseline non-consuming-check',
    'baseline': 'one-time-request baseline-only',
    'operation': 'named-operation fresh-grant fenced-lease independent-recheck',
    'package': 'package-scope',
    'installation': 'isolated-install',
    'branch': 'selected-inputs exact-artifact-review',
}
SPECIAL = {'combine', 'promotion', 'retention', 'platform', 'certificate', 'readiness', 'execution'}
STAGES = ('pre', 'certify', 'ready', 'execute', 'post')
EARLIEST = datetime.min.replace(tzinfo=UTC)
_END = object()

# Route checks that consume authority evidence are declared semantically; the
# receipt key itself is caller-controlled and cannot establish this role.
SIMPLE_AUTHORITY = {
    'runtime': {'profile-grant'},
    'enrollment': {'installation-grant'},
    'provision': {'provision-grant'},
    'baselineCheck': {'one-use-grant'},
    'operation': {'fresh-grant', 'fenced-lease'},
}


def is_label(value):
    return text(value) and '/' not in value


def labels(items):
    require(type(items) is list and all(map(is_label, items))
            and len(set(items)) == len(items), 'invalid label list')
    return items


class Routes:
    def __init__(self, raw, bindings):
        # Validate and retain the same private snapshot so caller mutations
        # cannot change the route after its checks have passed.
        raw, bindings = deepcopy(raw), deepcopy(bindings)
        fields(raw, 'version conditions actionGates scopedGates classAssignments equivalentRequests dispatch milestones')
        fields(bindings, 'roles pluginTasks pluginAction production bootClass')
        require(type(raw['version']) is int and raw['version'] == 2)
        self.roles = bindings['roles']
        require(type(self.roles) is dict and self.roles.keys() == SIMPLE.keys() | SPECIAL)
        labels(list(self.roles.values()))
        self.role = {v: k for k, v in self.roles.items()}
        self.plugin_tasks = labels(bindings['pluginTasks'])
        self.plugin_action = bindings['pluginAction']
        self.production = bindings['production']
        self.boot = bindings['bootClass']
        self.graph = {}
        require(type(raw['dispatch']) is list)
        for row in raw['dispatch']:
            fields(row, 'id requires')
            key = row['id']
            require(is_label(key) and key not in self.graph)
            self.graph[key] = labels(row['requires'])
        self.conditions = raw['conditions']
        self.classes = raw['classAssignments']
        self.alias = raw['equivalentRequests']
        self.actions, self.scopes = raw['actionGates'], raw['scopedGates']
        self.milestones = raw['milestones']
        for table in (self.conditions, self.classes, self.alias, self.actions, self.scopes, self.milestones):
            require(type(table) is dict)
            labels(list(table))
        classes = set(labels(list(self.classes.values())))
        require(is_label(self.boot) and self.boot in self.classes and not classes.intersection(self.role))
        require(self.conditions.keys() == self.role.keys() | classes and
                self.conditions.keys() <= self.graph.keys(), 'unbound conditional route')
        for k, v in self.conditions.items():
            if k == self.roles['combine']:
                fields(v, 'minimumDistinct verifiedClasses scope')
                require(text(v['scope']) and set(labels(v['verifiedClasses'])) == classes and
                        type(v['minimumDistinct']) is int and 2 <= v['minimumDistinct'] <= len(classes))
                self.minimum = v['minimumDistinct']
            elif k == self.roles['promotion']:
                fields(v, 'sourceAny scope')
                self.sources = labels(v['sourceAny'])
                require(text(v['scope']) and self.sources and set(self.sources) <= self.graph.keys())
            else:
                require(text(v))
        # Resolve every reference before dereferencing it so malformed bindings
        # fail through require() as a controlled Hold rather than KeyError.
        targets = list(self.alias.values())
        require(all(map(is_label, targets)) and
                set(self.alias) <= self.graph.keys() and
                set(targets) <= self.graph.keys(),
                'unbound equivalent request')
        for k, task in self.alias.items():
            # A source with its own condition must not borrow another task's
            # condition. Conditionless requests may still inherit the target's
            # requirements, which is the purpose of an equivalent request.
            require(k not in self.conditions, 'conditional request cannot be aliased')
            require(task not in self.alias and self.graph[k] == self.graph[task],
                    'invalid equivalent request')
        require(is_label(self.production) and self.production in self.scopes and
                is_label(self.plugin_action) and self.plugin_action in self.actions and
                self.plugin_tasks and set(self.plugin_tasks) <= self.graph.keys())
        self.producer = {}
        for k, spec in self.actions.items():
            fields(spec, 'scopes tasks preEvidence postEvidence')
            require(set(labels(spec['scopes'])) <= self.scopes.keys())
            require(set(labels(spec['tasks'])) <= self.graph.keys())
            labels(spec['preEvidence'])
            for tag in labels(spec['postEvidence']):
                self.producer.setdefault(tag, set()).add(k)
        for spec in self.scopes.values():
            fields(spec, 'name parents tasks evidence limit')
            require(text(spec['name']) and text(spec['limit']) and
                    set(labels(spec['parents'])) <= self.scopes.keys() and
                    set(labels(spec['tasks'])) <= self.graph.keys())
            labels(spec['evidence'])
        for spec in self.milestones.values():
            fields(spec, 'gate requiredForCertificate')
            require(is_label(spec['gate']) and spec['gate'] in self.scopes and
                    set(labels(spec['requiredForCertificate'])) <= self.graph.keys())
        ordered(self.graph, self.graph)
        ordered({k: v['parents'] for k, v in self.scopes.items()}, self.scopes)


def ordered(graph, roots):
    """Topological closure; no dependency levels or implied numeric order."""
    done, active = {}, set()
    for root in roots:
        require(root in graph and root not in active, 'missing route or cycle')
        if root in done:
            continue
        active.add(root)
        stack = [(root, iter(graph[root]))]
        while stack:
            node, parents = stack[-1]
            parent = next(parents, _END)
            if parent is _END:
                stack.pop()
                active.remove(node)
                done[node] = None
                continue
            require(parent in graph and parent not in active, 'missing route or cycle')
            if parent not in done:
                active.add(parent)
                stack.append((parent, iter(graph[parent])))
    return list(done)


class Proofs:
    """Receipt bytes are untrusted. An independent, current operator catalog pins
    each admissible proof (including the verifier, exact subject and outcome).
    The caller cannot add an approval by putting it in the evidence bundle.
    """
    def __init__(self, selection, catalog, presented, at):
        selection, catalog, presented = (deepcopy(selection), deepcopy(catalog),
                                         deepcopy(presented))
        fields(catalog, 'selection routes bindings receipts')
        self.binding = sha(encode(selection))
        require(catalog['selection'] == self.binding and type(catalog['receipts']) is dict
                and type(presented) is dict, 'wrong subject or superseded selection')
        self.pins = catalog['receipts']
        self.data = presented
        self.at = at
        self.used = {}
        self.authority = {}

    def fresh(self):
        """Give one check private receipt-use and authority traversal state."""
        result = object.__new__(Proofs)
        result.binding = self.binding
        result.pins = self.pins
        result.data = self.data
        result.at = self.at
        result.used = {}
        result.authority = {}
        return result

    def need(self, key, verdict='PASS', after=EARLIEST, *, authority=False):
        p = self.data.get(key)
        require(p is not None and self.pins.get(key) == sha(encode(p)), 'missing or unverified receipt')
        fields(p, 'key binding issuer reviewer evidence review verdict issued expires')
        require(p['key'] == key and p['binding'] == self.binding and p['verdict'] == verdict,
                'wrong branch or non-passing decision')
        require(text(p['issuer']) and text(p['reviewer']) and p['issuer'] != p['reviewer'] and
                digest(p['evidence']) and digest(p['review']) and p['evidence'] != p['review'],
                'independent evidence required')
        issued = utc(p['issued'])
        require(after <= issued <= self.at < utc(p['expires']), 'stale, premature or expired evidence')
        if authority:
            require(self.authority.setdefault(p['evidence'], key) == key, 'authority cannot transfer')
        self.used[key] = issued
        return issued


class Gate:
    def __init__(self, routes, selection, proofs):
        selection = deepcopy(selection)
        fields(selection, 'kind name candidate release artifact attempt previous variant classes devices source')
        self.r, self.s, self.p = routes, selection, proofs
        require(proofs.binding == sha(encode(selection)))
        require(all(digest(selection[k]) for k in ('candidate', 'artifact', 'attempt')))
        require(selection['release'] is None or (digest(selection['release']) and
                selection['release'] != selection['candidate']))
        require(selection['previous'] is None or (digest(selection['previous']) and
                selection['previous'] != selection['attempt']))
        require(selection['variant'] in ('base', 'plugin', 'reboot'))
        self.devices = labels(selection['devices'])
        self.classes = labels(selection['classes'])
        require(all(map(digest, self.devices)) and set(self.classes) <= routes.classes.keys())
        require(selection['source'] is None or selection['source'] in routes.sources)
        self.name = selection['name']
        self.active, self.done = set(), {}
        self.scopes_done, self.scopes_active = set(), set()

    def checks(self, prefix, names, after=EARLIEST, authority=()):
        authority = set(authority)
        return max(self.p.need(prefix + '/' + tag, after=after, authority=tag in authority)
                   for tag in names.split())

    def _condition_plan(self, task):
        r, s = self.r, self.s
        role = r.role.get(task)
        prefix = 'check/' + task
        if task not in r.conditions:
            return (), lambda start: start
        if role in SIMPLE:
            deps = ()
            plugin_specific = role in ('package', 'installation') and s['variant'] == 'plugin'
            if plugin_specific:
                deps = tuple(r.plugin_tasks)
            if role in ('enrollment', 'provision', 'baselineCheck', 'baseline', 'operation'):
                require(self.devices and s['release'], 'missing active device binding')
            authority = SIMPLE_AUTHORITY.get(role, ())

            def finish(start):
                if plugin_specific:
                    start = self.p.need(prefix + '/plugin-specific', after=start)
                if role == 'operation':
                    return max(self.checks(prefix + '/' + d, SIMPLE[role], start, authority)
                               for d in self.devices)
                return self.checks(prefix, SIMPLE[role], start, authority)

            return deps, finish
        require(role not in ('certificate', 'readiness', 'execution'), 'use the named stage')
        require(self.devices and s['release'], 'missing live subject')
        authority = set()
        deps = ()
        if role == 'platform':
            require(len(self.devices) >= 2)
            needs = 'enrolled independent-platform-proof'
        else:
            require(self.classes, 'no advertised class')
            if role == 'combine':
                require(len(self.classes) >= r.minimum, 'insufficient distinct classes')
                deps = tuple(r.classes[c] for c in self.classes)
                needs = 'actual-compatible-treatments sustained-proof fresh-grant fenced-lease'
                authority = {'fresh-grant', 'fenced-lease'}
            elif role == 'promotion':
                require(s['source'] in r.sources, 'no matching source')
                deps = (s['source'],)
                needs = 'actual-matching-source fresh-confirmation scientific-decision verified-promotion'
            elif role == 'retention':
                if s['variant'] == 'reboot':
                    require(r.boot in self.classes)
                    deps = (r.classes[r.boot],)
                needs = 'signed-winner verified-winner matching-readback'
            else:
                require(task in [r.classes[c] for c in self.classes], 'class outside selected claims')
                needs = ('class-controls actual-treatment independent-readback recovery-reserve '
                         'operation-recheck fresh-grant fenced-lease')
                authority = {'fresh-grant', 'fenced-lease'}
                if task == r.classes[r.boot]:
                    needs += ' boot-inverse'

        def finish(start):
            return max(self.checks(prefix + '/' + d, needs, start, authority) for d in self.devices)

        return deps, finish

    def condition(self, task, start):
        deps, finish = self._condition_plan(task)
        for dep in deps:
            start = max(start, self.task(dep))
        return finish(start)

    def task(self, task):
        if task in self.done:
            return self.done[task]
        require(task in self.r.graph and task not in self.active, 'missing or cyclic task')
        deps_iter = iter(self.r.graph[task])
        self.active.add(task)
        stack = [[task, 'graph', deps_iter, EARLIEST, None]]
        try:
            while stack:
                frame = stack[-1]
                name, phase, deps_iter, start, finish = frame
                dep = next(deps_iter, _END)
                if dep is not _END:
                    if dep in self.done:
                        frame[3] = max(start, self.done[dep])
                    else:
                        require(dep in self.r.graph and dep not in self.active,
                                'missing or cyclic task')
                        child_iter = iter(self.r.graph[dep])
                        self.active.add(dep)
                        stack.append([dep, 'graph', child_iter, EARLIEST, None])
                    continue
                if phase == 'graph':
                    cond_deps, finish = self._condition_plan(self.r.alias.get(name, name))
                    frame[1] = 'condition'
                    frame[2] = iter(cond_deps)
                    frame[4] = finish
                    continue
                start = finish(start)
                end = self.p.need('task/' + name, 'ACCEPT', start)
                stack.pop()
                self.active.remove(name)
                self.done[name] = end
                if stack:
                    stack[-1][3] = max(stack[-1][3], end)
                else:
                    return end
        finally:
            while stack:
                self.active.remove(stack.pop()[0])

    def evidence(self, tags):
        for tag in tags:
            producers = self.r.producer.get(tag, set())
            if producers:
                require(len(producers) == 1 and
                        not (self.s['kind'] == 'action' and self.name in producers),
                        'circular postcondition')
                self.p.need('post/' + next(iter(producers)) + '/' + tag)
            else:
                self.p.need('evidence/' + tag)

    def scope(self, scope):
        require(scope in self.r.scopes, 'unknown scope')
        if scope in self.scopes_done:
            return
        require(scope not in self.scopes_active, 'missing route or cycle')
        parents_iter = iter(self.r.scopes[scope]['parents'])
        self.scopes_active.add(scope)
        stack = [(scope, parents_iter)]
        try:
            while stack:
                name, parents = stack[-1]
                parent = next(parents, _END)
                if parent is not _END:
                    require(parent in self.r.scopes, 'unknown scope')
                    if parent not in self.scopes_done:
                        require(parent not in self.scopes_active, 'missing route or cycle')
                        child_parents = iter(self.r.scopes[parent]['parents'])
                        self.scopes_active.add(parent)
                        stack.append((parent, child_parents))
                    continue
                spec = self.r.scopes[name]
                for task in spec['tasks']:
                    self.task(task)
                self.evidence(spec['evidence'])
                if name == self.r.production:
                    require(self.classes and self.devices, 'empty production claim')
                    for c in self.classes:
                        self.task(self.r.classes[c])
                    if len(self.devices) > 1:
                        self.task(self.r.roles['platform'])
                stack.pop()
                self.scopes_active.remove(name)
                self.scopes_done.add(name)
        finally:
            while stack:
                self.scopes_active.remove(stack.pop()[0])

    def stage(self, role):
        task = self.r.roles[role]
        for parent in self.r.graph[task]:
            if parent not in self.done:
                self.task(parent)
        cutoff = max(self.p.used.values(), default=EARLIEST)
        self.done[task] = self.p.need('task/' + task, 'ACCEPT', cutoff)
        self.p.need('decision/' + role, 'PASS', self.done[task])

    def check(self, stage):
        # A Gate can be reused or checked concurrently. Each evaluation gets
        # its own proof-use and graph traversal state.
        evaluation = Gate(self.r, self.s, self.p.fresh())
        try:
            evaluation._check(stage)
            return deepcopy(evaluation.p.used)
        finally:
            # Keep completed work visible on this Gate even when a later
            # dependency holds, while each check still uses its own snapshots.
            self.done = evaluation.done
            self.active = evaluation.active
            self.scopes_done = evaluation.scopes_done
            self.scopes_active = evaluation.scopes_active
            self.p.used = evaluation.p.used
            self.p.authority = evaluation.p.authority

    def _check(self, stage):
        r, name, kind = self.r, self.name, self.s['kind']
        require(not self.p.used and stage in STAGES and text(name))
        if kind == 'task':
            require(stage == 'pre')
            self.task(name)  # accepted evidence, not permission to run it
            return
        if kind == 'action':
            require(name in r.actions)
            spec = r.actions[name]
            if name == r.plugin_action:
                require(self.s['variant'] == 'plugin')
            for scope in spec['scopes']:
                self.scope(scope)
            for task in spec['tasks']:
                self.task(task)
            self.evidence(spec['preEvidence'])
        else:
            require(kind in ('scope', 'milestone') and stage in ('pre', 'certify'))
            if kind == 'milestone':
                cert = r.milestones[name]
                self.scope(cert['gate'])
                for task in cert['requiredForCertificate']:
                    if task != r.roles['certificate']:
                        self.task(task)
            else:
                self.scope(name)
        if stage == 'pre':
            return
        self.stage('certificate')
        if stage == 'certify':
            return
        self.stage('readiness')
        if stage == 'ready':
            return
        if self.s['previous'] is not None:
            self.p.need('previous/reconciled')
        grant = self.p.need('action/explicit-grant', after=max(self.p.used.values()), authority=True)
        if stage == 'execute':
            return
        attempt = self.p.need('action/attempt', after=grant)
        for tag in spec['postEvidence']:
            self.p.need('post/' + name + '/' + tag, after=attempt)
        self.stage('execution')


def main():
    class ExactParser(argparse.ArgumentParser):
        def error(self, message):
            # argparse's default diagnostic may include an untrusted option value.
            self.exit(2, 'HOLD: invalid command line\n')

    parser = ExactParser(description=__doc__, allow_abbrev=False)
    for name in ('routes', 'bindings', 'catalog', 'pin', 'bundle'):
        parser.add_argument('--' + name, action='append', required=True)
    parser.add_argument('--stage', action='append', choices=STAGES, required=True)
    args = parser.parse_args()
    values = vars(args)
    if any(len(values[name]) != 1 for name in
           ('routes', 'bindings', 'catalog', 'pin', 'bundle', 'stage')):
        parser.exit(2, 'HOLD: invalid command line\n')
    for name in ('routes', 'bindings', 'catalog', 'pin', 'bundle', 'stage'):
        setattr(args, name, values[name][0])
    catalog = load(args.catalog, args.pin)
    routes = Routes(load(args.routes, catalog['routes']), load(args.bindings, catalog['bindings']))
    bundle = decode(raw_file(private(args.bundle)))
    fields(bundle, 'selection receipts')
    proofs = Proofs(bundle['selection'], catalog, bundle['receipts'], now())
    used = Gate(routes, bundle['selection'], proofs).check(args.stage)
    return dict(stage=args.stage, matched=len(used), authority='NONE')


if __name__ == '__main__':
    cli(main)
