"""Bounded autonomous local inference search and offline decision replay."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import Invalid, canonical, digest, require, vu_rate
import profiles
import search
import admission
import hardware
from host_bridge import BridgeError, HostBridge
import host_trials
import routing
if sys.platform == 'linux':
    import system_tuning as system

SCHEMA = 'device-lab/tuning/4'
PRIOR = ('device-lab/tuning/1', 'device-lab/tuning/2', 'device-lab/tuning/3')
FILES = ('core', 'search', 'model', 'kernels', 'system_tuning', 'worker', 'tune',
         'profiles', 'engines', 'gguf_adapter', 'hardware', 'routing', 'admission',
         'host_trials', 'host_bridge', 'host_controls', 'host_supervisor', 'host_service',
         'host_authority')
GOOD_STOPS = ('trial_limit', 'plateau', 'space_exhausted')
SEARCH_EVENT_KINDS = ('before', 'after', 'decision')
HOLD_EVENT_KINDS = ('deadline_hold', 'drift_hold', 'recovery_hold')
MAX_LOG = 32 * 1024 * 1024


def build_digest():
    root = Path(__file__).resolve().parent
    paths = [root / (name + '.py') for name in FILES]
    require(all(p.is_file() and not p.is_symlink() for p in paths), 'incomplete_install')
    return digest({p.name: sha256(p.read_bytes()).hexdigest() for p in paths})


def emit(data):
    line = canonical(data) + b'\n'
    stream = sys.stdout.buffer
    offset = 0
    while offset < len(line):
        written = stream.write(line[offset:])
        if type(written) is not int or not 0 < written <= len(line) - offset:
            raise OSError('stdout write made invalid progress')
        offset += written
    stream.flush()


class Evidence:
    """One stdout JSONL stream. A separately retained tip detects substitution."""
    def __init__(self):
        self.seq = 0
        self.tip = '0' * 64

    def add(self, kind, data):
        body = dict(seq=self.seq, prior=self.tip, kind=kind, data=data)
        self.tip = digest(body)
        self.seq += 1
        return {**body, 'sha256': self.tip}

    def send(self, kind, data):
        emit(self.add(kind, data))


def summary(report):
    rows = []
    for trial in report['trials']:
        changes = {k: v for k, v in trial['candidate'].items() if trial['before'][k] != v}
        pairs = {}
        for sample in trial['samples']:
            if sample['status'] == 'ok':
                key = (sample['split'], sample['seed'])
                pairs.setdefault(key, {})[sample['lane']] = sample['result']
        measured = []
        for (split, seed), pair in pairs.items():
            a, b = pair.get('incumbent'), pair.get('candidate')
            if not a or not b or (a['case_digest'], a['total']) != (b['case_digest'], b['total']):
                continue
            measured.append(dict(split=split, seed=seed, cases=a['total'],
                                 control_ns=a['elapsed_ns'], candidate_ns=b['elapsed_ns'],
                                 control_peak_bytes=a['peak_bytes'], candidate_peak_bytes=b['peak_bytes'],
                                 saved_basis_points=(a['elapsed_ns'] - b['elapsed_ns']) * 10_000
                                 // a['elapsed_ns']))
        rows.append(dict(trial=trial['number'], change=changes, decision=trial['decision'],
                         reason=trial['reason'], pairs=measured))
    base = report['baseline']
    rate = None
    if any(e.get('decision') == 'baseline' for e in report['events']):
        rate = vu_rate(base['correct'], base['elapsed_ns'])
    return dict(stop=report['stop'], trials=rows, elapsed_ns=report['elapsed_ns'],
                coverage=report.get('coverage'),
                baseline_correct_per_min_ratio=rate,
                recommendation=report['incumbent'] if report['stop'] in GOOD_STOPS else None,
                deployed=False)


def validate_workload(header):
    """Check visible profile commitments after verifying the search plan."""
    workload = header['workload']
    keys = {
        'generated-classifier/1': {'engine', 'precision', 'context', 'memory', 'batch'},
        profiles.LINEAR: {'engine', 'precision', 'context', 'memory', 'batch'},
        'device-lab/onnx-classifier/1': {'engine', 'model', 'context', 'padding', 'memory'},
        'device-lab/gguf/1': {'variant', 'n_ctx', 'n_batch', 'n_threads', 'use_mmap'},
    }
    require(type(workload) is str and workload in keys, 'invalid_workload')
    plan = header['plan']
    base, space = plan['base'], plan['space']
    controls = {'affinity', 'scheduler', 'nice_delta', 'address_mib'}
    require(set(base) - host_trials.AXES == keys[workload] | controls,
            'workload_plan_mismatch')
    # A strict backend pin can discard the CPU baseline and other options.
    # Check the original list as well as the engines left after admission.
    initial = header['route']['initial_engine']
    options = header['route']['engine_options']
    if 'engine' in base:
        require(type(options) is list and initial in options and
                all(type(e) is str for e in options) and set(space['engine']) <= set(options),
                'workload_plan_mismatch')
    else:
        require(initial is None and options is None, 'workload_plan_mismatch')

    pin, binding, runtimes = (header[k] for k in ('manifest_sha256', 'binding', 'runtimes'))
    def is_hash(value):
        return type(value) is str and re.fullmatch(r'[0-9a-f]{64}', value) is not None

    require(is_hash(binding) and type(runtimes) is dict and
            all(type(k) is str and (v is None or type(v) is str) for k, v in runtimes.items()),
            'invalid_commitment')
    # Only previews may report missing confirmations. They have no outcome.
    require(header['missing_confirmations'] == [], 'invalid_confirmations')
    if workload == 'generated-classifier/1':
        require(pin is None and binding == digest(None), 'workload_commitment_mismatch')
    else:
        require(is_hash(pin) and binding != digest(None), 'workload_commitment_mismatch')
    if workload in ('generated-classifier/1', profiles.LINEAR):
        require(runtimes == {}, 'runtime_mismatch')
        allowed_base, allowed = profiles.plan(None, cuda=True, rocm=True)
        for key in keys[workload]:
            require(all(type(v) is type(allowed_base[key]) and v in allowed[key]
                        for v in space[key]), 'invalid_workload_shape')
        if workload == profiles.LINEAR:
            allowed_base['context'] = 64
            require(space['context'] == [64] and space['memory'] == ['stream'],
                    'workload_plan_mismatch')
        require(all(base[k] == allowed_base[k] for k in keys[workload] - {'engine'}) and
                initial == 'dense' and set(options) <= set(allowed['engine']),
                'workload_plan_mismatch')
    elif workload == 'device-lab/gguf/1':
        require(set(runtimes) == {'llama-cpp-python'}, 'runtime_mismatch')
        variants = set(space['variant'])
        require(all(type(v) is str and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', v)
                    for v in variants), 'invalid_workload_shape')
        for key in keys[workload]:
            for value in space[key]:
                require(profiles.gguf._config_value(key, value, variants),
                        'invalid_workload_shape')
        require(base['n_batch'] <= base['n_ctx'], 'invalid_workload_shape')
    else:
        engine_packages = {'onnxruntime': 'onnxruntime', 'onnxruntime-cuda': 'onnxruntime-gpu',
                           'openvino': 'openvino'}
        runtime_options = header['route']['runtime_engine_options']
        require(type(runtime_options) is list and
                all(type(engine) is str and engine in engine_packages
                    for engine in runtime_options) and
                set(options) <= set(runtime_options), 'runtime_mismatch')
        # profiles.versions records distributions for the complete original
        # engine list. Admission may filter that list later, so replay must
        # bind the exact pre-filter set rather than the selected provider.
        expected_runtimes = {'numpy', 'onnx'} | {
            engine_packages[engine] for engine in runtime_options
        }
        require(set(runtimes) == expected_runtimes, 'runtime_mismatch')
        allowed = {'padding': {'context', 'bucket'}, 'memory': {'default', 'optimized'}}
        for key, choices in allowed.items():
            require(all(type(v) is str and v in choices for v in space[key]), 'invalid_workload_shape')
        require(all(type(v) is str and re.fullmatch(r'[a-zA-Z0-9_-]{1,32}', v)
                    for v in space['model']) and
                all(type(v) is int and 1 <= v <= 8192 for v in space['context']),
                'invalid_workload_shape')
        require(len(space['model']) <= 2 and len(space['context']) <= 16,
                'invalid_workload_shape')
        require(initial in ('onnxruntime', 'openvino'), 'runtime_mismatch')


def validate_gguf_evidence(events):
    """Reconcile successful GGUF arm identity claims across the whole search."""
    by_variant = {}
    digest_owners = {}
    type_owners = {}
    runtime_version = None
    for event in events:
        if event.get('kind') != 'after' or event.get('status') != 'ok':
            continue
        result = event.get('result')
        config = event.get('config')
        require(type(result) is dict and type(config) is dict, 'invalid_gguf_evidence')
        details = result.get('details')
        require(type(details) is dict and details.get('cpu_only') is True and
                details.get('greedy') is True, 'invalid_gguf_evidence')
        model_sha256 = details.get('model_sha256')
        file_type = details.get('file_type')
        version = details.get('runtime_version')
        variant = config.get('variant')
        require(type(variant) is str and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', variant) and
                type(model_sha256) is str and re.fullmatch(r'[0-9a-f]{64}', model_sha256) and
                type(file_type) is int and 0 <= file_type <= 100000 and
                type(version) is str and re.fullmatch(r'[A-Za-z0-9.+_-]{1,64}', version),
                'invalid_gguf_evidence')
        if runtime_version is None:
            runtime_version = version
        require(runtime_version == version, 'runtime_mismatch')
        identity = (model_sha256, file_type)
        require(variant not in by_variant or by_variant[variant] == identity,
                'variant_identity_mismatch')
        require(model_sha256 not in digest_owners or digest_owners[model_sha256] == variant,
                'variant_identity_reused')
        require(file_type not in type_owners or type_owners[file_type] == variant,
                'variant_identity_reused')
        by_variant[variant] = identity
        digest_owners[model_sha256] = variant
        type_owners[file_type] = variant


def validate_linear_evidence(events, workload):
    """Reconcile successful generated and private linear arm measurements."""
    if workload not in ('generated-classifier/1', profiles.LINEAR):
        return
    packed_sizes = {'i16': 4096 * 2, 'int8': 4096, 'int4': 4096 // 2}
    expected = {'features': 1024, 'classes': 4, 'quantization_verified': True}
    baseline = None
    development = None
    confirmations = {}
    for event in events:
        if event.get('kind') != 'after' or event.get('status') != 'ok':
            continue
        result, config = event.get('result'), event.get('config')
        require(type(result) is dict and type(config) is dict,
                'invalid_linear_evidence')
        require({'engine', 'precision', 'context', 'memory', 'batch'} <= set(config) and
                type(config['engine']) is str and config['engine'] in
                ('dense', 'sparse', 'cuda-64', 'cuda-128', 'rocm-64', 'rocm-128') and
                type(config['precision']) is str and config['precision'] in packed_sizes and
                type(config['context']) is int and config['context'] in (16, 32, 64) and
                type(config['memory']) is str and config['memory'] in ('stream', 'cached') and
                type(config['batch']) is int and config['batch'] in (1, 32),
                'invalid_linear_evidence')
        effective = result.get('effective')
        require(type(effective) is dict and set(effective) == set(config) and
                all(type(effective[key]) is type(value) and effective[key] == value
                    for key, value in config.items()), 'invalid_linear_evidence')
        details = result.get('details')
        require(type(details) is dict and
                all(type(details.get(key)) is type(value) and details.get(key) == value
                    for key, value in expected.items()) and
                type(details.get('packed_bytes')) is int and
                details['packed_bytes'] == packed_sizes[config['precision']] and
                type(details.get('engine')) is str and details['engine'] == config['engine'] and
                type(details.get('context')) is int and details['context'] == config['context'] and
                type(details.get('memory')) is str and details['memory'] == config['memory'] and
                type(details.get('batch')) is int and details['batch'] == config['batch'],
                'invalid_linear_evidence')
        total = result.get('total')
        require(type(total) is int and total > 0 and
                (workload != 'generated-classifier/1' or total == 256),
                'invalid_linear_evidence')
        if workload == profiles.LINEAR:
            split = event.get('split')
            identity = (result.get('case_digest'), total)
            require(type(identity[0]) is str and
                    re.fullmatch(r'[0-9a-f]{64}', identity[0]) is not None,
                    'invalid_linear_evidence')
            if split == 'baseline':
                require(baseline is None or baseline == identity,
                        'linear_baseline_mismatch')
                baseline = identity
            elif split == 'dev':
                require(development is None or development == identity,
                        'linear_development_drift')
                development = identity
            elif type(split) is str and re.fullmatch(r'confirm-[1-9][0-9]{0,5}', split):
                require(split not in confirmations or confirmations[split] == identity,
                        'linear_confirmation_mismatch')
                confirmations[split] = identity
            else:
                require(False, 'invalid_linear_evidence')
        entries, hits = details.get('cache_entries'), details.get('cache_hits')
        require(type(entries) is int and entries >= 0 and
                type(hits) is int and hits >= 0 and
                ((entries == 0 and hits == 0) if config['memory'] == 'stream'
                 else entries + hits == total), 'invalid_linear_evidence')
    if workload == profiles.LINEAR and baseline is not None and development is not None:
        require(baseline[0] != development[0], 'linear_baseline_reused')
    if workload == profiles.LINEAR and development is not None:
        require(all(identity[0] != development[0] for identity in confirmations.values()),
                'linear_confirmation_reused')
    if workload == profiles.LINEAR:
        groups = list(confirmations.values())
        require(len({identity[0] for identity in groups}) == len(groups),
                'linear_confirmation_reused')


def validate_campaign_header(header):
    """Validate the exact offline metadata emitted by the current writer."""
    fields = {'schema', 'build', 'workload', 'host', 'manifest_sha256', 'binding',
              'missing_confirmations', 'runtimes', 'hardware', 'capability_sha256',
              'route', 'controls', 'masks_sha256', 'python', 'utc', 'plan'}
    require(set(header) == fields, 'invalid_header_fields')

    def is_hash(value):
        return type(value) is str and re.fullmatch(r'[0-9a-f]{64}', value) is not None

    require(is_hash(header['build']) and is_hash(header['binding']) and
            is_hash(header['capability_sha256']) and is_hash(header['masks_sha256']),
            'invalid_header_digest')
    require(header['manifest_sha256'] is None or is_hash(header['manifest_sha256']),
            'invalid_header_digest')
    require(is_hash(header['controls']), 'invalid_controls')
    version = header['python']
    require(type(version) is list and len(version) == 3 and
            all(type(component) is int and component >= 0 for component in version),
            'invalid_python_version')
    stamp = header['utc']
    require(type(stamp) is str and
            re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{6})?\+00:00', stamp),
            'invalid_utc')
    try:
        parsed = datetime.fromisoformat(stamp)
    except ValueError as exc:
        raise Invalid('invalid_utc') from exc
    require(parsed.tzinfo is timezone.utc, 'invalid_utc')


def replay(stream, expected_tip):
    chain = Evidence()
    header = report = None
    events = []
    probes = []
    receipts = []
    remaining = MAX_LOG
    while raw := stream.readline(remaining + 1):
        remaining -= len(raw)
        require(remaining >= 0 and report is None, 'invalid_log')
        line = json.loads(raw)
        require(type(line) is dict and type(line.get('data')) is dict, 'invalid_log')
        data, kind = line['data'], line['kind']
        require(canonical(chain.add(kind, data)) + b'\n' == raw, 'invalid_chain')
        if header is None and kind in ('probe_begin', 'probe_end'):
            probes.append((kind, data))
        elif header is None:
            require(kind == 'plan' and data['schema'] in (*PRIOR, SCHEMA),
                    'invalid_plan')
            header = data
        elif kind == 'event':
            events.append(data)
        elif kind == 'host_restore':
            receipts.append((len(events), data))
        elif kind == 'outcome':
            report = data
        else:
            raise Invalid('invalid_record')
    require(header is not None or probes, 'empty_log')
    if expected_tip is not None:
        require(expected_tip == chain.tip, 'tip_mismatch')
    if report is None:
        require(all(type(event.get('kind')) is str and
                    event['kind'] in SEARCH_EVENT_KINDS + HOLD_EVENT_KINDS
                    for event in events), 'invalid_record')
        emit(dict(status='incomplete_hold', records=chain.seq, tip=chain.tip,
                  last_event=events[-1]['kind'] if events else None,
                  recommendation=None, deployed=False))
        return 3
    if header['schema'] == SCHEMA:
        validate_campaign_header(header)
    require('events' not in report, 'duplicate_event_source')
    report['events'] = events
    require(canonical(report['plan']) == canonical(header['plan']) and
            search.verify_report(report, allow_legacy=True), 'replay_failed')
    if header['schema'] != PRIOR[0]:
        admission.validate_route(header, probes, events, legacy=header['schema'] in PRIOR)
        if header['schema'] == SCHEMA:
            try:
                hardware.validate_inventory(header['hardware'])
            except (ValueError, TypeError, KeyError) as exc:
                raise Invalid('invalid_hardware_inventory') from exc
        require(hardware.identity(header['hardware']) == header['capability_sha256'],
                'capability_mismatch')
    else:
        require(not probes, 'unexpected_probes')
    if header['schema'] == SCHEMA:
        validate_workload(header)
        validate_linear_evidence(events, header['workload'])
        if header['workload'] == 'device-lab/gguf/1':
            validate_gguf_evidence(events)
        require(header['plan'].get('strategy') == 'coverage', 'strategy_mismatch')
        try:
            host_trials.verify(header, events, receipts)
        except BridgeError as exc:
            raise Invalid('invalid_host_receipt') from exc
    else:
        require(not receipts and not host_trials.AXES.intersection(header['plan']['space']),
                'unexpected_host')
    try:
        matches = (header['schema'] == SCHEMA
                   and header['plan'].get('cohort_policy') == search.COHORT_POLICY
                   and build_digest() == header['build'])
    except (Invalid, OSError):
        matches = False
    if header['schema'] in PRIOR:
        # Historical headers predate today's metadata validation. Their values
        # may be internally consistent with the chain yet still be attacker
        # controlled, so expose only counts established by replay validation
        # and fixed labels. In particular, don't serialize the archived plan,
        # trial changes, route selection, workload, or host values.
        emit(dict(status='historical_hold', tip=chain.tip, schema=header['schema'],
                  matches_install=False, workload='historical', host='withheld',
                  selection='withheld', selected_backend=None,
                  records=chain.seq, events=len(events), trials=len(report['trials']),
                  verified_transactions=len(receipts), recommendation=None,
                  deployed=False))
        return 3
    result = summary(report)
    # Search samples its final clock after choosing a stop reason. A campaign
    # can therefore replay a good stop even though its final tick reached the
    # deadline. Compare integer nanoseconds so equality is treated as expiry.
    expired = (header['schema'] == SCHEMA and report['stop'] in GOOD_STOPS and
               report['elapsed_ns'] >= header['plan']['seconds'] * 1_000_000_000)
    if not matches:
        result['recommendation'] = None
    if expired:
        result['recommendation'] = None
    selected = admission.engine(result['recommendation']) if result['recommendation'] else None
    emit(dict(status='deadline_hold' if expired else
              ('replayed' if matches else 'installation_hold'), tip=chain.tip,
              schema=header['schema'], workload=header['workload'], matches_install=matches,
              selected_backend=selected, selection=header.get('route', {}).get('selection'),
              host=header.get('host'), verified_transactions=len(receipts), **result))
    return 0 if matches and report['stop'] in GOOD_STOPS and not expired else 3


def campaign(args):
    require(sys.platform == 'linux' and os.geteuid() != 0, 'unprivileged_linux_required')
    profile = profiles.read(sys.stdin.buffer, args.manifest_sha256)
    mode = 'auto-cuda' if args.cuda else (args.backend or 'cpu')
    base, space = profiles.plan(profile, cuda=mode in ('cuda', 'auto', 'auto-cuda'),
                               rocm=mode in ('rocm', 'auto'))
    if args.cuda:
        require(any(routing.backend(e) == 'cuda' for e in space.get('engine', [])),
                'no_cuda_engine')
    defaults, controls = system.control_space()
    base.update(defaults)
    space.update(controls)
    axes = args.axes.split(',') if args.axes is not None else None
    requested = host_trials.requested(axes, args.host_controls)
    if axes is not None:
        require(len(set(axes)) == len(axes) and set(axes) <= space.keys() | set(requested),
                'invalid_axes')
        if 'engine' not in axes and mode in ('cuda', 'rocm'):
            pinned, _, _ = routing.choose(base, space, mode)
            space['engine'] = [base['engine'], pinned['engine']]
        space = {k: choices if k in axes or (k == 'engine' and mode in ('cuda', 'rocm'))
                 else [base[k]] for k, choices in space.items()}
    plan = dict(base=base, space=space, strategy='coverage', cohort_policy=search.COHORT_POLICY,
                max_trials=0 if args.action == 'baseline' else args.trials,
                seconds=args.seconds, plateau=args.plateau, min_gain_pct=args.gain_pct,
                max_peak_bytes=args.peak_mib * 1024 * 1024)
    search.validate_plan(**plan)
    require(not requested or (args.trials > 0 and args.seconds > 3), 'host_budget')
    missing = []
    if profile is not None:
        missing = [n for n in range(1, plan['max_trials'] + 1)
                   if f'confirm-{n}' not in profile['cases']]
        if missing and args.action == 'run':
            print('Missing confirmation groups for planned trials. Use plan to inspect.',
                  file=sys.stderr)
            return 2
    build = build_digest()
    state = digest(system.parent_state())
    masks = system.visibility_digest()
    inventory = hardware.probe()
    capability = hardware.identity(inventory)
    evidence = Evidence()
    start = time.monotonic_ns()
    # Validate device selection before acquiring any host lease.
    admission.prepare(base, space, mode, args.device_index, run=None,
                      emit=evidence.send, deadline=start, build=build, state=state)
    session = HostBridge().run() if requested and args.action == 'run' else nullcontext()
    with session as service:
        lane = None
        host = {'state': 'off'}
        if service is not None:
            lane = host_trials.Lane(service, requested, axes is not None, evidence.send)
            base.update(lane.base)
            space.update(lane.space)
            host = dict(state='enrolled', axes=sorted(lane.space))
        elif requested:
            host = dict(state='pending_lease', axes=requested)
        result = execute(args, profile, mode, plan, missing, build, state, masks, inventory,
                         capability, evidence, start, lane, host)
    # A failed lease release must never leave a replayable recommendation.
    if type(result) is int:
        return result
    if time.monotonic_ns() >= start + args.seconds * 1_000_000_000 and result['stop'] in GOOD_STOPS:
        evidence.send('event', {'kind': 'deadline_hold'})
        return 3
    del result['events']
    evidence.send('outcome', result)
    return 0 if result['stop'] in GOOD_STOPS else 3


def execute(args, profile, mode, plan, missing, build, state, masks, inventory, capability,
            evidence, start, lane, host):
    search.validate_plan(**plan)
    plan['base'], plan['space'], route = admission.prepare(
        plan['base'], plan['space'], mode, args.device_index,
        run=None if args.action == 'plan' else system.run_worker, emit=evidence.send,
        deadline=start + plan['seconds'] * 1_000_000_000, build=build, state=state)
    route['runtime_engine_options'] = (list(profile['space']['engine'])
                                       if profile is not None and
                                       profiles.name(profile) == 'device-lab/onnx-classifier/1'
                                       else list(route['engine_options'] or []))
    search.validate_plan(**plan)
    header = dict(schema=SCHEMA, build=build, workload=profiles.name(profile), host=host,
                  manifest_sha256=args.manifest_sha256, binding=digest(profile),
                  missing_confirmations=missing, runtimes=profiles.versions(profile),
                  hardware=inventory, capability_sha256=capability, route=route,
                  controls=state, masks_sha256=masks, python=list(sys.version_info[:3]),
                  utc=datetime.now(timezone.utc).isoformat(), plan=plan)
    if args.action == 'plan':
        emit(header)
        return 0
    evidence.send('plan', header)

    def unchanged():
        try:
            return (build_digest() == build and digest(system.parent_state()) == state
                    and system.visibility_digest() == masks
                    and profiles.versions(profile) == header['runtimes'])
        except (Invalid, OSError):
            return False

    def measure(config, split, seed, timeout_s):
        require(unchanged(), 'drift')
        target = admission.engine(config)
        require(target in route['selection']['permitted_backends'], 'backend_not_admitted')
        payload = dict(kind='arm', backend=target, controls=state, build=build, config=config, split=split,
                       device_index=args.device_index if target != 'cpu' else None,
                       device_key=route['probes'].get(target, {}).get('device_key'),
                       seed=seed, profile=profile, binding=header['binding'],
                       runtimes=header['runtimes'])
        result = system.run_worker(payload, min(300, timeout_s))
        if not unchanged():
            return {'error': 'control_drift', 'restored': False}
        return result

    def runner(config, split, seed, timeout_s):
        if lane is None:
            return measure(config, split, seed, timeout_s)
        require(unchanged(), 'drift')
        return lane.measure(config, timeout_s,
                            lambda local, limit: measure(local, split, seed, limit))

    # Include admission and selection in the wall budget and evidence replay.
    first_tick = [start]
    report = search.search(**plan, runner=runner, on_event=lambda e: evidence.send('event', e),
                           clock=lambda: first_tick.pop() if first_tick else time.monotonic_ns())
    if not unchanged() or hardware.identity(hardware.probe()) != capability:
        evidence.send('event', {'kind': 'drift_hold'})
        return 3
    if lane is not None and (lane.pending or report['stop'] == 'quarantine'):
        evidence.send('event', {'kind': 'recovery_hold'})
        return 3
    return report


def main():
    seen = set()

    class StoreOnce(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            if self.dest in seen:
                raise argparse.ArgumentError(self, 'may only be specified once')
            seen.add(self.dest)
            setattr(namespace, self.dest, values)

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('detect', allow_abbrev=False, help='passive hardware inventory with no GPU initialization')
    verify = sub.add_parser('verify', allow_abbrev=False, help='replay stdin without invoking a worker')
    verify.add_argument('--tip', action=StoreOnce, help='optional independent final record SHA-256')
    for action in ('plan', 'baseline', 'run'):
        p = sub.add_parser(action, allow_abbrev=False)
        policy = p.add_mutually_exclusive_group()
        policy.add_argument('--backend', action=StoreOnce, choices=('cpu', 'auto', 'cuda', 'rocm'),
                            help='CPU by default, auto compares authorized GPUs, pins refuse fallback')
        p.add_argument('--device-index', action=StoreOnce, type=int,
                       help='GPU ordinal within current visibility masks')
        if action != 'baseline':
            p.add_argument('--host-controls', action='store_true',
                           help='include separately enrolled Linux controls, preview only in plan')
            p.add_argument('--trials', action=StoreOnce, type=int, default=12)
            p.add_argument('--plateau', action=StoreOnce, type=int, default=10)
            p.add_argument('--gain-pct', action=StoreOnce, type=int, default=5)
            p.add_argument('--axes', action=StoreOnce, help='comma-separated subset of plan fields')
            policy.add_argument('--cuda', action='store_true', help='legacy opt-in CPU plus CUDA')
        else:
            p.set_defaults(trials=0, plateau=1, gain_pct=5, axes=None, cuda=False, host_controls=False)
        p.add_argument('--seconds', action=StoreOnce, type=int, default=60)
        p.add_argument('--manifest-sha256', action=StoreOnce, metavar='PIN',
                       help='read private ONNX or GGUF manifest from stdin with a trusted SHA-256 pin')
        p.add_argument('--peak-mib', action=StoreOnce, type=int, default=512,
                       help='per-worker peak RSS rejection limit')
    args = parser.parse_args()
    try:
        if args.action == 'detect':
            inventory = hardware.probe()
            emit(dict(hardware=inventory, capability_sha256=hardware.identity(inventory)))
            return 0
        if args.action == 'verify':
            return replay(sys.stdin.buffer, args.tip)
        return campaign(args)
    except BridgeError:
        print('Host admission or restoration unverified. Hold for the enrolled service.', file=sys.stderr)
        return 3
    except routing.RoutingError as exc:
        print('Backend selection refused. ' + str(exc), file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print('Interrupted. Retain the partial evidence and verify cleanup.', file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
        print('Request or evidence refused. Check the skill instructions and input.', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
