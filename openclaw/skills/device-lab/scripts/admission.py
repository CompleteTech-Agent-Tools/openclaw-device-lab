"""Record and verify the difference between inventory, admission and execution."""
import time
from core import require, canonical
import routing


def engine(config):
    return routing.backend(config.get('engine', 'gguf'))


def _validate_index(index, requested):
    require(index is None or (type(index) is int and 0 <= index < 64 and requested),
            'invalid_device_index')


def _probe_result(name, raw):
    """Validate the complete worker envelope before recording any evidence."""
    require(type(raw) is dict, 'probe_response')
    require(type(raw.get('elapsed_ns')) is int and 0 < raw['elapsed_ns'] <= 2**63 - 1,
            'probe_response')
    require(set(raw) <= {'started', 'restored', 'elapsed_ns', 'probe', 'error'} and
            ('probe' in raw) != ('error' in raw), 'probe_response')
    if raw.get('error') == 'unsupported_visibility':
        require(raw.get('started') is False and raw.get('restored') is None,
                'probe_response')
        return {'error': 'unsupported_visibility'}, False

    require(raw.get('restored') is True and
            ('started' not in raw or raw['started'] is True), 'probe_quarantine')
    if 'probe' in raw:
        # Routing accepts error observations, but workers report errors at the top level.
        evidence = raw['probe']
        require(type(evidence) is dict and 'error' not in evidence, 'probe_response')
    else:
        evidence = {'error': raw['error']}
    # This is the same validator routing.choose uses for replayed observations.
    try:
        routing._probe(name, evidence)
    except (ValueError, TypeError, KeyError):
        require(False, 'probe_response')
    return evidence, True


def prepare(base, space, mode, index, *, run, emit, deadline, build, state):
    """Planning has no runtime side effects. Only an authorized run supplies run()."""
    _, _, preview = routing.choose(base, space, mode)
    requested = preview['probe_backends']
    _validate_index(index, requested)
    probes = {}
    if run is not None:
        for name in requested:
            emit('probe_begin', dict(backend=name, device_index=index))
            remaining = deadline - time.monotonic_ns()
            require(remaining > 0, 'probe_deadline')
            raw = run(dict(kind='probe', backend=name, device_index=index, build=build,
                           controls=state), min(15, remaining / 1_000_000_000))
            evidence, started = _probe_result(name, raw)
            probes[name] = evidence
            emit('probe_end', dict(backend=name, observation=evidence,
                                  elapsed_ns=raw['elapsed_ns'], started=started))
    initial, filtered, decision = routing.choose(base, space, mode,
                                                 probes if run is not None else None)
    # Only engine alternatives are filtered. Preserve the original set for replay.
    return initial, filtered, dict(selection=decision, probes=probes, device_index=index,
                                   initial_engine=base.get('engine'),
                                   engine_options=space.get('engine'),
                                   runtime_engine_options=space.get('engine') or [])


def validate_route(header, records, events, *, legacy=False):
    route, plan = header['route'], header['plan']
    fields = {'selection', 'probes', 'device_index', 'initial_engine', 'engine_options'}
    runtime_fields = fields | {'runtime_engine_options'}
    require(type(route) is dict and
            (set(route) in (fields, runtime_fields) if legacy
             else set(route) == runtime_fields),
        'routing_mismatch')
    base, space = dict(plan['base']), dict(plan['space'])
    if route['initial_engine'] is not None:
        base['engine'] = route['initial_engine']
        space['engine'] = route['engine_options']
    decision = route['selection']
    initial, allowed, check = routing.choose(base, space, decision['mode'], route['probes'])
    index = route['device_index']
    _validate_index(index, check['probe_backends'])
    require(canonical([initial, allowed, check]) ==
            canonical([plan['base'], plan['space'], decision]), 'routing_mismatch')
    require(len(records) == 2 * len(check['probe_backends']), 'missing_probe')
    for i, name in enumerate(check['probe_backends']):
        before, after = records[i * 2:i * 2 + 2]
        refused = route['probes'][name] == {'error': 'unsupported_visibility'}
        require(type(after[1]) is dict and set(after[1]) ==
                {'backend', 'observation', 'elapsed_ns', 'started'} and
                before[0] == 'probe_begin' and
                canonical(before[1]) == canonical(dict(backend=name, device_index=index))
                and after[0] == 'probe_end' and after[1]['backend'] == name
                and canonical(after[1]['observation']) == canonical(route['probes'][name])
                and type(after[1]['elapsed_ns']) is int and after[1]['elapsed_ns'] > 0
                and after[1]['started'] is (not refused), 'probe_mismatch')
    for event in events:
        if event['kind'] != 'after' or event['status'] != 'ok':
            continue
        target = engine(event['config'])
        require(target in check['permitted_backends'], 'unauthorized_backend')
        result = event['result']
        proof = result['details']
        require(proof['executed_backend'] == target, 'backend_mismatch')
        if target != 'cpu':
            probe = route['probes'][target]
            require(probe['device_key'] == proof['device_key'], 'device_mismatch')
            validate_dispatch(event['config'], proof, result['total'])
            if not legacy:
                for key in ('free_device_bytes_before', 'free_device_bytes_after'):
                    reading = proof.get(key)
                    require(type(reading) is int and 0 <= reading <= probe['total_bytes'],
                            'device_memory_mismatch')
            if event['config']['engine'] != 'onnxruntime-cuda':
                # Linear batches run sequentially inside this arm's parent interval.
                require(proof['kernel_elapsed_ns'] <= result['elapsed_ns'],
                        'kernel_elapsed_mismatch')
                if not legacy:
                    require(proof['kernel_total_bytes'] == probe['total_bytes'] and
                            proof['kernel_reserve_bytes'] == probe['reserve_bytes'],
                            'device_memory_mismatch')


def validate_dispatch(config, details, total):
    name = config['engine']
    if name == 'onnxruntime-cuda':
        dispatch = details['dispatch']
        require(type(total) is int and total > 0 and
                type(details['cases']) is int and details['cases'] == total and
                dispatch['dispatch_verified'] is True and dispatch['instrumented'] is True and
                dispatch['backend'] == 'CUDAExecutionProvider' and
                type(dispatch['inference_runs']) is int and
                dispatch['inference_runs'] == details['cases'] and
                type(dispatch['cuda_node_events']) is int and
                dispatch['cuda_node_events'] >= details['cases'], 'missing_dispatch')
    else:
        batch = config.get('batch')
        variant = name.rsplit('-', 1)
        block = int(variant[1]) if len(variant) == 2 and variant[1].isdigit() else None
        counters = ('kernel_dispatches', 'kernel_elapsed_ns',
                    'kernel_free_bytes_before', 'kernel_total_bytes',
                    'kernel_workspace_bytes', 'kernel_reserve_bytes')
        accounting = all(type(details.get(key)) is int and details[key] >= 0
                         for key in counters)
        if accounting:
            free = details['kernel_free_bytes_before']
            total_bytes = details['kernel_total_bytes']
            workspace = details['kernel_workspace_bytes']
            reserve = details['kernel_reserve_bytes']
        require(type(total) is int and total > 0 and type(batch) is int and batch > 0 and
                type(details.get('batch')) is int and details['batch'] == batch and
                details['kernel_backend'] == engine(config) and
                details['kernel_variant'] == name and
                type(block) is int and type(details.get('kernel_block_size')) is int and
                details['kernel_block_size'] == block and
                type(details.get('kernel_dispatches')) is int and
                details['kernel_dispatches'] == (total + batch - 1) // batch and
                details['kernel_synchronized'] is True and
                details['kernel_parity_verified'] is True and accounting and
                reserve >= 768 * 1024 * 1024 and free >= reserve and
                total_bytes >= free and workspace <= total_bytes - reserve and
                (details['kernel_dispatches'] != 1 or free >= reserve + workspace),
                'missing_dispatch')
