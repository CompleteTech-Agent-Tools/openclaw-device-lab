"""One disposable inference arm. Only system_tuning.run_worker launches this."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import system_tuning as system


def measure(payload):
    import resource
    from core import Invalid, digest, require
    import admission
    import kernels
    import profiles
    from tune import build_digest
    require(payload['build'] == build_digest(), 'build_changed')
    require(digest(system.parent_state()) == payload['controls'], 'control_drift')
    target = payload['backend']
    common = {'controls', 'build', 'backend', 'device_index', 'kind'}
    if payload['kind'] == 'probe':
        require(set(payload) == common and target in ('cuda', 'rocm'), 'invalid_probe')
        result = {'probe': kernels.probe(target)}
        require(payload['build'] == build_digest(), 'build_changed')
        return result
    require(payload['kind'] == 'arm' and set(payload) == common | {
        'config', 'split', 'seed', 'device_key', 'profile', 'binding',
        'runtimes'}, 'invalid_request')
    binding = payload['binding']
    require(digest(payload['profile']) == binding, 'manifest_drift')
    require(profiles.versions(payload['profile']) == payload['runtimes'], 'runtime_drift')
    config, split, seed = payload['config'], payload['split'], payload['seed']
    controls, _ = system.control_space()
    settings = {k: config[k] for k in controls}
    profile = {k: v for k, v in config.items() if k not in controls}
    require(target == admission.engine(profile), 'backend_mismatch')
    if target == 'cpu':
        require(payload['device_index'] is None and payload['device_key'] is None,
                'invalid_device_selection')
    observed = system.apply_controls(settings)
    if target != 'cpu':
        before = kernels.probe(target)
        require(before['device_key'] == payload['device_key'], 'device_changed')
    result = profiles.measure(payload['profile'], profile, split, seed)
    result['details']['executed_backend'] = target
    if target != 'cpu':
        final = kernels.probe(target)
        require(final['device_key'] == before['device_key'], 'device_changed')
        admission.validate_dispatch(profile, result['details'], result['total'])
        result['details'].update(device_key=final['device_key'],
                                 free_device_bytes_before=before['free_bytes'],
                                 free_device_bytes_after=final['free_bytes'])
    # Check for runtime-induced drift even when the calculation was correct.
    after = system.parent_state()
    require(observed == {**settings, **after}, 'control_drift')
    require(profiles.versions(payload['profile']) == payload['runtimes'], 'runtime_drift')
    result['effective'].update(settings)
    result['details']['controls_sha256'] = digest(observed)
    result['peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    require(payload['build'] == build_digest(), 'build_changed')
    # The adapter and version lookups share the mutable manifest. Check it last.
    try:
        final_binding = digest(payload['profile'])
    except Invalid:
        raise Invalid('manifest_drift') from None
    require(final_binding == binding, 'manifest_drift')
    return result


def main():
    if (os.geteuid() == 0 or sys.platform != 'linux' or not sys.flags.isolated
            or not sys.flags.dont_write_bytecode or len(sys.argv) != 1):
        return 2
    system.guard_parent()
    from core import canonical, Invalid
    from kernels import KernelError
    from engines import EngineError
    from gguf_adapter import GGUFError

    try:
        raw = sys.stdin.buffer.read(1048577)
        if len(raw) > 1048576:
            return 2
        result = measure(system._worker_json(raw))
    except (KernelError, EngineError, GGUFError, Invalid) as exc:
        result = {'error': str(exc)}
    except MemoryError:
        result = {'error': 'worker_memory_limit'}
    except Exception:
        result = {'error': 'measurement_failed'}
    reply = canonical(result) + b'\n'
    try:
        offset = 0
        while offset < len(reply):
            written = sys.stdout.buffer.write(reply[offset:])
            if type(written) is not int or written <= 0 or written > len(reply) - offset:
                return 2
            offset += written
        sys.stdout.buffer.flush()
    except Exception:
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
