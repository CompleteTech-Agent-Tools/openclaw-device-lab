"""Closed profiles. A private manifest chooses data and options, never code."""
from hashlib import sha256
import hmac
from importlib.metadata import PackageNotFoundError, version
import json
import re

from core import canonical, require
import engines
import gguf_adapter as gguf
import model

ADAPTERS = {'device-lab/gguf/1': gguf, 'device-lab/onnx-classifier/1': engines}
LINEAR = 'device-lab/linear/1'
MAX_INPUT = 512 * 1024


def _object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'duplicate_key')
    return obj


def _read_bytes(stream, allowance):
    chunk = stream.read(allowance)
    # Binary streams signal EOF with b''. Other false values cannot establish
    # that a stream is empty, and oversized replies break the read bound.
    require(type(chunk) is bytes and len(chunk) <= allowance, 'manifest_read_invalid')
    return chunk


def read(stream, pin):
    if pin is None:
        terminal = stream.isatty()
        # Only actual booleans distinguish a terminal from a piped stream.
        require(type(terminal) is bool, 'manifest_terminal_invalid')
        if terminal:
            return None
        require(not _read_bytes(stream, 1), 'manifest_pin_required')
        return None
    require(re.fullmatch('[0-9a-f]{64}', pin), 'pin_invalid')
    chunks = []
    size = 0
    while size <= MAX_INPUT:
        allowance = MAX_INPUT + 1 - size
        chunk = _read_bytes(stream, allowance)
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    require(size <= MAX_INPUT, 'manifest_mismatch')
    raw = b''.join(chunks)
    require(hmac.compare_digest(sha256(raw).hexdigest(), pin), 'manifest_mismatch')
    data = json.loads(raw.decode('utf-8'), object_pairs_hook=_object)
    require(type(data) is dict and len(canonical(data)) <= MAX_INPUT, 'invalid_manifest')
    return data


def name(profile):
    if profile is None:
        return 'generated-classifier/1'
    require(type(profile) is dict and type(profile.get('schema')) is str and
            (profile['schema'] == LINEAR or profile['schema'] in ADAPTERS), 'unknown_schema')
    return profile['schema']


def versions(profile):
    """Record operator-provisioned distribution versions without importing runtimes."""
    workload = name(profile)
    if workload == 'device-lab/gguf/1':
        packages = ['llama-cpp-python']
    elif workload == 'device-lab/onnx-classifier/1':
        packages = ['numpy', 'onnx', *('onnxruntime-gpu' if engine == 'onnxruntime-cuda'
                                      else engine for engine in profile['space']['engine'])]
    else:
        return {}
    found = {}
    for package in packages:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = None
    return found


def plan(profile, *, cuda, rocm=False):
    if profile is None:
        return model.plan(cuda=cuda, rocm=rocm)
    if name(profile) == LINEAR:
        return model.private_plan(profile, cuda=cuda, rocm=rocm)
    return ADAPTERS[name(profile)].plan(profile)


def measure(profile, config, split, seed):
    if profile is None:
        return model.measure(config, split, seed)
    if name(profile) == LINEAR:
        return model.private_measure(profile, config, split, seed)
    return ADAPTERS[name(profile)].measure(profile, config, split, seed)
