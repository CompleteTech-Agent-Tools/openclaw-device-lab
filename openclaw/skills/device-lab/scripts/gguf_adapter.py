"""Operator-supplied, CPU-only GGUF next-token benchmark.

No model is opened by plan().  Cases contain UTF-8 prompts and integer token IDs;
expected IDs must come from the operator's pinned tokenizer, not this benchmark.
"""
import copy
import hashlib
import json
import math
import numbers
import os
import re
import stat
from collections.abc import Mapping


class GGUFError(ValueError):
    """A safe, fixed error code suitable for crossing the worker boundary."""


def _need(condition, code='invalid_manifest'):
    if not condition:
        raise GGUFError(code)


def _keys(value, keys):
    return type(value) is dict and set(value) == set(keys)


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _readback_integer(value, expected):
    """Accept an integer readback only when it is an actual integer value."""
    return type(value) is int and value == expected


def _readback_mmap(value, expected):
    """llama.cpp exposes mmap as bool in some versions and 0/1 in others."""
    if type(value) is bool:
        return value is expected
    return type(value) is int and value in (0, 1) and value == int(expected)


def _config_value(key, value, variants):
    if key == 'variant':
        return type(value) is str and value in variants
    if key == 'use_mmap':
        return type(value) is bool
    return _integer(value, 1, {'n_ctx': 131072, 'n_batch': 131072,
                               'n_threads': 1024}[key])


def _validate(manifest):
    _need(_keys(manifest, ('schema', 'model', 'base', 'space', 'cases')))
    _need(manifest['schema'] == 'device-lab/gguf/1')
    model = manifest['model']
    _need(_keys(model, ('family', 'revision', 'tokenizer', 'variants')))
    for key in ('family', 'revision', 'tokenizer'):
        _need(type(model[key]) is str and 0 < len(model[key]) <= 256)
    variants = model['variants']
    _need(type(variants) is list and 0 < len(variants) <= 64)
    names, digests, file_types = set(), set(), set()
    for variant in variants:
        _need(_keys(variant, ('id', 'path', 'sha256', 'file_type')))
        name, path, digest = variant['id'], variant['path'], variant['sha256']
        _need(type(name) is str and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', name) is not None and name not in names)
        names.add(name)
        _need(type(path) is str and os.path.isabs(path) and '\x00' not in path and path.lower().endswith('.gguf'))
        _need(re.search(r'-\d{5}-of-\d{5}\.gguf$', path, re.I) is None)
        _need(type(digest) is str and re.fullmatch(r'[0-9a-f]{64}', digest) is not None)
        _need(_integer(variant['file_type'], 0, 100000))
        _need(digest not in digests and variant['file_type'] not in file_types)
        digests.add(digest)
        file_types.add(variant['file_type'])
    config_keys = ('variant', 'n_ctx', 'n_batch', 'n_threads', 'use_mmap')
    base, space = manifest['base'], manifest['space']
    _need(_keys(base, config_keys) and type(space) is dict and set(space) <= set(config_keys))
    for key in config_keys:
        _need(_config_value(key, base[key], names))
    for key, values in space.items():
        _need(type(values) is list and 0 < len(values) <= 32)
        _need(all(_config_value(key, value, names) for value in values))
        _need(len({(type(value), value) for value in values}) == len(values))
        _need(base[key] in values or len(values) < 32)
    _need(base['n_batch'] <= base['n_ctx'])
    cases = manifest['cases']
    _need(type(cases) is dict and 'baseline' in cases and 'dev' in cases)
    seen = set()
    for group, entries in cases.items():
        _need(type(group) is str and (group in ('baseline', 'dev') or re.fullmatch(r'confirm-[1-9][0-9]*', group) is not None))
        _need(type(entries) is list and 0 < len(entries) <= 10000)
        local = set()
        for case in entries:
            _need(_keys(case, ('prompt', 'expected_token')))
            prompt = case['prompt']
            _need(type(prompt) is str and 0 < len(prompt) <= 65536)
            try:
                encoded = prompt.encode('utf-8')
            except UnicodeEncodeError:
                raise GGUFError('invalid_manifest') from None
            _need(len(encoded) <= 65536 and _integer(case['expected_token'], 0, 2**31 - 1))
            _need(prompt not in local)
            local.add(prompt)
        _need(not seen.intersection(local))
        seen.update(local)
    return {variant['id']: variant for variant in variants}


def plan(manifest):
    """Validate a manifest without opening a model; return independent config copies."""
    _validate(manifest)
    base = dict(manifest['base'])
    space = {}
    for key, value in base.items():
        values = list(manifest['space'].get(key, []))
        if value not in values:
            values.insert(0, value)
        space[key] = values
    return base, space


def _verify_file(path, expected):
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    chunk_size = 1024 * 1024
    try:
        fd = os.open(path, flags)
        try:
            before = os.fstat(fd)
            _need(stat.S_ISREG(before.st_mode), 'invalid_artifact')
            expected_size = before.st_size
            _need(type(expected_size) is int and expected_size >= 0, 'invalid_artifact')
            digest = hashlib.sha256()
            consumed = 0
            with os.fdopen(fd, 'rb', closefd=False) as source:
                while consumed < expected_size:
                    to_read = min(chunk_size, expected_size - consumed)
                    chunk = source.read(to_read)
                    _need(type(chunk) is bytes, 'invalid_artifact')
                    if not chunk:
                        raise GGUFError('artifact_changed')
                    _need(len(chunk) <= to_read, 'artifact_changed')
                    digest.update(chunk)
                    consumed += len(chunk)
                trailing = source.read(1)
                _need(type(trailing) is bytes, 'invalid_artifact')
                _need(trailing == b'', 'artifact_changed')
            after = os.fstat(fd)
            current = os.stat(path, follow_symlinks=False)
            identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            _need(identity(before) == identity(after) == identity(current), 'artifact_changed')
            _need(consumed == expected_size, 'artifact_changed')
            _need(digest.hexdigest() == expected, 'sha256_mismatch')
            return identity(after)
        finally:
            os.close(fd)
    except GGUFError:
        raise
    except (OSError, ValueError):
        raise GGUFError('invalid_artifact') from None


def _check_file_identity(path, expected):
    """Confirm that a previously verified artifact still names the same file."""
    try:
        current = os.stat(path, follow_symlinks=False)
    except (OSError, ValueError):
        raise GGUFError('artifact_changed') from None
    _need(stat.S_ISREG(current.st_mode), 'artifact_changed')
    identity = (current.st_dev, current.st_ino, current.st_size,
                current.st_mtime_ns, current.st_ctime_ns)
    _need(identity == expected, 'artifact_changed')


def _effective_cases(model, groups, split, context):
    """Check actual model inputs before scoring any one group."""
    seen, selected = set(), []
    vocab = _check_vocabulary(model)
    for group, rows in groups.items():
        for case in rows:
            ids = model.tokenize(case['prompt'].encode('utf-8'), add_bos=True, special=False)
            _check_vocabulary(model, vocab)
            _need(type(ids) is list and 0 < len(ids) < context, 'context_exceeded')
            _need(all(_integer(token, 0, vocab - 1) for token in ids)
                  and case['expected_token'] < vocab, 'invalid_case')
            sequence = tuple(ids)
            _need(sequence not in seen, 'duplicate_token_sequence')
            seen.add(sequence)
            if group == split:
                selected.append((sequence, case['expected_token']))
    return selected, vocab


def _check_vocabulary(model, expected=None):
    """Keep all token IDs and score rows bound to the initial runtime vocabulary."""
    try:
        vocab = model.n_vocab()
    except Exception:
        raise GGUFError('invalid_vocabulary') from None
    _need(_integer(vocab, 1, 2**31 - 1) and (expected is None or vocab == expected),
          'invalid_vocabulary')
    return vocab


def _validate_effective_options(model, config):
    """Recheck live llama.cpp option readbacks at each scoring boundary."""
    mp, cp = model.model_params, model.context_params
    _need(_readback_integer(model.n_ctx(), config['n_ctx'])
          and _readback_integer(model.n_batch, config['n_batch'])
          and _readback_integer(cp.n_ctx, config['n_ctx'])
          and _readback_integer(cp.n_batch, config['n_batch'])
          and _readback_integer(cp.n_threads, config['n_threads'])
          and _readback_integer(cp.n_threads_batch, config['n_threads'])
          and _readback_integer(mp.n_gpu_layers, 0)
          and _readback_mmap(mp.use_mmap, config['use_mmap']), 'unsupported_options')


def _check_runtime_version(module, expected):
    """Keep reported runtime identity bound to the loaded module throughout use."""
    try:
        version = getattr(module, '__version__', None)
    except Exception:
        version = None
    _need(type(version) is str and re.fullmatch(r'[A-Za-z0-9.+_-]{1,64}', version) is not None
          and version == expected, 'unsupported_runtime')


def measure(manifest, config, split, seed):
    # Runtime callbacks are outside this module's control. Freeze the complete
    # validated input before importing or invoking any of them so later
    # mutations of caller-owned dictionaries cannot alter grading or evidence.
    _validate(manifest)
    manifest = copy.deepcopy(manifest)
    variants = _validate(manifest)
    base, space = manifest['base'], manifest['space']
    _need(_keys(config, base), 'invalid_config')
    config = dict(config)
    for key, value in config.items():
        allowed = [base[key], *space.get(key, [])]
        _need(any(type(value) is type(v) and value == v for v in allowed), 'invalid_config')
    _need(config['n_batch'] <= config['n_ctx'], 'invalid_config')
    _need(type(split) is str and split in manifest['cases'], 'invalid_split')
    _need(_integer(seed, 0, 2**32 - 1), 'invalid_seed')
    try:
        allowed_cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        raise GGUFError('affinity_unavailable') from None
    _need(0 < config['n_threads'] <= allowed_cpus, 'oversubscribed')
    variant = variants[config['variant']]
    identity = _verify_file(variant['path'], variant['sha256'])
    try:
        import llama_cpp
        Llama = llama_cpp.Llama
    except (ImportError, AttributeError):
        raise GGUFError('llama_cpp_unavailable') from None
    version = getattr(llama_cpp, '__version__', None)
    _need(type(version) is str and re.fullmatch(r'[A-Za-z0-9.+_-]{1,64}', version) is not None, 'unsupported_runtime')
    model = None
    result = None
    try:
        model = Llama(model_path=variant['path'], n_gpu_layers=0,
                      n_ctx=config['n_ctx'], n_batch=config['n_batch'],
                      n_threads=config['n_threads'], n_threads_batch=config['n_threads'],
                      use_mmap=config['use_mmap'], seed=seed, verbose=False)
        _check_runtime_version(llama_cpp, version)
        _check_file_identity(variant['path'], identity)
        md = model.metadata
        expected = {'general.architecture': manifest['model']['family'],
                    'general.version': manifest['model']['revision'],
                    'tokenizer.ggml.model': manifest['model']['tokenizer'],
                    'general.file_type': str(variant['file_type'])}
        _need(type(md) is dict and all(md.get(k) == v for k, v in expected.items()), 'metadata_mismatch')
        _need(md.get('split.count', '1') == '1', 'unsupported_artifact')
        _validate_effective_options(model, config)
        data, vocab = _effective_cases(model, manifest['cases'], split, config['n_ctx'])
        _check_runtime_version(llama_cpp, version)
        # Tokenizers can mutate or replace the path after the constructor check.
        _check_file_identity(variant['path'], identity)
        _validate_effective_options(model, config)
        case_digest = hashlib.sha256(json.dumps(data, separators=(',', ':')).encode('ascii')).hexdigest()
        correct = 0
        for tokens, expected_token in data:
            model.reset()
            _check_runtime_version(llama_cpp, version)
            _check_vocabulary(model, vocab)
            _validate_effective_options(model, config)
            _need(_readback_integer(model.n_tokens, 0), 'unsupported_options')
            _check_runtime_version(llama_cpp, version)
            _check_vocabulary(model, vocab)
            model.eval(list(tokens))
            _check_runtime_version(llama_cpp, version)
            _check_vocabulary(model, vocab)
            _validate_effective_options(model, config)
            _need(_readback_integer(model.n_tokens, len(tokens)), 'unsupported_options')
            _check_vocabulary(model, vocab)
            try:
                score_rows = model.scores
                row_index = len(tokens) - 1
                # The outer scores object must use numeric positions for token
                # rows. Capacity-sized buffers are valid, so only require the
                # actual final prompt position to exist.
                _need(not isinstance(score_rows, (str, bytes, bytearray, Mapping)),
                      'unsupported_options')
                _need(len(score_rows) > row_index, 'unsupported_options')
                scores = score_rows[row_index]
                _need(not isinstance(scores, (str, bytes, bytearray, Mapping)),
                      'unsupported_options')
                _need(len(scores) == vocab, 'unsupported_options')
                numeric_scores = []
                # A logits row is meaningful only when each vocabulary token has
                # a stable integer position.  Iteration alone is insufficient:
                # sets (and other sized iterables) can have vocab entries but no
                # token-index ordering.
                for token_index in range(vocab):
                    score = scores[token_index]
                    _need(isinstance(score, numbers.Real) and not isinstance(score, bool), 'unsupported_options')
                    value = float(score)
                    _need(math.isfinite(value), 'unsupported_options')
                    numeric_scores.append(value)
            except GGUFError:
                raise
            except Exception:
                raise GGUFError('unsupported_options') from None
            finally:
                # Row lookup and scalar conversion can both change the vocabulary,
                # including when the new row width fails validation.
                _check_vocabulary(model, vocab)
            _need(len(numeric_scores) == vocab, 'unsupported_options')
            best = max(numeric_scores)
            winners = [i for i, score in enumerate(numeric_scores) if score == best]
            correct += len(winners) == 1 and winners[0] == expected_token
        result = {'correct': correct, 'total': len(manifest['cases'][split]),
                  'effective': dict(config), 'case_digest': case_digest,
                  'details': {'cpu_only': True, 'greedy': True, 'runtime_version': version,
                              'model_sha256': variant['sha256'], 'file_type': variant['file_type']}}
    except GGUFError:
        raise
    except Exception:
        raise GGUFError('inference_failed') from None
    finally:
        if model is not None:
            try:
                model.close()
            except Exception:
                raise GGUFError('close_failed') from None
    # Run after close so mutations made during teardown cannot escape in a
    # successful measurement. This branch runs only when inference succeeded.
    _check_file_identity(variant['path'], identity)
    _check_runtime_version(llama_cpp, version)
    return result
