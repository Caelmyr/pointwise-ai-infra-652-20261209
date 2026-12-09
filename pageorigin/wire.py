"""Bound and validate UTF-8 command framing while keeping the session usable."""
import json

from pageorigin.contracts import InputError, MAX_COMMAND_BYTES


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError('json_duplicate', f'duplicate JSON key {key}')
        result[key] = value
    return result


def _reject_constant(value):
    raise InputError('json', f'invalid JSON constant {value}')


def decode(content):
    try:
        return json.loads(content.decode('utf-8'), object_pairs_hook=_unique_pairs,
                          parse_constant=_reject_constant)
    except InputError:
        raise
    except (ValueError, RecursionError) as error:
        raise InputError('json', 'invalid UTF-8 JSON object or array') from error


def encode(result):
    return json.dumps(result, sort_keys=True, separators=(',', ':'), ensure_ascii=True) + '\n'


def commands(reader):
    while raw := reader.readline(MAX_COMMAND_BYTES + 1):
        if len(raw) <= MAX_COMMAND_BYTES:
            yield raw
            continue
        while raw and not raw.endswith(b'\n'):
            raw = reader.readline(65536)
        yield None


def read_training(reader):
    raw = reader.read(MAX_COMMAND_BYTES + 1)
    if len(raw) > MAX_COMMAND_BYTES:
        raise InputError('input_size', 'training request exceeds byte limit')
    return decode(raw)


def error_result(error):
    return {'error': error.tag, 'message': str(error)}
