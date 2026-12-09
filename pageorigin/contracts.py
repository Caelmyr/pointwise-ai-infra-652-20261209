"""Limits shared by the CLI and separately usable domain packages."""
import re

MAX_ROWS = 4096
MAX_FEATURES = 64
MAX_TOKEN = 32768
MAX_SCORE = MAX_FEATURES * MAX_TOKEN * MAX_TOKEN
MAX_COMMAND_BYTES = 32 << 20
CODE_MAX = 255
BOOT_ORIGIN = -128
IDENTIFIER = re.compile(r'[A-Za-z0-9_.-]{1,64}\Z')


class InputError(ValueError):
    def __init__(self, tag, message):
        super().__init__(message)
        self.tag = tag


def identifier(value, field):
    if not isinstance(value, str) or IDENTIFIER.fullmatch(value) is None:
        raise InputError('identifier', f'{field} must be an ASCII identifier of 1 to 64 characters')
    return value


def integer(value, minimum, maximum, field):
    if type(value) is not int or not minimum <= value <= maximum:
        raise InputError('integer', f'{field} must be an integer in [{minimum}, {maximum}]')
    return value


def object_fields(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise InputError('fields', f'expected fields: {", ".join(expected)}')
    return value


def row_count(size):
    if not 0 < size <= MAX_ROWS:
        raise InputError('batch_size', f'batches contain 1 to {MAX_ROWS} rows')
