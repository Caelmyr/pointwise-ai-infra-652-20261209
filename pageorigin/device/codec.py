"""The device's unsigned byte encoding and signed descriptor header."""
from dataclasses import dataclass
import struct

from pageorigin.contracts import BOOT_ORIGIN, CODE_MAX, MAX_SCORE

HEADER = struct.Struct('<q')


@dataclass(frozen=True, slots=True)
class Descriptor:
    origin: int = BOOT_ORIGIN

    def __post_init__(self):
        if type(self.origin) is not int or not -MAX_SCORE - CODE_MAX <= self.origin <= MAX_SCORE:
            raise ValueError('origin outside device range')

    def decode(self, code):
        if not 0 <= code <= CODE_MAX:
            raise ValueError('invalid device code')
        return self.origin + code

    def can_encode(self, score):
        return 0 <= score - self.origin <= CODE_MAX

    def encode_exact(self, score):
        if not self.can_encode(score):
            raise ValueError('score outside device range')
        return score - self.origin

    def encode_clamped(self, score):
        return min(CODE_MAX, max(0, score - self.origin))

    def to_bytes(self):
        return HEADER.pack(self.origin)

    @classmethod
    def from_buffer(cls, contents):
        if len(contents) < HEADER.size:
            raise ValueError('truncated device descriptor')
        return cls(HEADER.unpack_from(contents)[0])
