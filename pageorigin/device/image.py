"""Immutable device memory. Row identities are host-side slot metadata."""
from dataclasses import dataclass, field
from types import MappingProxyType

from pageorigin.device.codec import Descriptor, HEADER


@dataclass(frozen=True, slots=True)
class PageImage:
    contents: bytes
    names: tuple[str, ...]
    descriptor: Descriptor = field(init=False)
    slots: MappingProxyType = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.contents, bytes) or len(self.contents) != HEADER.size + len(self.names):
            raise ValueError('device page and row directory differ in length')
        if len(set(self.names)) != len(self.names):
            raise ValueError('device page contains duplicate row IDs')
        object.__setattr__(self, 'descriptor', Descriptor.from_buffer(self.contents))
        object.__setattr__(self, 'slots', MappingProxyType({name: i for i, name in enumerate(self.names)}))

    @classmethod
    def empty(cls):
        return cls(Descriptor().to_bytes(), ())

    def contains(self, name):
        return name in self.slots

    def code(self, name):
        return self.contents[HEADER.size + self.slots[name]]

    def score(self, name):
        return self.descriptor.decode(self.code(name))

    def scores(self):
        return dict(zip(self.names, (self.descriptor.decode(code) for code in memoryview(self.contents)[HEADER.size:]), strict=True))

    def append_clamped(self, entries):
        names = list(self.names)
        contents = bytearray(self.contents)
        for name, score in entries:
            names.append(name)
            contents.append(self.descriptor.encode_clamped(score))
        return PageImage(bytes(contents), tuple(names))

    @classmethod
    def build(cls, origin, entries):
        """Pack rows whose scores are all exactly representable under one origin."""
        descriptor = Descriptor(origin)
        names = tuple(name for name, _ in entries)
        contents = bytearray(descriptor.to_bytes())
        contents.extend(descriptor.encode_exact(score) for _, score in entries)
        return cls(bytes(contents), names)
