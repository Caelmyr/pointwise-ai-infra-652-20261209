"""Serve actual decoded device values in a stable prediction response."""
from dataclasses import dataclass

from pageorigin.contracts import InputError, identifier


@dataclass(frozen=True, slots=True)
class Prediction:
    logits: dict[str, int]
    missing: tuple[str, ...]

    @classmethod
    def from_page(cls, image, rows):
        if not isinstance(rows, list):
            raise InputError('query', 'rows must be an array')
        requested = {identifier(name, 'query row') for name in rows}
        logits = {name: image.score(name) for name in requested if image.contains(name)}
        return cls(logits, tuple(sorted(requested - logits.keys())))

    def winner(self):
        if not self.logits:
            return None
        return min(self.logits, key=lambda row: (-self.logits[row], row))

    def to_result(self):
        return {'logits': self.logits, 'missing': list(self.missing), 'winner': self.winner()}
