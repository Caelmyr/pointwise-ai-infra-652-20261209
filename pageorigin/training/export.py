"""All-or-nothing export of named training scores for inference."""
from dataclasses import dataclass

from pageorigin.contracts import InputError, MAX_SCORE, identifier, integer, row_count
from pageorigin.training.tensors import TrainingRow


@dataclass(frozen=True, slots=True)
class ScoreBatch:
    entries: tuple[tuple[str, int], ...]

    @classmethod
    def from_scores(cls, values):
        if not isinstance(values, dict):
            raise InputError('scores', 'scores must be an object')
        row_count(len(values))
        return cls(tuple((identifier(name, 'score id'), integer(value, -MAX_SCORE, MAX_SCORE, name))
                         for name, value in values.items()))

    @classmethod
    def from_training(cls, records):
        if not isinstance(records, list):
            raise InputError('training', 'training input must be an array')
        row_count(len(records))
        entries = {}
        for record in records:
            row = TrainingRow.from_record(record)
            if row.name in entries:
                raise InputError('duplicate_id', f'duplicate training row {row.name}')
            entries[row.name] = row.score()
        return cls(tuple(entries.items()))

    def names(self):
        return tuple(name for name, _ in self.entries)

    def as_dict(self):
        return dict(self.entries)

    def to_result(self):
        return {'scores': self.as_dict()}


@dataclass(frozen=True, slots=True)
class ExportDifference:
    """Inventory of missing IDs, unknown IDs and disagreeing logits."""
    missing: tuple[str, ...]
    unknown: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def agrees(self):
        return not (self.missing or self.unknown or self.changed)

    def to_result(self):
        return {
            'matches': self.agrees,
            'missing': list(self.missing),
            'unknown': list(self.unknown),
            'changed': list(self.changed),
        }


def compare_export(source, observed):
    """Compare independently generated named source values with an exported batch."""
    actual = ScoreBatch.from_scores(observed).as_dict()
    known = set(source)
    found = set(actual)
    different = tuple(sorted(name for name in known & found if source[name] != actual[name]))
    return ExportDifference(
        missing=tuple(sorted(known - found)),
        unknown=tuple(sorted(found - known)),
        changed=different,
    )
