"""Signed feature/weight vectors and exact integer dot products."""
from dataclasses import dataclass

from pageorigin.contracts import InputError, MAX_FEATURES, MAX_TOKEN, identifier, integer, object_fields


def vector(value, field):
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_FEATURES:
        raise InputError('vector', f'{field} requires 1 to {MAX_FEATURES} entries')
    return tuple(integer(item, -MAX_TOKEN, MAX_TOKEN - 1, f'{field}[{i}]')
                 for i, item in enumerate(value))


@dataclass(frozen=True, slots=True)
class TrainingRow:
    name: str
    features: tuple[int, ...]
    weights: tuple[int, ...]

    @classmethod
    def from_record(cls, record):
        row = object_fields(record, ('id', 'features', 'weights'))
        name = identifier(row['id'], 'id')
        features = vector(row['features'], 'features')
        weights = vector(row['weights'], 'weights')
        if len(features) != len(weights):
            raise InputError('shape', f'vector lengths differ for {name}')
        return cls(name, features, weights)

    def score(self):
        return sum(feature * weight for feature, weight in zip(self.features, self.weights, strict=True))

    def as_record(self):
        return {'id': self.name, 'features': list(self.features), 'weights': list(self.weights)}
