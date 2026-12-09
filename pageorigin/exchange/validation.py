"""Compare the source and all visible replies without interpreting raw device bytes."""
from dataclasses import dataclass

from pageorigin.contracts import InputError


def reply_ids(reply, field):
    values = reply.get(field)
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise InputError('reply', f'{field} is not a list of row IDs')
    if len(values) != len(set(values)):
        raise InputError('reply', f'{field} contains duplicate row IDs')
    return set(values)


@dataclass(frozen=True, slots=True)
class Readback:
    correct: tuple[str, ...]
    mismatched: tuple[str, ...]
    missing: tuple[str, ...]
    extra: tuple[str, ...]

    @classmethod
    def compare(cls, source, response):
        logits = response.get('logits')
        if not isinstance(logits, dict):
            raise InputError('reply', 'prediction lacks a logits object')
        shared = source.keys() & logits.keys()
        correct = {key for key in shared if type(logits[key]) is int and source[key] == logits[key]}
        return cls(tuple(sorted(correct)), tuple(sorted(shared - correct)),
                   tuple(sorted(source.keys() - logits.keys())), tuple(sorted(logits.keys() - source.keys())))

    @property
    def complete(self):
        return not (self.mismatched or self.missing or self.extra)

    def count_fields(self):
        return {
            'exact_after_release': len(self.correct),
            'inexact_after_release': len(self.mismatched),
            'missing_after_release': len(self.missing),
            'unrequested_after_release': len(self.extra),
        }


def receipt_covers(publication, source):
    adopted = reply_ids(publication, 'adopted')
    held = reply_ids(publication, 'held')
    return not adopted & held and adopted | held == source.keys()


def prediction_covers(response, requested):
    visible = set(response['logits'])
    absent = reply_ids(response, 'missing')
    return not visible & absent and visible | absent == set(requested)


def stable_reader(issued, observed):
    """Use receipt types and values for the externally retained byte."""
    if type(issued.get('code')) is not int or type(issued.get('score')) is not int:
        return False
    if type(observed.get('code')) is not int or type(observed.get('score')) is not int:
        return False
    return observed['code'] == issued['code'] and observed['score'] == issued['score']


def same_view(first, second):
    return all(first.get(part) == second.get(part) for part in ('logits', 'missing', 'winner'))
