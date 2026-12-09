"""The source logits collected between ordered publication barriers."""
from pageorigin.contracts import InputError
from pageorigin.training import ScoreBatch


class Inbox:
    def __init__(self):
        self._scores = {}

    def stage(self, scores, visible):
        batch = ScoreBatch.from_scores(scores)
        for row, _ in batch.entries:
            if row in self._scores or visible.contains(row):
                raise InputError('duplicate_row', f'row {row} is already staged or visible')
        self._scores.update(batch.entries)
        return {'staged': sorted(batch.names())}

    def entries(self):
        return tuple(self._scores.items())

    def pending_names(self):
        return sorted(self._scores)

    def acknowledge(self, names):
        for name in names:
            del self._scores[name]


class Publication:
    """A receipt partitions the previous staged IDs at the actual install barrier."""
    def __init__(self, inbox, adopted, replacement):
        self._inbox = inbox
        self._adopted = tuple(sorted(adopted))
        self._replacement = replacement
        self._held = self._validate_partition()

    def _validate_partition(self):
        pending = set(self._inbox.pending_names())
        adopted = set(self._adopted)
        if len(adopted) != len(self._adopted):
            raise ValueError('publication repeats an adopted row ID')
        if not adopted.issubset(pending):
            raise ValueError('publication adopted an unstaged row')
        if adopted and self._replacement is None:
            raise ValueError('published rows require a device replacement')
        if self._replacement is not None and any(not self._replacement.contains(name) for name in adopted):
            raise ValueError('adopted rows are missing from the replacement page')
        held = pending - adopted
        if self._replacement is not None and any(self._replacement.contains(name) for name in held):
            raise ValueError('held rows are visible in the replacement page')
        return tuple(sorted(held))

    def install(self, device):
        if self._replacement is not None:
            device.install(self._replacement)
        self._inbox.acknowledge(self._adopted)
        return {'adopted': list(self._adopted), 'held': list(self._held)}
