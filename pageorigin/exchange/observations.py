"""Measure an actual source-to-inference observation, including retries."""
from dataclasses import dataclass
import subprocess

from pageorigin.exchange.channel import ChannelError, SessionChannel, command
from pageorigin.exchange.validation import Readback, prediction_covers, receipt_covers, same_view, stable_reader
from pageorigin.training import compare_export
from pageorigin.wire import decode, encode


@dataclass(frozen=True, slots=True)
class Exchange:
    request: dict
    reply: dict

    def as_dict(self):
        return {'request': self.request, 'reply': self.reply}


def train(records):
    try:
        completed = subprocess.run(command('score'), input=encode(records).encode('ascii'),
                                   stdout=subprocess.PIPE, timeout=10, check=True)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
        raise ChannelError('training export did not complete') from error
    reply = decode(completed.stdout)
    if not isinstance(reply, dict) or not isinstance(reply.get('scores'), dict):
        raise ChannelError('training export is missing its scores')
    return reply['scores']


class Observations:
    def __init__(self, channel):
        self.channel = channel
        self.exchanges = []

    def record(self, action, **fields):
        request = {'op': action, **fields}
        reply = self.channel.call(request)
        self.exchanges.append(Exchange(request, reply))
        if 'error' in reply:
            raise ChannelError(f'{action} failed: {reply["error"]}')
        return reply

    def stage(self, scores):
        staged = self.record('adopt-scores', scores=scores)
        if staged.get('staged') != sorted(scores):
            raise ChannelError('server did not acknowledge the score export')

    def publish(self):
        reply = self.record('publish')
        if not all(isinstance(reply.get(field), list) for field in ('adopted', 'held')):
            raise ChannelError('server returned an incomplete publication receipt')
        return reply

    def predict(self, names):
        reply = self.record('predict', rows=list(names))
        if not isinstance(reply.get('logits'), dict) or not isinstance(reply.get('missing'), list):
            raise ChannelError('server returned an incomplete prediction')
        return reply


def observe(records, source_scores):
    scores = train(records)
    source_comparison = compare_export(source_scores, scores)
    if not source_comparison.agrees:
        raise ChannelError(f'training export disagrees with the source: {source_comparison.to_result()}')
    with SessionChannel() as channel:
        observed = Observations(channel)
        observed.stage({'live': 0})
        observed.publish()
        observed.stage(scores)
        issued = observed.record('attach', row='live', reader='resident-reader')
        before = observed.publish()
        prediction = observed.predict(('live', *scores))
        attached = observed.record('read-attached', reader='resident-reader')
        observed.record('release', reader='resident-reader')
        after = observed.publish()
        completed = observed.predict(('live', *scores))
        replay = observed.publish()
        reread = observed.predict(scores)
    audited = Readback.compare({'live': 0, **scores}, completed)
    counts = audited.count_fields()
    counts['exact_after_release'] -= 'live' in audited.correct
    summary = {
        'training_rows': len(scores), **counts, 'held_before_release': len(before['held']),
        'adopted_after_release': len(after['adopted']),
        'first_receipt_covers_source': receipt_covers(before, scores),
        'query_covers_request': prediction_covers(completed, ('live', *scores)),
        'reader_stable': attached.get('row') == 'live' and stable_reader(issued, attached),
        'fully_replayed': same_view(reread, {'logits': scores, 'missing': [],
                                             'winner': min(scores, key=lambda row: (-scores[row], row))})
                           and not replay['adopted'] and not replay['held'],
        'visible_before_release': len(prediction['logits']), 'complete_visible': len(completed['logits']),
    }
    return summary, observed.exchanges
