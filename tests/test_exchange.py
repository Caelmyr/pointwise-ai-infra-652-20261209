import io
import json
import subprocess
import unittest
from unittest.mock import patch

from pageorigin.cli import serve
from pageorigin.contracts import InputError
from pageorigin.exchange.channel import ChannelError, SessionChannel, command
from pageorigin.exchange.observations import Observations, train
from pageorigin.exchange.validation import Readback, prediction_covers, receipt_covers, reply_ids
from pageorigin.wire import decode, encode


class TestExchange(unittest.TestCase):
    def test_open_channel_has_replies_before_eof(self):
        with SessionChannel() as channel:
            observed = Observations(channel)
            observed.stage({'a': -10, 'b': 19})
            self.assertEqual(observed.publish(), {'adopted': ['a', 'b'], 'held': []})
            self.assertEqual(observed.predict(['a', 'b'])['winner'], 'b')
            self.assertEqual(observed.record('attach', row='a', reader='one')['score'], -10)
            self.assertEqual(observed.record('read-attached', reader='one')['score'], -10)
            self.assertEqual(observed.record('release', reader='one'), {'released': 'one'})
        self.assertEqual(len(observed.exchanges), 6)
        self.assertEqual(observed.exchanges[-1].as_dict()['request'], {'op': 'release', 'reader': 'one'})

    def test_training_child_and_inference_child_export(self):
        source = [{'id': 'a', 'features': [3, -2], 'weights': [-2, 5]},
                  {'id': 'b', 'features': [7], 'weights': [2]}]
        scores = train(source)
        self.assertEqual(scores, {'a': -16, 'b': 14})
        with SessionChannel() as channel:
            observed = Observations(channel)
            observed.stage(scores)
            self.assertEqual(observed.publish()['adopted'], ['a', 'b'])
            self.assertEqual(observed.predict(scores)['logits'], scores)
        with self.assertRaises(ChannelError):
            train([source[0], source[0]])

    def test_ack_and_prediction_partition(self):
        source = {'live': 0, 'a': -19, 'b': 12}
        self.assertTrue(receipt_covers({'adopted': ['live'], 'held': ['a', 'b']}, source))
        self.assertFalse(receipt_covers({'adopted': ['live', 'b'], 'held': ['a', 'b']}, source))
        self.assertFalse(receipt_covers({'adopted': ['live'], 'held': []}, source))
        prediction = {'logits': {'a': -19, 'b': 99, 'else': 5}, 'missing': ['live']}
        audit = Readback.compare(source, prediction)
        self.assertEqual(audit.correct, ('a',))
        self.assertEqual(audit.mismatched, ('b',))
        self.assertEqual(audit.extra, ('else',))
        self.assertEqual(audit.missing, ('live',))
        self.assertFalse(audit.complete)
        self.assertFalse(prediction_covers(prediction, source))
        self.assertTrue(Readback.compare(source, {'logits': source}).complete)

    def test_duplicate_and_false_reply_ids_rejected(self):
        for value in (None, {}, ['a', 'a'], ['b', False], 'a'):
            with self.subTest(value=value):
                with self.assertRaises(InputError):
                    reply_ids({'staged': value}, 'staged')
        audit = Readback.compare({'truth': 1}, {'logits': {'truth': True}})
        self.assertEqual(audit.mismatched, ('truth',))

    def test_reject_ambiguous_JSON_without_losing_session(self):
        # TRAP-55: fragmented or rejected input must not update later commands.
        malformed = b'{"op":"adopt-scores","scores":{"keep":2,"keep":4}}\n'
        incoming = io.BytesIO(malformed + b'{"op":"adopt-scores","scores":{"next":3}}\n'
                              b'{"op":"publish"}\n{"op":"predict","rows":["keep","next"]}\n')
        reply = io.StringIO()
        self.assertEqual(serve(incoming, reply), 0)
        errors, staged, published, predicted = map(json.loads, reply.getvalue().splitlines())
        self.assertEqual(errors['error'], 'json_duplicate')
        self.assertEqual(staged['staged'], ['next'])
        self.assertEqual(published['adopted'], ['next'])
        self.assertEqual(predicted['logits'], {'next': 3})
        self.assertEqual(predicted['missing'], ['keep'])

    def test_oversize_line_recovers_and_chunk_drain_stops_at_newline(self):
        target = io.StringIO()
        incoming = io.BytesIO(b'x' * 140000 + b'\n{"op":"publish"}')
        with patch('pageorigin.wire.MAX_COMMAND_BYTES', 24):
            serve(incoming, target)
        first, second = map(json.loads, target.getvalue().splitlines())
        self.assertEqual(first['error'], 'input_size')
        self.assertEqual(second, {'adopted': [], 'held': []})

    def test_invalid_data_forms_remain_errors(self):
        for raw in (b'\xff', b'NaN', b'Infinity', b'[1,]', b'{' + b'[' * 10000):
            with self.subTest(start=raw[:40]):
                with self.assertRaises(InputError):
                    decode(raw)
        self.assertEqual(decode(encode({'t': [2, -5, None]}).encode('ascii')), {'t': [2, -5, None]})

    def test_scoring_cli_returns_nonzero_on_bad_shape(self):
        job = subprocess.run(command('score'), input=b'[{"id":"r","features":[9],"weights":[4,7]}]',
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(job.returncode, 2)
        self.assertEqual(decode(job.stdout)['error'], 'shape')
        self.assertEqual(job.stderr, b'')

    def test_stable_reader_requires_actual_integer_code_and_value(self):
        from pageorigin.exchange.validation import stable_reader
        cases = [({'code': 19, 'score': -11}, {'code': 19, 'score': -11}, True),
                 ({'code': 1, 'score': 1}, {'code': True, 'score': 1}, False),
                 ({'code': 2, 'score': False}, {'code': 2, 'score': 0}, False),
                 ({'code': 2, 'score': 0}, {'score': 0}, False),
                 ({'code': 2, 'score': 0}, {'code': 2, 'score': 1}, False),
                 ({}, {}, False)]
        for issued, result, expected in cases:
            with self.subTest(issued=issued, result=result):
                self.assertEqual(stable_reader(issued, result), expected)

    def test_unordered_reply_lists_cover_expected_requests(self):
        requested = ['third', 'first', 'middle', 'first']
        verified = {'logits': {'third': 8, 'first': 11}, 'missing': ['middle']}
        self.assertTrue(prediction_covers(verified, requested))
        with self.assertRaises(InputError):
            prediction_covers({'logits': {}, 'missing': ['first', 'first']}, requested)
        self.assertFalse(prediction_covers({'logits': {'first': 1}, 'missing': ['first', 'middle', 'third']}, requested))
        self.assertFalse(prediction_covers({'logits': {'third': 2}, 'missing': ['middle']}, requested))
