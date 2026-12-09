import unittest

from pageorigin.contracts import InputError
from pageorigin.device.image import PageImage
from pageorigin.serving.inbox import Inbox
from pageorigin.serving.queries import Prediction
from pageorigin.serving.session import Session


def call(session, action, **fields):
    return session.dispatch({'op': action, **fields})


class TestServing(unittest.TestCase):
    def test_inbox_rejects_atomic_when_one_id_was_visible(self):
        # TRAP-26: a rejected overlap must not keep the new row.
        image = PageImage.empty().append_clamped((('old', 2),))
        inbox = Inbox()
        self.assertEqual(inbox.stage({'first': -12}, image), {'staged': ['first']})
        with self.assertRaises(InputError):
            inbox.stage({'new': 4, 'old': 9}, image)
        self.assertEqual(inbox.entries(), (('first', -12),))
        receipt = inbox.stage({'next': 8}, image)
        self.assertEqual(receipt, {'staged': ['next']})
        self.assertEqual(inbox.pending_names(), ['first', 'next'])

    def test_predictions_read_visible_snapshot_and_keep_missing_separate(self):
        image = PageImage.empty().append_clamped((('z', 2), ('a', 2), ('below', -7)))
        result = Prediction.from_page(image, ['z', 'lost', 'below', 'a', 'a'])
        self.assertEqual(result.to_result(), {'logits': {'z': 2, 'a': 2, 'below': -7}, 'missing': ['lost'], 'winner': 'a'})
        self.assertIsNone(Prediction.from_page(image, ['lost']).winner())
        self.assertEqual(Prediction.from_page(image, []).to_result(), {'logits': {}, 'missing': [], 'winner': None})

    def test_ordinary_publication_with_active_reader(self):
        session = Session()
        call(session, 'adopt-scores', scores={'a': -5, 'b': 0})
        call(session, 'publish')
        issued = call(session, 'attach', reader='watcher', row='a')
        call(session, 'adopt-scores', scores={'c': 12})
        expected_before = {'logits': {'a': -5, 'b': 0}, 'missing': ['c'], 'winner': 'b'}
        self.assertEqual(call(session, 'predict', rows=['a', 'b', 'c']), expected_before)
        self.assertEqual(call(session, 'publish'), {'adopted': ['c'], 'held': []})
        self.assertEqual(call(session, 'read-attached', reader='watcher'), {'row': 'a', 'code': issued['code'], 'score': -5})
        self.assertEqual(call(session, 'predict', rows=['a', 'b', 'c'])['logits'], {'a': -5, 'b': 0, 'c': 12})
        self.assertEqual(call(session, 'release', reader='watcher'), {'released': 'watcher'})

    def test_multiple_publishes_are_idempotent_without_new_input(self):
        session = Session()
        call(session, 'adopt-scores', scores={'m': 111})
        call(session, 'publish')
        first = session.device.visible.contents
        for attempt in range(3):
            with self.subTest(attempt=attempt):
                self.assertEqual(call(session, 'publish'), {'adopted': [], 'held': []})
                self.assertEqual(session.device.visible.contents, first)
                self.assertEqual(call(session, 'predict', rows=['m'])['logits'], {'m': 111})

    def test_session_opcode_validation_leaves_existing_order_intact(self):
        session = Session()
        call(session, 'adopt-scores', scores={'one': 12})
        for bad in (None, [], {}, {'op': 'unknown'}, {'op': 'publish', 'timestamp': 10},
                    {'op': 'adopt-scores'}, {'op': 'predict', 'rows': 5},
                    {'op': 'attach', 'reader': 'x', 'row': 'not staged'},
                    {'op': 'release', 'reader': 'other'}):
            with self.subTest(bad=bad):
                with self.assertRaises(InputError):
                    session.dispatch(bad)
        self.assertEqual(call(session, 'publish'), {'adopted': ['one'], 'held': []})
        self.assertEqual(call(session, 'predict', rows=['one'])['logits'], {'one': 12})

    def test_two_sessions_are_independent(self):
        one, two = Session(), Session()
        for session, value in ((one, 8), (two, -11)):
            call(session, 'adopt-scores', scores={'same': value})
            call(session, 'publish')
            call(session, 'attach', reader='reader', row='same')
        self.assertEqual(call(one, 'read-attached', reader='reader')['score'], 8)
        self.assertEqual(call(two, 'read-attached', reader='reader')['score'], -11)
        call(two, 'release', reader='reader')
        self.assertEqual(call(one, 'read-attached', reader='reader')['score'], 8)

    def test_valid_identifiers_are_kept_independently(self):
        session = Session()
        values = {'row-1': 11, 'row_1': 19, 'row.1': 9, 'ROW-1': -4}
        self.assertEqual(call(session, 'adopt-scores', scores=values)['staged'], sorted(values))
        self.assertEqual(call(session, 'publish')['adopted'], sorted(values))
        self.assertEqual(call(session, 'predict', rows=list(values))['logits'], values)

    def test_publication_receipt_requires_actual_device_visibility(self):
        from pageorigin.device import PageDevice
        from pageorigin.serving.inbox import Publication
        device = PageDevice()
        inbox = Inbox()
        inbox.stage({'queued': 19, 'held': 2}, device.visible)
        blank = device.visible
        chosen = blank.append_clamped((('queued', 19),))
        for invalid, replacement in ((('unknown',), chosen), (('queued',), None),
                                     (('queued',), blank), (('queued', 'queued'), chosen),
                                     (('held',), chosen)):
            with self.subTest(invalid=invalid, replacement=replacement):
                with self.assertRaises(ValueError):
                    Publication(inbox, invalid, replacement)
                self.assertEqual(inbox.pending_names(), ['held', 'queued'])
                self.assertEqual(device.visible, blank)
        self.assertEqual(Publication(inbox, ('queued',), chosen).install(device),
                         {'adopted': ['queued'], 'held': ['held']})
        self.assertEqual(device.visible.scores(), {'queued': 19})
        self.assertEqual(inbox.entries(), (('held', 2),))

    def test_receipt_never_labels_a_visible_row_as_held(self):
        from pageorigin.device import PageDevice
        from pageorigin.serving.inbox import Publication
        device = PageDevice()
        inbox = Inbox()
        inbox.stage({'a': 12, 'b': 4}, device.visible)
        snapshot = device.visible.append_clamped(inbox.entries())
        with self.assertRaisesRegex(ValueError, 'held rows are visible'):
            Publication(inbox, ['a'], snapshot)
        self.assertEqual(inbox.pending_names(), ['a', 'b'])
        self.assertFalse(device.visible.contains('a'))
        receipt = Publication(inbox, ['b', 'a'], snapshot).install(device)
        self.assertEqual(receipt, {'adopted': ['a', 'b'], 'held': []})
        self.assertTrue(device.visible.contains('a'))
        self.assertTrue(device.visible.contains('b'))

    def test_repeated_non_overlapping_short_publications(self):
        session = Session()
        expected = {}
        for number in range(31):
            name = f'shared{number}'
            delta = -35 + number * 2
            call(session, 'adopt-scores', scores={name: delta})
            old_view = call(session, 'predict', rows=[*expected, name])
            self.assertEqual(old_view['missing'], [name])
            self.assertEqual(old_view['logits'], expected)
            self.assertEqual(call(session, 'publish')['adopted'], [name])
            expected[name] = delta
            view = call(session, 'predict', rows=list(expected))
            self.assertEqual(view['missing'], [])
            self.assertEqual(view['winner'], name)
            self.assertEqual(view['logits'], expected)
