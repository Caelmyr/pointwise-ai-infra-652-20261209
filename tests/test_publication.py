import unittest

from pageorigin.contracts import MAX_SCORE
from pageorigin.serving.planning import plan_publication
from pageorigin.serving.session import Session


def call(session, action, **fields):
    return session.dispatch({'op': action, **fields})


def stage_publish_predict(session, scores, rows=None):
    call(session, 'adopt-scores', scores=scores)
    receipt = call(session, 'publish')
    view = call(session, 'predict', rows=list(scores) if rows is None else rows)
    return receipt, view


class TestExactPublication(unittest.TestCase):
    def test_conflict_rows_split_between_receipt_and_hold(self):
        session = Session()
        self.assertEqual(stage_publish_predict(session, {'live': 0})[0],
                         {'adopted': ['live'], 'held': []})
        call(session, 'adopt-scores', scores={'left': -200, 'right': 203})
        receipt = call(session, 'publish')
        self.assertEqual(len(receipt['adopted']) + len(receipt['held']), 2)
        self.assertEqual(receipt['adopted'], ['left'])
        self.assertEqual(receipt['held'], ['right'])
        view = call(session, 'predict', rows=['live', 'left', 'right'])
        self.assertEqual(view['logits'], {'live': 0, 'left': -200})
        self.assertEqual(view['missing'], ['right'])

    def test_reader_pins_origin_and_held_rows_install_after_release(self):
        session = Session()
        stage_publish_predict(session, {'live': 0})
        call(session, 'adopt-scores', scores={'left': -200, 'right': 203})
        issued = call(session, 'attach', reader='live-reader', row='live')
        blocked = call(session, 'publish')
        self.assertEqual(blocked, {'adopted': [], 'held': ['left', 'right']})
        self.assertEqual(call(session, 'predict', rows=['left', 'right'])['missing'],
                         ['left', 'right'])
        self.assertEqual(call(session, 'read-attached', reader='live-reader'),
                         {'row': 'live', 'code': issued['code'], 'score': 0})
        call(session, 'release', reader='live-reader')
        receipt = call(session, 'publish')
        self.assertEqual(receipt['held'], ['right'])
        self.assertEqual(call(session, 'predict', rows=['live', 'left'])['logits'],
                         {'live': 0, 'left': -200})

    def test_receipt_adopted_rows_always_read_back_exactly(self):
        session = Session()
        call(session, 'adopt-scores', scores={'a': MAX_SCORE - 255})
        first = call(session, 'publish')
        self.assertEqual(first['adopted'], ['a'])
        call(session, 'adopt-scores', scores={'b': MAX_SCORE, 'c': -MAX_SCORE})
        receipt = call(session, 'publish')
        view = call(session, 'predict', rows=['a', 'b', 'c'])
        for name in receipt['adopted']:
            self.assertIn(name, view['logits'])
        self.assertEqual(view['logits']['a'], MAX_SCORE - 255)
        self.assertEqual(view['logits']['b'], MAX_SCORE)
        self.assertEqual(view['missing'], ['c'])
        self.assertEqual(receipt['held'], ['c'])

    def test_held_rows_survive_repeated_empty_publications(self):
        session = Session()
        stage_publish_predict(session, {'anchor': -300})
        call(session, 'adopt-scores', scores={'far': 300})
        for _ in range(4):
            self.assertEqual(call(session, 'publish'), {'adopted': [], 'held': ['far']})
        self.assertEqual(call(session, 'predict', rows=['far'])['missing'], ['far'])
        # A compatible neighbor can still be delivered while the far row waits.
        call(session, 'adopt-scores', scores={'near': -290})
        receipt = call(session, 'publish')
        self.assertEqual(receipt, {'adopted': ['near'], 'held': ['far']})
        self.assertEqual(call(session, 'predict', rows=['near'])['logits'], {'near': -290})

    def test_repeated_publication_keeps_complete_exact_readback(self):
        session = Session()
        scores = {f'r{index:04d}': index % 256 - 100 for index in range(512)}
        stage_publish_predict(session, scores)
        expected = call(session, 'predict', rows=list(scores))
        for _ in range(5):
            self.assertEqual(call(session, 'publish'), {'adopted': [], 'held': []})
            self.assertEqual(call(session, 'predict', rows=list(scores)), expected)

    def test_planner_maximizes_exact_rows_without_clamping(self):
        session = Session()
        call(session, 'adopt-scores', scores={'base': 10})
        call(session, 'publish')
        call(session, 'adopt-scores',
             scores={'fit1': 20, 'fit2': 200, 'wide1': -300, 'wide2': 400})
        receipt = call(session, 'publish')
        # The 256-wide window around base keeps the two close rows exact.
        self.assertEqual(sorted(receipt['adopted']), ['fit1', 'fit2'])
        self.assertEqual(sorted(receipt['held']), ['wide1', 'wide2'])
        view = call(session, 'predict', rows=['base', 'fit1', 'fit2'])
        self.assertEqual(view['logits'], {'base': 10, 'fit1': 20, 'fit2': 200})

    def test_planner_unit_partitions_entries(self):
        session = Session()
        call(session, 'adopt-scores', scores={'base': 10})
        call(session, 'publish')
        staged = (('fit1', 20), ('fit2', 200), ('wide1', -300), ('wide2', 400))
        plan = plan_publication(staged, session.device.visible, session.device.locked_origin)
        self.assertEqual(sorted(name for name, _ in plan.adopted), ['fit1', 'fit2'])
        self.assertEqual(plan.held, ('wide1', 'wide2'))
        self.assertTrue(all(plan.origin <= score <= plan.origin + 255
                            for _, score in plan.adopted))


class TestEndurance(unittest.TestCase):
    def test_256_rounds_remain_correct_after_errors_and_repeats(self):
        session = Session()
        bad_commands = (
            {'op': 'unknown'},
            {'op': 'publish', 'extra': 1},
            {'op': 'adopt-scores'},
            {'op': 'predict', 'rows': 9},
            {'op': 'read-attached', 'reader': 'ghost'},
            {'op': 'release', 'reader': 'ghost'},
        )
        # Scores cover both byte endpoints within one jointly representable window.
        scores = {f'row{index:04d}': index % 256 - 128 for index in range(256)}
        for round_index in range(256):
            name = f'row{round_index:04d}'
            call(session, 'adopt-scores', scores={name: scores[name]})
            for bad in bad_commands:
                with self.assertRaises(Exception):
                    session.dispatch(bad)
            call(session, 'publish')
            # Repeated empty publications must not change any readback.
            call(session, 'publish')
            call(session, 'publish')
        visible = call(session, 'predict', rows=list(scores))
        self.assertEqual(visible['missing'], [])
        self.assertEqual(visible['logits'], scores)
        self.assertEqual(len(visible['logits']), 256)
        held = call(session, 'predict', rows=[])
        self.assertIsNone(held['winner'])
        # A normal request still succeeds immediately after the malformed stream.
        self.assertEqual(call(session, 'predict', rows=['row0000'])['logits'],
                         {'row0000': -128})

    def test_256_rounds_with_reader_churn_eventually_deliver_all_rows(self):
        session = Session()
        stage_publish_predict(session, {'anchor': 0})
        # Scores above the pinned origin's 255-offset window must wait for release.
        staged = {f'wide{index:03d}': 128 + index % 28 for index in range(256)}
        for index in range(256):
            name = f'wide{index:03d}'
            call(session, 'adopt-scores', scores={name: staged[name]})
            call(session, 'attach', reader='watcher', row='anchor')
            blocked = call(session, 'publish')
            self.assertEqual(blocked['adopted'], [])
            self.assertIn(name, blocked['held'])
            self.assertEqual(
                call(session, 'read-attached', reader='watcher')['score'], 0)
            call(session, 'release', reader='watcher')
        self.assertEqual(len(call(session, 'predict', rows=list(staged))['missing']), 256)
        receipt = call(session, 'publish')
        self.assertEqual(sorted(receipt['adopted']), sorted(staged))
        self.assertEqual(receipt['held'], [])
        view = call(session, 'predict', rows=['anchor', *staged])
        self.assertEqual(view['missing'], [])
        self.assertEqual(view['logits'], {'anchor': 0, **staged})
        # Repeated publications still return the same complete readback.
        self.assertEqual(call(session, 'publish'), {'adopted': [], 'held': []})
        self.assertEqual(call(session, 'predict', rows=list(staged))['logits'], staged)


if __name__ == '__main__':
    unittest.main()
