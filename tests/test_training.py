import itertools
import unittest

from pageorigin.contracts import InputError, MAX_SCORE
from pageorigin.training.corpus import expected_workload, workload_records
from pageorigin.training.export import ScoreBatch
from pageorigin.training.tensors import TrainingRow


def training(name, features, weights):
    return {'id': name, 'features': features, 'weights': weights}


class TestTraining(unittest.TestCase):
    def test_signed_accumulator(self):
        # TRAP-32: the result requires a wide signed accumulator.
        lower = -32768
        upper = 32767
        records = [training('a', [lower] * 64, [lower] * 64),
                   training('b', [lower] * 64, [upper] * 64),
                   training('c', [lower, lower, -1], [lower, upper, 17])]
        actual = ScoreBatch.from_training(records).as_dict()
        self.assertEqual(actual['a'], MAX_SCORE)
        self.assertEqual(actual['b'], 64 * lower * upper)
        self.assertEqual(actual['c'], 32751)

    def test_priority_and_input_order_do_not_change_logits(self):
        records = [training('n', [12, 1], [1, -19]),
                   training('x', [1, 2], [11, 2]),
                   training('z', [-1, 3], [7, 2])]
        for order in itertools.permutations(records):
            with self.subTest(order=[item['id'] for item in order]):
                batch = ScoreBatch.from_training(list(order))
                self.assertEqual(set(batch.names()), {'n', 'x', 'z'})
                self.assertEqual(batch.as_dict(), {'n': -7, 'x': 15, 'z': -1})

    def test_reject_bad_vectors(self):
        # TRAP-33: coercion, truncation or padding would create a false logit.
        bad = [([0, 1], [1]), ([], []), ([True], [1]), ([32768], [0]),
               ([-32769], [-1]), ([1.0], [1]), ([1] * 65, [0] * 65), ('1', [1])]
        for features, weights in bad:
            with self.subTest(features=features, weights=weights):
                with self.assertRaises(InputError):
                    ScoreBatch.from_training([training('a', features, weights)])

    def test_export_envelope(self):
        values = {'small': -MAX_SCORE, 'high': MAX_SCORE, 'zero': 0}
        self.assertEqual(ScoreBatch.from_scores(values).to_result(), {'scores': values})
        for scores in ([], {}, {'outside': MAX_SCORE + 1}, {'bad key': 1}, {'made-up': False}):
            with self.subTest(scores=scores):
                with self.assertRaises(InputError):
                    ScoreBatch.from_scores(scores)

    def test_duplicate_source_id_does_not_overwrite(self):
        row = training('same', [1], [2])
        with self.assertRaisesRegex(InputError, 'duplicate training row'):
            ScoreBatch.from_training([row, training('same', [1], [99])])
        self.assertEqual(ScoreBatch.from_training([row]).as_dict(), {'same': 2})

    def test_documented_source_reaches_both_byte_edges(self):
        cases = list(workload_records())
        self.assertEqual(len(cases), 4096)
        actual = ScoreBatch.from_training(cases).as_dict()
        self.assertEqual(actual, expected_workload())
        self.assertEqual((min(actual.values()), max(actual.values())), (-100, 155))
        self.assertEqual(len(set(actual.values())), 256)
        self.assertEqual(sum(value == -100 for value in actual.values()), 16)
        self.assertEqual(sum(value == 155 for value in actual.values()), 16)

    def test_exact_source_row_round_trip(self):
        name = 'mixed.row-1'
        raw = training(name, [-1, 7, 0], [6, -19, 2])
        row = TrainingRow.from_record(raw)
        self.assertEqual(row.as_record(), raw)
        self.assertEqual(row.score(), -139)
        raw['features'][0] = 9
        self.assertEqual(row.features, (-1, 7, 0))
        self.assertEqual(row.name, name)

    def test_empty_and_over_capacity_source(self):
        cases = list(workload_records())
        for bad in (None, [], [*cases, training('extra', [1], [1])]):
            with self.subTest(kind=type(bad).__name__):
                with self.assertRaises(InputError):
                    ScoreBatch.from_training(bad)
        with self.assertRaises(ValueError):
            list(workload_records(4097))

    def test_training_preserves_ids_rather_than_coercing(self):
        for key in ('', '  row', '行', 'x' * 65, 3):
            with self.subTest(key=key):
                with self.assertRaises(InputError):
                    TrainingRow.from_record(training(key, [4], [3]))
        maximum = 'x' * 64
        self.assertEqual(TrainingRow.from_record(training(maximum, [4], [3])).name, maximum)

    def test_independent_export_diff_all_categories(self):
        from pageorigin.training import compare_export
        readback = compare_export({'a': 1, 'b': 3, 'c': -2}, {'a': 1, 'c': 2, 'd': 28})
        self.assertFalse(readback.agrees)
        self.assertEqual(readback.missing, ('b',))
        self.assertEqual(readback.unknown, ('d',))
        self.assertEqual(readback.changed, ('c',))
        self.assertEqual(readback.to_result(), {'matches': False, 'missing': ['b'], 'unknown': ['d'], 'changed': ['c']})
        self.assertTrue(compare_export({'z': -6, 'a': 1}, {'a': 1, 'z': -6}).agrees)
        with self.assertRaises(InputError):
            compare_export({'z': 0}, {'z': False})

    def test_exhaustive_small_pair_signs(self):
        vector_values = (-4, -1, 0, 2, 5)
        for a, b, c, d in itertools.product(vector_values, repeat=4):
            record = training('pair', [a, b], [c, d])
            row = TrainingRow.from_record(record)
            expected = a * c + b * d
            observed = row.score()
            self.assertEqual(observed, expected, (a, b, c, d))

    def test_batch_duplicates_are_rejected_after_valid_prefix(self):
        first = [training(f'a{number}', [number, -1], [1, 2]) for number in range(8)]
        valid = ScoreBatch.from_training(first)
        for position in range(len(first)):
            with self.subTest(position=position):
                duplicate = training(f'a{position}', [32767], [-32768])
                with self.assertRaisesRegex(InputError, 'duplicate training row'):
                    ScoreBatch.from_training(first + [duplicate])
        self.assertEqual(valid.as_dict(), {f'a{number}': number - 2 for number in range(8)})
