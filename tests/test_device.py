import unittest

from pageorigin.contracts import InputError, MAX_SCORE
from pageorigin.device.codec import Descriptor, HEADER
from pageorigin.device.image import PageImage
from pageorigin.device.readers import PageDevice


def sampled(origin, entries):
    descriptor = Descriptor(origin)
    names = tuple(entries)
    encoded = bytes(descriptor.encode_exact(score) for score in entries.values())
    return PageImage(descriptor.to_bytes() + encoded, names)


class TestDevice(unittest.TestCase):
    def test_device_has_one_header_and_one_byte_each(self):
        page = sampled(-220, {'edge': -220, 'near': -11, 'far': 35})
        self.assertEqual(len(page.contents), 8 + 3)
        self.assertEqual(page.contents[:8], (-220).to_bytes(8, 'little', signed=True))
        self.assertEqual(page.contents[8:], bytes([0, 209, 255]))
        self.assertEqual(page.scores(), {'edge': -220, 'near': -11, 'far': 35})
        self.assertEqual(page.code('far'), 255)

    def test_fixed_origin_rejects_out_of_range_exactly(self):
        # TRAP-35: signed offsets must not wrap at either byte endpoint.
        for origin in (-128, 0, 200, MAX_SCORE - 255):
            with self.subTest(origin=origin):
                descriptor = Descriptor(origin)
                self.assertEqual(descriptor.encode_exact(origin), 0)
                self.assertEqual(descriptor.encode_exact(origin + 255), 255)
                for value in (origin - 1, origin + 256):
                    with self.assertRaises(ValueError):
                        descriptor.encode_exact(value)
                self.assertEqual(descriptor.encode_clamped(origin - 1), 0)
                self.assertEqual(descriptor.encode_clamped(origin + 256), 255)

    def test_reject_corrupt_image_and_directory(self):
        header = Descriptor().to_bytes()
        invalid = [(header[:-1], ()), (header, ('a',)), (header + b'\x00\xff', ('a', 'a')),
                   (bytearray(header), ()), (HEADER.pack(MAX_SCORE + 1), ())]
        for raw, names in invalid:
            with self.subTest(raw=raw, names=names):
                with self.assertRaises(ValueError):
                    PageImage(raw, names)

    def test_issued_byte_reads_installed_hardware_descriptor(self):
        # TRAP-49: issuing a byte and later reading an ID are different operations.
        device = PageDevice(sampled(-128, {'live': 0}))
        self.assertEqual(device.attach('reader', 'live'), {'reader': 'reader', 'code': 128, 'score': 0})
        device.install(sampled(-200, {'live': 0, 'left': -200}))
        self.assertEqual(device.visible.score('live'), 0)
        self.assertEqual(device.visible.code('live'), 200)
        self.assertEqual(device.read('reader'), {'row': 'live', 'code': 128, 'score': -72})
        self.assertTrue(device.has_readers)
        device.release('reader')
        self.assertFalse(device.has_readers)

    def test_reader_rejection_preserves_existing_binding(self):
        device = PageDevice(sampled(-128, {'a': 19, 'b': 10}))
        with self.assertRaises(InputError):
            device.attach('first', 'absent')
        self.assertFalse(device.has_readers)
        device.attach('first', 'a')
        with self.assertRaises(InputError):
            device.attach('first', 'b')
        self.assertEqual(device.read('first')['row'], 'a')
        device.attach('second', 'b')
        device.release('first')
        self.assertTrue(device.has_readers)
        self.assertEqual(device.read('second')['score'], 10)

    def test_origin_uses_signed_little_endian_integer(self):
        for origin in (-MAX_SCORE - 255, -1001, 0, 999, MAX_SCORE):
            descriptor = Descriptor(origin)
            self.assertEqual(Descriptor.from_buffer(memoryview(descriptor.to_bytes())), descriptor)
            self.assertEqual(descriptor.decode(0), origin)
            self.assertEqual(descriptor.decode(255), origin + 255)
        with self.assertRaises(ValueError):
            Descriptor(-MAX_SCORE - 256)

    def test_append_does_not_mutate_snapshot(self):
        page = sampled(-50, {'x': 0, 'y': 6})
        next_page = page.append_clamped((('a', 42), ('c', 99)))
        self.assertEqual(page.names, ('x', 'y'))
        self.assertEqual(next_page.names, ('x', 'y', 'a', 'c'))
        self.assertEqual(next_page.scores(), {'x': 0, 'y': 6, 'a': 42, 'c': 99})
        with self.assertRaises(TypeError):
            page.slots['x'] = 1

    def test_empty_page_errors_follow_reader_protocol(self):
        device = PageDevice()
        self.assertEqual(device.visible.contents, (-128).to_bytes(8, 'little', signed=True))
        with self.assertRaisesRegex(InputError, 'not attached'):
            device.release('missing')
        with self.assertRaisesRegex(InputError, 'not attached'):
            device.read('missing')
        with self.assertRaises(TypeError):
            device.install(b'not a page')

    def test_exhaustive_integer_code_roundtrip_under_two_origins(self):
        origins = (-51, MAX_SCORE - 255)
        for origin in origins:
            descriptor = Descriptor(origin)
            entries = {f'code{index}': origin + index for index in range(256)}
            page = sampled(origin, entries)
            self.assertEqual(page.contents[HEADER.size:], bytes(range(256)))
            self.assertEqual(page.scores(), entries)
            for index in range(256):
                score = origin + index
                self.assertTrue(descriptor.can_encode(score))
                self.assertEqual(page.code(f'code{index}'), index)
                self.assertEqual(page.score(f'code{index}'), score)

    def test_out_of_schema_reader_can_resume_after_device_rejects(self):
        fetched = sampled(-100, {'on': -19, 'other': 5})
        device = PageDevice(fetched)
        issued = device.attach('a', 'on')
        with self.assertRaises(TypeError):
            device.install({'bad': True})
        self.assertEqual(device.visible, fetched)
        self.assertEqual(device.read('a'), {'row': 'on', 'code': issued['code'], 'score': -19})
        self.assertEqual(device.release('a'), {'released': 'a'})
        retry = device.attach('a', 'other')
        self.assertEqual(retry['score'], 5)
        self.assertEqual(retry['reader'], 'a')
