"""An attached read holds the original hardware byte, independent of the host row index."""
from dataclasses import dataclass

from pageorigin.contracts import InputError
from pageorigin.device.image import PageImage


@dataclass(frozen=True, slots=True)
class IssuedByte:
    row: str
    value: int

    def read(self, descriptor):
        return {'row': self.row, 'code': self.value, 'score': descriptor.decode(self.value)}


class PageDevice:
    def __init__(self, image=None):
        self._visible = PageImage.empty() if image is None else image
        self._readers = {}

    @property
    def visible(self):
        return self._visible

    @property
    def has_readers(self):
        return bool(self._readers)

    @property
    def locked_origin(self):
        """While a reader holds a byte, the descriptor origin must not move."""
        if not self._readers:
            return None
        return self._visible.descriptor.origin

    def install(self, image):
        if not isinstance(image, PageImage):
            raise TypeError('device can install only a packed page')
        self._visible = image

    def attach(self, reader, row):
        if reader in self._readers:
            raise InputError('reader_exists', f'reader {reader} is already attached')
        if not self.visible.contains(row):
            raise InputError('row_missing', f'row {row} is not visible')
        issued = IssuedByte(row, self.visible.code(row))
        self._readers[reader] = issued
        return {'reader': reader, 'code': issued.value, 'score': self.visible.descriptor.decode(issued.value)}

    def read(self, reader):
        try:
            issued = self._readers[reader]
        except KeyError as error:
            raise InputError('reader_missing', f'reader {reader} is not attached') from error
        return issued.read(self.visible.descriptor)

    def release(self, reader):
        if reader not in self._readers:
            raise InputError('reader_missing', f'reader {reader} is not attached')
        del self._readers[reader]
        return {'released': reader}
