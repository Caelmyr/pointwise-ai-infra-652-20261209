"""A synchronous request/reply channel to the standalone inference process."""
import os
from pathlib import Path
import selectors
import subprocess
import sys
from time import monotonic

from pageorigin.wire import decode, encode


class ChannelError(RuntimeError):
    pass


def command(mode):
    return [sys.executable, '-B', str(Path(__file__).resolve().parents[2] / 'pilot/page_origin.py'), mode]


class SessionChannel:
    def __init__(self, timeout=10):
        self.timeout = timeout
        self._buffer = bytearray()
        self._process = None
        self._selector = None

    def __enter__(self):
        self._process = subprocess.Popen(command('serve'), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._selector = selectors.DefaultSelector()
        self._selector.register(self._process.stdout, selectors.EVENT_READ)
        return self

    def close(self):
        if self._process is None:
            return
        child = self._process
        self._process = None
        try:
            child.stdin.close()
            try:
                child.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired as error:
                child.kill()
                child.wait()
                raise ChannelError('inference process did not stop after input closed') from error
        finally:
            self._selector.close()
            child.stdout.close()
        if child.returncode:
            raise ChannelError(f'inference process returned {child.returncode}')

    def __exit__(self, exc_type, exc, traceback):
        if exc_type and self._process is not None and self._process.poll() is None:
            self._process.kill()
        try:
            self.close()
        except (OSError, ChannelError):
            if exc_type is None:
                raise

    def call(self, payload):
        if self._process is None:
            raise ChannelError('session pipe is closed')
        child = self._process
        try:
            child.stdin.write(encode(payload).encode('ascii'))
            child.stdin.flush()
        except BrokenPipeError as error:
            raise ChannelError('inference closed its request pipe') from error
        deadline = monotonic() + self.timeout
        while (end := self._buffer.find(b'\n')) < 0:
            remaining = deadline - monotonic()
            if remaining <= 0 or not self._selector.select(timeout=remaining):
                raise ChannelError('timed out waiting for an inference reply')
            block = os.read(child.stdout.fileno(), 65536)
            if not block:
                raise ChannelError('inference closed output mid-reply')
            self._buffer.extend(block)
        result = decode(bytes(self._buffer[:end]))
        del self._buffer[:end + 1]
        if not isinstance(result, dict):
            raise ChannelError('inference reply is not an object')
        return result
