"""Entry points for the trainer and the resident inference page."""
import argparse
import sys

from pageorigin.contracts import InputError
from pageorigin.serving.session import Session
from pageorigin.training.export import ScoreBatch
from pageorigin.wire import commands, decode, encode, error_result, read_training


def score(source, target):
    try:
        result = ScoreBatch.from_training(read_training(source)).to_result()
    except InputError as error:
        target.write(encode(error_result(error)))
        return 2
    target.write(encode(result))
    return 0


def serve(source, target, session=None):
    active = Session() if session is None else session
    for raw in commands(source):
        try:
            if raw is None:
                raise InputError('input_size', 'command exceeds byte limit')
            result = active.dispatch(decode(raw))
        except InputError as error:
            result = error_result(error)
        target.write(encode(result))
        target.flush()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description='Export training logits or run one inference page session')
    parser.add_argument('mode', choices=('score', 'serve'))
    args = parser.parse_args(argv)
    mode = score if args.mode == 'score' else serve
    return mode(sys.stdin.buffer, sys.stdout)
