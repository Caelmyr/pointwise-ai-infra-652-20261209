#!/usr/bin/env python3
"""Run the documented offline training and device workload."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pageorigin.contracts import MAX_ROWS
from pageorigin.exchange.channel import ChannelError
from pageorigin.exchange.observations import observe
from pageorigin.training.corpus import expected_workload, workload_records
from pageorigin.wire import encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transcript', type=Path, help='write the whole request and reply sequence to this path')
    parser.add_argument('--train-only', action='store_true', help='write the source training array and exit')
    args = parser.parse_args()
    records = list(workload_records())
    if args.train_only:
        sys.stdout.write(encode(records))
        return 0
    try:
        report, replies = observe(records, expected_workload())
    except ChannelError as error:
        print(str(error), file=sys.stderr)
        return 2
    if args.transcript:
        with args.transcript.open('w', encoding='utf-8') as writer:
            for item in replies:
                writer.write(encode(item.as_dict()))
    sys.stdout.write(encode(report))
    complete = (
        report['exact_after_release'] == MAX_ROWS
        and report['complete_visible'] == MAX_ROWS + 1
        and report['unrequested_after_release'] == 0
        and report['query_covers_request']
        and report['first_receipt_covers_source']
        and report['fully_replayed']
        and report['reader_stable']
    )
    return 0 if complete else 1


if __name__ == '__main__':
    raise SystemExit(main())
