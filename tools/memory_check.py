#!/usr/bin/env python3
"""Measure peak RSS of the documented workload and its serve child."""
import resource
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pageorigin.exchange.channel import SessionChannel
from pageorigin.exchange.observations import Observations, train
from pageorigin.training.corpus import expected_workload, workload_records
from pageorigin.wire import encode


def rss_kb(pid):
    for line in Path(f'/proc/{pid}/status').read_text().splitlines():
        if line.startswith('VmHWM:'):
            return int(line.split()[1])
    raise RuntimeError('VmHWM unavailable')


def main():
    records = list(workload_records())
    truth = expected_workload()
    scores = train(records)
    assert scores == truth
    with SessionChannel() as channel:
        child_pid = channel._process.pid
        observed = Observations(channel)
        observed.stage({'live': 0})
        observed.publish()
        observed.stage(scores)
        observed.record('attach', row='live', reader='resident-reader')
        observed.publish()
        observed.predict(('live', *scores))
        observed.record('read-attached', reader='resident-reader')
        observed.record('release', reader='resident-reader')
        observed.publish()
        completed = observed.predict(('live', *scores))
        replay = observed.publish()
        reread = observed.predict(scores)
        child_peak = rss_kb(child_pid)
    assert completed['logits'] == {'live': 0, **scores}
    assert not replay['adopted'] and not replay['held']
    assert reread['logits'] == scores
    parent_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f'serve child peak RSS: {child_peak / 1024:.2f} MiB')
    print(f'workload driver peak RSS: {parent_peak / 1024:.2f} MiB')
    limit_kib = 40 * 1024
    return 0 if child_peak <= limit_kib and parent_peak <= limit_kib else 1


if __name__ == '__main__':
    raise SystemExit(main())
