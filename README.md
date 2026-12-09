# Page Origin

Page Origin exports exact integer training logits and serves a long-lived inference page for the same scores. The hardware-facing representation stores one signed page origin and one unsigned byte per row. Attached readers can hold and reread a byte while the host publishes future batches.

Use Python 3.11. The project has no runtime dependencies or network access requirements.

```sh
python3.11 -B pilot/page_origin.py score < cases/first-training.json
python3.11 -B pilot/page_origin.py serve < cases/conflict.ndjson
python3.11 -B pilot/page_origin.py serve < cases/late-reader.ndjson
python3.11 -B -m unittest discover -s tests
```

`score` accepts a JSON array and emits one `scores` object. Its values can be sent to `serve` with `adopt-scores`. `serve` accepts one JSON command per line, replies immediately and retains state until EOF. `docs/FORMATS.md` documents messages, integer limits and the device format.

## Offline workload

```sh
python3.11 -B tools/workload.py
python3.11 -B tools/workload.py --transcript /tmp/page-origin-transcript.ndjson
```

The fixed workload exports and stages 4,096 named training rows. All exported logits fit together with the existing row in one page. The resident reader attaches after staging, then leaves before a second publication. The command also reads every requested score after the second publication and one repeat publication. Its exit status is 0 for a complete exact result, 1 for a numerical or readback discrepancy and 2 for an invalid exchange. `--train-only` writes the same source array without starting a session. Keep the transcript disabled when measuring the default workload.
