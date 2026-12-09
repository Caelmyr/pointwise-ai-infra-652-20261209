# Offline operation

Run `python3.11 -B pilot/page_origin.py serve` from the checkout root. To update a page, send the named score export as the `scores` field in `adopt-scores`, then send `publish`. Query the actual resident scores through `predict`. Issued bytes can be queried using `read-attached` until the reader releases them. A `publish` with no staged records can be sent without closing the connection.

In the fixed workload, the first row named `live` has score zero. After staging the 4,096-row training export, the client attaches a reader for `live`. A first publication and both forms of readback occur before the client releases the reader. The rows scoring above the pinned descriptor remain staged as `held` during that publication; they are adopted in the publication after the reader releases. The client then queries all rows, repeats publication and queries the training rows once more. The transcript lists the actual replies in command order.

A single CPU can be selected from the current allowed CPU list with `taskset -pc $$`. To measure the documented workload, wrap `python3.11 -B tools/workload.py` in `/usr/bin/time -v` and bind the operation and its subprocesses to a single CPU. The Dockerfile provides another offline checkout environment once its base image is available locally.
