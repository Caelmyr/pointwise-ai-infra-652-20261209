# Device page

The serving process owns an immutable page image. Its header and byte values form one local byte buffer. A sparse set of rows is stored in host order alongside the buffer, and the device exposes a row directory to the host. Readers attached through the CLI carry a byte value independently of a host prediction query. Neither command exposes host internals.

When reading a transcript, `staged` identifies an accepted source on the host. `adopted` refers to the operation's visible rows in the device. `held` refers to staged rows that remain for another publication. `missing` refers only to queried names absent from the device. A malformed request has no successful publication receipt.
