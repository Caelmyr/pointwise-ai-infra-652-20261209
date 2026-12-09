# Page Origin messages

All messages are UTF-8 JSON. IDs contain 1 to 64 ASCII letters, digits, dots, underscores or hyphens. Commands and source arrays have a 32 MiB encoded input limit. A score export or `adopt-scores` command accepts 1 to 4,096 distinct rows. `features` and `weights` are equal-length arrays with 1 to 64 signed 16-bit integer entries. The training score uses exact signed integer arithmetic. The published score envelope has magnitude at most 68,719,476,736.

`score` accepts an array of `{"id":"sample","features":[2,-1],"weights":[3,4]}`, and returns `{"scores":{"sample":2}}`. A rejected training export has a nonzero exit and no partial score map.

| `op` | Additional fields | Success reply |
|---|---|---|
| `adopt-scores` | `scores`, an object of row IDs and integer scores | `staged`, sorted IDs |
| `publish` | none | `adopted` and `held`, sorted IDs |
| `predict` | `rows`, an array of IDs | `logits`, `missing` and `winner` |
| `attach` | `reader`, `row` | `reader`, `code`, `score` |
| `read-attached` | `reader` | `row`, `code`, `score` |
| `release` | `reader` | `released` |

A prediction score is read from the device. A winner is the visible ID with the highest score, with ties resolved by ascending ID. If none of the requested rows are visible, `winner` is `null`. Duplicate queries return a single result per ID. A row ID already staged or visible rejects the whole `adopt-scores` call. An attached reader ID is unique until released. After a failed serving operation an `error` and `message` are returned and the session can continue. In `serve` a command's byte limit includes its final newline when present.

Each publication adopts only rows with an exact byte encoding under one origin; every adopted row is visible and reads back with its trained score, while rows the current page cannot represent exactly remain staged as `held` for a later publication. While a reader is attached the origin cannot move, so a held row waits until the reader releases. Repeated publications with no newly fitting rows return empty `adopted` and `held` lists without disturbing existing rows.

The byte page begins with a signed little-endian 64-bit origin, followed by one unsigned code per installed row. Host-side metadata maps IDs to byte slots. Each code decodes to its integer value plus the current origin. `attach` returns the reader's original code. `read-attached` uses that code and the device's current descriptor. Readers hold their original byte until release. `predict` reads the current row directory and codes. Replies arrive as each complete command is processed, including while the input pipe remains open.
