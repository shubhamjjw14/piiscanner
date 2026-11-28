# Changelog

## 1.0.1

- Published on PyPI as `piitrace`: `piiscanner` was refused as too close to
  an existing project. The import and the command are still `piiscanner`.
- `piiscanner.__version__` reported `0+unknown` when installed from PyPI; it
  now reports the package version.
- `piiscanner --version` printed the detection-rules version, so it would
  not have changed with a release. It now prints the package version, with
  the rules version after it: `piiscanner, version 1.0.1 (ruleset 1.0.0)`.
- README: install steps for Windows and for macOS/Linux, and how to check
  the install.

## 1.0.0

First public release.

- Scans MySQL, PostgreSQL and MongoDB for 26 kinds of personal data,
  including Aadhaar, PAN, GSTIN, voter ID, passport, UPI, IFSC, bank and
  card numbers.
- Read-only sessions, a read-only guard on every statement, masked evidence,
  no values in logs.
- Bounded sampling: index seeks on large MySQL tables, `TABLESAMPLE` on
  PostgreSQL, `$sample` or `_id` ranges on MongoDB.
- `import piiscanner; piiscanner.scan(dsn)` from Python, returning the
  findings and the tables that could not be read.
- MongoDB: a large collection written in one burst (a bulk load, a
  migration) is sampled in full. Its ObjectIds cluster, so seeking to random
  ids kept landing on the same few documents -- an 81,000-document collection
  was sampled as 25. Such samples are now topped up with `$sample` draws.
- `benchmark` against a synthetic Indian dataset; `audit` for measuring
  precision and recall on a real schema by hand-labelling a sample.
