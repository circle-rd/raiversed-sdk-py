# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [Semantic Versioning](https://semver.org/) (while below 1.0, minor versions may carry
breaking changes, always documented here).

## [0.2.0] - 2026-12-10

### Added

- `run(..., python="3.12" | "3.13" | "3.14")` selects the sandbox Python version. When
  omitted, the version of the local interpreter is used at call time; any other value
  raises `RUN_013`. There is no silent fallback.
- New error `RUN_015`: the relay did not confirm the requested Python version
  (`x-raiversed-python` header missing or mismatched, i.e. an old relay), or no node in the
  resource offers it (`422 python_unavailable`, details carry the available versions).
- New error codes `RUN_016` (no accessible GPU resource has capacity) and `RUN_017`
  (no GPU resource is shared with you in this context), mapped from the relay's
  `gpu_unavailable`/`resource_unavailable` and `no_accessible_gpu` responses.
- The job request now carries `pythonVersion`; the relay must confirm it in the
  `x-raiversed-python` response header. A relay predating this contract fails closed with
  `RUN_015`. Minimum relay: newer than `v0.2.6`, the last release without `pythonVersion`
  confirmation.
- The packaged source is re-validated with the target grammar
  (`ast.parse(..., feature_version=...)`) before it is sent; a syntax the target cannot
  parse raises `RUN_013`.

### Changed

- **Breaking.** GPU pools are gone; a node is now a resource
  `gpu://u-<user>/<name>` shared like a model. `@run("gpu://u-<user>/<name>")` runs on one
  resource; `@run("gpu://auto")` lets the relay pick the cheapest accessible online resource,
  narrowed by `context=` (`mine` by default, `worldwide`, or `org:<id>`). The `team-slug`
  locator is rejected client-side with `RUN_013`.
- The job request moved from `POST /gpu/v1/pools/{slug}/jobs` to `POST /gpu/v1/jobs` with
  `resource` and `context` in the body. Minimum relay: newer than `v0.2.6`, the last release
  with the pool routing.
- "Pool" wording removed; `RUN_006`/`RUN_007` messages now say "resource".
- The code emitted for the GPU is checked against the selected Python version; the
  documented sandbox runtimes are 3.12, 3.13 and 3.14.

## [0.1.0] - 2026-12-08

### Added

- `@run("gpu://<team-slug>", gpus=..., timeout=...)` decorator: runs a function on the GPU
  pool of a team, synchronously, from scripts, threads and Jupyter.
- Sign-in with the OAuth 2.0 device authorization grant (RFC 8628) through `auth-ai`
  (`>= 0.7.1`), for the public `raiversed-sdk` client and the `gpu:execute` scope; the
  refresh token is kept in an owner-only file (`grants.json`, mode `0600`).
- Discovery of the identity provider, relay and client from `GET /api/gpu/discovery`
  (`RAIVERSED_URL`, default `https://raiversed.com`).
- Function packaging: decorator and annotations dropped, imported modules recreated on the
  GPU, other globals and closures refused (`RUN_002`).
- Safe codec for arguments and results: JSON, `bytes`, and `numpy` arrays as `.npy` without
  pickle (`raiversed[numpy]`).
- Live streaming of standard output and error, with terminal control sequences removed.
- Typed errors under the `RUN_NNN` registry, `RemoteExecutionError` with the sanitised
  traceback, and `InsufficientCreditError` carrying the top-up URL.
- Ctrl+C closes the job's connection, which releases the GPU on the relay.
