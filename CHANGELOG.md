# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [Semantic Versioning](https://semver.org/) (while below 1.0, minor versions may carry
breaking changes, always documented here).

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
