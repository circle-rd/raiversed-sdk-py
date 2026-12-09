# raiversed

Run a Python function on a GPU that your team shares on [raiversed](https://raiversed.com).

```python
from raiversed import run


@run("gpu://team-a")
def gpu_name() -> str:
    import torch

    return torch.cuda.get_device_name(0)


print(gpu_name())
```

The first call prints a verification URL and a code: approve the machine in your browser,
then the remote GPU name is returned. Later runs need no approval. Standard output and
standard error of the function stream to your terminal while it runs. Your wallet is
debited per second of GPU lease by the relay; the node owner is paid.

## Install

```sh
pip install raiversed            # Python 3.12, 3.13 or 3.14
pip install "raiversed[numpy]"   # also send and receive numpy arrays
```

## Choosing the pool

`gpu://<team-slug>` names the GPU pool of a team you are a member of. The machine
of a team member attaches its GPU to that team; you need no other configuration.

## Sign-in

The first call starts an OAuth 2.0 device authorization (RFC 8628) with raiversed's
identity provider, for the `raiversed-sdk` public client and the `gpu:execute` scope.
The refresh token is kept in `$XDG_CONFIG_HOME/raiversed/grants.json` (default
`~/.config/raiversed/grants.json`), a file readable by you only (mode `0600`). Delete the
file to sign out. If the provider rejects the stored grant, the next call asks for approval
again.

## Configuration

| Variable          | Default                | Purpose                                                    |
| ----------------- | ---------------------- | ---------------------------------------------------------- |
| `RAIVERSED_URL`   | `https://raiversed.com` | Origin of the deployment. `https`, or `http` on localhost. |
| `XDG_CONFIG_HOME` | `~/.config`            | Base directory of the sign-in file (absolute paths only).  |

## Decorator

```python
run(locator, *, gpus=1, timeout=3600, python=None)
```

- `locator`: `gpu://<team-slug>`.
- `gpus`: 1 to 8 GPUs of the same node.
- `timeout`: wall-clock limit of the job in seconds (1 to 86400). The relay caps it.
- `python`: the sandbox Python version: `"3.12"`, `"3.13"` or `"3.14"`. Defaults to the
  minor version of the interpreter running the decorator; any other value raises `RUN_013`.
  The code is checked against the target grammar before it is sent, and the relay must
  confirm the selected version in its response or the call fails with `RUN_015`.

## Python versions

Sandbox images exist for Python 3.12, 3.13 and 3.14; the default sandbox image is 3.14.
The decorator auto-detects the local interpreter's minor version and asks for the same
runtime on the GPU. If your local interpreter is older or newer than those three, pass
`python="3.14"` explicitly (or `"3.12"` / `"3.13"`) — there is no silent fallback, the call
fails with `RUN_013`. Nodes advertise the versions they run; if no node in the pool offers
the requested one, the relay answers `422 python_unavailable` and the SDK raises `RUN_015`
with the available versions. A relay older than this protocol fails the call closed with
`RUN_015` instead of running the wrong runtime.

The decorated function is called synchronously, from scripts, threads and Jupyter alike.
Interrupting the call (Ctrl+C) closes the connection, which releases the GPU on the relay.

## What runs on the GPU

The function's source is sent, not its bytes, and it is executed in a sandbox with no
network and no host mount. Therefore:

- The decorator and annotations are dropped. Default values must be literals.
- A module the function reads (`import torch`, `import numpy as np`) is imported again
  on the GPU. Any other global value is refused, and so is a closure over a local variable,
  because neither exists there. Move such values inside the function.
- Packages are not installed at run time: only what the node image provides is available.
  `pip install` inside a function does not work.
- `async` functions and lambdas are refused.

Arguments and results go through a safe codec, and pickle is never used:

| Type                                   | Sent as                                   |
| -------------------------------------- | ----------------------------------------- |
| `None`, `bool`, `int`, finite `float`  | JSON                                      |
| `str`, `list`, `tuple` (as list), `dict` with `str` keys | JSON                    |
| `bytes`, `bytearray`                   | `{"__bytes__": base64url}`                |
| `numpy.ndarray` (`raiversed[numpy]`)   | `.npy` with `allow_pickle=False`          |

The `__bytes__`, `__ndarray__` and `__escaped__` keys are reserved: a dictionary
that uses one of them is escaped on the wire and comes back unchanged. A tagged
value with unexpected fields is refused with `RUN_005`.

The job is capped at 16 MiB of code and arguments. A result that cannot be decoded is
refused with `RUN_005`.

## Errors

Every failure raised by the SDK itself is a `raiversed.RaiversedError` with a stable
`code`; messages are generic and the details are in the exception's attributes.
Sign-in failures from the identity-provider client propagate unchanged as
`auth_ai.AuthAiError` with its own stable `OIDC_*` code, such as `OIDC_005` when the
approval is denied or expires.

| Code      | Meaning                                                                    |
| --------- | -------------------------------------------------------------------------- |
| `RUN_001` | The GPU service is unavailable, or GPU sharing is not configured           |
| `RUN_002` | The function cannot run on a GPU (closure, unavailable global, async, ...)  |
| `RUN_003` | A value cannot be sent or returned by the codec                            |
| `RUN_004` | The job is larger than the service accepts                                 |
| `RUN_005` | The service sent an invalid or incomplete response                         |
| `RUN_006` | The pool refused the job (not a member, unknown pool, or expired sign-in)  |
| `RUN_007` | No GPU is free in the pool right now                                       |
| `RUN_008` | The GPU service failed                                                     |
| `RUN_009` | The function raised: `RemoteExecutionError` (`ename`, `evalue`, `traceback`) |
| `RUN_010` | No spendable credit: `InsufficientCreditError.top_up_url` leads to the top-up page |
| `RUN_011` | The sign-in file is unreadable, not owner-only, or corrupt                 |
| `RUN_012` | The sign-in did not return a reusable grant                                |
| `RUN_013` | Invalid decorator parameters, or a `python` version outside 3.12-3.14       |
| `RUN_014` | Invalid configuration (`RAIVERSED_URL`)                                    |
| `RUN_015` | The pool cannot run the requested Python version (or the relay is too old)  |

Sign-in failures (denied, expired approval) raise the `auth-ai` error `OIDC_005`.

## Security

- **Team trust.** Any member's machine can run your code, and any member can run code on
  the team's GPUs. Do not pass secrets, tokens or private data to a remote function.
- **Node output.** Remote text is stripped of terminal control sequences before it is
  printed; results are data only, decoded without pickle.
- **Credentials.** The device code and access tokens never appear in `repr`, logs or errors.
  The refresh token is stored in plain text in the owner-only sign-in file.
- **Bounds.** Every stream line is limited to 1 MiB, every wait and retry is bounded, and the
  connection is closed when the call is interrupted.

## Minimum relay version

This SDK requires a relay that understands `pythonVersion` in the job request and answers
with the `x-raiversed-python` header. Against an older relay every call fails with
`RUN_015`. Deploy the relay update before upgrading the SDK.

## Development

```sh
pip install -e ".[numpy]" --group dev
ruff format --check . && ruff check . && mypy && pytest --cov && python -m build && pip-audit
```

Tests run against an in-process identity provider and relay (no network). Gates run on
Python 3.12, 3.13 and 3.14.

## License

MIT. See [LICENSE](LICENSE).
