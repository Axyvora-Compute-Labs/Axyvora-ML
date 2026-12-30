# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| 0.4.x | yes |
| < 0.4 | no |

## Reporting a vulnerability

Please **do not open public issues for security problems.** Use GitHub's private vulnerability reporting
("Security" tab → "Report a vulnerability") on this repository. Include a description, affected versions,
reproduction steps and the impact you expect.

We aim to acknowledge reports within 3 business days and to provide a fix or mitigation plan within 30 days.
Reporters are credited in the release notes unless they prefer otherwise.

## Security model

* **Model and checkpoint files** (`.axw`, `.axm`, `.safetensors`) are parsed without `pickle`; loading them
  never executes code. Loaders validate headers and offsets. A malicious file may still cause large memory
  allocations — load models from sources you trust.
* **Custom operators** are found by name in Axyvora's registry. Loading a model never imports a module because the
  file names it: only Axyvora's own facets, installed `axyvora.ops` plugins, and modules that you list in the
  `AXYVORA_OP_MODULES` environment variable. (Up to version 0.3.0, a file could name any importable module, and
  loading imported it: load files from others with 0.4.0 or later.)
* **The HTTP model server** (`axyvora serve`) binds to `127.0.0.1` by default and does not terminate TLS. API keys
  (`AXYVORA_API_KEYS`, `AXYVORA_ADMIN_KEYS`) are off until you set them, and the command warns when it listens on a
  public address without them. Expose it only behind a reverse proxy or gateway that provides TLS and rate limiting.
  Request bodies are size-limited (`--max-body-mb`) and internal errors are not reflected to clients.
* **Dataset downloaders** fetch over HTTPS where the mirror supports it and verify MD5 checksums before use
  (integrity, not authenticity).
* **Plugins** are installed Python packages that Axyvora imports through entry points (`axyvora.ops` when a
  model uses an op it does not know, `axyvora.cli` when the CLI starts, `axyvora.plugins` on request). Their
  code runs with your permissions, like any package you install: install plugins only from sources you trust.
  `axyvora info --facets` lists the plugins it finds.
* **Releases** are built by GitHub Actions and published as GitHub releases, with SHA-256 checksums and build
  provenance that `gh attestation verify` can check. The package is not on PyPI: a project with this name there
  is not ours. If publishing to PyPI is ever turned on, it uses trusted publishing (no long-lived upload token)
  and every upload waits for a maintainer's approval (see RELEASING.md).
