# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| 0.3.x | yes |
| < 0.3 | no |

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
* **Custom operators** referenced by an exported graph are resolved by name through Axyvora's registry and,
  for user-defined ops, by importing the module that defines them. Only load graphs from trusted sources.
* **The HTTP model server** (`axyvora serve`) has no authentication or TLS and binds to `127.0.0.1` by default.
  Expose it only behind a reverse proxy / gateway that provides TLS, authentication and rate limiting.
  Request bodies are size-limited (`--max-body-mb`) and internal errors are not reflected to clients.
* **Dataset downloaders** fetch over HTTPS where the mirror supports it and verify MD5 checksums before use
  (integrity, not authenticity).
* **Plugins** are installed Python packages that Axyvora imports through entry points (`axyvora.ops` when a
  model uses an op it does not know, `axyvora.cli` when the CLI starts, `axyvora.plugins` on request). Their
  code runs with your permissions, like any package you install: install plugins only from sources you trust.
  `axyvora info --facets` lists the plugins it finds.
* **Releases** are built and uploaded by GitHub Actions with PyPI trusted publishing: no long-lived upload
  token exists, and every upload waits for a maintainer's approval (see RELEASING.md). For public
  repositories, release files carry build provenance that `gh attestation verify` can check.
