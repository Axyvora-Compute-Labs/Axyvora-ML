# Homebrew tap for Axyvora ML

This directory is the content of a separate public repository named `homebrew-tap`, owned by the
same GitHub account as the Axyvora ML repository. Homebrew finds a tap only in a repository whose
name starts with `homebrew-`, so `brew tap OWNER/tap` clones `github.com/OWNER/homebrew-tap`.

```bash
brew tap OWNER/tap
brew trust --formula OWNER/tap/axyvora-ml
brew install axyvora-ml
axyvora --version
```

Current Homebrew (7.0.20 was checked) refuses to load formulae from a tap until you trust them;
`brew trust --formula` trusts this one formula. If your Homebrew has no `brew trust` command, skip
that line.

`OWNER` is the account that owns the Axyvora ML repository.

## What the formula does

`Formula/axyvora-ml.rb` installs the source archive attached to a GitHub release (`v<version>`,
checked against its SHA-256) into a virtualenv of its own under `libexec`, and links the `axyvora`
command into Homebrew's `bin`. Homebrew does not read Python dependencies from `pyproject.toml`, so
the formula names them: NumPy comes from Homebrew's `numpy` formula and Python from `python@3.14`.
The optional extras (`[cpu]`, `[ml]`, ...) are not installed by Homebrew; use pip for those.

## Updating it

The release workflow of the main repository writes the formula for each release with
`tools/homebrew_formula.py`, after building and testing it on macOS. It pushes it here when the main
repository has a secret `HOMEBREW_TAP_TOKEN`: a fine-grained token with "Contents: read and write"
on this repository only. Without the token, copy `axyvora-ml.rb` from the release's files into
`Formula/` and commit it.

This repository's own workflow (`.github/workflows/tests.yml`) checks the formula's style and
installs and tests it on macOS for every push and pull request.

## Uninstalling

```bash
brew uninstall axyvora-ml
brew untap OWNER/tap
```
