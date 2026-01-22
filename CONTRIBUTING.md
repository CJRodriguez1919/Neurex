# Contributing to Neurex

Thanks for your interest in contributing. This document covers the
practical bits: how to set up, what we expect from PRs, and how the
review process works.

## Setup

```bash
git clone https://github.com/CJRodriguez1919/Neurex
cd Neurex
python -m venv .venv
source .venv/bin/activate    # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"
pre-commit install
```

This installs Neurex in editable mode, all the dev dependencies, and
sets up pre-commit hooks that will run automatically on `git commit`.

Run the tests to confirm your environment is set up:

```bash
pytest
```

You should see ~108 tests pass in under 10 seconds.

## Development workflow

We use a standard fork-and-PR workflow:

1. Fork the repo
2. Create a branch off `main` for your change
3. Write the change AND a test that demonstrates it works
4. Run the test suite, fix anything that breaks
5. Open a PR against `main`

Every PR runs the full CI matrix (Python 3.11, 3.12, 3.13 on Linux/Mac/
Windows). If CI is red, the PR will not be reviewed until it's green.

## What we're looking for in PRs

**Tests are mandatory** for any change touching `neurex/`. New features
need both unit tests and at least one integration test that exercises
the feature end-to-end.

**Docstrings are mandatory** for any new public API. Reference papers
(if implementing a published algorithm) and explain non-obvious choices
in the docstring, not just the code.

**Type hints are mandatory** on all public functions. We run `mypy
--strict` in CI; private functions (leading underscore) can skip them.

**No silent semantic changes.** If you're changing behavior of an
existing function, even if the tests still pass, that needs a CHANGELOG
entry under `[Unreleased]` and the PR description should call out the
behavior change explicitly.

**Performance regressions matter.** We run benchmarks on `main` after
every merge. If your PR slows down a hot path significantly (>20%),
that's likely to block merge unless you can justify the trade-off.

## What we're NOT looking for

- Code style PRs (we use ruff, that's settled)
- "Modernize the codebase" PRs that touch dozens of files for marginal benefit
- New decoders that beat existing ones by < 1% on a single benchmark dataset
- LLM-generated stubs without tests or rationale

## Algorithmic contributions

If you're implementing an algorithm from a paper:

1. Cite the paper in the module docstring with a DOI
2. Note any deviations from the paper's exact algorithm and why
3. Include at least one test that validates correctness against a known
   case from the paper or a follow-up benchmark study
4. Add an entry to docs/REFERENCES.md

If your algorithm has a license-restricted reference implementation
(e.g., academic research code with restricted use clauses), DO NOT copy
it. Implement from the paper's description.

## Hardware contributions

If you have an EEG headset and want to add a board adapter:

1. Open an issue first describing what you want to add
2. The adapter goes in `neurex/io/`
3. The synthetic board catches most regressions, but new adapters need
   one in-the-loop test against your real hardware. Document the test
   procedure (which board, which OS, what to expect) in the adapter's
   docstring so others can reproduce.

## Commit messages

Follow Conventional Commits where reasonable:

```
feat: add SSVEP decoder via canonical correlation
fix: correct CSP whitening when one class is rank-deficient
docs: explain why ICA is not in the default pipeline
test: cover OAS edge case with constant data
chore: bump scipy minimum to 1.11
```

Subject line under 72 chars. Body explains *why*, not *what*. We don't
require this religiously but PRs with thoughtful commit messages get
reviewed faster.

## License

By contributing you agree your contributions will be licensed under the
MIT License (the project's license).
