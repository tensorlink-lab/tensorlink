# Contributing to Tensorlink

Thank you for your interest in contributing! This guide will help you get started.

**Prerequisites:**
- Python 3.11+
- Poetry
- Git
- A UNIX-like OS (Linux, macOS, or Windows through WSL)

A GPU is not required for most development. Many tests run on CPU with small models, and `local` mode runs every node on your machine.

## Getting Started

1. Fork and clone the repository:

```bash
git clone https://github.com/mattjhawken/tensorlink.git
cd tensorlink
```

2. Install Poetry if you don't have it:

```bash
curl -sSL https://install.python-poetry.org | python3 -
```

Verify installation:

```bash
poetry --version
```

3. Install all dependencies, including the dev group. This also installs Tensorlink in editable mode:

```bash
poetry install --with dev
```

4. Run commands through Poetry so they use the project's environment. For example:

```bash
poetry run pytest
poetry run python bin/run_node.py
```

Or activate the environment for your whole terminal session, and then you can drop `poetry run`:

```bash
eval $(poetry env activate)
```

> **Using pyenv?** If `poetry install` fails with "python: command not found", select a Python version first (`pyenv local 3.12.7`) and run `poetry env use "$(pyenv which python)"`.

5. Set up the pre-commit hooks. This is once per clone, because git hooks aren't committed:

```bash
poetry run pre-commit install
```

## Project Layout

| Path | What lives there |
|---|---|
| `tensorlink/ml/` | `DistributedModel`, `DistributedOptimizer`, and the validator-side job logic |
| `tensorlink/ml/partition/` | How models are split across nodes: the pipeline planner, and the legacy `ModelParser` fallback |
| `tensorlink/nodes/` | Worker, validator and user node implementations |
| `tensorlink/config/` | The unified `config.json` loader shared by nodes and `DistributedModel` |
| `bin/` | The node package contents: `run_node.py`, `run-node.sh` and the default `config.json` |
| `tests/` | The test suite |
| `docs/` | User documentation |

## Configuration While Developing

Nodes and the node that `DistributedModel` starts read the same `config.json`. Precedence is explicit arguments, then `TENSORLINK_<SECTION>_<KEY>` environment variables, then the config file, then defaults. See the [Configuration reference](../docs/use-tensorlink/configuration.md).

For local development, run everything on one machine with `"mode": "local"` in `config.json`, or `UserConfig(local_test=True)` from Python. See [Private clusters](../docs/use-tensorlink/private-clusters.md#local-testing).

## Running Tests

Run the full test suite. Adding `-s` shows node logging in real time:

```bash
poetry run pytest -s
```

Some useful variations:

```bash
poetry run pytest -x -q                       # stop at the first failure, quiet output
poetry run pytest tests/torch                 # one directory
poetry run pytest -k "qwen3-0.6b"             # tests matching a name
```

A few things to know:

- **Some tests start real nodes and download small Hugging Face models.** They need network access on the first run and can take a while. Tests that depend on running in a specific order use `pytest-order`, which is in the dev dependencies.
- **Hosting tests.** The model architecture tests cover a validator with hosting enabled, hosting with `host_fill`, and hosting disabled. They set `TENSORLINK_ML_HOST_FILL` for the life of the node group, so you don't need to edit a config to run them.
- **Some tests print instead of asserting.** The partitioning inspection tests print distribution tables for reading. Run them with `-s` to see the output.

## Code Quality

Before committing, run:

```bash
poetry run pre-commit run -a
```

This runs the hooks defined in `.pre-commit-config.yaml`, including Black (formatting) and Flake8 (linting). If a hook reformats files, it fails the commit. Stage the changes (`git add -u`) and commit again.

## Documentation

If you change `config.json` fields, `DistributedModel` arguments, node behavior or API endpoints, update the matching page in `docs/` in the same PR:

- Config fields: `docs/use-tensorlink/configuration.md`
- Node setup: `docs/use-tensorlink/node-quickstart.md` and `docs/use-tensorlink/nodes.md`
- `DistributedModel` and training: `docs/use-tensorlink/torch-integration.md`
- HTTP endpoints: `docs/use-tensorlink/api.md`

Check that internal links and anchors still resolve when you rename a heading or a file.

## Submitting Changes

1. Create a feature branch: `git checkout -b feature/your-feature-name`
2. Make your changes
3. Run tests: `poetry run pytest`
4. Run pre-commit: `poetry run pre-commit run -a`
5. Commit with a clear message. We use conventional prefixes such as `feat:`, `fix:`, `docs:`, `test:` and `chore:`
6. Push and create a PR

---

## Creating a New Release

Tensorlink uses [Poetry](https://python-poetry.org/) for packaging and follows
[PEP 440](https://peps.python.org/pep-0440/) versioning (`MAJOR.MINOR.PATCH`,
e.g. `0.4.1`). Releases are triggered by pushing a git tag. The CI workflow
handles building, publishing to PyPI, and creating the GitHub Release with
attached artifacts automatically.

> **Releases reach node operators immediately.** `run-node.sh` upgrades `tensorlink` from PyPI every time a node starts. A broken release takes running nodes down on their next restart, and PyPI never lets you re-upload a version number, so check the release before you tag it.

### Before you release

Run these on the commit you plan to tag:

1. **CI is green** on that commit, on every supported Python version in the matrix.
2. **Tests pass locally** from a fresh environment:

   ```bash
   poetry env remove --all
   poetry install --with dev
   poetry run pytest -q
   ```

3. **The built package installs and imports in a clean environment.** PyPI users resolve dependencies from the ranges in `pyproject.toml`, not from `poetry.lock`, so test the wheel itself:

   ```bash
   poetry build
   python3 -m venv /tmp/tl-test && source /tmp/tl-test/bin/activate
   pip install dist/tensorlink-*.whl
   pip check
   python -c "import tensorlink; from tensorlink.ml import DistributedModel; from tensorlink.config import load; print('ok')"
   deactivate
   ```

4. **New packages are in the wheel.** After adding a package, confirm it ships: `unzip -l dist/*.whl | grep <package>`.
5. **Docs match the release.** Config fields, defaults and links in `docs/` and the README reflect what you're shipping.

### Release steps

**1. Bump the version in `pyproject.toml`**

Use Poetry's built-in version command so it updates the file correctly:

```bash
# Explicit version
poetry version 0.4.1

# Or let Poetry increment for you
poetry version patch   # 0.4.0 → 0.4.1
poetry version minor   # 0.4.0 → 0.5.0
poetry version major   # 0.4.0 → 1.0.0
```

**2. Regenerate the lockfile**

```bash
poetry lock
```

**3. Commit and merge via PR**

```bash
git checkout -b release/0.4.1
git add pyproject.toml poetry.lock
git commit -m "chore: bump version to 0.4.1"
git push origin release/0.4.1
# Open a PR, get it reviewed, and merge to main
```

**4. Tag the release**

After the PR is merged and CI is green on main, pull main and push the tag:

```bash
git checkout main
git pull origin main
git tag v0.4.1
git push origin v0.4.1
```

> ⚠️ The tag **must match** the version in `pyproject.toml` exactly (minus the
> `v` prefix). The release workflow verifies this and will fail early if they
> don't match. Nothing will be published until they're in sync.

If a bad release does get out, yank it on PyPI (it stays installable by exact pin but is skipped by normal installs) and publish a fixed patch version.

---

## Questions?

Join our [Discord](https://discord.gg/aCW2kTNzJ2) for development discussions!