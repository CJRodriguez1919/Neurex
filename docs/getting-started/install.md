# Installation

## Base install

```bash
pip install neurex
```

This installs the core package plus the synthetic board.

Required Python: 3.11+. We test against 3.11, 3.12, and 3.13.

## Optional dependencies

For real EEG hardware:

```bash
pip install "neurex[brainflow]"   # OpenBCI, Muse, Crown, Emotiv
pip install "neurex[lsl]"         # any device with an LSL outlet
```

For visualization (matplotlib + seaborn, used in notebooks):

```bash
pip install "neurex[viz]"
```

For all extras at once:

```bash
pip install "neurex[all]"
```

## Development install

```bash
git clone https://github.com/CJRodriguez1919/Neurex
cd Neurex
pip install -e ".[dev]"
pre-commit install
```

This installs Neurex in editable mode along with all dev dependencies.
Run `pytest` to confirm the install worked.
