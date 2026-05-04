# Neurex

Open-source brain-computer interface software stack.

Neurex sits between consumer EEG hardware and your application. It owns
the signal processing, feature extraction, and decoding pipelines that
turn raw electrode samples into intent. It is the layer everyone with a
headset ends up writing themselves; we wrote it once, carefully, and
gave it away.

## What it decodes today

| Decoder | Description | Reference |
|---------|-------------|-----------|
| `motor_imagery` | Left vs right hand imagined movement | Pfurtscheller, 2000 |
| `focus` | Continuous attention scalar | Pope-Bogart-Bartolome, 1995 |
| `p300` | Event-related potential for spellers | Donchin & Smith, 1970 |
| `ssvep` | Steady-state visual evoked potentials | Vialatte et al., 2010 |
| `valence` | Emotional valence from frontal asymmetry | Davidson, 1992 |

## What it is NOT

- Not a medical device
- Not an LLM project
- Not a hardware company
- Not finished, but real

## Install

```bash
pip install neurex
```

For real hardware:

```bash
pip install "neurex[brainflow]"
pip install "neurex[lsl]"
```

See the [Quickstart](getting-started/quickstart.md) for a 30-second
pipeline example.
