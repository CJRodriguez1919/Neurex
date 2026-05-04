# Hardware compatibility

Neurex is hardware-agnostic by design. Anything that exposes a stream
of EEG samples can be made to work; we ship adapters for the common
cases.

## Verified compatible

| Headset | Channels | Sample rate | Adapter | Notes |
|---------|----------|-------------|---------|-------|
| OpenBCI Cyton | 8 | 250 Hz | `brainflow:cyton` | Serial port required |
| OpenBCI Cyton+Daisy | 16 | 125 Hz | `brainflow:cyton_daisy` | Serial port required |
| OpenBCI Ganglion | 4 | 200 Hz | `brainflow:ganglion` | Bluetooth |
| Muse 2 | 4 | 256 Hz | `brainflow:muse_2` | Bluetooth |
| Muse S | 4 | 256 Hz | `brainflow:muse_s` | Bluetooth |
| Neurosity Crown | 8 | 256 Hz | `brainflow:neurosity_crown` | WiFi |
| OpenBCI Galea | 16 | 250 Hz | `brainflow:galea` | Includes EOG, EMG channels |
| Any LSL outlet | varies | varies | `lsl` | Most academic rigs |

## Not yet supported

- BIOPAC systems (LSL bridge needed; PRs welcome)
- Mensia Koala (proprietary protocol)
- Tobii Pro (eye-tracking, not EEG, but sometimes asked about)

## Synthetic board

For development and CI:

```python
from neurex.io.board import open_board
board = open_board("synthetic")
```

The synthetic board generates plausibly-shaped EEG: 1/f baseline, alpha
bump near 10 Hz, configurable planted motor-imagery patterns. It is the
same shape as a real board to the rest of the pipeline; it is not a
substitute for testing on real hardware before claiming a decoder works.
