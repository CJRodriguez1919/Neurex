# Quickstart

End-to-end real-time motor imagery decoding in ~30 lines of Python:

```python
from neurex.io.board import open_board
from neurex.decoders.decoder import MotorImageryDecoder
from neurex.streaming.pipeline import Pipeline, PipelineConfig
from neurex.preprocess.filters import FilterSpec

decoder = MotorImageryDecoder()
decoder.fit(training_windows, training_labels)

board = open_board("brainflow:cyton", serial_port="/dev/ttyUSB0")
pipeline = Pipeline(
    board=board,
    decoder=decoder,
    config=PipelineConfig(
        window_seconds=2.0,
        stride_seconds=0.5,
        filter=FilterSpec(bandpass=(8.0, 30.0), notch_hz=50.0),
    ),
)

for decision in pipeline.decisions():
    print(f"{decision.label}  conf={decision.confidence:.2f}")
```

The pipeline streams samples from the board, applies a stateful causal
filter, slides a window across the buffer, and yields a `Decision` every
`stride_seconds`.

There is no separate background thread; the pipeline runs on whichever
thread calls `.decisions()`. If you want concurrency, wrap it.

## Without hardware

The synthetic board generates plausibly-shaped EEG with controllable
planted features. It runs in CI; it should work on your laptop:

```python
board = open_board("synthetic")
```

Everything downstream is unchanged.
