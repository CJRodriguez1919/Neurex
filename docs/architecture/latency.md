# Latency budget

A real-time BCI pipeline has a fixed latency budget from neural event
to decoded output. Knowing where the budget goes is essential for
designing applications.

## Where time goes

Numbers below are measured on an Apple M2 Air with the synthetic board
at 250 Hz, 8 channels, 2-second window, 0.5-second stride.

| Stage | Time |
|-------|------|
| Sample acquisition (per chunk of 32 samples) | 0.1 ms |
| Notch + bandpass filter (causal lfilter on 32 samples) | 0.4 ms |
| Window assembly from ring buffer | 0.05 ms |
| CSP transform | 0.6 ms |
| LDA scoring | 0.05 ms |
| **Total compute per decision** | **1.2 ms** |

The dominant latency is NOT compute. It is:

| Source | Time |
|--------|------|
| Causal filter group delay (200ms at 8-30 Hz) | ~20 ms |
| Window length (2 seconds, half = 1 second of "look-back") | 1000 ms |
| Stride (0.5 seconds, average half-stride wait) | 250 ms |
| **Total perceived latency** | **~1270 ms** |

The window length dominates. To reduce perceived latency, shrink the
window; the trade-off is reduced classifier accuracy because shorter
windows have less signal. 1-second windows are the typical lower bound
for motor imagery.

## Memory

The pipeline allocates a ring buffer sized to twice the window length:

`memory = 2 * window_seconds * sampling_rate * n_channels * 4 bytes`

A 4-second window at 250 Hz with 16 channels is 64 KB. Not memory bound.
