# Architecture

Neurex is one Python package with a small set of subpackages, each
owning one concern. A `Pipeline` orchestrates them. This document is
about the choices that matter, not the obvious ones.

## One process, no separate workers

The whole stack runs in one Python process. Sample acquisition,
filtering, windowing, decoding, all of it happens on whatever thread
calls `Pipeline.decisions()`. Most BCI rigs run as a single Python
script next to the hardware; we do not need an actor system.

If your application needs to do other work while the pipeline runs,
wrap the iterator in a thread or asyncio task at the application layer.
Neurex does not own concurrency by design.

## Why float32 everywhere

EEG hardware tops out at 24-bit ADCs. Float32 has 24 bits of mantissa.
Carrying float64 through the pipeline doubles memory pressure and
halves cache utilization for no precision benefit. We coerce to float32
at the IO boundary and stay there until the application is done.

The exception is filter design and CSP eigenvalue solving. Internal
computations in `scipy.signal` and `np.linalg.eigh` happen in float64
because numerical conditioning matters there; we cast back to float32
at the public API boundary.

## Why filtfilt offline, lfilter online

`scipy.signal.filtfilt` runs the filter forward and backward, producing
zero phase distortion. It is the right choice for offline analysis. It
is the wrong choice for real-time work because it requires the full
window to exist before filtering can start; you cannot use it in a
stream without re-introducing latency equal to half the window.

For streaming, we use stateful `lfilter` with carried `zi` state. This
is causal, introduces phase lag, and runs at constant time per sample.
The trade-off is that real-time decisions arrive a few hundred
milliseconds late relative to the underlying brain event. This is
unavoidable in any real-time BCI; we do not pretend otherwise.

The offline `filter_window` and the online `OnlineFilter` are
deliberately separate functions with different signatures. We do not
provide a single `filter()` that picks one or the other based on a
flag, because the latency contract is too different to hide.
