# Architecture

Neurex is one Python package with a small set of subpackages, each owning one concern. A `Pipeline` orchestrates them. This document is about the choices that matter, not the obvious ones.

## One process, no separate workers

The whole stack runs in one Python process. Sample acquisition, filtering, windowing, decoding, all of it happens on whatever thread calls `Pipeline.decisions()`. Most BCI rigs run as a single Python script next to the hardware; we do not need an actor system.

If your application needs to do other work (render a UI, drive a robot, talk to a server) while the pipeline runs, wrap the iterator in a thread or asyncio task at the application layer. Neurex does not own concurrency by design. Adding a built-in thread pool would force every user to think about which thread their callback runs on; not adding one means people who do not care never have to.

## Why float32 everywhere

EEG hardware tops out at 24-bit ADCs. Float32 has 24 bits of mantissa. Carrying float64 through the pipeline doubles memory pressure and halves cache utilization for no precision benefit. We coerce to float32 at the IO boundary and stay there until the application is done with the data.

The exception is filter design and CSP eigenvalue solving. Internal computations in `scipy.signal` and `np.linalg.eigh` happen in float64 because numerical conditioning matters there; we cast back to float32 at the public API boundary.

## Why filtfilt offline, lfilter online

`scipy.signal.filtfilt` runs the filter forward and backward, producing zero phase distortion. It is the right choice for offline analysis. It is the wrong choice for real-time work because it requires the full window to exist before filtering can start; you cannot use it in a stream without re-introducing latency equal to half the window.

For streaming, we use stateful `lfilter` with carried `zi` state. This is causal, introduces phase lag (about 0.5 / cutoff_hz seconds at the band edge), and runs at constant time per sample. The trade-off is that real-time decisions arrive a few hundred milliseconds late relative to the underlying brain event. This is unavoidable in any real-time BCI; we do not pretend otherwise.

The offline `filter_window` and the online `OnlineFilter` are deliberately separate functions with different signatures. We do not provide a single `filter()` that picks one or the other based on a flag, because the latency contract is too different to hide.

## Why CSP+LDA for motor imagery instead of deep learning

Two reasons. The first is honest: CSP+LDA is the field's standard recipe and has been since Pfurtscheller (2000). It works. Reproducing it lets people compare new algorithms against a baseline that everyone in BCI knows.

The second is practical: motor imagery datasets are tiny (typically 30-100 trials per class per subject). Deep models overfit. There is recent work on transfer learning across subjects that helps, but it adds substantial complexity and runtime cost for marginal gains on the typical end-user case. We may add a deep-learning decoder later as an optional extra, but it will not be the default.

## Why the engagement index for focus, not a learned model

The Pope-Bogart-Bartolome engagement index (beta / (theta + alpha) over frontal channels) was published in 1995 and works across subjects with minimal calibration. A learned model can do better on a single subject after a long calibration session, but the wins are not large enough to justify the calibration burden for the typical use case.

The decoder accepts pluggable feature extractors, so a research user can swap in a learned model with a few lines of code. The default stays the index because the default has to work for someone's first session.

## Why no ICA in the default preprocessing

Independent Component Analysis is the standard tool for removing eye blinks and muscle artifacts from EEG. We did not include it by default for two reasons:

1. ICA needs a reasonably long window to converge (30+ seconds typical). Real-time pipelines on 1-2 second windows cannot run it.
2. ICA component selection (which components are artifact, which are brain signal) is hard to automate. Most production BCI systems use ICA offline during calibration, then apply the resulting unmixing matrix online. This works but is enough complexity that it deserves its own subpackage when someone needs it.

For now the default pipeline relies on bandpass filtering, common-average referencing, and per-trial rejection of windows whose maximum amplitude exceeds a threshold. This is enough for clean recordings and low-impedance setups. The ICA module is on the roadmap.

## Why we do not ship a board

Hardware is its own business. The market already has good consumer EEG hardware (OpenBCI, Muse, Crown). What is missing is the software layer that connects them to applications. Building a headset would mean we are competing for users' attention against the hardware companies whose libraries we want to wrap. Staying software-only means everyone with a headset is a potential user.

The synthetic board exists for tests and dev. It is not a product. It generates plausibly-shaped EEG with planted features that the decoders can learn; it is not a substitute for a real device.

## Why MIT and not a copyleft license

BCI research is in a period where infrastructure that is freely usable in commercial work has more impact than infrastructure that is freely modifiable but commercially restricted. We want consumer apps, indie hardware experiments, and clinical-pipeline research to all be able to use this without lawyer involvement.

If you fork Neurex into a closed-source product, that is fine. Send patches back when you can.

## What we considered and did not ship

**Built-in MNE-Python interop.** MNE is the standard library for offline EEG analysis. Loading and converting between MNE's `Raw` / `Epochs` and Neurex's `Window` is trivial. We chose not to depend on MNE because it is heavy and most real-time use cases do not need it. Users who need MNE can convert at the boundary.

**A web UI.** A browser dashboard that visualizes decoder output in real time would be useful and is on the roadmap. We did not ship it on day one because the visualization concerns are different enough from the decoding concerns that they belong in their own package.

**Inverse modeling / source localization.** Going from electrode signals to estimated cortical source activity requires a head model and a forward solution. This is a significant subproject of its own and Neurex is not the right starting point. Researchers who need source-level analysis should use MNE for that step.

**Built-in transfer learning.** Cross-subject decoding is an active research area; including a half-good solution in the default pipeline would mislead users. Once we have something we believe works robustly across subjects, it goes in.

## Operational notes

- Sample rates above 1 kHz are supported but not the focus. Most consumer hardware tops out at 250 or 500 Hz; that is what the defaults assume.
- The pipeline allocates a ring buffer sized to twice the window length. Memory footprint is `2 * window_seconds * sampling_rate_hz * n_channels * 4` bytes plus some overhead. A 4-second window at 250 Hz with 16 channels is 64 KB. This is not a memory-bound system.
- Decoder fit times are seconds, not minutes, on typical training sets. CSP eigendecomposition is the heaviest step at O(n_channels^3); even with 32 channels this is well under a second.
- We explicitly do not support GPU. The pipeline is small enough that NumPy + SciPy on a single CPU core is faster than dispatching to a GPU because of the per-call overhead. If a deep-learning decoder lands later, that one will use GPU at fit time.
