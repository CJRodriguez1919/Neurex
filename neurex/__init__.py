"""Neurex: an open-source brain-computer interface software stack.

Neurex sits on top of consumer EEG hardware (OpenBCI Cyton/Ganglion, Muse,
Neurosity Crown, Emotiv EPOC, etc.) and provides the signal processing,
feature extraction, and decoding pipelines that turn raw electrode samples
into intent.

What it decodes (today):
    * motor imagery (left hand vs right hand vs rest)
    * focus / attention state (continuous scalar 0-1)
    * P300 event-related potentials (for spellers and binary choice)
    * SSVEP (steady-state visual evoked potentials, for high-throughput selection)
    * emotional valence (positive / negative / neutral)

What it is not:
    Neurex is not hardware. We do not sell a headset. We do not ship
    firmware. Neurex is the layer between your headset and your application.

    Neurex is not a clinical device. Nothing in this repository is approved
    for medical diagnosis or treatment. The project is for research,
    education, and consumer applications.

License: MIT. See LICENSE.
"""
from neurex._version import __version__

__all__ = ["__version__"]
