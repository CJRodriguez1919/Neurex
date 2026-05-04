# References

This is the bibliography for the algorithms implemented in Neurex.
Every implemented algorithm has a citation here. If you implement a new
algorithm in this codebase, add its primary reference (and, where
relevant, follow-up papers that informed implementation choices).

## Spatial filtering

**CSP.** Pfurtscheller G, Neuper C (2001). Motor imagery and direct
brain-computer communication. *Proceedings of the IEEE* 89(7).
doi:10.1109/5.939829

Koles ZJ (1991). The quantitative extraction and topographic mapping of
the abnormal components in the clinical EEG. *Electroencephalography
and Clinical Neurophysiology* 79(6). The original CSP formulation,
predating the BCI application.

**Filter Bank CSP (FBCSP).** Ang KK, Chin ZY, Zhang H, Guan C (2008).
Filter Bank Common Spatial Pattern (FBCSP) in Brain-Computer Interface.
*IEEE IJCNN 2008*. doi:10.1109/IJCNN.2008.4634130

Ang KK, Chin ZY, Wang C, Guan C, Zhang H (2012). Filter bank common
spatial pattern algorithm on BCI competition IV datasets 2a and 2b.
*Frontiers in Neuroscience* 6:39.

## Riemannian methods

**Tangent-space classification.** Barachant A, Bonnet S, Congedo M,
Jutten C (2012). Multiclass Brain-Computer Interface Classification by
Riemannian Geometry. *IEEE Trans. Biomed. Eng.* 59(4).
doi:10.1109/TBME.2011.2172210

**Review.** Yger F, Berar M, Lotte F (2017). Riemannian Approaches in
Brain-Computer Interfaces: A Review. *IEEE TNSRE* 25(10).
doi:10.1109/TNSRE.2016.2627016

**Geometric mean computation.** Moakher M (2005). A differential
geometric approach to the geometric mean of symmetric positive-definite
matrices. *SIAM J. Matrix Analysis* 26(3).

## Covariance estimation

**Ledoit-Wolf shrinkage.** Ledoit O, Wolf M (2004). A well-conditioned
estimator for large-dimensional covariance matrices. *Journal of
Multivariate Analysis* 88(2). doi:10.1016/S0047-259X(03)00096-4

**OAS.** Chen Y, Wiesel A, Eldar YC, Hero AO (2010). Shrinkage
Algorithms for MMSE Covariance Estimation. *IEEE Trans. Signal
Processing* 58(10). doi:10.1109/TSP.2010.2053029

## Independent Component Analysis

**FastICA.** Hyvarinen A (1999). Fast and robust fixed-point algorithms
for independent component analysis. *IEEE Trans. Neural Networks* 10(3).
doi:10.1109/72.761722

**ICA for EEG artifacts.** Delorme A, Sejnowski T, Makeig S (2007).
Enhanced detection of artifacts in EEG data using higher-order
statistics and independent component analysis. *NeuroImage* 34(4).

## Decoders

**P300 speller.** Farwell LA, Donchin E (1988). Talking off the top of
your head: toward a mental prosthesis utilizing event-related brain
potentials. *Electroencephalogr Clin Neurophysiol* 70(6).
doi:10.1016/0013-4694(88)90149-6

**P300 SWLDA.** Krusienski DJ, Sellers EW, McFarland DJ, Vaughan TM,
Wolpaw JR (2008). Toward enhanced P300 speller performance. *Journal
of Neuroscience Methods* 167(1).

**SSVEP via CCA.** Lin Z, Zhang C, Wu W, Gao X (2007). Frequency
Recognition Based on Canonical Correlation Analysis for SSVEP-based
BCIs. *IEEE Trans. Biomed. Eng.* 54(6). doi:10.1109/TBME.2006.889197

**SSVEP high-speed spelling.** Chen X, Wang Y, Nakanishi M, Gao X,
Jung TP, Gao S (2015). High-speed spelling with a noninvasive
brain-computer interface. *PNAS* 112(44).

**Frontal alpha asymmetry.** Davidson RJ (1992). Anterior cerebral
asymmetry and the nature of emotion. *Brain and Cognition* 20(1).

## Reviews

Lotte F, Bougrain L, Cichocki A, Clerc M, Congedo M, Rakotomamonjy A,
Yger F (2018). A review of classification algorithms for EEG-based
brain-computer interfaces: a 10 year update. *J. Neural Eng.* 15(3).
doi:10.1088/1741-2552/aab2f2 (the standard reference for the state of
the field; required reading)

Wolpaw JR, Birbaumer N, McFarland DJ, Pfurtscheller G, Vaughan TM
(2002). Brain-computer interfaces for communication and control.
*Clinical Neurophysiology* 113(6). The original survey of the field.

## Adjacent open-source projects

These are not citations in the academic sense, but every BCI library
owes a debt to the projects that came before. Particular thanks to:

- **MNE-Python** (https://mne.tools): the reference Python EEG
  analysis library
- **PyRiemann** (https://github.com/pyRiemann/pyRiemann): comprehensive
  Riemannian methods for BCI
- **BCILAB** (https://www.sccn.ucsd.edu/wiki/BCILAB): MATLAB-based BCI
  toolbox that established many design patterns
- **BrainFlow** (https://brainflow.org): hardware abstraction for
  consumer EEG; we wrap their adapters
- **OpenViBE** (http://openvibe.inria.fr): open-source BCI platform
- **EEGLAB** (https://sccn.ucsd.edu/eeglab): MATLAB toolbox, source
  of the standard ICA-for-artifact-rejection workflow
