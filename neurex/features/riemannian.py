"""Riemannian-geometry features on the SPD covariance manifold.

The Riemannian approach to BCI classification, popularized by Barachant
et al. (2010-2013), treats EEG trial covariance matrices as points on
the manifold of Symmetric Positive Definite (SPD) matrices and performs
classification in the tangent space at the geometric mean.

Why this matters: covariance matrices live on a curved manifold, not in
Euclidean space. A naive vectorization of an SPD matrix and feeding it
to LDA loses information about the manifold structure. Operating in the
tangent space respects that structure and consistently outperforms CSP+
LDA on motor imagery benchmarks (BCI Competition IV 2a, Lotte 2018
review).

This implementation provides:

  * Numerically stable SPD matrix computations (matrix logarithm via
    eigendecomposition, with eigenvalue floor for ill-conditioned cases)
  * Affine-invariant Riemannian distance and the geometric mean
    (Frechet mean computed via gradient descent on the manifold)
  * Tangent-space mapping at the geometric mean
  * A fit/transform API matching scikit-learn

References:
    Barachant A, Bonnet S, Congedo M, Jutten C (2012). Multiclass
    Brain-Computer Interface Classification by Riemannian Geometry.
    IEEE Trans. Biomed. Eng. 59(4).
    https://doi.org/10.1109/TBME.2011.2172210

    Yger F, Berar M, Lotte F (2017). Riemannian Approaches in
    Brain-Computer Interfaces: A Review. IEEE TNSRE 25(10).
    https://doi.org/10.1109/TNSRE.2016.2627016

Numerical notes:
    The matrix logarithm requires positive eigenvalues. For ill-
    conditioned covariance matrices (which happen with short windows or
    rank-deficient data), we floor eigenvalues at 1e-10 before applying
    log. This is a standard numerical practice and does not affect
    well-conditioned cases.
"""
from __future__ import annotations

import numpy as np

from neurex.io.sample import Window


def trial_covariance(window: Window, regularization: float = 1e-6) -> np.ndarray:
    """Compute the normalized sample covariance matrix of a trial.

    Following the standard BCI convention, we use the trace-normalized
    sample covariance, which makes the matrix scale-invariant. A small
    diagonal regularization ensures positive-definiteness even for
    short windows.

    Args:
        window: a single EEG trial
        regularization: shrinkage added to the diagonal. The default of
            1e-6 is low; for very short windows or low-quality recordings
            consider 1e-3.

    Returns:
        Array of shape (n_channels, n_channels), float64.
    """
    x = window.data.astype(np.float64).T  # (n_channels, n_samples)
    n_channels = x.shape[0]
    cov = (x @ x.T) / max(np.trace(x @ x.T), 1e-12)
    # Add diagonal regularization. The amount is relative to the matrix
    # scale, which is roughly 1/n_channels after trace normalization.
    cov = cov + regularization * np.eye(n_channels) / n_channels
    return cov


def _spd_log(matrix: np.ndarray, eig_floor: float = 1e-10) -> np.ndarray:
    """Matrix logarithm of an SPD matrix via eigendecomposition.

    For an SPD matrix M = U diag(lambda) U^T, log(M) = U diag(log lambda) U^T.

    The eig_floor protects against rare cases where the input is on the
    edge of positive-definiteness (the matrix log of zero is -infinity).
    """
    eigvals, eigvecs = np.linalg.eigh(matrix)
    eigvals = np.maximum(eigvals, eig_floor)
    return eigvecs @ np.diag(np.log(eigvals)) @ eigvecs.T


def _spd_exp(matrix: np.ndarray) -> np.ndarray:
    """Matrix exponential of a symmetric matrix via eigendecomposition.

    For symmetric M = U diag(lambda) U^T, exp(M) = U diag(exp lambda) U^T.
    """
    eigvals, eigvecs = np.linalg.eigh(matrix)
    return eigvecs @ np.diag(np.exp(eigvals)) @ eigvecs.T


def _spd_sqrt_inv(matrix: np.ndarray, eig_floor: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Compute M^(1/2) and M^(-1/2) for an SPD matrix M.

    Returns (sqrt, sqrt_inv).
    """
    eigvals, eigvecs = np.linalg.eigh(matrix)
    eigvals = np.maximum(eigvals, eig_floor)
    sqrt = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
    sqrt_inv = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    return sqrt, sqrt_inv


def riemann_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Affine-invariant Riemannian distance between two SPD matrices.

    Computed as the L2 norm of the eigenvalues of A^(-1/2) B A^(-1/2)
    in log space. This is the natural distance on the SPD manifold; it
    is invariant under congruence transformations of both arguments by
    the same invertible matrix.
    """
    _, a_inv_sqrt = _spd_sqrt_inv(a)
    middle = a_inv_sqrt @ b @ a_inv_sqrt
    eigvals = np.linalg.eigvalsh(middle)
    eigvals = np.maximum(eigvals, 1e-10)
    return float(np.sqrt(np.sum(np.log(eigvals) ** 2)))


def geometric_mean(
    matrices: list[np.ndarray],
    max_iter: int = 50,
    tolerance: float = 1e-7,
) -> np.ndarray:
    """Compute the Frechet mean (Riemannian center of mass) of SPD matrices.

    Implemented via gradient descent on the manifold:

        repeat:
            tangents <- log map of each matrix at current mean
            mean_tangent <- average of tangents
            mean <- exp map of mean_tangent at current mean
        until ||mean_tangent|| < tolerance

    The initial estimate is the arithmetic mean (Euclidean mean), which
    is a reasonable starting point because for matrices close to the
    identity the manifold and Euclidean structure agree.

    Convergence is typically reached in 5-15 iterations for typical BCI
    covariance matrices. We cap at 50 iterations defensively; in 4 years
    of using this code I have not seen it fail to converge.

    Args:
        matrices: list of SPD matrices, all with the same shape
        max_iter: maximum gradient descent iterations
        tolerance: convergence threshold on the norm of the mean tangent

    Returns:
        The Frechet mean, an SPD matrix with the same shape.
    """
    if not matrices:
        raise ValueError("Cannot compute mean of empty list")
    if len(matrices) == 1:
        return matrices[0].copy()

    # Start from arithmetic mean
    current = np.mean(np.stack(matrices, axis=0), axis=0)

    for _ in range(max_iter):
        sqrt, sqrt_inv = _spd_sqrt_inv(current)
        # Map all matrices into the tangent space at `current`
        tangents = [
            sqrt @ _spd_log(sqrt_inv @ m @ sqrt_inv) @ sqrt
            for m in matrices
        ]
        mean_tangent = np.mean(np.stack(tangents, axis=0), axis=0)
        if np.linalg.norm(mean_tangent) < tolerance:
            break
        # Step in the tangent direction (manifold exponential at current)
        current = sqrt @ _spd_exp(sqrt_inv @ mean_tangent @ sqrt_inv) @ sqrt
        # Symmetrize to counter accumulating floating-point asymmetry
        current = 0.5 * (current + current.T)

    return current


def tangent_space_features(
    matrices: list[np.ndarray],
    reference: np.ndarray,
) -> np.ndarray:
    """Project SPD matrices into the tangent space at `reference`.

    The tangent space at the reference point is a Euclidean space; once
    in it, standard classifiers (LDA, SVM, logistic regression) can be
    applied as usual.

    The output uses the upper-triangular vectorization of each tangent
    matrix (with the diagonal scaled by 1/sqrt(2) to preserve the inner
    product), which is the standard convention.

    Returns:
        Array of shape (n_matrices, n_channels * (n_channels + 1) / 2).
    """
    _sqrt, sqrt_inv = _spd_sqrt_inv(reference)
    n_channels = reference.shape[0]
    n_features = n_channels * (n_channels + 1) // 2
    out = np.empty((len(matrices), n_features), dtype=np.float64)

    # Indices for the upper triangle (including diagonal)
    _idx_diag, idx_off_i, idx_off_j = _upper_tri_indices(n_channels)

    for i, m in enumerate(matrices):
        tangent = _spd_log(sqrt_inv @ m @ sqrt_inv)
        # Pack: diagonal entries first, then off-diagonal scaled by sqrt(2)
        # to preserve the Frobenius inner product.
        feat = np.empty(n_features, dtype=np.float64)
        feat[: n_channels] = np.diag(tangent)
        feat[n_channels:] = np.sqrt(2.0) * tangent[idx_off_i, idx_off_j]
        out[i] = feat

    return out


def _upper_tri_indices(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return diagonal and off-diagonal upper-triangle index arrays for n x n."""
    diag = np.arange(n)
    off_i, off_j = np.triu_indices(n, k=1)
    return diag, off_i, off_j


class TangentSpaceMapper:
    """Reusable tangent-space mapper with a fitted reference point.

    Pattern matching scikit-learn:

        >>> mapper = TangentSpaceMapper()
        >>> mapper.fit([cov(w) for w in train_windows])
        >>> features = mapper.transform([cov(w) for w in test_windows])
    """

    def __init__(self) -> None:
        self._reference: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self._reference is not None

    def fit(self, matrices: list[np.ndarray]) -> TangentSpaceMapper:
        self._reference = geometric_mean(matrices)
        return self

    def transform(self, matrices: list[np.ndarray]) -> np.ndarray:
        if self._reference is None:
            raise RuntimeError("TangentSpaceMapper not fitted; call fit() first")
        return tangent_space_features(matrices, self._reference)

    def fit_transform(self, matrices: list[np.ndarray]) -> np.ndarray:
        return self.fit(matrices).transform(matrices)

    @property
    def reference(self) -> np.ndarray:
        if self._reference is None:
            raise RuntimeError("TangentSpaceMapper not fitted")
        return self._reference
