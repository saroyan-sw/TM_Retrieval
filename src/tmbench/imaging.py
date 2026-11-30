"""Second phase-retrieval stage: recover a known test pattern from speckle."""

import numpy as np

from .solvers.prvamp.utils import align_phase, phase_nmse
from .solvers.wf import WFConfig, WirtingerFlow


def reconstruct_image(matrix, intensities, target, *, seed=0, iterations=500):
    """Fit the input field using a previously calibrated TM.

    The returned coefficient vector is aligned only for evaluation against the
    known held-out target. Alignment never enters the reconstruction solver.
    """
    A = np.asarray(matrix)
    I = np.asarray(intensities, dtype=float)
    x = np.asarray(target)
    if A.ndim != 2 or A.shape[1:] != x.shape or I.shape != (A.shape[0],):
        raise ValueError('Expected TM (detectors, modes), intensity vector, and target vector')
    if A.shape[0] < 4*A.shape[1]:
        raise ValueError('At least four detector measurements per input mode are required')
    if not np.isfinite(A).all() or not np.isfinite(I).all() or np.any(I < 0):
        raise ValueError('TM and intensities must be finite and intensities nonnegative')
    solver = WirtingerFlow(A)
    initial = solver.spectral_initialize(I, iterations=50, seed=seed)
    fit = solver.fit(I, initial, WFConfig(policy='original', max_iter=iterations))
    aligned = align_phase(fit.x, x)
    score = dict(status=fit.status, iterations=len(fit.history),
                 phase_nmse=float(phase_nmse(fit.x, x)),
                 relative_amplitude_residual=float(
                     np.linalg.norm(np.abs(A @ fit.x)-np.sqrt(I))/np.linalg.norm(np.sqrt(I))))
    if np.isrealobj(x) and np.isin(x, (-1, 1)).all():
        score['binary_pattern_accuracy'] = float(np.mean(np.where(aligned.real >= 0, 1, -1) == x))
    return fit.x, score
