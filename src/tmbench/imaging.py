"""Image recovery and evaluation are separate: targets never enter inference."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .solvers.prvamp import SVDLinear
from .solvers.prvamp.release import ReleasePrVAMP, ReleaseVAMPConfig
from .solvers.prvamp.utils import align_phase, phase_nmse
from .solvers.wf import WFConfig, WirtingerFlow


def image_metrics(matrix, intensities, estimate, target):
    A, I, x, truth = map(np.asarray, (matrix, intensities, estimate, target))
    if x.shape != truth.shape or A.shape != (I.size, x.size):
        raise ValueError('Incompatible matrix, observation, estimate, or target shape')
    if not all(np.isfinite(v).all() for v in (A, I, x, truth)):
        raise ValueError('Image metrics require finite inputs')
    if np.any(I < 0) or not np.any(I > 0):
        raise ValueError('Positive intensity energy required')
    aligned = align_phase(x, truth)
    score = dict(phase_nmse=phase_nmse(x, truth), relative_amplitude_residual=float(
        np.linalg.norm(np.abs(A @ x)-np.sqrt(I))/np.linalg.norm(np.sqrt(I))))
    if np.isrealobj(truth) and np.isin(truth, (-1, 1)).all():
        predicted = np.where(aligned.real >= 0, 1, -1)
        recalls = [np.mean(predicted[truth == value] == value)
                   for value in (-1, 1) if np.any(truth == value)]
        score.update(binary_pattern_accuracy=float(np.mean(predicted == truth)),
                     balanced_binary_accuracy=float(np.mean(recalls)),
                     majority_class_accuracy=float(max(np.mean(truth == -1), np.mean(truth == 1))))
    return score


class ImageReconstructor:
    """Share matrix preparation across test frames. No target argument here."""
    def __init__(self, matrix, method='gs_prvamp'):
        self.A = np.asarray(matrix)
        if (self.A.ndim != 2 or min(self.A.shape) == 0
                or not np.isfinite(self.A).all()):
            raise ValueError('Expected a finite nonempty matrix')
        if self.A.shape[0] < 4*self.A.shape[1]:
            raise ValueError('At least four detector measurements per input mode are required')
        if method not in ('gs_prvamp', 'gs', 'real_gs', 'wf', 'wf_original'):
            raise ValueError('Unknown image reconstruction method')
        self.method = method
        if method == 'real_gs':
            self.adjoint = self.A.conj().T
            self.real_factor = cho_factor((self.adjoint @ self.A).real, lower=True)
            self.model = None
        else:
            self.model = (SVDLinear(self.A) if method in ('gs_prvamp', 'gs')
                          else WirtingerFlow(self.A))

    def reconstruct(self, intensities, *, seed=0, iterations=200, gs_iterations=200):
        I = np.asarray(intensities, float)
        if (I.shape != (self.A.shape[0],) or not np.isfinite(I).all()
                or np.any(I < 0) or not np.any(I > 0)):
            raise ValueError('Expected finite nonnegative intensities with positive energy')
        if type(iterations) is not int or iterations < 1 or type(gs_iterations) is not int or gs_iterations < 1:
            raise ValueError('Iteration counts must be positive integers')
        if self.method == 'real_gs':
            # The physical SLM input is real. Rowwise conjugation of a TM is
            # invisible on real calibration probes, so preserve that domain
            # during inverse imaging. This is an explicit extension, not the
            # released complex solver. Three fixed starts use measurements only.
            y = np.sqrt(I)
            rng = np.random.default_rng(seed)
            candidates, residuals = [], []
            for _ in range(3):
                x = rng.standard_normal(self.A.shape[1])
                for iteration in range(iterations):
                    z = self.A @ x
                    phase = np.divide(z, abs(z), out=np.ones_like(z), where=abs(z) > 0)
                    x = cho_solve(self.real_factor, (self.adjoint @ (y*phase)).real, check_finite=False)
                residuals.append(float(np.linalg.norm(abs(self.A @ x)-y)/np.linalg.norm(y)))
                candidates.append(x)
            best = int(np.argmin(residuals))
            return candidates[best], dict(method=self.method, status='max_iter_reached',
                iterations=iterations, restarts=3, restart_amplitude_residuals=residuals,
                selected_restart=best, selection='observed_amplitude_residual', signal_domain='real')
        if self.method.startswith('wf'):
            initial = self.model.spectral_initialize(I, iterations=50, seed=seed)
            original = self.method == 'wf_original'
            result = self.model.fit(I, initial, WFConfig(
                policy='original' if original else 'adaptive', max_iter=iterations,
                normalize_operator=not original))
            return result.x, dict(method=self.method, status=result.status,
                                  iterations=len(result.history), initial_loss=result.initial_loss,
                                  final_loss=result.final_loss)
        y = np.sqrt(I)
        rng = np.random.default_rng(seed)
        # Literal GS.m initializer: exp(2*pi*rand), with NO imaginary unit.
        initial = self.model.pseudoinverse(y*np.exp(2*np.pi*rng.random(len(y))))
        for _ in range(gs_iterations):
            field = self.model.forward(initial)
            phase = np.divide(field, abs(field), out=np.ones_like(field), where=abs(field) > 0)
            initial = self.model.pseudoinverse(y*phase)
        residual = float(np.linalg.norm(abs(self.model.forward(initial))-y)/np.linalg.norm(y))
        info = dict(method=self.method, initializer='literal_Rice_GS_m',
                    gs_iterations=gs_iterations, gs_relative_amplitude_residual=residual)
        if self.method == 'gs':
            return initial, dict(info, status='max_iter_reached', iterations=gs_iterations)
        noise = max(float(np.mean((y-abs(self.model.forward(initial)))**2)),
                    1e-12*float(np.mean(I)))
        solver = ReleasePrVAMP(self.model, ReleaseVAMPConfig(max_iter=iterations))
        errors = []
        for multiplier in (1, 2, 4):
            try:
                result = solver.fit(y, x0=initial, noise_variance=multiplier*noise)
                return result.x, dict(info, status=result.status, iterations=len(result.history),
                                      noise_variance=noise*multiplier, noise_retry_errors=errors,
                                      output_channel=solver.config.output_channel,
                                      backend='numpy_VampGlmEst2_r633_equations')
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                errors.append(str(error))
        # The release prints that it falls back to GS but actually writes zero.
        # Keep a usable GS estimate AND expose the failure explicitly.
        return initial, dict(info, status='prvamp_failed_gs_fallback', iterations=0,
                             noise_retry_errors=errors)


def reconstruct_image(matrix, intensities, target, *, seed=0, iterations=500, method='wf'):
    model = ImageReconstructor(matrix, method)
    estimate, info = model.reconstruct(intensities, seed=seed, iterations=iterations)
    return estimate, dict(info, **image_metrics(matrix, intensities, estimate, target))
