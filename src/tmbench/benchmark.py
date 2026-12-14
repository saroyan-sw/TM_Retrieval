"""Solver dispatch and measurements shared by the I11 and I12 campaigns."""

from dataclasses import dataclass, replace
import time

import numpy as np

from .solvers.bayes import Design, prgamp, prsamp, prvbem
from .solvers.gs import GerchbergSaxton
from .solvers.phaselift import OperatorPhaseLift, OperatorPhaseLiftConfig
from .solvers.phasemax import OperatorPhaseMax, PhaseMaxConfig
from .solvers.prvamp import PrVAMP, SVDLinear, VAMPConfig
from .solvers.prvamp.release import ReleasePrVAMP, ReleaseVAMPConfig
from .solvers.prvamp.linear import matvec
from .solvers.prvamp.utils import complex_normal
from .solvers.wf import WFConfig, WirtingerFlow


PAPER_ITERATIONS = {
    'prgamp': 50, 'prsamp': 50, 'prvbem': 50, 'prvamp': 50,
    'gs50': 50, 'gs100': 100, 'wf50': 50, 'wf500': 500,
    'phaselift': 50, 'phasemax': 50,
}
AMP_METHODS = frozenset(('prgamp', 'prvbem', 'prsamp', 'prvamp'))


def method_family(method):
    if method.startswith('gs'):
        return 'gs'
    if method.startswith('wf'):
        return 'wf'
    if method == 'phaselift_zero':
        return 'phaselift'
    if method == 'phasemax_random':
        return 'phasemax'
    return method


def prepare(family, X):
    if family == 'prvamp':
        return SVDLinear(X)
    if family in ('prvbem', 'prsamp', 'prgamp'):
        return Design(X, gram=family != 'prgamp')
    if family == 'gs':
        return GerchbergSaxton(X, rcond=1e-12)
    if family == 'wf':
        return WirtingerFlow(X)
    if family == 'phaselift':
        return OperatorPhaseLift(X, OperatorPhaseLiftConfig(solver_time_limit_seconds=3600))
    if family == 'phasemax':
        model = OperatorPhaseMax(X, PhaseMaxConfig(solver_time_limit_seconds=3600))
        return model, WirtingerFlow(model.X)
    raise ValueError(f'Unknown benchmark method: {family}')


@dataclass
class Solve:
    x: np.ndarray | None
    metrics: dict
    history: list


def training_variances(X, y, noise_fraction=0.01):
    energy = float(np.mean(y**2))
    probe_energy = float(np.einsum('ij,ij->', X.conj(), X).real / len(X))
    return noise_fraction * energy, (1 - noise_fraction) * energy / probe_energy


def fit(method, prepared, y, seed, variances, *, simulated, max_iter, cpu_seconds=None,
        protocol='historical'):
    """Fit one detector or simulated target with an independent CPU budget."""
    family = method_family(method)
    if protocol not in ('historical', 'corrected'):
        raise ValueError('Unknown benchmark protocol')
    corrected = protocol == 'corrected'
    y = np.asarray(y, dtype=float)
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    stop = None if cpu_seconds is None else lambda: time.process_time() - cpu_start >= cpu_seconds
    noise, prior = variances
    initial_cpu = initial_wall = 0.
    details = dict(protocol=protocol, requested_iterations=max_iter, cpu_limit_seconds=cpu_seconds)

    if family == 'prvamp':
        if corrected:
            initial = complex_normal(np.random.default_rng(seed), prepared.N, prior)
            cfg = ReleaseVAMPConfig(max_iter=max_iter)
            result = ReleasePrVAMP(prepared, cfg).fit(y, x0=initial, noise_variance=noise,
                                                     prior_variance=prior, stop=stop)
            details['implementation'] = 'VampGlmEst2_r633_equations'
        else:
            cfg = VAMPConfig(max_iter=max_iter, min_iter=min(10, max_iter), tolerance=1e-7, damping=.2)
            result = PrVAMP(prepared, noise_variance=noise, prior_variance=prior, config=cfg).fit(
                y, seed=seed, stop=stop
            )
    elif family in ('prgamp', 'prvbem', 'prsamp'):
        cfg = dict(max_iter=max_iter, min_iter=min(10, max_iter), tol=1e-7,
                   damping={'prgamp': .2, 'prsamp': .1, 'prvbem': 1.}[family],
                   stable_output_messages=corrected,
                   learn_noise=not simulated, learn_prior=not simulated and not corrected)
        if family == 'prsamp':
            warm_cfg = dict(cfg, max_iter=50, min_iter=10, damping=1.,
                            learn_noise=False, learn_prior=False)
            warm = prvbem(prepared, y, noise, prior, warm_cfg, [*seed, 606], stop=stop)
            if corrected:
                # The paper specifies transferring the VBEM solution, not
                # its factorized covariance, which can be overconfident.
                warm = replace(warm, variance=np.full(prepared.N, prior))
                cfg['negative_variance_policy'] = 'reference_substitution'
                cfg['keep_best'] = True
                details.update(warm_variance_policy='prior', negative_variance_policy='reference_substitution',
                               replacement_variance=.5*prior)
            initial_cpu = time.process_time() - cpu_start
            initial_wall = time.perf_counter() - wall_start
            result = prsamp(prepared, y, noise, prior, cfg, seed, initial=warm, stop=stop)
            details['warm_iterations'] = len(warm.history)
            details['warm_status'] = warm.status
            details.update(result.metadata)
            details['completed_sweeps'] = sum(
                len(entry['coordinate_order']) == prepared.N for entry in result.history
            )
            details['coordinate_updates'] = sum(len(entry['coordinate_order']) for entry in result.history)
            if not details['coordinate_updates']:
                result.status = 'timed_out_warm_start'
        else:
            solver = prgamp if family == 'prgamp' else prvbem
            result = solver(prepared, y, noise, prior, cfg, seed, stop=stop)
        if family == 'prvbem' and corrected and not simulated:
            # Detect a collapsed posterior, never silently call it recovery.
            predicted_energy = float(np.mean(abs(result.z)**2))
            if predicted_energy < 1e-8*float(np.mean(y**2)):
                result.status = 'collapsed_posterior'
        details.update(final_noise_variance=result.noise_variance, final_prior_variance=result.prior_variance)
    elif family == 'gs':
        result = prepared.fit(y, max_iter=max_iter, seed=seed, stop=stop)
    elif family == 'wf':
        cfg = WFConfig(policy='original' if simulated else 'adaptive', max_iter=max_iter,
                       normalize_operator=corrected)
        if not corrected:
            cfg = WFConfig(policy='original', max_iter=max_iter)
        intensity = y**2
        initial = prepared.spectral_initialize(intensity, iterations=cfg.spectral_iterations, seed=seed)
        initial_cpu = time.process_time() - cpu_start
        initial_wall = time.perf_counter() - wall_start
        result = prepared.fit(intensity, initial, cfg, stop=stop)
        details.update(initial_intensity_loss=result.initial_loss, final_intensity_loss=result.final_loss,
                       operator_normalization=cfg.normalize_operator, step_policy=cfg.policy)
    elif family == 'phaselift':
        prepared.config = OperatorPhaseLiftConfig(max_iter=max_iter,
            solver_time_limit_seconds=max(14400,cpu_seconds or 14400) if corrected else 3600,
            backtracking=corrected, regularization_fraction=1e-5 if corrected else .001)
        lift_seed = None if method == 'phaselift_zero' else seed
        details['lift_initialization'] = 'zero' if lift_seed is None else 'random_rank_one'
        result = prepared.fit(y**2, seed=lift_seed, stop=stop)
    else:
        model, initializer = prepared
        model.config = PhaseMaxConfig(max_iter=max_iter,
            solver_time_limit_seconds=max(14400,cpu_seconds or 14400) if corrected else 3600)
        random_anchor = method == 'phasemax_random' or (simulated and not corrected)
        if random_anchor:
            anchor = complex_normal(np.random.default_rng(seed), model.N)
        elif corrected and np.isrealobj(model.X):
            anchor = initializer.real_probe_anchor(y**2,iterations=50,seed=seed)
        else:
            anchor = initializer.spectral_initialize(y**2, iterations=50, seed=seed)
        details['anchor_policy'] = ('random' if random_anchor else
                                   'training_rank_two_spectral' if corrected and np.isrealobj(model.X)
                                   else 'training_spectral')
        initial_cpu = time.process_time() - cpu_start
        initial_wall = time.perf_counter() - wall_start
        result = model.fit(y, anchor, stop=stop)

    diagnostics = getattr(result, 'diagnostics', {})
    history = getattr(result, 'history', [])
    x = result.x if result.status not in ('timed_out_warm_start', 'collapsed_posterior') else None
    if x is not None and not np.isfinite(x).all():
        raise FloatingPointError('Nonfinite estimate')
    status = result.status
    if corrected and x is not None:
        X = (prepared.phi if family == 'prvamp' else prepared[0].X if family == 'phasemax'
             else prepared.X)
        field = matvec(X, x)
        residual = float(np.linalg.norm(abs(field)-y)/np.linalg.norm(y))
        details['training_relative_amplitude_residual'] = residual if np.isfinite(residual) else None
        # This checks numerical runaway using observations only, not recovery
        # quality or the held-out target. Finite overflow precursors are failures.
        if not np.isfinite(residual) or residual > 1e6:
            status, x = 'diverged', None
    return Solve(x, dict(
        status=status, converged=status in ('converged', 'fixed_point_tolerance', 'optimal'),
        iterations=diagnostics.get('backend_iterations', len(history)),
        solve_cpu_seconds=time.process_time()-cpu_start, solve_wall_seconds=time.perf_counter()-wall_start,
        initialization_cpu_seconds=initial_cpu, initialization_wall_seconds=initial_wall,
        stabilized_updates=sum(entry.get('stabilized', 0) for entry in history),
        constraint_violation=diagnostics.get('relative_amplitude_violation'),
        feasible=diagnostics.get('feasible'), lifted_rank=diagnostics.get('numerical_rank'),
        diagnostics=diagnostics,
        **details,
    ), history)


def prediction_metrics(X, estimate, observed, valid):
    y = observed[valid]
    prediction = np.abs(matvec(X, estimate))[valid]
    if not len(y) or not np.isfinite(prediction).all():
        return None
    error = float(np.sum((prediction-y)**2))
    energy = float(y @ y)
    return dict(count=len(y), squared_error=error, energy=energy, amplitude_mse=error / len(y),
                relative_residual=float(np.sqrt(error / energy)) if energy > 0 else None)
