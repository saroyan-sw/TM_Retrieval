"""Complex Bayesian row solvers. Source equations and deviations: docs/bayes_source_audit.md."""
from dataclasses import dataclass, field
import numpy as np
from scipy.special import i0e

from .prvamp.linear import matvec
from .prvamp.moments import bessel_ratio, positive_scalar


class Design:
    """Reusable X-only preparation; sample-major forward map X @ a."""
    def __init__(self, X, gram=False):
        self.X = np.asarray(X, dtype=np.complex128 if np.iscomplexobj(X) else np.float64, order='F')
        if self.X.ndim != 2 or min(self.X.shape) == 0 or not np.isfinite(self.X).all():
            raise ValueError('X must be a nonempty finite matrix')
        self.P, self.N = self.X.shape
        self.H = self.X.conj().T if np.iscomplexobj(self.X) else self.X.T
        self.power = np.abs(self.X)**2
        self.colnorm = self.power.sum(axis=0)
        if np.any(self.colnorm == 0):
            raise ValueError('Unilluminated input columns are unsupported')
        self.probe_energy = float(self.colnorm.sum() / self.P)
        self.gram = self.H @ self.X if gram else None

    def forward(self, a):
        return matvec(self.X, a)

    def adjoint(self, z):
        return matvec(self.H, z)


@dataclass
class Result:
    x: np.ndarray
    variance: np.ndarray
    z: np.ndarray
    status: str
    history: list
    noise_variance: float
    prior_variance: float
    metadata: dict = field(default_factory=dict)

    @property
    def converged(self):
        return self.status == 'converged'


def channel(p, V, y, noise):
    """Exact Rician posterior, total complex variance, vector incoming variances."""
    S = V + noise
    radius = np.abs(p)
    k = 2 * y * radius / S
    ratio = bessel_ratio(k)
    direction = np.divide(p, radius, out=np.zeros_like(p), where=radius > 0)
    mean = noise / S * p + V / S * y * ratio * direction
    complement = ratio_complement(k, ratio)
    variance = noise * V / S + (V / S)**2 * y**2 * complement * (1 + ratio)
    return mean, variance


def ratio_complement(k, ratio):
    """Stable 1-I1(k)/I0(k), including highly concentrated phase factors."""
    inv = np.divide(1., k, out=np.zeros_like(k), where=k > 0)
    return np.where(k > 1e6, inv/2+inv**2/8+inv**3/8, 1-ratio)


def output_messages(p, V, y, noise):
    """Rician score and derivative without subtracting nearly equal moments.

    Algebraically (E[z]-p)/V and (Var[z]/V-1)/V. Direct evaluation
    loses precision when V is tiny relative to the noise variance.
    """
    total=V+noise
    radius=abs(p)
    k=2*y*radius/total
    ratio=bessel_ratio(k)
    direction=np.divide(p,radius,out=np.zeros_like(p),where=radius>0)
    angular=ratio_complement(k,ratio)*(1+ratio)
    return (y*ratio*direction-p)/total, -1/total+y**2*angular/total**2


def initialize(design, y, noise, prior, config, seed, initial=None):
    y = np.asarray(y, dtype=float)
    if y.shape != (design.P,) or not np.isfinite(y).all() or np.any(y < 0) or not np.any(y > 0):
        raise ValueError('Positive-energy finite amplitude vector required')
    noise, prior = positive_scalar(noise, 'noise'), positive_scalar(prior, 'prior')
    if not 0 < config.get('damping', 1.) <= 1:
        raise ValueError('damping is the new-value fraction in (0, 1]')
    if not isinstance(config['max_iter'], int) or config['max_iter'] < 1:
        raise ValueError('max_iter must be a positive integer')
    if not 1 <= config.get('min_iter', 1) <= config['max_iter'] or config.get('tol', 1e-6) <= 0:
        raise ValueError('Invalid stopping configuration')
    rng = np.random.default_rng(seed)
    if initial is None:
        a = np.sqrt(prior / 2) * (rng.standard_normal(design.N) + 1j*rng.standard_normal(design.N))
        c = np.full(design.N, prior)
    else:
        a, c = np.array(initial.x, copy=True), np.array(initial.variance, copy=True)
        if a.shape != (design.N,) or c.shape != a.shape or np.any(c <= 0) or not np.isfinite(a).all() or not np.isfinite(c).all():
            raise ValueError('Invalid warm-start moments')
    return y, noise, prior, rng, a, c


def history_entry(design, a, old, y, iteration, stabilized, **extra):
    if not np.isfinite(a).all():
        raise FloatingPointError('Nonfinite estimate')
    change = float(np.linalg.norm(a-old) / max(np.linalg.norm(old), 1e-30))
    residual = float(np.linalg.norm(np.abs(design.forward(a))-y) / np.linalg.norm(y))
    if not np.isfinite(change + residual):
        raise FloatingPointError('Nonfinite diagnostic')
    return dict(iteration=iteration, relative_change=change,
                relative_amplitude_residual=residual, stabilized=int(stabilized), **extra)


def prgamp(design, y, noise, prior, config, seed, *, stop=None):
    """Damped sum-product GAMP, Schniter/Rangan Table I, Gaussian dense prior."""
    y, noise, prior, rng, a, c = initialize(design, y, noise, prior, config, seed)
    s = np.zeros(design.P, complex)
    ts = np.zeros(design.P)
    history, status = [], 'max_iter_reached'
    damping = config.get('damping', 1.)
    floor = 1e-12 / prior
    for iteration in range(1, config['max_iter'] + 1):
        old, old_c, old_s, old_ts = a.copy(), c.copy(), s.copy(), ts.copy()
        V = np.maximum(design.power @ c, 1e-12 * noise)
        p = design.forward(a) - V * s
        if config.get('stable_output_messages',False):
            score,derivative=output_messages(p,V,y,noise)
        else:
            z,vz=channel(p,V,y,noise)
            score,derivative=(z-p)/V,(vz/V-1)/V
        s = (1-damping)*old_s + damping*score
        ts = (1-damping)*old_ts - damping*derivative
        precision = design.power.T @ ts
        stabilized = np.count_nonzero(precision < floor)
        vr = 1 / np.maximum(precision, floor)
        r = a + vr * design.adjoint(s)
        a = (1-damping)*old + damping*prior/(prior+vr)*r
        c = (1-damping)*old_c + damping*prior*vr/(prior+vr)
        entry = history_entry(design, a, old, y, iteration, stabilized)
        history.append(entry)
        # Monitor all iterative messages, not just a potentially damped mean.
        state_change = max(entry['relative_change'], float(np.linalg.norm(c-old_c)/np.linalg.norm(old_c)),
                           float(np.linalg.norm(s-old_s)/max(np.linalg.norm(old_s), 1e-30)),
                           float(np.linalg.norm(ts-old_ts)/max(np.linalg.norm(old_ts), 1e-30)))
        entry['state_relative_change'] = state_change
        if iteration >= config.get('min_iter', 1) and state_change < config.get('tol', 1e-6):
            status = 'converged'
            break
        if stop is not None and stop():
            status = 'timed_out'
            break
    return Result(a, c, design.forward(a), status, history, noise, prior)


def prgamp_batch(design, amplitudes, noise, prior, config, seeds):
    """Fit independent detector rows together under a fixed iteration budget.

    The columns are separate prGAMP problems sharing the same probe matrix.
    This uses matrix products for the expensive forward and adjoint steps and
    the same channel, damping and precision floor as :func:`prgamp`.
    """
    y = np.asarray(amplitudes, dtype=float)
    if y.ndim != 2 or y.shape[0] != design.P or not y.shape[1]:
        raise ValueError('Expected a nonempty (patterns, detectors) amplitude matrix')
    rows = y.shape[1]
    noise = np.broadcast_to(np.asarray(noise, dtype=float), (rows,))
    prior = np.broadcast_to(np.asarray(prior, dtype=float), (rows,))
    if (not np.isfinite(y).all() or np.any(y < 0) or
            not np.all(np.any(y > 0, axis=0)) or
            not np.isfinite(noise).all() or np.any(noise <= 0) or
            not np.isfinite(prior).all() or np.any(prior <= 0)):
        raise ValueError('Every detector needs finite, positive-energy data and variances')
    if len(seeds) != rows:
        raise ValueError('Need one initialization seed per detector')
    damping = config.get('damping', 1.)
    iterations = config['max_iter']
    if not 0 < damping <= 1 or type(iterations) is not int or iterations < 1:
        raise ValueError('Invalid prGAMP batch configuration')
    starts = []
    for j, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        starts.append(np.sqrt(prior[j]/2) *
                      (rng.standard_normal(design.N) + 1j*rng.standard_normal(design.N)))
    a = np.column_stack(starts)
    c = np.broadcast_to(prior, (design.N, rows)).copy()
    s = np.zeros((design.P, rows), complex)
    ts = np.zeros((design.P, rows))
    floor = 1e-12 / prior
    unit_magnitude = bool(np.all(design.power == 1))
    for _ in range(iterations):
        old_a, old_c, old_s, old_ts = a, c, s, ts
        V = np.maximum(np.sum(c, axis=0, keepdims=True) if unit_magnitude else design.power @ c,
                       1e-12 * noise)
        p = design.X @ a - V*s
        z, vz = channel(p, V, y, noise)
        s = (1-damping)*old_s + damping*(z-p)/V
        ts = (1-damping)*old_ts + damping*(1-vz/V)/V
        precision = (np.sum(ts, axis=0, keepdims=True) if unit_magnitude else design.power.T @ ts)
        vr = 1 / np.maximum(precision, floor)
        r = a + vr * (design.H @ s)
        a = (1-damping)*old_a + damping*prior/(prior+vr)*r
        c = (1-damping)*old_c + damping*prior*vr/(prior+vr)
        if not np.isfinite(a).all() or not np.isfinite(c).all():
            raise FloatingPointError('Nonfinite batched prGAMP state')
    return a.T


def phase_mean(field, y, noise):
    """Mean of y*exp(i theta) under the mean-field phase factor (not GAMP)."""
    radius = abs(field)
    k = 2*y*radius/noise
    ratio = bessel_ratio(k)
    direction = np.divide(field, radius, out=np.zeros_like(field), where=radius > 0)
    return y*ratio*direction, k, ratio


def expected_error(design, y, pseudo, field, c, phase_variance=None):
    # This form avoids cancellation of three O(||y||²) terms near exact fit.
    if phase_variance is None:
        phase_variance = (y-abs(pseudo))*(y+abs(pseudo))
    difference = field-pseudo
    return float(np.vdot(difference, difference).real + np.sum(phase_variance) + design.colnorm@c)


def prvbem(design, y, noise, prior, config, seed, *, stop=None):
    """Mean-field coordinate VB-EM, Dremeau/Krzakala equations 8–18."""
    if design.gram is None:
        raise ValueError('VBEM requires Gram preparation')
    y, noise, prior, rng, a, c = initialize(design, y, noise, prior, config, seed)
    damping = config.get('damping', 1.)
    history, status = [], 'max_iter_reached'
    energy = float(y@y/design.P)
    for iteration in range(1, config['max_iter']+1):
        old, old_c, old_noise, old_prior = a.copy(), c.copy(), noise, prior
        pseudo, k, ratio = phase_mean(design.forward(a), y, noise)
        target_c = 1/(1/prior + design.colnorm/noise)
        c = (1-damping)*c + damping*target_c
        # Cached Gram residual is exactly X.H @ (pseudo - X @ a).
        residual = design.adjoint(pseudo) - matvec(design.gram, a)
        for i in range(design.N):
            target = target_c[i]/noise * (residual[i]+design.colnorm[i]*a[i])
            delta = damping*(target-a[i])
            a[i] += delta
            residual -= design.gram[:, i]*delta
        field = design.forward(a)
        complement = ratio_complement(k, ratio)
        error = expected_error(design, y, pseudo, field, c, y**2*complement*(1+ratio))
        stabilized = 0
        if config.get('learn_noise', True):
            target = error/design.P
            stabilized += int(target < 1e-12*energy)
            noise = max(target, 1e-12*energy)
        if config.get('learn_prior', False):
            target = float(np.mean(abs(a)**2+c))
            stabilized += int(target < 1e-12*energy/design.probe_energy)
            prior = max(target, 1e-12*energy/design.probe_energy)
        # ELBO up to observation-only constants, with the current phase factor.
        bound = (-design.P*np.log(noise)-error/noise-design.N*np.log(prior)
                 -float(np.sum(abs(a)**2+c))/prior+np.sum(np.log(c)+1)
                 +np.sum(np.log(i0e(k))+k*complement))
        entry = history_entry(design, a, old, y, iteration, stabilized,
                              noise_variance=noise, prior_variance=prior, variational_bound=float(bound))
        change = max(entry['relative_change'], float(np.linalg.norm(c-old_c)/np.linalg.norm(old_c)),
                     abs(noise-old_noise)/old_noise, abs(prior-old_prior)/old_prior)
        entry['state_relative_change'] = change
        history.append(entry)
        if iteration >= config.get('min_iter', 1) and change < config.get('tol', 1e-6):
            status = 'converged'
            break
        if stop is not None and stop():
            status = 'timed_out'
            break
    return Result(a, c, design.forward(a), status, history, noise, prior)


def prsamp(design, y, noise, prior, config, seed, initial=None, *, stop=None):
    """Seeded swept GAMP; IPOL Algorithm 1 generalized to dense signed/complex X."""
    y, noise, prior, rng, a, c = initialize(design, y, noise, prior, config, seed, initial)
    g = np.zeros(design.P, complex)
    sigma, r = np.zeros(design.N), np.zeros(design.N, complex)
    history, status = [], 'max_iter_reached'
    damping = config.get('damping', .1)
    floor = 1e-12/prior
    variance_policy = config.get('negative_variance_policy', 'precision_floor')
    if variance_policy not in ('precision_floor', 'reference_substitution'):
        raise ValueError('Unknown negative-variance policy')
    # IPOL calibration/cgamp.c substitutes 0.1*vnf AFTER variance damping.
    # The supplied fixture uses vnf=.5 with prior=.1. Scale that ratio to
    # the declared prior rather than importing fixed units from the fixture.
    replacement_variance = positive_scalar(config.get('replacement_variance', .5*prior),
                                           'replacement_variance')
    keep_best = config.get('keep_best', False)
    best_a, best_c = a.copy(), c.copy()
    best_residual = float(np.linalg.norm(abs(design.forward(a))-y)/np.linalg.norm(y))
    best_iteration = 0
    for iteration in range(1, config['max_iter']+1):
        old, old_c = a.copy(), c.copy()
        V = np.maximum(design.power@c, 1e-12*noise)
        omega = design.forward(a)-V*g
        if config.get('stable_output_messages',False):
            g,dg=output_messages(omega,V,y,noise)
        else:
            z,vz=channel(omega,V,y,noise)
            g,dg=(z-omega)/V,(vz/V-1)/V
        g_start = g.copy()
        stabilized = 0
        order = rng.permutation(design.N)
        completed = 0
        for i in order:
            if completed % 32 == 0 and stop is not None and stop():
                status = 'timed_out'
                break
            column, power = design.X[:, i], design.power[:, i]
            precision = -float(power@dg)
            if variance_policy == 'reference_substitution':
                target_sigma = 1/precision if precision != 0 else replacement_variance
            else:
                stabilized += int(precision < floor)
                target_sigma = 1/max(precision, floor)
            # Reference C uses undamped first sweep; subsequent s/r are damped.
            weight = 1. if iteration == 1 else damping
            sigma[i] = (1-weight)*sigma[i]+weight*target_sigma
            if variance_policy == 'reference_substitution' and (sigma[i] <= 0 or not np.isfinite(sigma[i])):
                sigma[i] = replacement_variance
                stabilized += 1
            target_r = a[i]+sigma[i]*np.vdot(column, g)
            r[i] = (1-weight)*r[i]+weight*target_r
            next_a = prior/(prior+sigma[i])*r[i]
            next_c = prior*sigma[i]/(prior+sigma[i])
            delta_v = power*(next_c-c[i])
            next_V = V+delta_v
            stabilized += np.count_nonzero(next_V < 1e-12*noise)
            next_V = np.maximum(next_V, 1e-12*noise)
            # Accumulate omega; use sweep-start g, not the evolving g.
            omega += column*(next_a-a[i])-(next_V-V)*g_start
            V = next_V
            a[i], c[i] = next_a, next_c
            if config.get('stable_output_messages',False):
                g,dg=output_messages(omega,V,y,noise)
            else:
                z,vz=channel(omega,V,y,noise)
                g,dg=(z-omega)/V,(vz/V-1)/V
            completed += 1
        try:
            entry = history_entry(design, a, old, y, iteration, stabilized)
        except FloatingPointError:
            if not keep_best:
                raise
            status = 'diverged_best_retained'
            break
        entry['variance_relative_change'] = float(np.linalg.norm(c-old_c)/np.linalg.norm(old_c))
        # Store permutations themselves: transparent replay of every swept order.
        entry['coordinate_order'] = order[:completed].tolist()
        history.append(entry)
        if keep_best:
            residual = entry['relative_amplitude_residual']
            if residual < best_residual:
                best_a, best_c, best_residual, best_iteration = a.copy(), c.copy(), residual, iteration
            elif residual > 1e6*max(best_residual,1e-8):
                status = 'diverged_best_retained'
                break
        if status == 'timed_out':
            break
        if (iteration >= config.get('min_iter', 1)
                and max(entry['relative_change'], entry['variance_relative_change']) < config.get('tol', 1e-6)):
            status = 'converged'
            break
    if keep_best:
        a, c = best_a, best_c
        if best_iteration != len(history) and status in ('max_iter_reached','converged'):
            status = 'best_iterate_retained'
    return Result(a, c, design.forward(a), status, history, noise, prior,
                  dict(sweep_seed=seed, initialization='provided warm moments' if initial is not None else 'seeded Gaussian',
                       best_iteration=best_iteration if keep_best else None,
                       selection='training_amplitude_residual' if keep_best else 'last_iterate'))
