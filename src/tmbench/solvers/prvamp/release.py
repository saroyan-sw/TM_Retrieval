"""Rice November-2017 settings for the simultaneous VampGlmEst2 equations.

Independent NumPy implementation, checked against GAMPmatlab SVN r633.
This is not a claim of MATLAB executable parity or the original figure code.
The teaching solver remains available in solver.py with its original semantics.
"""

from dataclasses import dataclass
import numpy as np
from scipy.special import expit

from .linear import SVDLinear
from .moments import Moments, positive_scalar, rician_output
from .solver import VAMPResult


@dataclass(frozen=True)
class ReleaseVAMPConfig:
    max_iter: int = 200
    tolerance: float = 1e-6
    damping: float = .8
    precision_damping: float = .5
    active_probability: float = .999
    precision_min: float = 1e-8
    precision_max: float = 1e8
    output_channel: str = 'amos_bounds'

    def __post_init__(self):
        if type(self.max_iter) is not int or self.max_iter < 1:
            raise ValueError('max_iter must be positive')
        for name in ('damping', 'precision_damping', 'active_probability'):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in (0, 1]')
        positive_scalar(self.tolerance, 'tolerance')
        if not 0 < self.precision_min < self.precision_max < np.inf:
            raise ValueError('Invalid precision bounds')
        if self.output_channel not in ('amos_bounds', 'exact_bessel'):
            raise ValueError('Unknown output-channel policy')


def release_output(p, precision, y, noise):
    """ncCAwgnEstimOut's Amos bound approximation, evaluated stably.

    The reference uses min(B/hypot(B,2), B/(.5+hypot(B,.5))) rather
    than I1(B)/I0(B). Exact moments remain a separately named variant.
    """
    V = 1/precision
    total = V+noise
    radius = abs(p)
    B = 2*y*radius/total
    h1, h2 = np.hypot(B,2), np.hypot(B,.5)
    complement = np.maximum((2/h1)*(2/(h1+B)),
                            (.5+.25/(h2+B))/(.5+h2))
    ratio = 1-complement
    direction = np.divide(p,radius,out=np.zeros_like(p),where=radius>0)
    mean = noise/total*p + V/total*y*ratio*direction
    variance = noise*V/total + (V/total*y)**2*complement*(1+ratio)
    return Moments(mean,variance,float(np.mean(precision*variance)))


def sparse_gaussian_moments(r, precision, variance, probability):
    """Zero-mean circular Gaussian slab and a point mass at zero."""
    incoming = 1 / precision
    conditional_variance = variance * incoming / (variance + incoming)
    conditional_mean = variance / (variance + incoming) * r
    if probability == 1:
        active = np.ones(r.shape)
    else:
        log_odds = (np.log(probability) - np.log1p(-probability)
                    + np.log(incoming / (incoming + variance))
                    + np.abs(r)**2 * (1/incoming - 1/(incoming + variance)))
        active = expit(log_odds)
    mean = active * conditional_mean
    posterior_variance = active * conditional_variance + active*(1-active)*abs(conditional_mean)**2
    return mean, posterior_variance


class ReleasePrVAMP:
    def __init__(self, matrix, config=None):
        self.linear = matrix if isinstance(matrix, SVDLinear) else SVDLinear(matrix)
        self.config = config or ReleaseVAMPConfig()

    def fit(self, y, *, x0, noise_variance, prior_variance=None, stop=None):
        cfg, linear = self.config, self.linear
        y = np.asarray(y, float)
        x0 = np.asarray(x0, complex)
        if (y.shape != (linear.P,) or x0.shape != (linear.N,)
                or not np.isfinite(y).all() or np.any(y < 0) or not np.any(y)
                or not np.isfinite(x0).all()):
            raise ValueError('Invalid amplitude vector or initialization')
        noise = positive_scalar(noise_variance, 'noise_variance')
        prior = positive_scalar(np.var(x0) if prior_variance is None else prior_variance,
                                'prior_variance')
        r, p = x0.copy(), linear.forward(x0)
        gx = 1 / prior
        gz = 1 / positive_scalar(np.var(y), 'amplitude variance')
        old = None
        history, status = [], 'max_iter_reached'
        bounds = (cfg.precision_min, cfg.precision_max)
        for iteration in range(1, cfg.max_iter + 1):
            output = (release_output(p, gz, y, noise) if cfg.output_channel == 'amos_bounds'
                      else rician_output(p, gz, y, noise))
            eta_z = 1 / np.mean(output.variance)
            raw_tz = eta_z - gz
            # Reference computes centers BEFORE clipping precision. Clipping
            # the sensitivity first changes the algorithm substantially.
            if raw_tz == 0:
                raise FloatingPointError('Zero output extrinsic precision')
            q = (eta_z * output.mean - gz * p) / raw_tz
            tz = float(np.clip(raw_tz, *bounds))
            if old is not None:
                tz = cfg.precision_damping*tz + (1-cfg.precision_damping)*old['tz']
                q = cfg.damping*q + (1-cfg.damping)*old['q']
            x1, variance = sparse_gaussian_moments(r, gx, prior, cfg.active_probability)
            eta_x = 1 / np.mean(variance)
            if old is not None:
                x1 = cfg.damping*x1 + (1-cfg.damping)*old['x1']
            raw_tx = eta_x - gx
            if raw_tx == 0:
                raise FloatingPointError('Zero input extrinsic precision')
            s = (eta_x*x1 - gx*r) / raw_tx
            tx = float(np.clip(raw_tx, *bounds))
            belief = linear.solve(s, tx, q, tz)
            alpha, beta = belief.alpha, belief.beta
            r_new = (belief.x - alpha*s) / (1-alpha)
            gx = float(np.clip(tx*(1-alpha)/alpha, *bounds))
            if old is not None:
                r_new = cfg.damping*r_new + (1-cfg.damping)*r
            p_new = (belief.z - beta*q) / (1-beta)
            gz = float(np.clip(tz*(1-beta)/beta, *bounds))
            if not np.isfinite(r_new).all() or not np.isfinite(p_new).all():
                raise FloatingPointError('Nonfinite reference prVAMP message')
            change = max(np.linalg.norm(r_new-r)/max(np.linalg.norm(r_new), 1e-30),
                         np.linalg.norm(p_new-p)/max(np.linalg.norm(p_new), 1e-30))
            history.append(dict(iteration=iteration, message_change=float(change),
                                stabilized=int(raw_tx != tx)+int(raw_tz < bounds[0] or raw_tz > bounds[1])))
            r, p = r_new, p_new
            if old is not None and change < cfg.tolerance:
                status = 'fixed_point_tolerance'
                break
            old = dict(tz=tz, q=q, x1=x1)
            if stop is not None and stop():
                status = 'timed_out'
                break
        # VampGlmEst2 exports the nonlinear input posterior x1, not x2.
        return VAMPResult(x1.copy(), linear.forward(x1), history,
                          status == 'fixed_point_tolerance', status)

    def fit_many(self, y, *, x0, noise_variance, prior_variance=None):
        """Column-parallel release equations, as in the original MATLAB demo.

        Each column retains its own prior, noise and message precisions.
        Stopping requires all columns, as in VampGlmEst2. No target is used.
        """
        cfg,linear=self.config,self.linear
        y,x0=np.asarray(y,float),np.asarray(x0,complex)
        if y.ndim!=2 or y.shape[0]!=linear.P or x0.shape!=(linear.N,y.shape[1]):
            raise ValueError('Expected amplitudes (P,L) and initial coefficients (N,L)')
        noise=np.broadcast_to(np.asarray(noise_variance,float),(y.shape[1],))
        prior=np.var(x0,axis=0) if prior_variance is None else np.broadcast_to(np.asarray(prior_variance,float),noise.shape)
        vy=np.var(y,axis=0)
        if (not all(np.isfinite(v).all() for v in (y,x0,noise,prior,vy))
                or np.any(y<0) or np.any(noise<=0) or np.any(prior<=0) or np.any(vy<=0)):
            raise ValueError('Finite data and positive per-column variances required')
        r,p=x0.copy(),linear.forward(x0)
        gx,gz=1/prior,1/vy
        old=None
        history,status=[],'max_iter_reached'
        bounds=(cfg.precision_min,cfg.precision_max)
        for iteration in range(1,cfg.max_iter+1):
            if cfg.output_channel=='amos_bounds':
                output=release_output(p,gz,y,noise)
            else:
                moments=[rician_output(p[:,j],gz[j],y[:,j],noise[j]) for j in range(y.shape[1])]
                output=Moments(np.column_stack([m.mean for m in moments]),
                               np.column_stack([m.variance for m in moments]),0.)
            eta_z=1/np.mean(output.variance,axis=0)
            raw_tz=eta_z-gz
            if np.any(raw_tz==0):
                raise FloatingPointError('Zero output extrinsic precision')
            q=(eta_z*output.mean-gz*p)/raw_tz
            tz=np.clip(raw_tz,*bounds)
            if old is not None:
                tz=cfg.precision_damping*tz+(1-cfg.precision_damping)*old['tz']
                q=cfg.damping*q+(1-cfg.damping)*old['q']
            x1,variance=sparse_gaussian_moments(r,gx,prior,cfg.active_probability)
            eta_x=1/np.mean(variance,axis=0)
            if old is not None:
                x1=cfg.damping*x1+(1-cfg.damping)*old['x1']
            raw_tx=eta_x-gx
            if np.any(raw_tx==0):
                raise FloatingPointError('Zero input extrinsic precision')
            s=(eta_x*x1-gx*r)/raw_tx
            tx=np.clip(raw_tx,*bounds)
            belief=linear.solve_many(s,tx,q,tz)
            alpha,beta=belief.alpha,belief.beta
            r_new=(belief.x-alpha*s)/(1-alpha)
            gx=np.clip(tx*(1-alpha)/alpha,*bounds)
            if old is not None:
                r_new=cfg.damping*r_new+(1-cfg.damping)*r
            p_new=(belief.z-beta*q)/(1-beta)
            gz=np.clip(tz*(1-beta)/beta,*bounds)
            if not np.isfinite(r_new).all() or not np.isfinite(p_new).all():
                raise FloatingPointError('Nonfinite batched reference message')
            change=max(np.max(np.linalg.norm(r_new-r,axis=0)/np.maximum(np.linalg.norm(r_new,axis=0),1e-30)),
                       np.max(np.linalg.norm(p_new-p,axis=0)/np.maximum(np.linalg.norm(p_new,axis=0),1e-30)))
            history.append(dict(iteration=iteration,message_change=float(change)))
            r,p=r_new,p_new
            if old is not None and change<cfg.tolerance:
                status='fixed_point_tolerance'
                break
            old=dict(tz=tz,q=q,x1=x1)
        return VAMPResult(x1.copy(),linear.forward(x1),history,status=='fixed_point_tolerance',status)
