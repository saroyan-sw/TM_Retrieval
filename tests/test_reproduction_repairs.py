"""Regression checks for the observed benchmark failure mechanisms."""
import numpy as np
import pytest

from scripts.run_i12 import summarize_group
from tmbench.benchmark import fit, prepare
from tmbench.imaging import ImageReconstructor, image_metrics
from tmbench.solvers.prvamp import SVDLinear
from tmbench.solvers.prvamp.release import sparse_gaussian_moments
from tmbench.solvers.prvamp.utils import phase_nmse
from tmbench.solvers.wf import WirtingerFlow, WFConfig


@pytest.mark.parametrize('policy', ['original', 'adaptive'])
def test_normalized_wf_is_invariant_to_measurement_units(policy):
    rng = np.random.default_rng(19)
    A = (rng.normal(size=(100, 8))+1j*rng.normal(size=(100, 8)))/np.sqrt(2)
    truth = rng.normal(size=8)+1j*rng.normal(size=8)
    intensity = abs(A@truth)**2
    estimates = []
    for scale in (1e-3, 1, 37):
        solver = WirtingerFlow(scale*A)
        initial = solver.spectral_initialize(scale**2*intensity, iterations=50, seed=9)
        result = solver.fit(scale**2*intensity, initial,
                            WFConfig(policy, 100, normalize_operator=True))
        estimates.append(result.x)
    np.testing.assert_allclose(estimates[0], estimates[1], atol=1e-10)
    np.testing.assert_allclose(estimates[2], estimates[1], atol=1e-10)


def test_shared_svd_inverse_handles_wide_and_rank_deficient_operators():
    rng = np.random.default_rng(3)
    for A in (rng.normal(size=(12, 4))+1j*rng.normal(size=(12, 4)),
              rng.normal(size=(4, 12)), np.ones((7, 3))):
        b = rng.normal(size=(len(A), 2))+1j*rng.normal(size=(len(A), 2))
        np.testing.assert_allclose(SVDLinear(A).pseudoinverse(b), np.linalg.pinv(A)@b, atol=1e-12)


@pytest.mark.parametrize('real',[True,False])
def test_reference_batched_updates_match_independent_columns(real):
    from tmbench.solvers.prvamp.release import ReleasePrVAMP,ReleaseVAMPConfig
    rng=np.random.default_rng(44)
    A=rng.normal(size=(120,8))
    if not real:
        A=A+1j*rng.normal(size=A.shape)
    truth=rng.normal(size=(8,3))+1j*rng.normal(size=(8,3))
    y=abs(A@truth)
    initial=truth+.1*(rng.normal(size=truth.shape)+1j*rng.normal(size=truth.shape))
    noise=np.array([.01,.1,.2])
    model=ReleasePrVAMP(A,ReleaseVAMPConfig(max_iter=12,tolerance=1e-30))
    batch=model.fit_many(y,x0=initial,noise_variance=noise)
    columns=np.column_stack([model.fit(y[:,j],x0=initial[:,j],noise_variance=noise[j]).x for j in range(3)])
    np.testing.assert_allclose(batch.x,columns,rtol=1e-9,atol=1e-10)


def test_batched_linear_beliefs_match_dense_solves_with_nullspace():
    rng=np.random.default_rng(14)
    A=rng.normal(size=(4,7))+1j*rng.normal(size=(4,7))
    r=rng.normal(size=(7,3))+1j*rng.normal(size=(7,3))
    p=rng.normal(size=(4,3))+1j*rng.normal(size=(4,3))
    gx,gz=np.array([.3,1,4]),np.array([.1,3,2])
    result=SVDLinear(A).solve_many(r,gx,p,gz)
    for j in range(3):
        covariance=np.linalg.inv(gx[j]*np.eye(7)+gz[j]*A.conj().T@A)
        expected=covariance@(gx[j]*r[:,j]+gz[j]*A.conj().T@p[:,j])
        np.testing.assert_allclose(result.x[:,j],expected,atol=1e-12)
        assert result.variance_x[j]==pytest.approx(np.trace(covariance).real/7)


def test_sparse_gaussian_moments_match_complex_derivative():
    r = np.array([.4+.2j, -.9j, 2.+1j])
    precision, variance = 1.8, .7
    mean, posterior_variance = sparse_gaussian_moments(r, precision, variance, .83)
    eps = 1e-6
    real_derivative = (sparse_gaussian_moments(r+eps, precision, variance, .83)[0].real
                       - sparse_gaussian_moments(r-eps, precision, variance, .83)[0].real)/(2*eps)
    imag_derivative = (sparse_gaussian_moments(r+1j*eps, precision, variance, .83)[0].imag
                       - sparse_gaussian_moments(r-1j*eps, precision, variance, .83)[0].imag)/(2*eps)
    np.testing.assert_allclose((real_derivative+imag_derivative)/2, precision*posterior_variance, rtol=1e-8)


def test_rician_messages_retain_the_likelihood_score_at_tiny_variance():
    from scipy.special import i0e
    from tmbench.solvers.bayes import output_messages
    p=np.array([.3+.2j])
    y,noise=np.array([1.2]),.5
    score,derivative=output_messages(p,np.array([1e-20]),y,noise)
    def log_likelihood(z):
        k=2*y*abs(z)/noise
        return float((-abs(z)**2/noise+np.log(i0e(k))+k)[0])
    direction=.2-.7j
    epsilon=1e-6
    numerical=(log_likelihood(p+epsilon*direction)-log_likelihood(p-epsilon*direction))/(2*epsilon)
    assert 2*np.vdot(score,np.array([direction])).real==pytest.approx(numerical,rel=1e-7)
    assert np.isfinite(derivative).all()


def test_release_channel_matches_source_formula_and_large_arguments():
    from tmbench.solvers.prvamp.release import release_output
    p = np.array([0j,.3+.2j,3-1j,20j])
    y = np.array([1.,2.,3.,25.])
    V,noise = .7,.1
    B = 2*y*abs(p)/(V+noise)
    ratio = np.minimum(B/np.sqrt(B**2+4),B/(.5+np.sqrt(B**2+.25)))
    a,b = y/(1+noise/V), abs(p)/(1+V/noise)
    direction = np.divide(p,abs(p),out=np.zeros_like(p),where=abs(p)>0)
    mean = (b+a*ratio)*direction
    variance = a*a+b*b+(1+B*ratio)/(1/noise+1/V)-abs(mean)**2
    actual = release_output(p,1/V,y,noise)
    np.testing.assert_allclose(actual.mean,mean,atol=1e-14)
    np.testing.assert_allclose(actual.variance,variance,rtol=1e-10)
    large = release_output(np.array([1e9+1j]),1.,np.array([1e9]),1e-9)
    assert np.isfinite(large.variance).all() and np.all(large.variance>0)


def test_release_imaging_recovers_without_target_and_scores_imbalance():
    rng = np.random.default_rng(31)
    A = (rng.normal(size=(240, 16))+1j*rng.normal(size=(240, 16)))/np.sqrt(2)
    truth = rng.choice([-1., 1.], 16)
    I = abs(A@truth)**2
    model = ImageReconstructor(A)
    estimate, info = model.reconstruct(I, seed=0)
    assert info['status'] != 'prvamp_failed_gs_fallback'
    assert phase_nmse(estimate, truth) < 1e-8
    imbalance = np.array([1., 1., 1., -1.])
    scores = image_metrics(np.eye(4), np.ones(4), np.ones(4), imbalance)
    assert scores['binary_pattern_accuracy'] == scores['majority_class_accuracy'] == .75
    assert scores['balanced_binary_accuracy'] == .5


def test_conjugation_is_only_allowed_for_real_probe_score():
    truth = np.array([1., 2j, -1+3j])
    estimate = np.exp(.4j)*truth.conj()
    assert phase_nmse(estimate, truth) > .1
    assert phase_nmse(estimate, truth, allow_conjugation=True) < 1e-25


def test_failures_and_unrun_trials_remain_in_recovery_denominator():
    records = [dict(finite=True, converged=False, status='timed_out', phase_nmse=.001),
               dict(finite=False, converged=False, status='failed')]
    summary = summarize_group(records, 4)
    assert summary['phase_nmse_recovery_fraction'] == .25
    assert summary['finite_coverage'] == .25
    assert summary['budget_limited'] == 1
    assert summary['unrecorded'] == 2


def test_corrected_phasemax_uses_observations_for_anchor():
    rng = np.random.default_rng(5)
    A = (rng.normal(size=(192, 16))+1j*rng.normal(size=(192, 16)))/np.sqrt(2)
    truth = rng.normal(size=16)+1j*rng.normal(size=16)
    result = fit('phasemax', prepare('phasemax', A), abs(A@truth), [4], (1e-8, 1),
                 simulated=True, max_iter=1000, protocol='corrected')
    assert result.metrics['anchor_policy'] == 'training_spectral'
    assert phase_nmse(result.x, truth) < 1e-6


def test_rank_two_anchor_recovers_complex_signal_with_real_probes():
    rng = np.random.default_rng(92)
    A = rng.choice([-1.,1.],(512,32))
    truth = rng.normal(size=32)+1j*rng.normal(size=32)
    result = fit('phasemax',prepare('phasemax',A),abs(A@truth),[8],(1e-8,1),
                 simulated=True,max_iter=1000,protocol='corrected')
    assert result.metrics['anchor_policy'] == 'training_rank_two_spectral'
    assert phase_nmse(result.x,truth,allow_conjugation=True) < 1e-6


def test_samp_best_iterate_retention_cannot_degrade_warm_fit():
    from tmbench.solvers.bayes import Design, prvbem, prsamp
    rng=np.random.default_rng(64)
    A=rng.choice([0.,1.],size=(192,16))
    truth=rng.normal(size=16)+1j*rng.normal(size=16)
    y=abs(A@truth)
    design=Design(A,gram=True)
    warm=prvbem(design,y,1e-10,1.,dict(max_iter=50,learn_noise=False,learn_prior=False),8)
    result=prsamp(design,y,1e-10,1.,dict(max_iter=20,keep_best=True,
        negative_variance_policy='reference_substitution'),9,initial=warm)
    assert np.linalg.norm(abs(result.z)-y) <= np.linalg.norm(abs(warm.z)-y)+1e-12
    assert result.metadata['selection']=='training_amplitude_residual'


def test_real_imaging_respects_independent_row_conjugation():
    rng = np.random.default_rng(413)
    A = (rng.normal(size=(180, 8))+1j*rng.normal(size=(180, 8)))/np.sqrt(2)
    truth = rng.choice([-1., 1.], 8)
    I = abs(A@truth)**2
    conjugated = A.copy()
    conjugated[::2] = conjugated[::2].conj()
    first, _ = ImageReconstructor(A, 'real_gs').reconstruct(I, seed=13, iterations=100)
    second, _ = ImageReconstructor(conjugated, 'real_gs').reconstruct(I, seed=13, iterations=100)
    np.testing.assert_allclose(first, second, atol=1e-12)
    assert phase_nmse(first, truth) < 1e-10


def test_pilot_rejects_a_finite_collapsed_solution(monkeypatch):
    from types import SimpleNamespace
    from tmbench import pilots
    from tmbench.data import CalibrationSplit
    from tmbench.solvers.bayes import Design
    X = np.array([[1., 1.], [1., -1.], [-1., 1.]])
    split = CalibrationSplit(X, np.ones((3,1)), np.ones((3,1),bool), np.arange(3), np.array([7]))
    monkeypatch.setattr(pilots, 'prvbem', lambda *args: SimpleNamespace(z=np.zeros(3)))
    result = pilots.estimate_variances(split, Design(X, gram=True), dict(rows=1,max_iter=10,seed=2))
    assert result['status'] == 'failed'
    assert 'Collapsed' in result['rows'][0]['error']
    assert 'prior_factor' not in result


def test_training_pattern_rejection_matches_matlab_indexing_and_ties():
    from scripts.run_release_calibration import retained_patterns
    X = np.ones((6,2))
    Y = np.array([0.,1.,2.,3.,4.,5.])[:,None]
    keep, _ = retained_patterns(X,Y,np.zeros((2,1)))
    np.testing.assert_array_equal(keep,[True,True,True,True,False,False])
    Y[-2:] = 3
    keep, _ = retained_patterns(X,Y,np.zeros((2,1)))
    assert keep.all()


def test_calibration_random_phase_avoids_real_invariant_subspace():
    from scripts.run_release_calibration import gs_rows
    rng = np.random.default_rng(5)
    X = rng.choice([-1.,1.], size=(256,16))
    truth = rng.normal(size=16)+1j*rng.normal(size=16)
    model = SVDLinear(X)
    y = abs(X@truth)[:,None]
    literal = gs_rows(model,y,200,7,'literal_release')[:,0]
    fixed = gs_rows(model,y,200,7,'random_phase')[:,0]
    assert phase_nmse(literal,truth,allow_conjugation=True) > .5
    assert phase_nmse(fixed,truth,allow_conjugation=True) < 1e-10
