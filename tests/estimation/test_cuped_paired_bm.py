"""Dense-oracle checks for the private paired Bell-McCaffrey kernels."""

import numpy as np
import pytest

from increment.estimation.cuped.inference import _paired_bm_dof, _paired_kappa

SCENARIOS = [
    pytest.param(("c", "t"), (11, 15), "log", False, 1, id="two_arm_log"),
    pytest.param(("c", "t"), (11, 15), "absolute", False, 2, id="two_arm_absolute"),
    pytest.param(("c", "t", "u"), (9, 7, 10), "log", False, 3, id="three_arm_log"),
    pytest.param(("c", "t"), (11, 15), "log", True, 4, id="rank_one_log"),
]


def _scenario(arm_order, sizes, seed, singular):
    rng = np.random.default_rng(seed)
    arm = np.repeat(np.array(arm_order), sizes)
    n = arm.size
    x = rng.normal(size=n)
    eps = rng.normal(size=(n, 2))
    numerator = 5.0 + x + eps[:, 0] + 0.5 * (arm == arm_order[-1])
    denominator = 3.0 + 0.5 * x + 0.8 * eps[:, 0] + 0.6 * eps[:, 1]
    if singular:
        denominator = 2.0 * numerator + 1.0
    weights = 1.0 + 0.5 * rng.random(n)
    return {
        "arm": arm,
        "x": x,
        "numerator": numerator,
        "denominator": denominator,
        "weights": weights,
    }


def _ratio_contrasts(beta, data, arm_order, treatment, control, scale):
    """Return the 2 x k gradient of the treatment-vs-control ratio contrast.

    Row 0 is the numerator response and row 1 the denominator response; the
    columns are the arm indicators followed by the centred covariate slope.
    """
    arm, x = data["arm"], data["x"]
    xbar = x.mean()
    index = {a: i for i, a in enumerate(arm_order)}
    k = len(arm_order) + 1
    adjusted = {}
    for a in (treatment, control):
        xa = x[arm == a].mean() - xbar
        adjusted[a] = (beta[index[a]] + beta[-1] * xa, xa)
    (mt, xt), (mc, xc) = adjusted[treatment], adjusted[control]
    if scale == "log":
        g_t = np.array([1.0 / mt[0], -1.0 / mt[1]])
        g_c = np.array([-1.0 / mc[0], 1.0 / mc[1]])
    else:
        g_t = np.array([1.0 / mt[1], -mt[0] / mt[1] ** 2])
        g_c = np.array([-1.0 / mc[1], mc[0] / mc[1] ** 2])
    contrasts = np.zeros((2, k))
    for a, g, xa in ((treatment, g_t, xt), (control, g_c, xc)):
        contrasts[:, index[a]] += g
        contrasts[:, -1] += g * xa
    return contrasts


def _dense_parts(data, arm_order, treatment, control, scale):
    arm, x, w = data["arm"], data["x"], data["weights"]
    n = arm.size
    z = np.column_stack([(arm == a).astype(float) for a in arm_order] + [x - x.mean()])
    weight_matrix = np.diag(w)
    inverse = np.linalg.inv(z.T @ weight_matrix @ z)
    hat = z @ inverse @ z.T @ weight_matrix
    resid = np.eye(n) - hat
    outcomes = np.column_stack([data["numerator"], data["denominator"]])
    beta = inverse @ z.T @ weight_matrix @ outcomes
    residuals = resid @ outcomes
    kappa = float(np.trace(resid @ resid.T))
    contrasts = _ratio_contrasts(beta, data, arm_order, treatment, control, scale)
    a = (weight_matrix @ z @ inverse @ contrasts.T).T
    t = a / np.sqrt(1.0 - np.diag(hat))[None, :]
    return {
        "z": z,
        "weights": w,
        "resid": resid,
        "kappa": kappa,
        "covariance": residuals.T @ residuals / kappa,
        "t": t,
        "contrasts": contrasts,
    }


def _dense_dof(parts, covariance):
    t, resid = parts["t"], parts["resid"]
    n = resid.shape[0]
    operator = np.hstack([np.diag(t[0]) @ resid, np.diag(t[1]) @ resid])
    variance = operator @ np.kron(covariance, np.eye(n)) @ operator.T
    return float(np.trace(variance) ** 2 / np.trace(variance @ variance))


def _kernel_inputs(parts):
    q, r = np.linalg.qr(np.sqrt(parts["weights"])[:, None] * parts["z"])
    coefficients = np.linalg.solve(r.T, parts["contrasts"].T).T
    return q, coefficients


@pytest.mark.parametrize(("arm_order", "sizes", "scale", "singular", "seed"), SCENARIOS)
def test_paired_kernel_matches_dense_oracle(arm_order, sizes, scale, singular, seed):
    data = _scenario(arm_order, sizes, seed, singular)
    parts = _dense_parts(data, arm_order, arm_order[1], arm_order[0], scale)
    q, coefficients = _kernel_inputs(parts)
    assert _paired_kappa(q, parts["weights"]) == pytest.approx(parts["kappa"], rel=1e-12)
    kernel = _paired_bm_dof(q, parts["weights"], coefficients, parts["covariance"])
    assert kernel == pytest.approx(_dense_dof(parts, parts["covariance"]), rel=1e-9)


@pytest.mark.parametrize(("arm_order", "sizes", "scale", "singular", "seed"), SCENARIOS)
def test_paired_kernel_is_invariant_to_unit_order(arm_order, sizes, scale, singular, seed):
    data = _scenario(arm_order, sizes, seed, singular)
    order = np.random.default_rng(seed + 100).permutation(data["arm"].size)
    permuted = {key: value[order] for key, value in data.items()}
    base = _dense_parts(data, arm_order, arm_order[1], arm_order[0], scale)
    shuffled = _dense_parts(permuted, arm_order, arm_order[1], arm_order[0], scale)
    q, coefficients = _kernel_inputs(base)
    q_perm, coefficients_perm = _kernel_inputs(shuffled)
    kernel = _paired_bm_dof(q, base["weights"], coefficients, base["covariance"])
    kernel_perm = _paired_bm_dof(
        q_perm, shuffled["weights"], coefficients_perm, shuffled["covariance"]
    )
    assert kernel_perm == pytest.approx(kernel, rel=1e-9)


@pytest.mark.parametrize("scale", [1e-160, 1e160])
def test_paired_kernel_is_invariant_to_covariance_scale(scale):
    arm_order = ("c", "t")
    data = _scenario(arm_order, (11, 15), seed=1, singular=False)
    parts = _dense_parts(data, arm_order, "t", "c", "log")
    q, coefficients = _kernel_inputs(parts)
    base = _paired_bm_dof(q, parts["weights"], coefficients, parts["covariance"])
    scaled = _paired_bm_dof(q, parts["weights"], coefficients, parts["covariance"] * scale)
    assert scaled == pytest.approx(base, rel=1e-9)


def test_paired_kernel_is_invariant_to_joint_coefficient_and_covariance_scale():
    arm_order = ("c", "t")
    data = _scenario(arm_order, (11, 15), seed=1, singular=False)
    parts = _dense_parts(data, arm_order, "t", "c", "log")
    q, coefficients = _kernel_inputs(parts)
    base = _paired_bm_dof(q, parts["weights"], coefficients, parts["covariance"])
    scaled = _paired_bm_dof(q, parts["weights"], coefficients * 1e200, parts["covariance"] * 1e240)
    assert scaled == pytest.approx(base, rel=1e-9)


def test_correlated_covariance_is_not_stacked_as_independent():
    arm_order = ("c", "t")
    data = _scenario(arm_order, (11, 15), seed=5, singular=False)
    parts = _dense_parts(data, arm_order, "t", "c", "log")
    correlated = parts["covariance"]
    independent = np.diag(np.diag(correlated))
    assert abs(correlated[0, 1]) > 0.1 * np.sqrt(correlated[0, 0] * correlated[1, 1])
    q, coefficients = _kernel_inputs(parts)
    kernel_correlated = _paired_bm_dof(q, parts["weights"], coefficients, correlated)
    kernel_independent = _paired_bm_dof(q, parts["weights"], coefficients, independent)
    assert kernel_independent == pytest.approx(_dense_dof(parts, independent), rel=1e-9)
    assert kernel_correlated == pytest.approx(_dense_dof(parts, correlated), rel=1e-9)
    assert abs(kernel_correlated - kernel_independent) > 1e-3 * kernel_independent


def test_single_unit_arm_reports_unavailable_degrees_of_freedom():
    arm = np.array(["c"] + ["t"] * 7)
    z = np.column_stack([arm == "c", arm == "t"]).astype(float)
    weights = np.ones(arm.size)
    q, r = np.linalg.qr(np.sqrt(weights)[:, None] * z)
    coefficients = np.linalg.solve(r.T, np.array([[1.0, -1.0], [0.5, 0.5]]).T).T
    dof = _paired_bm_dof(q, weights, coefficients, np.eye(2))
    assert np.isnan(dof)


def test_singleton_arm_with_covariate_reports_unavailable_degrees_of_freedom():
    arm = np.array(["c"] + ["t"] * 7)
    covariate = np.zeros(arm.size)
    covariate[0] = 1e4
    covariate[1:] = np.linspace(-1.0, 1.0, 7)
    z = np.column_stack([arm == "t", covariate]).astype(float)
    weights = np.ones(arm.size)
    q, _ = np.linalg.qr(np.sqrt(weights)[:, None] * z)
    leverage = np.einsum("ij,ij->i", q, q)
    assert 1.0 - 1e-6 <= leverage.max() < 1.0
    coefficients = np.array([[1.0, -1.0], [0.5, 1.0]])
    dof = _paired_bm_dof(q, weights, coefficients, np.eye(2))
    assert np.isnan(dof)
