import numpy as np
from scipy.optimize import least_squares
from scipy.special import factorial


def partial_deriv_lamb(lamb, mu, BST, K):
    N = BST.shape[0]
    BST = BST.reshape((-1, 1))
    term1 = 1 / (mu - lamb)
    term2 = (K * (lamb ** (K - 1))) / (mu ** K - lamb ** K)
    k_values = np.arange(K)
    k_factorial = factorial(k_values, exact=False)
    lamda_powers = lamb ** (k_values - 1)
    numerator = (BST ** k_values) * lamda_powers * k_values
    term = numerator / k_factorial
    inner_sum = np.sum(term, axis=1)
    denominator = (lamb ** k_values) * (BST ** k_values) / k_factorial
    denominator = np.sum(denominator, axis=1)
    term3 = inner_sum / denominator
    term3 = np.sum(term3) / N
    return term1 - term2 - term3


def partial_deriv_mu(mu, lamb, BST, K):
    sum_xi = np.sum(BST)
    N = BST.shape[0]
    term2 = 1 / (mu - lamb)
    term3 = (K * (mu ** (K - 1))) / (mu ** K - lamb ** K)
    term4 = K / mu
    result = sum_xi / N - term2 + term3 - term4
    return result


def partial_deriv_two(paras, BST, K):
    lamb, mu = paras
    return np.array([
        partial_deriv_lamb(lamb, mu, BST, K),
        partial_deriv_mu(mu, lamb, BST, K),
    ])


def _prepare_samples(y_s, capacity):
    y = np.asarray(y_s, dtype=float).reshape(-1)
    if y.size == 0 or not np.all(np.isfinite(y)) or np.any(y <= 0):
        raise ValueError("GVST samples must be nonempty, positive, and finite")
    if isinstance(capacity, (bool, np.bool_)):
        raise ValueError("Capacity must be a positive integer")
    K = int(capacity)
    if K < 1 or K != capacity:
        raise ValueError("Capacity must be a positive integer")
    return y, K


def _positive_rate(value):
    rate = float(value)
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Observed rates must be finite and positive")
    return rate


def estimate_two_sided(y_s, observed_lambda_s, observed_mu_s, capacity=20):
    y, K = _prepare_samples(y_s, capacity)
    obs_lamb = _positive_rate(observed_lambda_s)
    obs_mu = _positive_rate(observed_mu_s)
    upper_lamb = 200.0 / 3600
    upper_mu = 300.0 / 3600
    result = least_squares(
        partial_deriv_two,
        x0=np.array([obs_lamb, obs_mu]),
        args=(y, K),
        bounds=(np.array([obs_lamb, obs_mu]),
                np.array([upper_lamb, upper_mu])),
        method="trf",
        jac="2-point",
        ftol=1e-8,
        xtol=1e-8,
        gtol=100.0,
        x_scale=1.0,
        loss="linear",
        f_scale=1.0,
        diff_step=None,
        max_nfev=200,
    )
    lamb, mu = result.x
    estimate_lambda_h = float(lamb * 3600)
    estimate_mu_h = float(mu * 3600)
    if not np.all(np.isfinite([estimate_lambda_h, estimate_mu_h])):
        raise RuntimeError("Two-sided estimation returned nonfinite rates")
    return {
        "estimate_lambda_h": estimate_lambda_h,
        "estimate_mu_h": estimate_mu_h,
    }


def estimate_one_sided(y_s, observed_lambda_s, capacity=20):
    y, _ = _prepare_samples(y_s, capacity)
    obs_lamb = _positive_rate(observed_lambda_s)
    estimate = obs_lamb + 1 / y.mean()
    estimate_lambda_h = float(obs_lamb * 3600)
    estimate_mu_h = float(estimate * 3600)
    if not np.all(np.isfinite([estimate_lambda_h, estimate_mu_h])):
        raise RuntimeError("One-sided estimation returned nonfinite rates")
    return {
        "estimate_lambda_h": estimate_lambda_h,
        "estimate_mu_h": estimate_mu_h,
    }
