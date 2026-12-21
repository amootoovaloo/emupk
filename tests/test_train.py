import numpy as np

from emupk import config
from emupk.gp.bank import GPBank, polynomial
from emupk.gp.train import fit_gp, negative_log_evidence


def target(x):
    return 3 + x[:, 0] - x[:, 1] ** 2 + np.sin(2 * x[:, 0] * x[:, 2])


def test_evidence_gradient():
    x = np.random.RandomState(0).uniform(-1, 1, (50, 3))
    phi = polynomial(x)
    squares = np.array([(x[:, [i]] - x[:, i]) ** 2 for i in range(3)])
    args = target(x), config.training.prior_variance * phi @ phi.T, squares
    params = np.array([0.3, -0.2, 0.1, 0.4, -3.0])
    _, grad = negative_log_evidence(params, *args)
    numeric = [
        (negative_log_evidence(params + h, *args)[0] - negative_log_evidence(params - h, *args)[0]) / 2e-5
        for h in 1e-5 * np.eye(5)
    ]
    np.testing.assert_allclose(grad, numeric, rtol=1e-6)


def test_learns_a_smooth_function():
    x, new = np.random.RandomState(1).uniform(-1, 1, (2, 120, 3))
    fit = {name: np.array([value]) for name, value in fit_gp((x, target(x))).items()}
    bank = GPBank(x, np.zeros(3), np.eye(3), **fit)
    predicted = np.array([bank.predict(p)[0][0] for p in new])
    assert np.std(predicted - target(new)) < 0.01 * np.std(target(new))
