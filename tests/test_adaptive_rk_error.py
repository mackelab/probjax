import jax.numpy as jnp
import numpy as np
import pytest
from probjax.utils.odeint import odeint
from probjax.utils.odeutil import StepSizeAdaptor
from probjax.utils.odeutil.solvers.rk_explicit import (
    RKState,
    build_bogacki_shampine_tablau,
    build_heun_adaptive_tablau,
    build_rk_step,
)


@pytest.mark.parametrize(
    ("tableau", "embedded"),
    [
        (build_heun_adaptive_tablau, [1.0, 0.0]),
        (build_bogacki_shampine_tablau, [7 / 24, 1 / 4, 1 / 3, 1 / 8]),
    ],
)
@pytest.mark.parametrize("constant_drift", [True, False])
def test_embedded_error_is_difference_between_solutions(
    tableau, embedded, constant_drift
):
    c, a, b_sol, b_error, b_mid = tableau(jnp.float32)
    drift = (lambda t, y: jnp.ones_like(y)) if constant_drift else (lambda t, y: y + t)
    step = build_rk_step(drift, c, a, b_sol, b_error, b_mid)
    y0, dt = jnp.array([1.0]), 0.1
    state, info = step(RKState(t0=jnp.array(0.0), y0=y0, f0=None), dt)
    embedded_y = y0 + dt * jnp.dot(jnp.array(embedded), info.k)
    np.testing.assert_allclose(info.y1_error, state.y0 - embedded_y, atol=1e-7)
    if constant_drift:
        np.testing.assert_allclose(info.y1_error, 0, atol=1e-7)


@pytest.mark.parametrize("method", ["heun_euler", "bogacki_shampine"])
def test_adaptive_solver_integrates_constant_drift(method):
    drift = lambda t, y: jnp.ones_like(y)
    result = odeint(
        drift,
        jnp.array([0.0]),
        jnp.array([0.0, 1.0]),
        solver=method,
        step_size_adaptor=StepSizeAdaptor(rtol=1e-5, atol=1e-5, mxstep=100),
    )
    np.testing.assert_allclose(result[-1], [1.0], atol=1e-5)


@pytest.mark.parametrize("method", ["heun_euler", "bogacki_shampine"])
def test_adaptive_solver_integrates_exponential_growth(method):
    result = odeint(
        lambda t, y: y,
        jnp.array([1.0]),
        jnp.array([0.0, 1.0]),
        solver=method,
        step_size_adaptor=StepSizeAdaptor(rtol=1e-4, atol=1e-4, mxstep=1000),
    )
    np.testing.assert_allclose(result[-1], [np.e], atol=2e-3)
