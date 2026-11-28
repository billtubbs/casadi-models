"""Tests of the time delay options of the continuous-time parameter
estimation (estimate_params with time_delay, and
estimate_params_and_continuous_delay)."""

import numpy as np
import pytest

from cas_models.continuous_time.estimate import (
    estimate_params,
    estimate_params_and_continuous_delay,
)
from cas_models.continuous_time.models import SSModelCTLinearO2SISO
from cas_models.continuous_time.simulate import (
    make_sim_step_function_integrator,
)

TRUE_PARAMS = {"K": 2.0, "T1": 3.0, "T2": 8.0}
PARAMS_INIT = {"K": 1.0, "T1": 1.0, "T2": 4.0}
PARAM_BOUNDS = {"T1": (0.1, None), "T2": (0.1, None)}
QUIET = {"print_level": 0}


def simulate_delayed(model, t, U, delay, u_init, params):
    """Outputs at the times t of a model whose input is delayed, i.e.
    U[k] applies from t[k] + delay to t[k+1] + delay and u_init before
    t[0] + delay. Integrated with CVODES (accurate and independent of
    the RK4 code tested) on a grid including the delayed switch times.
    """
    F = make_sim_step_function_integrator(
        model.f,
        model.n,
        model.nu,
        params=model.params,
        solver="cvodes",
        integrator_opts={"abstol": 1e-10, "reltol": 1e-10},
    )
    p = list(params.values())
    switches = t[:-1] + delay
    grid = np.unique(np.r_[t, switches[switches < t[-1]]])

    def u_at(time):
        # Input in effect just after time
        k = np.searchsorted(switches, time, side="right") - 1
        return np.atleast_1d(u_init) if k < 0 else U[k]

    x = np.zeros(model.n)
    Y = {}
    for a, b in zip(grid[:-1], grid[1:]):
        if np.isclose(t, a).any():
            Y[a] = float(model.h(a, x, u_at(a), *p))
        x = F(a, x, u_at(a), b - a, *p).full().ravel()
    Y[grid[-1]] = float(model.h(grid[-1], x, U[-1], *p))
    return np.array([Y[ti] for ti in t])[:, None]


def prbs(rng, nT):
    return np.repeat(rng.choice([-1.0, 1.0], size=nT // 8 + 1), 8)[:nT, None]


@pytest.fixture
def regular_data():
    model = SSModelCTLinearO2SISO()
    rng = np.random.default_rng(1)
    nT = 120
    t = np.arange(nT + 1, dtype=float)
    U = prbs(rng, nT)
    return model, t, U


@pytest.fixture
def irregular_data():
    model = SSModelCTLinearO2SISO()
    rng = np.random.default_rng(0)
    nT = 120
    t = np.cumsum(np.r_[0.0, rng.uniform(0.1, 1.5, nT)])
    U = prbs(rng, nT)
    return model, t, U


def check_o2_estimates(est, rtol):
    assert np.isclose(est["K"], TRUE_PARAMS["K"], rtol=rtol)
    assert np.allclose(
        sorted([est["T1"], est["T2"]]),
        sorted([TRUE_PARAMS["T1"], TRUE_PARAMS["T2"]]),
        rtol=rtol,
    )


@pytest.mark.parametrize("n_steps", [None, 10])
@pytest.mark.parametrize(
    "delay, delay_steps", [(0.4, 0), (2.4, 2), (3.0, 3)]
)
def test_estimate_delay_regular(regular_data, delay, delay_steps, n_steps):
    model, t, U = regular_data
    Y = simulate_delayed(model, t, U, delay, [0.0], TRUE_PARAMS)
    params_est, delay_est, x0_est, sol = (
        estimate_params_and_continuous_delay(
            model,
            t,
            U,
            Y,
            n_steps=n_steps,
            params_init=PARAMS_INIT,
            param_bounds=PARAM_BOUNDS,
            delay_steps=delay_steps,
            u_init=[0.0],
            solver_options=QUIET,
            n_sub=4,
        )
    )
    assert sol.stats()["return_status"] == "Solve_Succeeded"
    # Only model parameters in params_est
    assert list(params_est) == list(model.params)
    assert x0_est is None
    assert isinstance(delay_est, float)
    check_o2_estimates(params_est, rtol=1e-4)
    assert np.isclose(delay_est, delay, atol=1e-4)


@pytest.mark.parametrize("n_steps", [None, 10])
def test_estimate_delay_irregular(irregular_data, n_steps):
    model, t, U = irregular_data
    delay = 0.07  # shortest time step is about 0.1
    Y = simulate_delayed(model, t, U, delay, [0.0], TRUE_PARAMS)
    params_est, delay_est, _, sol = estimate_params_and_continuous_delay(
        model,
        t,
        U,
        Y,
        n_steps=n_steps,
        params_init=PARAMS_INIT,
        param_bounds=PARAM_BOUNDS,
        u_init=[0.0],
        solver_options=QUIET,
        n_sub=4,
    )
    assert sol.stats()["return_status"] == "Solve_Succeeded"
    check_o2_estimates(params_est, rtol=1e-4)
    assert np.isclose(delay_est, delay, atol=1e-4)


def test_estimate_delay_init_and_fixed(regular_data):
    model, t, U = regular_data
    Y = simulate_delayed(model, t, U, 0.4, [0.0], TRUE_PARAMS)
    kwargs = dict(
        params_init=PARAMS_INIT,
        param_bounds=PARAM_BOUNDS,
        u_init=[0.0],
        solver_options=QUIET,
        n_sub=4,
    )
    # Same estimate from different initial guesses
    for delay_init in [0.1, 0.9]:
        _, delay_est, _, _ = estimate_params_and_continuous_delay(
            model, t, U, Y, delay_init=delay_init, **kwargs
        )
        assert np.isclose(delay_est, 0.4, atol=1e-4)
    # Equal bounds fix the delay
    _, delay_est, _, _ = estimate_params_and_continuous_delay(
        model, t, U, Y, delay_bounds=(0.6, 0.6), **kwargs
    )
    assert np.isclose(delay_est, 0.6)


def test_u_init(regular_data):
    """Data starting from a steady state at a non-zero input."""
    model, t, U = regular_data
    u0 = 0.5
    U = U.copy()
    U[:10] = u0
    x_ss = np.array([u0, 0.0])  # steady state of the O2 model at u0
    # Simulate from the steady state: shift the data by the steady-state
    # output, which is equivalent for a linear model
    Y = simulate_delayed(model, t, U - u0, 0.4, [0.0], TRUE_PARAMS)
    Y = Y + TRUE_PARAMS["K"] * u0
    x0 = x_ss * TRUE_PARAMS["T1"] * TRUE_PARAMS["T2"]
    params_est, delay_est, _, _ = estimate_params_and_continuous_delay(
        model,
        t,
        U,
        Y,
        x0=x0,
        params_init={"K": 2.0, "T1": 3.0, "T2": 8.0},
        param_bounds=PARAM_BOUNDS,
        u_init=None,  # U[0] = u0
        solver_options=QUIET,
        n_sub=4,
    )
    check_o2_estimates(params_est, rtol=1e-4)
    assert np.isclose(delay_est, 0.4, atol=1e-4)


@pytest.mark.parametrize("delay", [0.4, 2.4])
def test_estimate_params_known_delay(regular_data, delay):
    model, t, U = regular_data
    Y = simulate_delayed(model, t, U, delay, [0.0], TRUE_PARAMS)
    params_est, _, sol = estimate_params(
        model,
        t,
        U,
        Y,
        params_init=PARAMS_INIT,
        param_bounds=PARAM_BOUNDS,
        time_delay=delay,
        u_init=[0.0],
        solver_options=QUIET,
        n_sub=4,
    )
    assert sol.stats()["return_status"] == "Solve_Succeeded"
    check_o2_estimates(params_est, rtol=1e-4)


def test_estimate_params_known_delay_irregular(irregular_data):
    model, t, U = irregular_data
    Y = simulate_delayed(model, t, U, 0.07, [0.0], TRUE_PARAMS)
    params_est, _, _ = estimate_params(
        model,
        t,
        U,
        Y,
        params_init=PARAMS_INIT,
        param_bounds=PARAM_BOUNDS,
        time_delay=0.07,
        u_init=[0.0],
        solver_options=QUIET,
        n_sub=4,
    )
    check_o2_estimates(params_est, rtol=1e-4)


def test_zero_delay_same_as_no_delay(regular_data):
    model, t, U = regular_data
    Y = simulate_delayed(model, t, U, 0.0, [0.0], TRUE_PARAMS)
    kwargs = dict(
        params_init=PARAMS_INIT,
        param_bounds=PARAM_BOUNDS,
        solver_options=QUIET,
        n_sub=4,
    )
    p_none, _, _ = estimate_params(model, t, U, Y, **kwargs)
    p_zero, _, _ = estimate_params(model, t, U, Y, time_delay=0, **kwargs)
    assert p_none == p_zero
    check_o2_estimates(p_zero, rtol=1e-4)
    # A whole-step delay (theta = 0, inputs shifted only)
    Y1 = simulate_delayed(model, t, U, 1.0, [U[0, 0]], TRUE_PARAMS)
    p_one, _, _ = estimate_params(
        model, t, U, Y1, time_delay=1.0, **kwargs
    )
    check_o2_estimates(p_one, rtol=1e-4)


def test_delay_errors(regular_data, irregular_data):
    model, t, U = regular_data
    Y = np.zeros((len(t), 1))
    est = estimate_params_and_continuous_delay
    kwargs = dict(params_init=PARAMS_INIT, param_bounds=PARAM_BOUNDS)
    with pytest.raises(ValueError, match="delay_bounds"):
        est(model, t, U, Y, delay_bounds=(0.0, 1.5), **kwargs)
    with pytest.raises(ValueError, match="delay_bounds"):
        est(model, t, U, Y, delay_bounds=(-0.1, None), **kwargs)
    with pytest.raises(ValueError, match="delay_init"):
        est(model, t, U, Y, delay_init=1.2, **kwargs)
    with pytest.raises(ValueError, match="delay_steps"):
        est(model, t, U, Y, delay_steps=-1, **kwargs)
    with pytest.raises(ValueError, match="delay_steps"):
        est(model, t, U, Y, delay_steps=1.5, **kwargs)
    with pytest.raises(ValueError, match="less than the number"):
        est(model, t, U, Y, delay_steps=len(t), **kwargs)
    with pytest.raises(ValueError, match="unknown parameter"):
        est(model, t, U, Y, params_init={"T3": 1.0})
    with pytest.raises(ValueError, match="time_delay must not be negative"):
        estimate_params(model, t, U, Y, time_delay=-1.0, **kwargs)

    model, t, U = irregular_data
    Y = np.zeros((len(t), 1))
    with pytest.raises(ValueError, match="irregular"):
        est(model, t, U, Y, delay_steps=1, **kwargs)
    with pytest.raises(ValueError, match="delay_bounds"):
        est(model, t, U, Y, delay_bounds=(0.0, 0.5), **kwargs)
    with pytest.raises(ValueError, match="irregular"):
        estimate_params(model, t, U, Y, time_delay=0.5, **kwargs)
