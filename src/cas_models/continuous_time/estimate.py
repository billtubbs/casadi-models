"""Parameter estimation for continuous-time models.

Output-error (simulation error) estimation, as in
cas_models.discrete_time.estimate, but for continuous-time models
simulated with explicit RK4 (see make_n_step_simulation_function_RK4).
The sample times can be irregular: each time step's length is taken from
the time vector t. The inputs are held constant between samples
(zero-order hold).

These functions use the same core as the discrete-time versions, with
one extra argument, n_sub, the number of RK4 substeps per time step.
CasADi's integrators (cvodes, rk) aren't used because they are very slow
to differentiate in these problems.

Functions
---------
prediction_errors
    Output errors of a CT model over a data set (single shooting).
prediction_errors_ms
    Output errors of a CT model over a data set by multiple shooting, for
    parameter estimation with cas.Opti.
estimate_params
    Estimate the parameters of a CT model from input-output data,
    optionally with a known time delay between the inputs and outputs.
estimate_params_and_continuous_delay
    Estimate the parameters of a CT model and a real-valued time delay
    between the inputs and outputs.

Time delays
-----------
A delay D means the plant sees the input U[k] from t[k] + D to
t[k+1] + D. On a regular grid with interval dt, D = d * dt + theta, where
d is a whole number of samples (an index shift of the inputs) and
0 <= theta <= dt. Each time step is then split in two at t[k] + theta,
the input before the split being the previous (shifted) input, so theta
can be a decision variable with smooth derivatives. On an irregular grid
only d = 0 is possible, so the delay is at most the shortest time step.
The delay isn't part of the model: it is only used to fit the model to
the data.
"""

import casadi as cas
import numpy as np

from cas_models.continuous_time.simulate import (
    make_n_step_simulation_function_RK4,
    make_sim_step_function_RK4,
)
from cas_models.discrete_time.estimate import (
    _estimate_params,
    _prediction_errors,
    _prediction_errors_ms,
    _value,
)

# Name of the time delay among the decision variables (internal)
_DELAY = "_time_delay"
# Relative tolerance for checking that the time grid is regular
_RTOL_REGULAR = 1e-6


def prediction_errors(model, t, U, Y, x0, params, n_sub=1):
    """Output errors of a continuous-time model simulated over a data set.

    Simulates the model over the whole data set from x0 (single
    shooting) with RK4 and returns the differences between the simulated
    and measured outputs. See the discrete-time prediction_errors().

    Args:
        model: A continuous-time state-space model with f, h, n, nu, ny,
            and params attributes.
        t (array): Sample times, length nT+1, strictly increasing (not
            necessarily evenly spaced).
        U (array): Inputs, shape (nT, nu). U[k] is applied from t[k] to
            t[k+1].
        Y (array): Measured outputs, shape (nT+1, ny).
        x0: Initial state, length n (numeric, or a decision variable to
            estimate it).
        params (dict or list): Parameter values or decision variables, in
            the order of model.params.
        n_sub (int, optional): Number of RK4 substeps per time step.

    Returns:
        E: Errors, simulated minus measured outputs, shape (nT+1, ny).
    """
    _check_time(t)
    return _prediction_errors(
        _rk4_sim(model, n_sub), model, t, U, Y, x0, params
    )


def prediction_errors_ms(
    opti, model, t, U, Y, x0, params, n_steps, X_init=None, n_sub=1
):
    """Output errors of a continuous-time model by multiple shooting.

    See the discrete-time prediction_errors_ms() for the method. The
    segments are n_steps time steps long, whatever the lengths of the
    time steps.

    Args:
        opti (cas.Opti): Optimization problem to add the segment initial
            states and the continuity constraints to.
        model: A continuous-time state-space model with f, h, n, nu, ny,
            and params attributes.
        t (array): Sample times, length nT+1, strictly increasing.
        U (array): Inputs, shape (nT, nu). U[k] is applied from t[k] to
            t[k+1].
        Y (array): Measured outputs, shape (nT+1, ny).
        x0: Initial state of the first segment, length n (numeric, or a
            decision variable to estimate it).
        params (dict or list): Parameter values or decision variables, in
            the order of model.params.
        n_steps (int): Number of time steps per segment.
        X_init (array, optional): Initial guesses of the states, shape
            (nT+1, n). If None, the segment initial states start from
            zero.
        n_sub (int, optional): Number of RK4 substeps per time step.

    Returns:
        E: Errors, simulated minus measured outputs, shape (nT+1, ny).
        X0 (list): Initial states of the segments, x0 then the decision
            variables of the others (n x 1 each).
    """
    _check_time(t)
    return _prediction_errors_ms(
        _rk4_sim(model, n_sub),
        opti,
        model,
        t,
        U,
        Y,
        x0,
        params,
        n_steps,
        X_init,
    )


def estimate_params(
    model,
    t,
    U,
    Y,
    x0=None,
    estimate_x0=False,
    n_steps=None,
    params_init=None,
    X_init=None,
    param_bounds=None,
    solver_options=None,
    n_sub=1,
    time_delay=None,
    u_init=None,
):
    """Estimate the parameters of a continuous-time model from input-
    output data by minimizing the sum of squared output errors.

    Same as the discrete-time estimate_params(), with the model
    simulated by RK4 over time steps taken from t (which can be
    irregular).

    Example:
        >>> params_est, _, sol = estimate_params(
        ...     model,
        ...     t,
        ...     U,
        ...     Y,
        ...     n_sub=2,
        ...     params_init={"K": 1.0, "T1": 2.0},
        ...     param_bounds={"T1": (0.1, None)},
        ...     solver_options={"print_level": 0},
        ... )

    Args:
        model: A continuous-time state-space model with symbolic
            parameters (f, h, n, nu, ny and params attributes).
        t (array): Sample times, length nT+1, strictly increasing (not
            necessarily evenly spaced).
        U (array): Inputs, shape (nT, nu). U[k] is applied from t[k] to
            t[k+1].
        Y (array): Measured outputs, shape (nT+1, ny).
        x0 (array, optional): Initial state, or its initial guess if
            estimate_x0 is True. If None, zeros.
        estimate_x0 (bool): If True, the initial state is also estimated.
        n_steps (int, optional): Number of time steps per multiple-
            shooting segment. If None, single shooting.
        params_init (dict, optional): Initial guesses of the parameters,
            by name. Parameters not given start at 0, so give at least
            the time constants (a zero time constant gives a division by
            zero in most models).
        X_init (array, optional): Initial guesses of the states for
            multiple shooting, shape (nT+1, n). If None and params_init is
            given, simulated with params_init.
        param_bounds (dict, optional): (lower, upper) bounds of
            parameters, by name. None for no bound. Lower bounds on time
            constants keep them positive and RK4 stable. The initial
            guess of each bounded parameter (0 if not in params_init)
            must be within its bounds.
        solver_options (dict, optional): IPOPT options, e.g.
            {"print_level": 0} or
            {"hessian_approximation": "limited-memory"}.
        n_sub (int, optional): Number of RK4 substeps per time step.
            Increase it until the estimates stop changing.
        time_delay (float, optional): Known time delay between the
            inputs and the outputs (the plant sees U[k] from
            t[k] + time_delay to t[k+1] + time_delay). Any size on a
            regular grid; at most the shortest time step on an irregular
            grid. None or 0 for no delay. To estimate the delay, use
            estimate_params_and_continuous_delay().
        u_init (array, optional): Input before t[0], length nu, used
            when time_delay > 0. If None, U[0].

    Returns:
        params_est (dict): Estimated parameter values, by name, in the
            order of model.params.
        x0_est (np.ndarray or None): Estimated initial state if
            estimate_x0, else None.
        sol (cas.OptiSol): The solution (see sol.stats()).

    Raises:
        ValueError: If t isn't strictly increasing, params_init or
            param_bounds contain names that aren't parameters of the
            model, or the initial guess of a bounded parameter is
            outside its bounds.
        RuntimeError: If IPOPT fails.
    """
    _check_time(t)
    if time_delay is None or time_delay == 0:
        return _estimate_params(
            _rk4_sim(model, n_sub),
            model,
            t,
            U,
            Y,
            x0=x0,
            estimate_x0=estimate_x0,
            n_steps=n_steps,
            params_init=params_init,
            X_init=X_init,
            param_bounds=param_bounds,
            solver_options=solver_options,
        )

    # Split the delay into a whole number of time steps and a fraction
    time_delay = float(time_delay)
    if time_delay < 0:
        raise ValueError("time_delay must not be negative")
    dt = _regular_step(t)
    if dt is None:
        theta_max = float(np.min(np.diff(np.asarray(t, dtype=float))))
        if time_delay > theta_max:
            raise ValueError(
                f"on an irregular time grid, time_delay must not exceed "
                f"the shortest time step ({theta_max})"
            )
        d, theta = 0, time_delay
    else:
        d = int(np.floor(time_delay / dt + _RTOL_REGULAR))
        theta = max(time_delay - d * dt, 0.0)
    U_split = _split_inputs(model, t, U, d, u_init)
    return _estimate_params(
        _rk4_delay_sim(model, n_sub, theta=theta),
        _SplitInputModel(model, model.params),
        t,
        U_split,
        Y,
        x0=x0,
        estimate_x0=estimate_x0,
        n_steps=n_steps,
        params_init=params_init,
        X_init=X_init,
        param_bounds=param_bounds,
        solver_options=solver_options,
    )


def estimate_params_and_continuous_delay(
    model,
    t,
    U,
    Y,
    x0=None,
    estimate_x0=False,
    n_steps=None,
    params_init=None,
    X_init=None,
    param_bounds=None,
    solver_options=None,
    n_sub=1,
    delay_init=None,
    delay_bounds=None,
    delay_steps=0,
    u_init=None,
):
    """Estimate the parameters of a continuous-time model and a real-
    valued time delay between the inputs and outputs.

    Same as estimate_params(), with the delay as an extra decision
    variable. Use it to find out whether the data contains a delay and
    how big it is. The delay isn't a model parameter, so it is returned
    separately and params_est can be used with set_param_values() as
    usual.

    The delay is delay_steps * dt + theta, where delay_steps is a known
    whole number of time steps (regular grids only) and theta is
    estimated, with 0 <= theta <= dt (or the shortest time step on an
    irregular grid). Within this range the step lengths of the
    simulation are smooth functions of theta. Over a wider range they
    aren't, so to search for longer delays, repeat the estimation with
    delay_steps = 0, 1, 2, ... and compare the costs (sol.value(
    sol.opti.f)). The cost can have local minima in theta, so check the
    result with more than one delay_init if in doubt.

    If the model has direct feedthrough (D != 0), the output at t[k]
    uses the input in effect just after t[k], which is the previous
    (shifted) input when theta > 0.

    Example:
        >>> params_est, delay_est, _, sol = (
        ...     estimate_params_and_continuous_delay(
        ...         model,
        ...         t,
        ...         U,
        ...         Y,
        ...         params_init={"K": 1.0, "T1": 2.0},
        ...         param_bounds={"T1": (0.1, None)},
        ...         delay_init=0.5,
        ...         u_init=[0.0],
        ...         solver_options={"print_level": 0},
        ...         n_sub=4,
        ...     )
        ... )

    Args:
        model, t, U, Y, x0, estimate_x0, n_steps, params_init, X_init,
        param_bounds, solver_options, n_sub: As for estimate_params().
            params_init and param_bounds are for the model parameters
            only.
        delay_init (float, optional): Initial guess of theta, the
            fractional part of the delay. If None, the middle of
            delay_bounds.
        delay_bounds (tuple, optional): (lower, upper) bounds of theta,
            within [0, dt] (dt is the shortest time step on an irregular
            grid). None for either bound means that limit. Equal bounds
            fix the delay.
        delay_steps (int, optional): Known whole number of time steps of
            delay, added to theta. Must be 0 on an irregular grid.
        u_init (array, optional): Input before t[0], length nu (e.g. the
            input at the initial steady state). If None, U[0].

    Returns:
        params_est (dict): Estimated model parameter values, by name, in
            the order of model.params.
        delay_est (float): Estimated delay, delay_steps * dt + theta.
        x0_est (np.ndarray or None): Estimated initial state if
            estimate_x0, else None.
        sol (cas.OptiSol): The solution (see sol.stats()).

    Raises:
        ValueError: As for estimate_params(), or if the delay bounds or
            initial guess aren't within [0, dt], or delay_steps isn't a
            non-negative integer less than the number of time steps, or
            is non-zero on an irregular grid.
        RuntimeError: If IPOPT fails.
    """
    _check_time(t)
    if _DELAY in model.params:
        raise ValueError(f"model parameter name {_DELAY!r} is reserved")
    for name in {**(params_init or {}), **(param_bounds or {})}:
        if name not in model.params:
            raise ValueError(
                f"unknown parameter {name!r}; model parameters: "
                f"{list(model.params)}"
            )

    # Range of theta
    dt = _regular_step(t)
    if delay_steps != int(delay_steps) or delay_steps < 0:
        raise ValueError("delay_steps must be a non-negative integer")
    delay_steps = int(delay_steps)
    if dt is None:
        if delay_steps != 0:
            raise ValueError(
                "delay_steps must be 0 on an irregular time grid"
            )
        theta_max = float(np.min(np.diff(np.asarray(t, dtype=float))))
    else:
        theta_max = dt
    lb, ub = delay_bounds if delay_bounds is not None else (None, None)
    lb = 0.0 if lb is None else float(lb)
    ub = theta_max if ub is None else float(ub)
    if not 0.0 <= lb <= ub <= theta_max:
        raise ValueError(
            f"delay_bounds ({lb}, {ub}) must satisfy "
            f"0 <= lower <= upper <= {theta_max} (the time step)"
        )
    if delay_init is None:
        delay_init = (lb + ub) / 2
    delay_init = float(delay_init)
    if not lb <= delay_init <= ub:
        raise ValueError(
            f"delay_init ({delay_init}) is outside the delay bounds "
            f"({lb}, {ub})"
        )

    U_split = _split_inputs(model, t, U, delay_steps, u_init)
    params = {**model.params, _DELAY: cas.SX.sym(_DELAY)}
    params_est, x0_est, sol = _estimate_params(
        _rk4_delay_sim(model, n_sub),
        _SplitInputModel(model, params),
        t,
        U_split,
        Y,
        x0=x0,
        estimate_x0=estimate_x0,
        n_steps=n_steps,
        params_init={**(params_init or {}), _DELAY: delay_init},
        X_init=X_init,
        param_bounds={**(param_bounds or {}), _DELAY: (lb, ub)},
        solver_options=solver_options,
    )
    theta_est = _value(params_est.pop(_DELAY))
    delay_est = delay_steps * (dt or 0.0) + theta_est
    return params_est, delay_est, x0_est, sol


class _SplitInputModel:
    """Stand-in for a model in the estimation core, for simulations
    with split time steps (see _rk4_delay_sim): twice as many inputs
    and, optionally, the delay as an extra parameter."""

    def __init__(self, model, params):
        self.n = model.n
        self.nu = 2 * model.nu
        self.ny = model.ny
        self.params = params


def _regular_step(t):
    """Return the time step if t is a regular grid, else None."""
    steps = np.diff(np.asarray(t, dtype=float))
    if np.allclose(steps, steps[0], rtol=_RTOL_REGULAR, atol=0.0):
        return float(steps[0])
    return None


def _split_inputs(model, t, U, d, u_init):
    """Inputs for the two parts of each time step with a delay.

    Returns [U_a, U_b], shape (nT, 2 * nu), where U_b[k] is the input
    shifted by d time steps (u_init before the data starts), which
    applies from t[k] + theta to t[k+1], and U_a[k] = U_b[k-1] (u_init
    for k = 0), which applies from t[k] to t[k] + theta.
    """
    nT = len(t) - 1
    U = np.asarray(U, dtype=float).reshape(-1, model.nu)
    if U.shape[0] != nT:
        raise ValueError(
            f"U has {U.shape[0]} rows, expected {nT} (one fewer than t; "
            "U[k] is applied from t[k] to t[k+1])"
        )
    if d >= nT:
        raise ValueError(
            f"the delay ({d} time steps) must be less than the number of "
            f"time steps ({nT})"
        )
    if u_init is None:
        u_init = U[0]
    u_init = np.asarray(u_init, dtype=float).reshape(1, model.nu)
    U_b = np.vstack([np.repeat(u_init, d, axis=0), U[: nT - d]])
    U_a = np.vstack([u_init, U_b[:-1]])
    return np.hstack([U_a, U_b])


def _rk4_delay_sim(model, n_sub, theta=None):
    """Return make_sim(L) for a continuous-time model with each time step
    split in two at t[k] + theta (RK4).

    The simulation functions take the split inputs [U_a, U_b] (see
    _split_inputs) and, if theta is None, theta as the last parameter;
    otherwise theta is the given number. Each part is integrated with
    n_sub RK4 substeps. The output at t[k] uses the input in effect just
    after t[k]: U_a[k] if theta > 0, else U_b[k].
    """
    n_sub = int(n_sub)
    if n_sub < 1:
        raise ValueError("n_sub must be at least 1")
    nu = model.nu
    F = make_sim_step_function_RK4(
        model.f, model.n, nu, params=model.params
    )
    params = list(model.params.values())
    names = list(model.params.keys())

    def make_sim(L):
        t_eval = cas.SX.sym("t_eval", L + 1)
        U = cas.SX.sym("U", L, 2 * nu)
        x0 = cas.SX.sym("x0", model.n)
        th = cas.SX.sym(_DELAY) if theta is None else theta
        out_before = theta is None or theta > 0
        X = [x0.T]
        Y = []
        xk = x0
        for k in range(L):
            ua = U[k, :nu].T
            ub = U[k, nu:].T
            Y.append(
                model.h(t_eval[k], xk, ua if out_before else ub, *params).T
            )
            dt_a = th / n_sub
            dt_b = (t_eval[k + 1] - t_eval[k] - th) / n_sub
            for j in range(n_sub):
                xk = F(t_eval[k] + j * dt_a, xk, ua, dt_a, *params)
            for j in range(n_sub):
                xk = F(t_eval[k] + th + j * dt_b, xk, ub, dt_b, *params)
            X.append(xk.T)
        Y.append(model.h(t_eval[L], xk, ub, *params).T)

        args = [t_eval, U, x0, *params]
        arg_names = ["t_eval", "U", "x0", *names]
        if theta is None:
            args.append(th)
            arg_names.append(_DELAY)
        return cas.Function(
            f"{model.f.name()}_rk4_delay_sim_{L}_steps",
            args,
            [cas.vcat(X), cas.vcat(Y)],
            arg_names,
            ["X", "Y"],
        )

    return make_sim


def _rk4_sim(model, n_sub):
    """Return make_sim(L) for a continuous-time model (RK4)."""

    def make_sim(L):
        return make_n_step_simulation_function_RK4(model, L, n_sub=n_sub)

    return make_sim


def _check_time(t):
    """Check that the sample times are strictly increasing."""
    if np.any(np.diff(np.asarray(t, dtype=float)) <= 0):
        raise ValueError("t must be strictly increasing")
