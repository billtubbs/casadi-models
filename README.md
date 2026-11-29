# CasADi Dynamic Models

Python tools to define and combine dynamic system models in [CasADi](https://web.casadi.org)
for use in nonlinear modelling, dynamic optimization and control.

The models' equations and the notation used in the code and these
docs are in [equations.ipynb](equations.ipynb).

## Key features

 - Construct large complex system models by connecting sub-models
 - Combine custom nonlinear models with standard linear dynamical systems
 - Python classes keep track of variable names (inputs, states, outputs and parameters) when connecting and combining models.
 - Built with CasADi's high-performance functions which are automatically differentiable
 - Uses CasADi's built-in integrators to simulate or discretize continuous time models
 - Model parameters can be symbolic, allowing them to be estimated using CasADi's optimization tools
 - Supports both continuous and discrete time models
 - Saving and loading of models as human-readable text files

## Use Cases

Add linear dynamical systems to a nonlinear model to introduce simple identifiable dynamics.

Use nonlinear constrained optimization to identify linear model parameters
(see [Examples: Parameter Estimation](#examples-parameter-estimation)).

Easily construct and evaluate different model structures.

I'm not aware of a system identification toolbox for CasADi models so I developed these
tools to identify and simulate simple dynamical systems for my projects.

Note this is still a work-in-progress and only a small subset of possible model types have been
implemented.

## Examples: Building Models

The general forms of the continuous- and discrete-time models, and
their names in the code (`f`, `h`, `F`, `H`, ...), are in section 1 of
[equations.ipynb](equations.ipynb).

```python
from cas_models.continuous_time.models import (
    StateSpaceModelCT, SSModelCTLinearFOSISO, SSModelCTLinearO2NoGainSISO
)

# First order, single-input single-output (SISO), continuous-time (CT)
# state-space (SS) model with symbolic parameters
sys_model = SSModelCTLinearFOSISO()
print(sys_model.f)
# f:(t,x,u,K,T1)->(rhs) SXFunction
print(sys_model.h)
# h:(t,x,u,K,T1)->(y) SXFunction
```

Alternatively, some or all model parameters can be set to constants.
```python
sys_model = SSModelCTLinearFOSISO(K=2.5)
print(sys_model.f)
# f:(t,x,u,T1)->(rhs) SXFunction
print(sys_model.h)
# h:(t,x,u,T1)->(y) SXFunction
```

```python
# Second order, SISO continuous-time SS model with unit gain and 
# symbolic time constants
sys_model_2 = SSModelCTLinearO2NoGainSISO()
print(sys_model_2.f)
# f:(t,x[2],u,T1,T2)->(rhs[2]) SXFunction
print(sys_model_2.h)
# h:(t,x[2],u,T1,T2)->(y) SXFunction
```

## Connecting Models

```python
from cas_models.transformations import connect_systems_in_series

# Combine systems by connecting in series
sys = connect_systems_in_series([sys_model, sys_model_2])
print(sys.f)
# f:(t,x[3],u,sys1_T1,sys2_T1,T2)->(rhs[3]) SXFunction
print(sys.h)
# h:(t,x[3],u,sys1_T1,sys2_T1,T2)->(y) SXFunction
```

```python
# The '*' operator follows the matrix-multiplication convention:
# the rightmost operand acts first on the input.
# u -> sys_model -> sys_model_2 -> y
sys = sys_model_2 * sys_model
```

Connection functions in `cas_models.transformations` (for both continuous-time and
discrete-time models):

| Function | Operator | Inputs | Outputs | Transfer matrix |
|---|---|---|---|---|
| `connect_systems_in_series([sys1, ... sysn])` | `sysn * ... * sys1` | sys1's | sysN's | Gn * ... * G1 |
| `connect_systems_in_parallel([sys1, ... sysn])` | `sys1 + ... + sysn` | shared | summed | G1 + ... + Gn |
| `hstack_systems([sys1, ... sysn])` | | separate | summed | [G1, ... Gn] |
| `vstack_systems([sys1, ... sysn])` | | shared | stacked | [G1; ... Gn] |
| `block_diag_systems([sys1, ... sysn])` | | separate | stacked | [G1, 0, ... ; ... 0, Gn] |
| `connect_feedback_system(sys1, sys2)` | | sys1's | sys1's | G / (1 + G*K) |
| `connect_systems([sys1, ... sysn], connections)` | | any | any | |
| `negate_system(sys)` | `-sys` | | negated | -G |

`sys1 - sys2` is `sys1 + (-sys2)`. The names follow Matlab and
python-control: `parallel()` there is `connect_systems_in_parallel`,
`append()` is `block_diag_systems`.

## Linearizing Models

`linearize(sys, x=None, u=None, t=0.0, params=None)` in
`cas_models.transformations` returns a set of linear model state-space matrices
`A, B, C, D` as numpy arrays, i.e. the Jacobians of its state and output
functions at the state `x` and input `u` (zeros by default). For a continuous-time model,
`dx/dt = Ax + Bu`, for a discrete-time model, `x(k+1) = Ax(k) + Bu(k)`. For a linear 
model they are exact at any operating point. All parameter values must be provided
(using either `params`, or by calling `set_param_values` first). See
section 1 of [equations.ipynb](equations.ipynb).

<!-- skip-test -->
```python
from cas_models.transformations import linearize

A, B, C, D = linearize(fitted_model)
```

## Linear Analysis with python-control

Numerical linear analysis (poles and zeros, minimal realizations,
balanced truncation, Bode plots, `dcgain`, `lqr`, ...) is
python-control's: `cas_models.control_conversion` converts linear
models both ways.

- `to_control(sys, params=None)`: a linear model (checked) as a
  python-control `StateSpace`, with its name, input, output and state
  names, and sample time (`dt` 0 for continuous time; a discrete-time
  model's `dt`, or `True` if it has none). A model with parameters
  needs their values.
- `from_control(ctsys, name=None, input_names=None, state_names=None,
  output_names=None)`: a python-control system (or a transfer function)
  as a `StateSpaceModelCTFromABCD` or `StateSpaceModelDTFromABCD`.
  python-control's functions mostly drop the names (`minreal`, `balred`
  and `feedback` return `sys[k]`, `u[i]`, `y[i]`, `x[i]`): those
  generic names become cas_models' defaults, and names given replace
  the system's.

For example, reducing a fourth-order model (two second-order models in
series) to second order by balanced truncation (`balred`, which, like
`minreal`, needs slycot: see below):

```python
import control
from cas_models.continuous_time.models import SSModelCTLinearO2SISO
from cas_models.control_conversion import from_control, to_control

g1 = SSModelCTLinearO2SISO(K=2.0, T1=10.0, T2=0.5, name="g1")
g2 = SSModelCTLinearO2SISO(K=1.0, T1=5.0, T2=0.2, name="g2")
sys = g2 * g1  # u -> g1 -> g2 -> y
print(sys.n, sys.input_names, sys.output_names)
# 4 ['u'] ['y']

ctsys_red = control.balred(to_control(sys), 2, method="matchdc")
print(ctsys_red.input_labels, ctsys_red.output_labels)  # names lost
# ['u[0]'] ['y[0]']
sys_red = from_control(
    ctsys_red,
    name="sys_red",
    input_names=sys.input_names,
    output_names=sys.output_names,
)
print(sys_red.n, sys_red.input_names, sys_red.output_names)
# 2 ['u'] ['y']
print(round(control.dcgain(to_control(sys_red)), 6))  # as the original's
# 2.0
```

These are plain functions, outside the recipes: a model from
`from_control()` is saved by its matrices, not by redoing the
python-control calls when it's loaded (numerical results, such as a
minimal realization's states, can change with library versions).

`minimal_realization(sys, tol=0.0, params=None, name=None)` (in
`cas_models.transformations`) does that round trip with python-control's
`minreal`, keeping the input and output names: it removes the
uncontrollable and unobservable states that connecting models in
series, parallel or feedback often leaves (a pole and a zero that
cancel, or duplicates). python-control's `minreal` needs slycot
(`pip install slycot`), which cas_models doesn't install. The results
match Octave's `minreal` but not necessarily MATLAB's, which uses
another algorithm (see the docstring).

<!-- skip-test -->
```python
from cas_models.transformations import minimal_realization

cloop_min = minimal_realization(cloop)  # MATLAB's example: 3 -> 2 states
```

## Examples: Simulation

```python
import numpy as np
import matplotlib.pyplot as plt

from cas_models.continuous_time.models import SSModelCTLinearFOSISO
from cas_models.discrete_time.models import StateSpaceModelDTFromCT
from cas_models.discrete_time.simulate import make_n_step_simulation_function_from_model

# Continuous time model
sys_ct = SSModelCTLinearFOSISO(K=1, T1=2)

# Convert to discrete-time with dt=0.1
dt = 0.1
sys_dt = StateSpaceModelDTFromCT(sys_ct, dt)
print(sys_dt.F)
# F:(t,xk,uk)->(xkp1) SXFunction
print(sys_dt.H)
# H:(t,xk,uk)->(yk) SXFunction
```

```python
# Number of time-steps to simulate
nT = 100
simulate = make_n_step_simulation_function_from_model(sys_dt, nT)
print(simulate)
# F_sim_100_steps:(t_eval[101],U[100],x0)->(X[101],Y[101]) SXFunction
```

```python
# Simulation time
# Note: Simulation outputs include values for nT+1 time instants
t = dt * np.arange(nT + 1)
t_in = t[:-1]

# Simulation inputs
U = np.zeros((nT, 1))
U[t_in >= 1] = 1.0

# Initial condition
x0 = np.zeros(sys_dt.n)
X, Y = simulate(t, U, x0)

assert X.shape == (nT + 1, sys_dt.n)   # states
assert Y.shape == (nT + 1, sys_dt.ny)  # outputs
```

```python
# Make time-series plot
fig, ax = plt.subplots(figsize=(4, 2.5))
ax.plot(t, Y[:, 0])
ax.set_xlabel("t")
ax.set_ylabel("y")
ax.grid(False)
plt.tight_layout()
plt.show()
```
![Time series plot of step response of system](plots/example_sr.svg)

## Examples: Simulating a Feedback Loop

```python
from cas_models.continuous_time.regulators import SSModelCTPIInt
from cas_models.transformations import connect_feedback_system

# First-order plant: G(s) = 1 / (2s + 1)
plant = SSModelCTLinearFOSISO(K=1, T1=2, name="plant")
plant.describe()
# SSModelCTLinearFOSISO:
#   Name: plant
#   f:(t,x,u)->(rhs) SXFunction
#   h:(t,x,u)->(y) SXFunction
#   States (n=1): ['x']
#   Inputs (nu=1): ['u']
#   Outputs (ny=1): ['y']
#   Parameters: []
```

```python
# PI controller: Gc(s) = Kc * (Ti*s + 1) / (Ti*s)
ctrl = SSModelCTPIInt(name="ctrl")
ctrl.describe()
# SSModelCTPIInt:
#   Name: ctrl
#   f:(t,x,u,Kc,Ti)->(rhs) SXFunction
#   h:(t,x,u,Kc,Ti)->(y) SXFunction
#   States (n=1): ['x']
#   Inputs (nu=1): ['e']
#   Outputs (ny=1): ['u']
#   Parameters: ['Kc', 'Ti']
```

```python
# First, join controller and plant in series: u -> ctrl -> plant -> y
sys1 = plant * ctrl
sys1.describe()
# StateSpaceModelCT:
#   Name: ctrl_plant
#   f:(t,x[2],u,Kc,Ti)->(rhs[2]) SXFunction
#   h:(t,x[2],u,Kc,Ti)->(y) SXFunction
#   States (n=2): ['plant_x', 'ctrl_x']
#   Inputs (nu=1): ['e']
#   Outputs (ny=1): ['y']
#   Parameters: ['Kc', 'Ti']
```

```python
# Negative feedback loop: reference -> ctrl -> plant -> (feedback) -> ctrl
sys_cl = connect_feedback_system(sys1)
sys_cl.describe()
# StateSpaceModelCT:
#   Name: fbk_ctrl_plant
#   f:(t,x[2],u,Kc,Ti)->(rhs[2]) SXFunction
#   h:(t,x[2],u,Kc,Ti)->(y) SXFunction
#   States (n=2): ['plant_x', 'ctrl_x']
#   Inputs (nu=1): ['y_sp']
#   Outputs (ny=1): ['y']
#   Parameters: ['Kc', 'Ti']
```

```python
# Convert to discrete-time and simulate step response
dt = 0.1
sys_cl_dt = StateSpaceModelDTFromCT(sys_cl, dt)

nT = 200
simulate_cl = make_n_step_simulation_function_from_model(sys_cl_dt, nT)
# Function(F_sim_200_steps:(t_eval[201],U[200],x0[2],Kc,Ti)->(X[201x2],Y[201]) SXFunction)
```

```python
t = dt * np.arange(nT + 1)
R_full = np.where(t >= 1, 1.0, 0.0)      # reference at all nT+1 time instants
R = R_full[:-1].reshape(-1, 1)            # inputs at nT steps

# Set parameters for simulation
Kc, Ti = 1, 2
x0 = np.zeros(sys_cl_dt.n)
X, Y = simulate_cl(t, R, x0, Kc, Ti)

assert X.shape == (nT + 1, sys_cl_dt.n)
assert Y.shape == (nT + 1, sys_cl_dt.ny)
```

```python
fig, ax = plt.subplots(figsize=(4, 2.5))
ax.step(t, R_full, "k--", where="post", label="reference")
ax.plot(t, Y[:, 0], label="output y")
ax.set_xlabel("t")
ax.set_ylabel("y")
ax.legend()
plt.tight_layout()
plt.show()
```
![Time series plot of closed-loop step response](plots/example_cl_sr.svg)

## Examples: Parameter Estimation

`estimate_params` fits a model's symbolic parameters to input-output data by
minimizing the sum of squared output errors (the output-error method) with
`cas.Opti` and IPOPT. There are two versions with the same arguments:

- `cas_models.discrete_time.estimate`: discrete-time models.
- `cas_models.continuous_time.estimate`: continuous-time models, simulated
  with RK4 over the time steps in `t`, which can be irregular (inputs held
  between samples). `n_sub` sets the number of RK4 substeps per time step.
  RK4 is unstable if a substep is longer than about 2.8 times the smallest
  time constant, so bound the time constants from below.

```python
import numpy as np
from cas_models.continuous_time.models import SSModelCTLinearFOSISO
from cas_models.continuous_time.estimate import estimate_params
from cas_models.continuous_time.simulate import make_n_step_simulation_function_RK4

# Data: a first-order system sampled at irregular times
rng = np.random.default_rng(0)
nT = 100
t = np.cumsum(np.r_[0.0, rng.uniform(0.2, 1.0, nT)])
U = np.where(t[:-1] % 20 < 10, 1.0, 0.0).reshape(-1, 1)
simulate = make_n_step_simulation_function_RK4(SSModelCTLinearFOSISO(K=2, T1=3), nT, n_sub=4)
_, Y = simulate(t, U, np.zeros(1))

# Estimate K and T1 from the data
sys_model = SSModelCTLinearFOSISO()
params_est, _, sol = estimate_params(
    sys_model,
    t,
    U,
    Y.full(),
    params_init={"K": 1.0, "T1": 1.0},
    param_bounds={"T1": (0.1, None)},
    solver_options={"print_level": 0},
    n_sub=4,
)
print(params_est)
# {'K': 2.000000000020711, 'T1': 3.0000000002056453}
```

`set_param_values` makes the fitted model: `sys_model` with the
estimated values in place of its symbolic parameters.

```python
from cas_models.transformations import set_param_values

fitted_model = set_param_values(sys_model, params_est)
fitted_model.describe()
# StateSpaceModelCT:
#   Name: None
#   f:(t,x,u)->(rhs) SXFunction
#   h:(t,x,u)->(y) SXFunction
#   States (n=1): ['x']
#   Inputs (nu=1): ['u']
#   Outputs (ny=1): ['y']
#   Parameters: []
```

It works on any model, continuous- or discrete-time, however it was
built (connected models included: use the names in its `params`). Values
can be given for some parameters only; the others stay symbolic. Saving
`fitted_model` writes its structure and the values (see
[Fitted models](#fitted-models)).

Other options:

- `n_steps`: multiple shooting in segments of `n_steps` time steps (more
  robust for slow or unstable models; the default is single shooting).
- `estimate_x0=True`: also estimate the initial state.
- `solver_options`: IPOPT options, e.g.
  `{"hessian_approximation": "limited-memory"}` (the exact Hessian is the
  default and usually converges faster).

`prediction_errors` and `prediction_errors_ms` return the output errors as
CasADi expressions, for building your own estimation problem.
[system_identification_example.ipynb](examples/system_identification_example.ipynb)
is a complete example.

`SSModelDTARXSISO` is an ARX model with the same polynomials as
MATLAB's `arx` and `filter([zeros(1, nk) B], [1 A], u)`. Octave's `arx`
counts the delay `nk` one less (see the class docstring). Its equations
and state-space realization are in section 3 of [equations.ipynb](equations.ipynb), and those
of the transfer function models (`StateSpaceModelDTTFSISO`) in
section 2.

## Kalman Filters

`cas_models.discrete_time.kalman` has Kalman filters and extended
Kalman filters as models (inputs `[u(k); y(k)]`), so they can be
simulated, connected to controllers and plants, saved, or fitted. Their
equations, and the notation x_est(k|j) with its names in the code, are
in section 4 of [equations.ipynb](equations.ipynb).

| Class | Filter | Built from |
|---|---|---|
| `KFP` | dynamic (time-varying gain), prediction form: x_est(k+1\|k) | A, B, C, D, Q, R |
| `KFF` | dynamic, filtering form: x_est(k\|k) | A, B, C, D, Q, R |
| `KFPSS` | steady-state (fixed gain), prediction form: the innovations form | A, B, C, D, K |
| `KFFSS` | steady-state, filtering form | A, B, C, D, Kf |
| `EKFP` | extended, prediction form | a discrete-time model, Q, R |
| `EKFF` | extended, filtering form | a discrete-time model, Q, R |

The extended Kalman filters (EKF) linearize the model's functions F and H
about the latest estimates at each time step (Jacobians by automatic
differentiation, inside the filter's graph); with a linear model they
are `KFP` and `KFF`, which are built the same way. The model's
parameters become the filter's. A continuous-time model must be
discretized first (e.g. `StateSpaceModelDTFromCTRK4`).

The steady-state filters with the optimal gain (from the discrete
algebraic Riccati equation, given Q and R) are made by
`make_steady_state_KFP_with_fixedABCDQR` and
`make_steady_state_KFF_with_fixedABCDQR`. Any matrix may be symbolic:
its symbols become the filter's parameters. `KFP` and `KFF` are
nonlinear in their states (the error covariance recursion);
`KFPSS` and `KFFSS` are linear systems.

### State estimators in system identification

`estimate_params` fits a model by comparing its output at each time k
with the measurement y(k). Which output the model gives decides the
kind of fit, and where a state estimator comes in.

**Output error (no estimator).** The model is simulated from the
inputs alone, and its outputs are compared with the measurements. This
is the simplest and most common fit, and the right one when the
measurements are the process's response to the inputs plus
measurement noise. If an unmeasured disturbance (a drift, a load
change) also drives the process, it appears in the errors as slow,
correlated deviations, which the fit then tries to explain with the
model's parameters.

**Prediction error, with a steady-state filter.** When unmeasured
disturbances act on the process, a model that also uses past
measurements predicts better, and its parameters are less distorted by
the disturbances. The predictor is a `KFPSS` with a symbolic gain K,
and its output is y_est(k|k-1) (`include_output_predictions=True`),
the prediction of y(k) from the data up to k - 1. It must be this
output: the filter's other outputs, such as y_est(k+1|k) or
y_est(k|k), use y(k), the measurement they would be compared with. The
fit estimates the model and K together by minimizing the innovations
y(k) - y_est(k|k-1) (the innovations form: Ljung, *System
Identification*, 1999). Output error is the special case K = 0. The
fitted filter is then the state estimator for that model, e.g. for a
controller.

```python
import casadi as cas
import numpy as np
from cas_models.discrete_time.kalman import KFPSS

A = np.array([[0.8, 0.5], [0.0, 0.6]])
B = np.array([[0.0], [1.0]])
C = np.array([[1.0, 0.0]])
D = np.zeros((1, 1))
K = cas.vertcat(cas.SX.sym("k_1"), cas.SX.sym("k_2"))  # gain to fit

predictor = KFPSS(
    A, B, C, D, K, dt=1.0,
    include_state_estimates=False, include_output_predictions=True,
)
print(predictor.output_names, list(predictor.params))
# ['yk_pred'] ['k_1', 'k_2']
```

**Closed-loop data.** Data recorded while a feedback controller was
running are a further reason to fit through a filter. The inputs u(k)
then depend on past outputs, and so on past disturbances and noise, and
an output-error fit is biased: the errors it leaves are correlated with
the inputs. A prediction-error fit with the `KFPSS` predictor above
(the direct method) remains consistent if its noise model, the filter
gain K, can describe the disturbances, and needs only the measured u
and y: the controller doesn't have to be known or modelled. The data must still be exciting
enough, e.g. with setpoint changes or a dither signal added to u, since
feedback alone can tie u to y.

### State estimators in closed-loop simulation

A filter is connected to a plant and a controller like any other
model, with `connect_systems`. At each time k the connected system
computes its outputs in the order of their dependencies, e.g. the
plant's y(k) (from its states), a `KFF`'s correction x_est(k|k) (from
y(k)), then the controller's u(k); only then are the states updated,
and the filter's prediction x_est(k+1|k) uses the u(k) just computed.
So a `KFF` can be connected to a controller with direct transmission
(e.g. state feedback or a PI regulator) without an algebraic loop, as
long as D = 0. A `KFP`'s outputs, x_est(k+1|k), depend on u(k), so
connected to such a controller they form an algebraic loop: use a
`KFP` with controllers that have a one-step delay (e.g. MPC).

Example: [kalman_filter_closed_loop_example.ipynb](examples/kalman_filter_closed_loop_example.ipynb).

## Saving and Reconstructing Models

### Model specs

A model spec is a human-readable YAML description of how to build a
model, including its class and the arguments used to initialize it, or in
the case of models connected together, the transformation functions used
and their arguments, recursively to any depth.

The model spec is automatically generated as models are defined and 
connected and attached to the model like a recipe (see `cas_models/recipes.py`).

The `save()` and `to_yaml()` methods turn this recipe into spec in [Yaml](https://pyyaml.org/wiki/PyYAMLDocumentation)
format. The `load_model()` and `from_yaml()` functions can then be used to
re-construct an identical model from the spec.

<!-- skip-test -->
```python
from cas_models.yaml_utils import from_yaml, load_model

model.save("models/R11")                      # model.yaml in the folder
model.save()                                  # a folder named model.name
model.save("models/R11", overwrite=True)      # replace a saved model
model = load_model("models/R11")              # any model
model = StateSpaceModelDT.load("models/R11")  # a DT model, or an error

text = model.to_yaml()                        # the spec as text
model = from_yaml(text)
```

`SomeClass.load()` accepts only that class or one of its subclasses.
Without a folder, `save()` uses one named after the model, with any
characters a folder name can't have replaced by `_`
(`safe_folder_name()`). `save()` and `save_model()` return the folder.

The spec of a model made by a class holds the class and the arguments
given, leaving out those equal to their defaults (here `T1` and `T2`, so
they are symbolic), and loads as that class.  For example:

```
from cas_models.continuous_time.models import SSModelCTLinearO2SISO
model = SSModelCTLinearO2SISO(K=2.5, name="G2")
model.save()
```

G2/model.yaml
```yaml
cas_models_format: 1
class: SSModelCTLinearO2SISO
args: {K: 2.5, name: G2}
```

A model instantiated with no arguments is defined simply by its class name
(`class: SSModelCTLinearFOSISO`). A model given as an argument, such as
the `model_ct` of `StateSpaceModelDTFromCTRK4`, is a nested
`{class: ..., args: ...}`.

Vectors of up to 8 elements and matrices of up to 5 x 5 are written in
the spec, a column vector as a list and other matrices as a list of
rows; larger ones go to tab-separated text files in the folder, one row
per line, which `model.yaml` refers to (`to_yaml()` writes everything
inline):

```yaml
args:
  A:
    file: A.tsv
    shape: [6, 6]
  B:
    DM: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  C:
    DM:
    - [0.5, 0.5, 0.0, 0.0, 0.0, 0.0]
  D:
    DM: [0.0]
```

Values are written in full precision, and sparse matrices dense (the
constructors sparsify their matrices). Tuples are written as
`{tuple: [...]}` and complex numbers (e.g. ARX poles) as
`{complex: [re, im]}`.

### Models built from other models

The spec of a model built by a transformation function from
`cas_models.transformations` is the function and its arguments, with the
models it takes given in the same way, to any depth. The following
functions can be used in model construction:

- `connect_systems`
- `connect_systems_in_series` or `sys2 * sys1`
- `connect_systems_in_parallel` or `sys1 + sys2`
- `sys1 - sys2` is `sys1 + (-sys2)`
- `connect_feedback_system`
- `block_diag_systems`, `hstack_systems`, `vstack_systems`
- `negate_system` (`-sys`)
- `set_param_values` (see [Fitted models](#fitted-models))
- `rename_system` or `sys.rename(name, input_names=..., output_names=...)`
  (a copy with new names; a list replaces all the names, a dict
  `{old: new}` some of them)

Example:
```yaml
cas_models_format: 1
function: hstack_systems
args:
  systems:
  - class: SSModelDTARXSISO
    args: {na: 2, nb: 2, dt: 2.0, name: CRAC1}
  - class: SSModelDTARXSISO
    args: {na: 1, nb: 1, dt: 2.0, name: CRAC2}
  name: R11
```

Every model in a spec is a mapping of `class` or `function` and its
`args` (named arguments only); `cas_models_format` is only at the top.
`model_class` can be left out: it is the base class
(`StateSpaceModelCT` or `StateSpaceModelDT`) of the models connected.
Specs can also be written by hand.

A symbolic argument is `{symbol: name}` (a scalar), or `{symbol: name,
shape: [n]}` (a column vector) or `shape: [n, m]` (a matrix), wherever a
value can go, e.g. `poles: [{symbol: p_1}, 0.5]`; a matrix of numbers and
single symbols is written element by element,
`A: [[{symbol: A_0}, {symbol: A_1}], [0.0, 1.0]]`. The same name in one
spec is the same symbol, so the models that use it share the parameter
(one `K` here, not `a_K` and `b_K`):

```yaml
cas_models_format: 1
function: vstack_systems
args:
  systems:
  - class: SSModelCTLinearO2SISO
    args: {K: {symbol: K}, T1: {symbol: T1}, T2: 5.0, name: a}
  - class: SSModelCTLinearFOSISO
    args: {K: {symbol: K}, T1: {symbol: T1}, name: b}
```

The parameter is named after the symbol, not the argument (a vector's
elements are `name_0`, `name_1`, ..., as CasADi names them). Two
different symbols with the same name can't be saved (they would load as
one): saving raises an error.

### Fitted models

A model made by `set_param_values` (e.g. the `fitted_model` of
[Examples: Parameter Estimation](#examples-parameter-estimation)) is saved
as that call: the spec of the model with symbolic parameters, from
scratch, and the values.

```yaml
cas_models_format: 1
function: set_param_values
args:
  sys:
    class: SSModelCTLinearFOSISO
  values: {K: 2.000000000020711, T1: 3.0000000002056453}
```

It loads as the model built again with the values set (by name: the same
structure gives the same names). Estimation statistics (standard errors,
fit errors) aren't part of the spec (see [To do](#to-do)).

### Models without a spec

A model made directly from functions (by a base class's `__init__`), or
with an argument that can't be written in a spec (an expression such as
`2 * K`, a SymPy object, a Python function), is saved from its fields
instead: the base class, `StateSpaceModelCT` or `StateSpaceModelDT`, with
the functions `f` and `h` (`F` and `H`) in `.casadi` files (CasADi's
serialization of the expression graph: exact, but not human-readable),
and the dimensions, the names, and the parameters' names and shapes in
`model.yaml`. It loads as the base class, its symbolic parameters as new
symbols with the same names. Files saved in this form by earlier versions
still load.

### Pickle

Models with fixed parameter values pickle like ordinary Python objects:

<!-- skip-test -->
```python
import pickle

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
```

Models with symbolic parameters pickle the same way for now, but this may
be withdrawn (see the TODO in `cas_models/pickle_utils.py`): a symbolic
model is a template, cheap to rebuild from code. CasADi pickles SX and MX
objects only inside a `cas.global_pickle_context()` (and loads them inside
a `cas.global_unpickle_context()`), and the models open one for themselves.
The loaded model has new symbols, shared within it as in the original
(e.g. a model's `params` and its expressions); symbols shared between
models stay shared only if they are pickled together inside a context:

<!-- skip-test -->
```python
with cas.global_pickle_context():
    pickle.dump((model_a, model_b), f)
```

Pickle files are binary and tied to the class names in this package and to
the CasADi version.

## To do

- **Kalman filters in identification (2026-11-16):**
  - SISO versions of KFP and KFF for identification: with one output,
    the gain's linear system is a scalar division, so the dynamic
    filter with symbolic Q and R stays cheap (the cost is the n(n+1)/2
    covariance states).
  - Multi-step prediction-error objective: correct with the filter up to
    time k, then simulate h steps without corrections, so a fit isn't
    dominated by one-step-ahead accuracy (the slow dynamics matter for
    control over minutes).
  - Grey-box maximum likelihood of nonlinear stochastic models with an
    extended Kalman filter inside the likelihood (Kristensen, Madsen
    and Jorgensen, 2004, Automatica; CTSM), with EKFP or EKFF.
  - Estimating Q and R of an identified model from its innovations'
    autocovariances (autocovariance least squares: Odelson, Rajamani
    and Rawlings, 2006, Automatica; Rajamani and Rawlings for offset-free
    MPC disturbance models). Check its limitations in practice.
  - Later, maybe: subspace identification (N4SID, Van Overschee and De
    Moor, 1996), estimating A, B, C, D and K without iteration (e.g. as
    starts for a prediction-error fit).
  - Maybe a common StateEstimator base (or mixin) once something needs
    the type.
- **AR models for unmeasured disturbances (2026-11-16):**
  `SSModelDTARXSISO` needs na >= 1 and nb >= 1 (as `idarx`; MATLAB's
  `arx` also allows na = 0, FIR, or nb = 0, AR). An AR model,
  y(k) = e(k) / A(q^-1), driven by its noise e(k) as the input, could
  model an unmeasured disturbance, e.g. as the noise part of an
  innovations-form model or a disturbance model for the Kalman filter.
  Probably a separate class, since its input would be the noise rather
  than u. FIR models and pure gains aren't planned (FIR models have too
  many parameters to identify with these methods).
- **Estimation statistics in fitted models:** a model saved after
  `set_param_values(model, params_est)` holds its structure and the
  values, but nothing about how they were found (standard errors,
  RMSE on the estimation and validation data, the data sets, solver
  status). Decide whether the fitted model (its recipe and YAML) should
  carry these, e.g. as an optional `info` mapping that loading keeps
  but ignores, or whether the user keeps them alongside, as
  `ffd-fit-models` does now (`models.yaml`, `stats.csv`).
- **`connect_systems`, vectorize the connections:** each pass of the
  input resolution (`_build_internal_input_vector`) sets the connected
  inputs one element at a time (a symbolic multiply, add and set per
  source). Building them as `G_y y + G_u u_ext` with sparse gain matrices
  would make each pass one operation. Minor since the number of passes
  was cut to the connections' depth (2026-11-09: 11 s to 0.29 s for the
  ffd data centre MPC loop), but it would matter for very large models.
- **Name counts in models:** the model classes don't check that
  `input_names`, `state_names` and `output_names` have `nu`, `n` and `ny`
  entries, so a wrong count goes unnoticed (it hid a bug in
  `connect_feedback_system`'s default input names with a model as sys2,
  fixed 2026-11-09). Check them in the base classes' constructors (and
  see what existing code relies on a mismatch).
