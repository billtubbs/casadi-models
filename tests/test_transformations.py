"""Unit tests for src/cas_models/transformations.py module"""

import importlib.util
from pathlib import Path

import casadi as cas
import numpy as np
import pytest

from cas_models.continuous_time.models import (
    SSModelCTDirectTransmission,
    SSModelCTFromABCDSISO,
    SSModelCTLinearFONoGainSISO,
    SSModelCTLinearFOSISO,
    StateSpaceModelCT,
    StateSpaceModelCTFromABCD,
)
from cas_models.continuous_time.regulators import SSModelCTPIInt
from cas_models.discrete_time.models import (
    SSModelDTARXSISO,
    StateSpaceModelDT,
    StateSpaceModelDTFromABCD,
    StateSpaceModelDTFromCT,
    StateSpaceModelDTTFSISO,
)
from cas_models.discrete_time.simulate import (
    make_n_step_simulation_function_from_model,
)
from cas_models.transformations import (
    block_diag_systems,
    connect_feedback_system,
    connect_systems,
    connect_systems_in_parallel,
    connect_systems_in_series,
    hstack_systems,
    linearize,
    minimal_realization,
    negate_system,
    rename_system,
    vstack_systems,
)
from cas_models.validation import is_ss_ct, is_ss_dt


# Fixtures for continuous-time systems
@pytest.fixture
def ct_sys1_with_gain():
    """CT system with gain (K, T1)"""
    return SSModelCTLinearFOSISO(
        input_name="u1", state_names=["x1"], output_name="y1"
    )


@pytest.fixture
def ct_sys2_no_gain():
    """CT system without gain (T1 only)"""
    return SSModelCTLinearFONoGainSISO(
        input_name="u2", state_names=["x2"], output_name="y2"
    )


@pytest.fixture
def ct_sys3_no_gain():
    """CT system without gain (T1 only)"""
    return SSModelCTLinearFONoGainSISO(
        input_name="u3", state_names=["x3"], output_name="y3"
    )


# Fixtures for discrete-time systems
@pytest.fixture
def dt_sys1_with_gain():
    """DT system: G1(z) = K / (z - a) with K and a as parameters"""
    # Transfer function: K / (z - a) => num = [0, K], den = [1, -a]
    K = cas.SX.sym("K")
    a = cas.SX.sym("a")
    return StateSpaceModelDTTFSISO(
        num=cas.vertcat(0, K),
        den=cas.vertcat(1, -a),
        input_name="u1",
        state_names=["x1"],
        output_name="y1",
    )


@pytest.fixture
def dt_sys2_no_gain():
    """DT system: G2(z) = 1 / (z - b) with b as parameter"""
    b = cas.SX.sym("b")
    return StateSpaceModelDTTFSISO(
        num=cas.vertcat(0, 1),
        den=cas.vertcat(1, -b),
        input_name="u2",
        state_names=["x2"],
        output_name="y2",
    )


@pytest.fixture
def dt_sys3_no_gain():
    """DT system: G3(z) = 1 / (z - c) with c as parameter"""
    c = cas.SX.sym("c")
    return StateSpaceModelDTTFSISO(
        num=cas.vertcat(0, 1),
        den=cas.vertcat(1, -c),
        input_name="u3",
        state_names=["x3"],
        output_name="y3",
    )


# Test data for parameterized tests
@pytest.fixture(params=["ct", "dt"])
def system_type(request):
    """Fixture to parameterize tests for both CT and DT systems"""
    return request.param


@pytest.fixture
def sys1_with_gain(system_type, ct_sys1_with_gain, dt_sys1_with_gain):
    """Return CT or DT system based on parameterization"""
    if system_type == "ct":
        return ct_sys1_with_gain
    else:
        return dt_sys1_with_gain


@pytest.fixture
def sys2_no_gain(system_type, ct_sys2_no_gain, dt_sys2_no_gain):
    """Return CT or DT system based on parameterization"""
    if system_type == "ct":
        return ct_sys2_no_gain
    else:
        return dt_sys2_no_gain


@pytest.fixture
def sys3_no_gain(system_type, ct_sys3_no_gain, dt_sys3_no_gain):
    """Return CT or DT system based on parameterization"""
    if system_type == "ct":
        return ct_sys3_no_gain
    else:
        return dt_sys3_no_gain


@pytest.fixture
def model_class(system_type):
    """Return appropriate model class based on system type"""
    return StateSpaceModelCT if system_type == "ct" else StateSpaceModelDT


@pytest.fixture
def expected_parallel_default(system_type):
    """Expected string representation for parallel connection with defaults"""
    if system_type == "ct":
        return (
            "StateSpaceModelCT("
            "f=Function(f:(t,x[2],u[2],K,sys1_T1,sys2_T1)->(rhs[2]) SXFunction), "
            "h=Function(h:(t,x[2],u[2],K,sys1_T1,sys2_T1)->(y[2]) SXFunction), "
            "n=2, nu=2, ny=2, "
            "params={'K': SX(K), 'sys1_T1': SX(T1), 'sys2_T1': SX(T1)}, "
            "name='sys1_sys2', "
            "input_names=['u1', 'u2'], state_names=['x1', 'x2'], "
            "output_names=['y1', 'y2'])"
        )
    else:
        # DT systems: K, a, b don't conflict, so no sys1_/sys2_ prefix
        # dt=None is valid - indicates DT model with unspecified time step
        return (
            "StateSpaceModelDT("
            "F=Function(F:(t,xk[2],uk[2],K,a,b)->(xkp1[2]) SXFunction), "
            "H=Function(H:(t,xk[2],uk[2],K,a,b)->(yk[2]) SXFunction), "
            "n=2, nu=2, ny=2, dt=None, "
            "params={'K': SX(K), 'a': SX(a), 'b': SX(b)}, "
            "name='sys1_sys2', "
            "input_names=['u1', 'u2'], state_names=['x1', 'x2'], "
            "output_names=['y1', 'y2'])"
        )


def test_block_diag_systems(
    system_type,
    sys1_with_gain,
    sys2_no_gain,
    sys3_no_gain,
    model_class,
    expected_parallel_default,
):
    """Test parallel connection for both CT and DT systems"""
    # With defaults - using new generalized function
    sys_combined = block_diag_systems(
        [sys1_with_gain, sys2_no_gain], model_class
    )

    assert str(sys_combined) == expected_parallel_default

    # With custom keys
    sys_combined = block_diag_systems(
        [sys1_with_gain, sys2_no_gain, sys3_no_gain],
        model_class,
        keys=["a", "b", "c"],
    )

    # Verify basic properties
    assert sys_combined.n == 3
    assert sys_combined.nu == 3
    assert sys_combined.ny == 3
    assert sys_combined.input_names == ["u1", "u2", "u3"]
    assert sys_combined.state_names == ["x1", "x2", "x3"]
    assert sys_combined.output_names == ["y1", "y2", "y3"]

    # With one constant and a shared parameter (only for CT)
    if system_type == "ct":
        sys1 = SSModelCTLinearFOSISO(K=2)
        sys2 = SSModelCTLinearFONoGainSISO(T1=sys1.params["T1"])
        sys3 = SSModelCTLinearFONoGainSISO(T1=sys1.params["T1"])
        sys_combined = block_diag_systems(
            [sys1, sys2, sys3], StateSpaceModelCT, keys=["a", "b", "c"]
        )
        assert str(sys_combined) == (
            "StateSpaceModelCT("
            "f=Function(f:(t,x[3],u[3],T1)->(rhs[3]) SXFunction), "
            "h=Function(h:(t,x[3],u[3],T1)->(y[3]) SXFunction), "
            "n=3, nu=3, ny=3, params={'T1': SX(T1)}, name='sys1_sys2_sys3', "
            "input_names=['a_u', 'b_u', 'c_u'], "
            "state_names=['a_x', 'b_x', 'c_x'], "
            "output_names=['a_y', 'b_y', 'c_y'])"
        )


def test_connect_systems_in_parallel(
    system_type, sys1_with_gain, sys2_no_gain, sys3_no_gain, model_class
):
    """Test connect_systems_in_parallel (shared input, summed outputs) for CT and DT systems."""
    # Inputs u1 and u2 shared: their names must be given
    with pytest.raises(ValueError, match="input names differ"):
        connect_systems_in_parallel(
            [sys1_with_gain, sys2_no_gain], model_class
        )
    sys_combined = connect_systems_in_parallel(
        [sys1_with_gain, sys2_no_gain], model_class, input_names=["u1"]
    )

    # Dimensions: states stacked, but nu and ny are unchanged
    assert sys_combined.n == 2
    assert sys_combined.nu == 1
    assert sys_combined.ny == 1
    assert sys_combined.input_names == sys1_with_gain.input_names
    # Outputs y1 and y2: the sum is named after both, not the first
    assert sys1_with_gain.output_names == ["y1"]
    assert sys2_no_gain.output_names == ["y2"]
    assert sys_combined.output_names == ["sum_y1_y2"]
    assert "x1" in sys_combined.state_names
    assert "x2" in sys_combined.state_names

    # Three systems
    sys_combined_3 = connect_systems_in_parallel(
        [sys1_with_gain, sys2_no_gain, sys3_no_gain],
        model_class,
        input_names=["u"],
    )
    assert sys_combined_3.input_names == ["u"]
    assert sys_combined_3.n == 3
    assert sys_combined_3.nu == 1
    assert sys_combined_3.ny == 1

    # Numeric check: output equals sum of individual outputs
    if system_type == "ct":
        K_val = 2.0
        T1_val = 1.0
        T2_val = 0.5
        x1 = cas.DM([1.5])
        x2 = cas.DM([0.8])
        x = cas.vertcat(x1, x2)
        u = cas.DM([1.0])
        t = cas.DM(0.0)
        y1 = float(sys1_with_gain.h(t, x1, u, K_val, T1_val))
        y2 = float(sys2_no_gain.h(t, x2, u, T2_val))
        y_combined = float(sys_combined.h(t, x, u, K_val, T1_val, T2_val))
        assert np.isclose(y_combined, y1 + y2)
    else:
        K_val = 2.0
        a_val = 0.5
        b_val = 0.3
        x1 = cas.DM([1.5])
        x2 = cas.DM([0.8])
        x = cas.vertcat(x1, x2)
        u = cas.DM([1.0])
        t = cas.DM(0.0)
        y1 = float(sys1_with_gain.H(t, x1, u, K_val, a_val))
        y2 = float(sys2_no_gain.H(t, x2, u, b_val))
        y_combined = float(sys_combined.H(t, x, u, K_val, a_val, b_val))
        assert np.isclose(y_combined, y1 + y2)

    # Mismatched dimensions should raise
    if system_type == "ct":
        sys_mimo = block_diag_systems(
            [sys1_with_gain, sys2_no_gain], model_class
        )
        with pytest.raises(ValueError):
            connect_systems_in_parallel(
                [sys1_with_gain, sys_mimo], model_class
            )


def test_connect_nonlinear_systems_in_series(
    system_type, sys1_with_gain, sys2_no_gain, model_class
):
    """Test series connection for both CT and DT systems"""
    # With defaults
    sys_combined = connect_systems_in_series(
        [sys1_with_gain, sys2_no_gain], model_class
    )

    # Verify basic properties
    assert sys_combined.n == 2
    assert sys_combined.nu == 1
    assert sys_combined.ny == 1
    assert sys_combined.input_names == ["u1"]
    assert "x1" in sys_combined.state_names
    assert "x2" in sys_combined.state_names

    # With custom keys
    sys_combined = connect_systems_in_series(
        [sys1_with_gain, sys2_no_gain], model_class, keys=["in", "out"]
    )
    assert sys_combined.n == 2
    assert sys_combined.nu == 1
    assert sys_combined.ny == 1
    assert sys_combined.input_names == ["u1"]

    # With verbose names (only test CT as DT params are different)
    if system_type == "ct":
        sys1 = SSModelCTLinearFOSISO(
            input_name="u1", state_names=["x1"], output_name="y1"
        )
        sys2 = SSModelCTLinearFONoGainSISO(
            input_name="u2", state_names=["x2"], output_name="y2"
        )
        sys_combined = connect_systems_in_series(
            [sys1, sys2],
            StateSpaceModelCT,
            keys=["in", "out"],
            verbose_names=True,
        )
        assert str(sys_combined) == (
            "StateSpaceModelCT("
            "f=Function(f:(t,x[2],u,in_K,in_T1,out_T1)->(rhs[2]) SXFunction), "
            "h=Function(h:(t,x[2],u,in_K,in_T1,out_T1)->(y) SXFunction), "
            "n=2, nu=1, ny=1, "
            "params={'in_K': SX(K), 'in_T1': SX(T1), 'out_T1': SX(T1)}, "
            "name='sys1_sys2', "
            "input_names=['in_u1'], state_names=['out_x2', 'in_x1'], "
            "output_names=['out_y2'])"
        )

        # With one constant and a shared parameter
        sys1 = SSModelCTLinearFOSISO(K=2)
        sys2 = SSModelCTLinearFONoGainSISO(T1=sys1.params["T1"])
        sys_combined = connect_systems_in_series(
            [sys1, sys2],
            StateSpaceModelCT,
            keys=["in", "out"],
            verbose_names=True,
        )
        assert str(sys_combined) == (
            "StateSpaceModelCT("
            "f=Function(f:(t,x[2],u,in_out_T1)->(rhs[2]) SXFunction), "
            "h=Function(h:(t,x[2],u,in_out_T1)->(y) SXFunction), "
            "n=2, nu=1, ny=1, "
            "params={'in_out_T1': SX(T1)}, name='sys1_sys2', "
            "input_names=['in_u'], state_names=['out_x', 'in_x'], "
            "output_names=['out_y'])"
        )


def test_connect_vs_series(system_type, model_class):
    """Test that connect gives same result as series for simple cascade."""
    if system_type == "ct":
        sys1 = SSModelCTLinearFOSISO(K=1.0, T1=1.0)
        sys2 = SSModelCTLinearFOSISO(K=2.0, T1=0.5)
    else:
        sys1 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 1.0]), den=cas.DM([1, -0.5])
        )
        sys2 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 2.0]), den=cas.DM([1, -0.3])
        )

    # Connect in series using connect_nonlinear_systems
    connected_via_connect = connect_systems(
        [sys1, sys2],
        connections={"sys2_u": "sys1_y"},  # sys1 output to sys2 input
        model_class=model_class,
        input_names=["sys1_u"],
        output_names=["sys2_y"],
    )

    # Connect using series function
    connected_via_series = connect_systems_in_series(
        [sys1, sys2],
        model_class=model_class,
    )

    # Should have same dimensions
    assert connected_via_connect.n == connected_via_series.n
    assert connected_via_connect.nu == connected_via_series.nu
    assert connected_via_connect.ny == connected_via_series.ny

    # Test with same inputs
    t_val = 0.0
    x_val = cas.DM.zeros(2, 1)
    u_val = cas.DM([1.0])

    if system_type == "ct":
        y_connect = connected_via_connect.h(t_val, x_val, u_val)
        y_series = connected_via_series.h(t_val, x_val, u_val)
    else:
        y_connect = connected_via_connect.H(t_val, x_val, u_val)
        y_series = connected_via_series.H(t_val, x_val, u_val)

    assert np.allclose(np.array(y_connect), np.array(y_series))


def test_connect_connection_formats(system_type, model_class):
    """Test different connection format options."""
    if system_type == "ct":
        sys1 = SSModelCTLinearFOSISO(K=1.0, T1=1.0)
        sys2 = SSModelCTLinearFOSISO(K=2.0, T1=0.5)
    else:
        sys1 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 1.0]), den=cas.DM([1, -0.5])
        )
        sys2 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 2.0]), den=cas.DM([1, -0.3])
        )

    # Test list of tuples format
    connected_list = connect_systems(
        [sys1, sys2],
        connections=[("sys2_y", "sys1_u")],
        model_class=model_class,
    )
    assert connected_list.n == 2
    assert connected_list.nu == 1
    assert "sys2_u" in connected_list.input_names

    # Test dictionary format
    connected_dict = connect_systems(
        [sys1, sys2],
        connections={"sys1_u": "sys2_y"},
        model_class=model_class,
    )
    assert connected_dict.n == 2
    assert connected_dict.nu == 1
    assert "sys2_u" in connected_dict.input_names


def test_connect_summing_junction(system_type, model_class):
    """Test summing junction with multiple outputs to one input."""
    if system_type == "ct":
        sys1 = SSModelCTLinearFOSISO(K=1.0, T1=1.0)
        sys2 = SSModelCTLinearFOSISO(K=2.0, T1=0.5)
        sys3 = SSModelCTLinearFOSISO(K=0.5, T1=0.25)
    else:
        sys1 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 1.0]), den=cas.DM([1, -0.5])
        )
        sys2 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 2.0]), den=cas.DM([1, -0.3])
        )
        sys3 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 0.5]), den=cas.DM([1, -0.2])
        )

    # Test weighted sum with dict format
    connected_weighted = connect_systems(
        [sys1, sys2, sys3],
        connections={
            "sys1_u": {"sys2_y": 1.0, "sys3_y": -0.5},  # Weighted sum
        },
        model_class=model_class,
    )
    assert connected_weighted.n == 3
    assert connected_weighted.nu == 2
    assert "sys1_u" not in connected_weighted.input_names

    # Test unit gains with list format
    connected_unit = connect_systems(
        [sys1, sys2, sys3],
        connections={
            "sys1_u": ["sys2_y", "sys3_y"],  # Sum with unit gains
        },
        model_class=model_class,
    )
    assert connected_unit.n == 3
    assert connected_unit.nu == 2
    assert "sys1_u" not in connected_unit.input_names


def test_connect_trimming(system_type, model_class):
    """Test input/output trimming."""
    if system_type == "ct":
        sys1 = SSModelCTLinearFOSISO(K=1.0, T1=1.0)
        sys2 = SSModelCTLinearFOSISO(K=2.0, T1=0.5)
    else:
        sys1 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 1.0]), den=cas.DM([1, -0.5])
        )
        sys2 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 2.0]), den=cas.DM([1, -0.3])
        )

    # Connect with explicit input/output selection
    connected = connect_systems(
        [sys1, sys2],
        connections={"sys1_u": "sys2_y"},
        model_class=model_class,
        input_names=["sys2_u"],  # Only expose sys2_u
        output_names=["sys1_y"],  # Only expose sys1_y
    )

    assert connected.nu == 1
    assert connected.ny == 1
    assert connected.input_names == ["sys2_u"]
    assert connected.output_names == ["sys1_y"]


def test_connect_feedback_and_empty(system_type, model_class):
    """Test feedback connections and edge cases."""
    if system_type == "ct":
        sys1 = SSModelCTLinearFOSISO(K=1.0, T1=1.0)
        sys2 = SSModelCTLinearFOSISO(K=2.0, T1=0.5)
    else:
        sys1 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 1.0]), den=cas.DM([1, -0.5])
        )
        sys2 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 2.0]), den=cas.DM([1, -0.3])
        )

    # Test no connections (parallel case)
    parallel = connect_systems(
        [sys1, sys2],
        connections=[],
        model_class=model_class,
    )
    assert parallel.n == 2
    assert parallel.nu == 2  # All inputs external
    assert parallel.ny == 2

    # Test closed-loop feedback (all inputs connected)
    feedback_dict = connect_systems(
        [sys1, sys2],
        connections={"sys1_u": "sys2_y", "sys2_u": "sys1_y"},
        model_class=model_class,
    )
    assert feedback_dict.n == 2
    assert feedback_dict.nu == 0  # No external inputs
    assert feedback_dict.ny == 2
    assert feedback_dict.input_names == []

    # Test feedback with list format
    feedback_list = connect_systems(
        [sys1, sys2],
        connections=[("sys2_y", "sys1_u"), ("sys1_y", "sys2_u")],
        model_class=model_class,
    )
    assert feedback_list.n == 2
    assert feedback_list.nu == 0

    # Verify system type
    if system_type == "ct":
        assert is_ss_ct(feedback_list) is True
    else:
        assert is_ss_dt(feedback_list) is True


def test_connect_error_handling(system_type, model_class):
    """Test error handling for invalid connections."""
    if system_type == "ct":
        sys1 = SSModelCTLinearFOSISO(K=1.0, T1=1.0)
        sys2 = SSModelCTLinearFOSISO(K=2.0, T1=0.5)
    else:
        sys1 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 1.0]), den=cas.DM([1, -0.5])
        )
        sys2 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 2.0]), den=cas.DM([1, -0.3])
        )

    # Test error on non-existent input
    with pytest.raises(
        ValueError, match="Connection target 'sys3_u' not found"
    ):
        connect_systems(
            [sys1, sys2],
            connections={"sys3_u": "sys1_y"},
            model_class=model_class,
        )

    # Test error on non-existent source (output or input)
    with pytest.raises(ValueError, match="Connection source 'sys3_y'"):
        connect_systems(
            [sys1, sys2],
            connections={"sys1_u": "sys3_y"},
            model_class=model_class,
        )

    # Test error on duplicate connections in list format
    with pytest.raises(
        ValueError, match="Duplicate connection target 'sys1_u'"
    ):
        connect_systems(
            [sys1, sys2],
            connections=[
                ("sys2_y", "sys1_u"),
                ("sys1_y", "sys1_u"),  # Duplicate target
            ],
            model_class=model_class,
        )


def test_connect_complex_example(system_type, model_class):
    """Complex example combining multiple connection features."""
    if system_type == "ct":
        sys1 = SSModelCTLinearFOSISO(K=1.0, T1=1.0)
        sys2 = SSModelCTLinearFOSISO(K=2.0, T1=0.5)
        sys3 = SSModelCTLinearFOSISO(K=0.5, T1=0.25)
    else:
        sys1 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 1.0]), den=cas.DM([1, -0.5])
        )
        sys2 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 2.0]), den=cas.DM([1, -0.3])
        )
        sys3 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 0.5]), den=cas.DM([1, -0.2])
        )

    # Complex connections with summing junction, feedback, and I/O trimming
    connected = connect_systems(
        [sys1, sys2, sys3],
        connections={
            "sys1_u": {"sys2_y": 1.0, "sys3_y": -0.5},  # Summing junction
            "sys2_u": "sys1_y",  # Feedback from sys1
        },
        model_class=model_class,
        input_names=["sys3_u"],  # Only sys3 input is external
        output_names=["sys1_y", "sys2_y"],  # Expose sys1 and sys2 outputs
    )

    assert connected.n == 3  # All three state variables
    assert connected.nu == 1  # Only sys3_u is external
    assert connected.ny == 2  # sys1_y and sys2_y
    assert connected.input_names == ["sys3_u"]
    assert connected.output_names == ["sys1_y", "sys2_y"]


def test_connect_input_to_input(system_type, model_class):
    """Test input-to-input connections (external inputs on RHS)."""
    if system_type == "ct":
        sys1 = SSModelCTLinearFOSISO(K=1.0, T1=1.0, name="sys1")
        sys2 = SSModelCTLinearFOSISO(K=2.0, T1=0.5, name="sys2")
        sys3 = SSModelCTLinearFOSISO(K=0.5, T1=0.25, name="sys3")
    else:
        sys1 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 1.0]), den=cas.DM([1, -0.5]), name="sys1"
        )
        sys2 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 2.0]), den=cas.DM([1, -0.3]), name="sys2"
        )
        sys3 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 0.5]), den=cas.DM([1, -0.2]), name="sys3"
        )

    # Test simple input-to-input connection
    # sys1_u gets its value from external input sys2_u
    connected = connect_systems(
        [sys1, sys2, sys3],
        connections={
            "sys1_u": "sys2_u",  # Input from another external input
        },
        model_class=model_class,
    )
    assert connected.n == 3
    assert connected.nu == 2  # sys2_u and sys3_u are external
    assert "sys2_u" in connected.input_names
    assert "sys3_u" in connected.input_names
    assert "sys1_u" not in connected.input_names  # Connected

    # Test input-to-input with summing junction
    # sys1_u gets sum of two external inputs
    connected = connect_systems(
        [sys1, sys2, sys3],
        connections={
            "sys1_u": ["sys2_u", "sys3_u"],  # Sum of two inputs
        },
        model_class=model_class,
    )
    assert connected.n == 3
    assert connected.nu == 2
    assert "sys2_u" in connected.input_names
    assert "sys3_u" in connected.input_names
    assert "sys1_u" not in connected.input_names

    # Test weighted sum of inputs
    connected = connect_systems(
        [sys1, sys2, sys3],
        connections={
            "sys1_u": {"sys2_u": 1.0, "sys3_u": -0.5},  # Weighted sum
        },
        model_class=model_class,
    )
    assert connected.n == 3
    assert connected.nu == 2
    assert "sys1_u" not in connected.input_names

    # Test mixed output and input sources
    connected = connect_systems(
        [sys1, sys2, sys3],
        connections={
            "sys1_u": {"sys2_y": 1.0, "sys3_u": 0.5},  # Mix output & input
            "sys2_u": "sys3_u",  # Input from external input
        },
        model_class=model_class,
    )
    assert connected.n == 3
    assert connected.nu == 1  # Only sys3_u is external
    assert connected.input_names == ["sys3_u"]

    # Verify the functions actually execute
    t_val = 0.0
    x_val = cas.DM.zeros(3, 1)
    u_val = cas.DM([1.0])

    if system_type == "ct":
        y_result = connected.h(t_val, x_val, u_val)
        f_result = connected.f(t_val, x_val, u_val)
    else:
        y_result = connected.H(t_val, x_val, u_val)
        f_result = connected.F(t_val, x_val, u_val)

    assert y_result.shape == (3, 1)  # All outputs
    assert f_result.shape == (3, 1)  # All states


def test_connect_input_to_input_errors(system_type, model_class):
    """Test error handling for invalid input-to-input connections."""
    if system_type == "ct":
        sys1 = SSModelCTLinearFOSISO(K=1.0, T1=1.0, name="sys1")
        sys2 = SSModelCTLinearFOSISO(K=2.0, T1=0.5, name="sys2")
    else:
        sys1 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 1.0]), den=cas.DM([1, -0.5]), name="sys1"
        )
        sys2 = StateSpaceModelDTTFSISO(
            num=cas.DM([0, 2.0]), den=cas.DM([1, -0.3]), name="sys2"
        )

    # Test error when trying to use a connected input as a source
    # sys1_u is connected, so it can't be used as a source for sys2_u
    with pytest.raises(
        ValueError,
        match="Connection source input 'sys1_u' .* must be an external input",
    ):
        connect_systems(
            [sys1, sys2],
            connections={
                "sys1_u": "sys2_y",  # sys1_u is now connected
                "sys2_u": "sys1_u",  # ERROR: Can't use sys1_u as source
            },
            model_class=model_class,
        )

    # Test error when source input doesn't exist
    with pytest.raises(
        ValueError,
        match="Connection source 'sys3_u' .* not found",
    ):
        connect_systems(
            [sys1, sys2],
            connections={
                "sys1_u": "sys3_u",  # sys3_u doesn't exist
            },
            model_class=model_class,
        )


def test_mixed_ct_dt_systems_error():
    """Test that mixing CT and DT systems raises appropriate errors."""
    ct_sys1 = SSModelCTLinearFOSISO(K=1.0, T1=1.0)
    ct_sys2 = SSModelCTLinearFOSISO(K=2.0, T1=0.5)
    dt_sys1 = StateSpaceModelDTTFSISO(
        num=cas.DM([0, 1.0]), den=cas.DM([1, -0.5])
    )
    dt_sys2 = StateSpaceModelDTTFSISO(
        num=cas.DM([0, 2.0]), den=cas.DM([1, -0.3])
    )

    # Test parallel connection with mixed systems
    with pytest.raises(
        ValueError,
        match="Cannot combine systems with different types",
    ):
        block_diag_systems([ct_sys1, dt_sys1], StateSpaceModelCT)

    # Test series connection with mixed systems
    with pytest.raises(
        ValueError,
        match="Cannot combine systems with different types",
    ):
        connect_systems_in_series([ct_sys1, dt_sys1], StateSpaceModelCT)

    # Test general connection with mixed systems
    with pytest.raises(
        ValueError,
        match="Cannot combine systems with different types",
    ):
        connect_systems(
            [ct_sys1, dt_sys1],
            connections={"sys2_u": "sys1_y"},
            model_class=StateSpaceModelCT,
        )

    # Test with all DT systems but wrong model_class shouldn't raise in validation
    # (it would fail later during construction, but validation only checks compatibility)
    # Actually, let's verify CT systems also fail when mixed
    with pytest.raises(
        ValueError,
        match="Cannot combine systems with different types",
    ):
        connect_systems(
            [dt_sys1, ct_sys2],
            connections=[],
            model_class=StateSpaceModelDT,
        )


def test_connect_systems_multistage_mixed_sources():
    """connect_systems resolves multi-stage connections with mixed sources.

    The PI controller (D=Kc, direct feedthrough) creates a chain:
        ref → pi_e = ref - plant_y → pi_u = Kc*pi_e + (Kc/Ti)*pi_x → plant_u

    Previously _build_internal_input_vector could not resolve this because
    pi_e has mixed sources (external ref + system output plant_y).  It left
    pi_e=0 when computing pi_u, so plant_u only received the integral term
    (Kc/Ti)*pi_x, dropping the proportional term Kc*(ref - plant_y).

    This test verifies that both the output function (y) and the state
    function (f) receive the correct fully-resolved internal signals after
    the fix.
    """
    Kc_val = 2.0
    Ti_val = 1.0
    K_val = 1.0
    T1_val = 1.0

    pi_ctrl = SSModelCTPIInt(
        Kc=Kc_val,
        Ti=Ti_val,
        name="pi",
        input_name="pi_e",
        output_name="pi_u",
    )
    plant = SSModelCTLinearFOSISO(
        K=K_val,
        T1=T1_val,
        name="plant",
        input_name="plant_u",
        output_name="plant_y",
    )

    sys_cl = connect_systems(
        [pi_ctrl, plant],
        connections={
            "plant_u": "pi_u",
            "pi_e": {"ref": 1.0, "plant_y": -1.0},
        },
        model_class=StateSpaceModelCT,
        input_names=["ref"],
        output_names=["pi_u", "plant_y"],
    )

    assert sys_cl.input_names == ["ref"]
    assert sys_cl.output_names == ["pi_u", "plant_y"]
    assert sys_cl.n == 2

    pi_x_val = 0.5
    plant_x_val = 0.3
    ref_val = 1.0
    t_val = cas.DM(0.0)
    # State order: pi_ctrl first, plant second (matches systems list order)
    x_val = cas.DM([pi_x_val, plant_x_val])
    u_val = cas.DM([ref_val])

    # plant_y = plant_x (C=1, D=0 — no feedthrough)
    # pi_e   = ref - plant_y = 1.0 - 0.3 = 0.7
    # pi_u   = Kc*pi_e + (Kc/Ti)*pi_x = 2.0*0.7 + 2.0*0.5 = 2.4
    expected_plant_y = plant_x_val
    expected_pi_u = (
        Kc_val * (ref_val - plant_x_val) + (Kc_val / Ti_val) * pi_x_val
    )

    y = sys_cl.h(t_val, x_val, u_val)
    assert np.isclose(float(y[0]), expected_pi_u), (
        f"pi_u: got {float(y[0]):.4f}, expected {expected_pi_u:.4f} "
        f"(bug would give {(Kc_val / Ti_val) * pi_x_val:.4f})"
    )
    assert np.isclose(float(y[1]), expected_plant_y)

    f = sys_cl.f(t_val, x_val, u_val)
    pi_x_idx = sys_cl.state_names.index("pi_x")
    plant_x_idx = sys_cl.state_names.index("plant_x")

    # d(pi_x)/dt = pi_e = ref - plant_y = 0.7
    expected_d_pi_x = ref_val - plant_x_val
    # d(plant_x)/dt = (-plant_x + K*plant_u) / T1, plant_u = pi_u = 2.4
    # = (-0.3 + 1.0*2.4) / 1.0 = 2.1
    # (bug would give (-0.3 + 1.0*1.0) / 1.0 = 0.7 — integral term only)
    expected_d_plant_x = (-plant_x_val + K_val * expected_pi_u) / T1_val

    assert np.isclose(float(f[pi_x_idx]), expected_d_pi_x), (
        f"d(pi_x)/dt: got {float(f[pi_x_idx]):.4f}, expected {expected_d_pi_x:.4f}"
    )
    assert np.isclose(float(f[plant_x_idx]), expected_d_plant_x), (
        f"d(plant_x)/dt: got {float(f[plant_x_idx]):.4f}, "
        f"expected {expected_d_plant_x:.4f}"
    )


def test_connect_new_output_sum(system_type, model_class):
    """A new external output can be a weighted sum of subsystem outputs."""
    if system_type == "ct":
        sys1 = SSModelCTLinearFOSISO(K=1.0, T1=1.0)
        sys2 = SSModelCTLinearFOSISO(K=2.0, T1=0.5)
    else:
        sys1 = StateSpaceModelDTTFSISO(
            num=cas.DM([0.5, 1.0]), den=cas.DM([1, -0.5])
        )
        sys2 = StateSpaceModelDTTFSISO(
            num=cas.DM([0.2, 2.0]), den=cas.DM([1, -0.3])
        )

    connected = connect_systems(
        [sys1, sys2],
        connections={"y": {"sys1_y": 1.0, "sys2_y": -0.5}},
        model_class=model_class,
        input_names=["sys1_u", "sys2_u"],
        output_names=["sys1_y", "y"],
    )
    assert connected.n == 2
    assert connected.input_names == ["sys1_u", "sys2_u"]
    assert connected.output_names == ["sys1_y", "y"]

    # Outputs match those of the separate subsystems
    H = getattr(connected, model_class._attr_names["output_func"])
    H1 = getattr(sys1, model_class._attr_names["output_func"])
    H2 = getattr(sys2, model_class._attr_names["output_func"])
    x1, x2, u1, u2 = 0.3, -0.7, 1.5, 2.0
    # State order follows the systems list order
    y = H(0.0, cas.DM([x1, x2]), cas.DM([u1, u2])).full()
    y1 = float(H1(0.0, x1, u1))
    y2 = float(H2(0.0, x2, u2))
    assert np.allclose(y, [[y1], [y1 - 0.5 * y2]])


def test_connect_new_output_matches_summing_block():
    """A two-input rack model built with a new output equals the same
    model built with a parallel connection and a summing block in series."""
    keys = ["CRAC1", "CRAC2"]
    models = [
        SSModelCTLinearFOSISO(input_name=f"{key}_flow", output_name="R11")
        for key in keys
    ]

    # Same output name in both models, so prefixed with the keys
    rack = connect_systems(
        models,
        connections={"R11_intake": ["CRAC1_R11", "CRAC2_R11"]},
        model_class=StateSpaceModelCT,
        input_names=["CRAC1_flow", "CRAC2_flow"],
        output_names=["R11_intake"],
        keys=keys,
    )

    paths = block_diag_systems(models, StateSpaceModelCT, keys=keys)
    summer = SSModelCTDirectTransmission(
        D=cas.DM.ones(1, 2), output_names=["R11_intake"]
    )
    rack_ref = connect_systems_in_series([paths, summer], StateSpaceModelCT)

    assert rack.input_names == rack_ref.input_names
    assert rack.output_names == rack_ref.output_names
    assert list(rack.params) == list(rack_ref.params)
    assert rack.n == rack_ref.n == 2

    x = cas.DM([0.4, -1.2])
    u = cas.DM([0.1, -0.3])
    p = [1.5, -2.0, 3.0, 20.0]  # CRAC1_K, CRAC2_K, CRAC1_T1, CRAC2_T1
    f, f_ref = rack.f(0.0, x, u, *p), rack_ref.f(0.0, x, u, *p)
    h, h_ref = rack.h(0.0, x, u, *p), rack_ref.h(0.0, x, u, *p)
    assert np.allclose(f.full(), f_ref.full())
    assert np.allclose(h.full(), h_ref.full())


def test_connect_new_output_internal_signals():
    """New external outputs can expose an external input and a connected
    subsystem input (here the error signal of a PI controller)."""
    pi_ctrl = SSModelCTPIInt(
        Kc=2.0, Ti=1.0, name="pi", input_name="pi_e", output_name="pi_u"
    )
    plant = SSModelCTLinearFOSISO(
        K=1.0,
        T1=1.0,
        name="plant",
        input_name="plant_u",
        output_name="plant_y",
    )
    sys_cl = connect_systems(
        [pi_ctrl, plant],
        connections={
            "plant_u": "pi_u",
            "pi_e": {"ref": 1.0, "plant_y": -1.0},
            "error": "pi_e",  # connected subsystem input
            "setpoint": "ref",  # new external input
        },
        model_class=StateSpaceModelCT,
        input_names=["ref"],
        output_names=["plant_y", "error", "setpoint"],
    )
    assert sys_cl.output_names == ["plant_y", "error", "setpoint"]

    plant_x, ref = 0.3, 1.0
    y = sys_cl.h(0.0, cas.DM([0.5, plant_x]), cas.DM([ref])).full()
    assert np.allclose(y, [[plant_x], [ref - plant_x], [ref]])


def test_connect_new_signal_errors():
    """New external inputs and outputs must be declared in input_names and
    output_names, and subsystem outputs can't be targets."""
    sys1 = SSModelCTLinearFOSISO(K=1.0, T1=1.0)
    sys2 = SSModelCTLinearFOSISO(K=2.0, T1=0.5)
    systems = [sys1, sys2]

    # Target that is neither a subsystem input nor in output_names
    with pytest.raises(ValueError, match="add it to output_names"):
        connect_systems(
            systems,
            connections={"y": ["sys1_y", "sys2_y"]},
            model_class=StateSpaceModelCT,
        )

    # Target that is a subsystem output
    with pytest.raises(ValueError, match="'sys1_y' is an output of a"):
        connect_systems(
            systems,
            connections={"sys1_y": "sys2_y"},
            model_class=StateSpaceModelCT,
            output_names=["sys1_y"],
        )

    # New output in output_names without a connection
    with pytest.raises(ValueError, match="not a connection target"):
        connect_systems(
            systems,
            connections={},
            model_class=StateSpaceModelCT,
            output_names=["y"],
        )

    # Source that is neither a signal nor in input_names
    with pytest.raises(ValueError, match="add it to input_names"):
        connect_systems(
            systems,
            connections={"sys1_u": {"ref": 1.0, "sys2_y": -1.0}},
            model_class=StateSpaceModelCT,
        )


def test_connect_systems_algebraic_loop():
    """connect_systems detects an algebraic loop and raises ValueError.

    Two pure-gain systems connected in negative feedback form an algebraic
    loop: fwd_u depends on fbk_y, which depends on fwd_y, which depends on
    fwd_u, all instantaneously. (Before 2026-11-09 this was accepted and
    gave a wrong result.)
    """
    fwd = SSModelCTDirectTransmission(D=cas.SX([[2.0]]), name="fwd")
    fbk_gain = SSModelCTDirectTransmission(D=cas.SX([[0.5]]), name="fbk")
    with pytest.raises(
        ValueError, match="Algebraic loop.*fwd_u -> fbk_u -> fwd_u"
    ):
        connect_systems(
            [fwd, fbk_gain],
            connections={
                "fwd_u": {"y_sp": 1.0, "fbk_y": -1.0},
                "fbk_u": "fwd_y",
            },
            model_class=StateSpaceModelCT,
            input_names=["y_sp"],
            output_names=["fwd_y"],
        )


def test_connect_systems_feedthrough_chain():
    """A chain of three static gains (direct feedthrough at every link)
    and a first-order system at the end: the connected inputs have depths
    0, 1 and 2, so three iterations; the result is the product of the
    gains."""
    from cas_models.transformations import _connection_depth, _feedthrough

    g1 = SSModelCTDirectTransmission(D=cas.SX([[2.0]]), name="g1")
    g2 = SSModelCTDirectTransmission(D=cas.SX([[3.0]]), name="g2")
    g3 = SSModelCTDirectTransmission(D=cas.SX([[0.5]]), name="g3")
    lag = SSModelCTLinearFOSISO(K=1.0, T1=1.0, name="lag")
    systems = [g1, g2, g3, lag]
    connections = {"g2_u": "g1_y", "g3_u": "g2_y", "lag_u": "g3_y"}
    sys_c = connect_systems(
        systems,
        connections=connections,
        model_class=StateSpaceModelCT,
        input_names=["g1_u"],
        output_names=["g3_y", "lag_y"],
    )
    y = np.array(sys_c.h(0.0, cas.DM([0.7]), cas.DM([1.0]))).ravel()
    np.testing.assert_allclose(y, [2.0 * 3.0 * 0.5, 0.7])
    rhs = float(sys_c.f(0.0, cas.DM([0.7]), cas.DM([1.0])))
    assert rhs == pytest.approx(-0.7 + 3.0)  # (K u - x) / T1, u = 3

    # The depths: g2_u 0 (g1_y depends only on the external input g1_u),
    # g3_u 1, lag_u 2
    parallel = block_diag_systems(systems, StateSpaceModelCT)
    out_idx = {n: i for i, n in enumerate(parallel.output_names)}
    in_idx = {n: i for i, n in enumerate(parallel.input_names)}
    norm = {k: {v: 1.0} for k, v in connections.items()}
    attr = StateSpaceModelCT._attr_names
    for feedthrough in (
        _feedthrough(systems, attr),
        _feedthrough([parallel], attr),
    ):
        assert (
            _connection_depth(norm, parallel, in_idx, out_idx, feedthrough)
            == 2
        )


def test_connect_systems_loop_without_feedthrough_depth():
    """A plant (no feedthrough) and a controller with feedthrough in a
    loop: depth 1 (the controller's input from the plant, then the plant's
    input from the controller), however many signals are connected."""
    from cas_models.transformations import _connection_depth, _feedthrough

    plant = SSModelCTLinearFOSISO(K=1.0, T1=2.0, name="plant")
    ctrl = SSModelCTDirectTransmission(D=cas.SX([[-1.5]]), name="ctrl")
    connections = {"plant_u": {"ctrl_y": 1.0}, "ctrl_u": {"plant_y": 1.0}}
    parallel = block_diag_systems([plant, ctrl], StateSpaceModelCT)
    out_idx = {n: i for i, n in enumerate(parallel.output_names)}
    in_idx = {n: i for i, n in enumerate(parallel.input_names)}
    feedthrough = _feedthrough([plant, ctrl], StateSpaceModelCT._attr_names)
    np.testing.assert_array_equal(feedthrough, [[False, False], [False, True]])
    assert (
        _connection_depth(connections, parallel, in_idx, out_idx, feedthrough)
        == 1
    )


# --- Tests for connect_feedback_system ---


def test_connect_feedback_system_unity_properties():
    """Unity negative feedback: structural properties (names, dimensions)."""
    plant = SSModelCTLinearFOSISO(K=2.0, T1=1.0, name="plant")
    sys_cl = connect_feedback_system(plant, model_class=StateSpaceModelCT)

    assert sys_cl.n == 1
    assert sys_cl.nu == 1
    assert sys_cl.ny == 1
    assert sys_cl.input_names == ["y_sp"]
    assert sys_cl.output_names == ["y"]
    assert sys_cl.state_names == ["x"]
    assert sys_cl.name == "fbk_plant"
    assert is_ss_ct(sys_cl)


def test_connect_feedback_system_pi_plant():
    """PI controller + first-order plant — the README/notebook example."""
    plant = SSModelCTLinearFOSISO(K=1, T1=2, name="plant")
    ctrl = SSModelCTPIInt(Kc=1, Ti=2, name="ctrl")
    # plant * ctrl: signal flows u -> ctrl -> plant -> y (ctrl acts first)
    sys_cl = connect_feedback_system(
        plant * ctrl, model_class=StateSpaceModelCT
    )

    assert sys_cl.n == 2
    assert sys_cl.nu == 1
    assert sys_cl.ny == 1
    assert sys_cl.input_names == ["y_sp"]
    assert sys_cl.output_names == ["y"]
    assert "plant_x" in sys_cl.state_names
    assert "ctrl_x" in sys_cl.state_names
    assert repr(sys_cl) == (
        "StateSpaceModelCT("
        "f=Function(f:(t,x[2],u)->(rhs[2]) SXFunction), "
        "h=Function(h:(t,x[2],u)->(y) SXFunction), "
        "n=2, nu=1, ny=1, params={}, name='fbk_ctrl_plant', "
        "input_names=['y_sp'], state_names=['plant_x', 'ctrl_x'], "
        "output_names=['y'])"
    )


def test_connect_feedback_system_simulation():
    """Verify closed-loop steady-state via discrete-time simulation."""
    dt = 0.01

    # Unity feedback, K=2, T1=1 → closed-loop y_ss = K/(1+K) = 2/3 for r=1
    plant = SSModelCTLinearFOSISO(K=2.0, T1=1.0, name="plant")
    sys_cl = connect_feedback_system(plant, model_class=StateSpaceModelCT)
    sys_dt = StateSpaceModelDTFromCT(sys_cl, dt)
    nT = 1000
    simulate = make_n_step_simulation_function_from_model(sys_dt, nT)
    t = dt * np.arange(nT + 1)
    _, Y = simulate(t, np.ones((nT, 1)), np.zeros(sys_dt.n))
    assert abs(float(Y[-1]) - 2.0 / 3.0) < 1e-4

    # PI controller eliminates steady-state offset → y_ss → 1.0
    plant2 = SSModelCTLinearFOSISO(K=1, T1=2, name="plant")
    ctrl = SSModelCTPIInt(Kc=1, Ti=2, name="ctrl")
    sys_cl2 = connect_feedback_system(
        plant2 * ctrl, model_class=StateSpaceModelCT
    )
    sys_dt2 = StateSpaceModelDTFromCT(sys_cl2, dt)
    nT2 = 2000
    simulate2 = make_n_step_simulation_function_from_model(sys_dt2, nT2)
    t2 = dt * np.arange(nT2 + 1)
    _, Y2 = simulate2(t2, np.ones((nT2, 1)), np.zeros(sys_dt2.n))
    assert abs(float(Y2[-1]) - 1.0) < 1e-3


def test_connect_feedback_system_custom_input_names():
    """Custom reference signal name via input_names."""
    plant = SSModelCTLinearFOSISO(K=1.0, T1=1.0, name="plant")
    sys_cl = connect_feedback_system(
        plant, model_class=StateSpaceModelCT, input_names=["r"]
    )
    assert sys_cl.input_names == ["r"]
    assert sys_cl.output_names == ["y"]


def test_connect_feedback_system_scalar_gain():
    """Non-unity scalar gain in the feedback path."""
    plant = SSModelCTLinearFOSISO(K=2.0, T1=1.0, name="plant")
    sys_cl = connect_feedback_system(
        plant, sys2=2.0, model_class=StateSpaceModelCT
    )

    assert sys_cl.n == 1
    assert sys_cl.nu == 1
    assert sys_cl.ny == 1
    assert sys_cl.input_names == ["u_0"]  # generic: a scalar sys2
    assert sys_cl.name == "fbk_plant_gain"


def test_connect_feedback_system_errors():
    """Error handling for invalid arguments."""
    plant = SSModelCTLinearFOSISO(K=1.0, T1=1.0, name="plant")

    # model_class can be left out: it is the plant's base class
    inferred = connect_feedback_system(plant)
    given = connect_feedback_system(plant, model_class=StateSpaceModelCT)
    assert type(inferred) is StateSpaceModelCT
    assert inferred.f.serialize() == given.f.serialize()
    assert inferred.h.serialize() == given.h.serialize()

    # CT and DT can't be mixed
    dt_sys = StateSpaceModelDTTFSISO(num=[0.2], den=[1, -0.8])
    with pytest.raises(ValueError, match="continuous-time and discrete-time"):
        connect_feedback_system(plant, sys2=dt_sys)

    # sys2 dimension mismatch: use a two-output system as feedback for a SISO forward path
    plant_a = SSModelCTLinearFOSISO(K=1.0, T1=1.0, name="a")
    plant_b = SSModelCTLinearFOSISO(K=1.0, T1=1.0, name="b")
    mimo_feedback = block_diag_systems(
        [plant_a, plant_b], StateSpaceModelCT
    )  # ny=2, nu=2
    with pytest.raises(
        ValueError, match="sys2 must have same number of inputs"
    ):
        connect_feedback_system(
            plant, sys2=mimo_feedback, model_class=StateSpaceModelCT
        )


# A discrete-time plant with 2 inputs and 3 outputs (no feedthrough)
NS_A = np.array([[0.9, 0.0], [0.1, 0.8]])
NS_B = np.array([[0.1, 0.0], [0.0, 0.2]])
NS_C = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])


def _non_square_loop(sys2_output_names=None):
    """The plant above and a controller with 3 inputs and 2 outputs
    (static gains K, with feedthrough)."""
    plant = StateSpaceModelDTFromABCD(
        NS_A,
        NS_B,
        NS_C,
        np.zeros((3, 2)),
        name="plant",
        input_names=["F1", "F2"],
        output_names=["T1", "T2", "T3"],
    )
    K = np.array([[0.5, 0.0, 0.1], [0.0, 0.4, 0.2]])
    ctrl = StateSpaceModelDTFromABCD(
        [[0.0]],
        np.zeros((1, 3)),
        np.zeros((2, 1)),
        K,
        name="ctrl",
        input_names=["T1", "T2", "T3"],
        output_names=sys2_output_names,
    )
    return plant, ctrl, K


def test_connect_feedback_system_non_square():
    """A model as sys2 with sys1 not square: one input name per sys1
    input, from sys2's output names; the loop is e = r - K y."""
    plant, ctrl, K = _non_square_loop(sys2_output_names=["F1", "F2"])
    sys_cl = connect_feedback_system(plant, ctrl)
    assert sys_cl.nu == 2 and sys_cl.ny == 3 and sys_cl.n == 3
    assert sys_cl.input_names == ["F1_sp", "F2_sp"]
    assert sys_cl.output_names == ["T1", "T2", "T3"]

    # Simulated against the loop worked out by hand
    A, B, C = NS_A, NS_B, NS_C
    x_cl = np.zeros(sys_cl.n)
    x = np.zeros(2)
    r = np.array([1.0, -0.5])
    for _ in range(5):
        y = C @ x
        np.testing.assert_allclose(
            np.array(sys_cl.H(0, x_cl, r)).ravel(), y, atol=1e-12
        )
        x_cl = np.array(sys_cl.F(0, x_cl, r)).ravel()
        x = A @ x + B @ (r - K @ y)
        np.testing.assert_allclose(x_cl[:2], x, atol=1e-12)

    # sys2 with default output names
    plant, ctrl, _ = _non_square_loop()
    assert connect_feedback_system(plant, ctrl).input_names == [
        "y1_sp",
        "y2_sp",
    ]


def test_connect_feedback_system_generic_input_names():
    """Positive feedback (sign=1) or a scalar sys2: generic input names
    u_0, ..., u_{N-1}."""
    plant, ctrl, _ = _non_square_loop(sys2_output_names=["F1", "F2"])
    sys_cl = connect_feedback_system(plant, ctrl, sign=1)
    assert sys_cl.input_names == ["u_0", "u_1"]
    siso = SSModelCTLinearFOSISO(K=1.0, T1=1.0, name="plant")
    assert connect_feedback_system(siso, sign=1).input_names == ["u_0"]
    assert connect_feedback_system(siso, sys2=2.0).input_names == ["u_0"]
    assert connect_feedback_system(siso).input_names == ["y_sp"]


def test_connect_feedback_system_input_name_count():
    """input_names must have one name per sys1 input."""
    plant, ctrl, _ = _non_square_loop()
    with pytest.raises(ValueError, match="3 input names for 2 inputs"):
        connect_feedback_system(plant, ctrl, input_names=["a", "b", "c"])


def test_connect_feedback_system_detects_algebraic_loop():
    """Raises ValueError when sys1 has direct feedthrough (algebraic loop).

    Two pure-gain systems in feedback form an algebraic loop: neither
    sys1 nor sys2 has any state, so the output always depends directly
    on the input and the closed-loop gain cannot be resolved symbolically.
    connect_feedback_system detects this and raises ValueError rather than
    silently returning an incorrect result.
    """
    fwd = SSModelCTDirectTransmission(D=cas.SX([[2.0]]), name="fwd")
    fbk = SSModelCTDirectTransmission(D=cas.SX([[0.5]]), name="fbk")

    with pytest.raises(ValueError, match="Algebraic loop"):
        connect_feedback_system(fwd, fbk, model_class=StateSpaceModelCT)

    # Unity feedback on a pure-gain forward path is also an algebraic loop
    with pytest.raises(ValueError, match="Algebraic loop"):
        connect_feedback_system(fwd, model_class=StateSpaceModelCT)

    # A plant with no direct feedthrough must NOT raise even in unity feedback
    plant = SSModelCTLinearFOSISO(K=2.0, T1=1.0, name="plant")
    sys_cl = connect_feedback_system(plant, model_class=StateSpaceModelCT)
    assert sys_cl.n == 1


# Stacking (hstack_systems, vstack_systems, block_diag_systems) and
# negation, with fixed parameters


def fixed_models(kind):
    """Three fixed-parameter models: SISO, SISO and 2-input 1-output
    (CT, or DT with dt 1)"""
    if kind == "ct":
        from cas_models.continuous_time.models import (
            SSModelCTLinearO2SISO,
            StateSpaceModelCTFromABCD,
        )

        return (
            SSModelCTLinearFOSISO(K=2.0, T1=3.0, name="a"),
            SSModelCTLinearO2SISO(K=-1.0, T1=2.0, T2=5.0, name="b"),
            StateSpaceModelCTFromABCD(
                -1.0, [[1.0, 0.5]], 2.0, [[0.0, 0.1]], name="c"
            ),
        )
    from cas_models.discrete_time.models import SSModelDTARXSISO

    return (
        SSModelDTARXSISO(poles=[0.9], B=[0.2], dt=1.0, name="a"),
        SSModelDTARXSISO(
            poles=[0.8, 0.5], B=[0.1, -0.05], nk=0, dt=1.0, name="b"
        ),
        SSModelDTARXSISO(poles=[0.7], B=[0.3], dt=1.0, name="c"),
    )


def eval_model(model, x, u):
    """(next state or derivative, output) of a fixed-parameter model"""
    attr = model._attr_names
    f = getattr(model, attr["state_func"])
    h = getattr(model, attr["output_func"])
    return f(0.0, x, u).full().ravel(), h(0.0, x, u).full().ravel()


@pytest.fixture(params=["ct", "dt"])
def kind(request):
    return request.param


def base_class(kind):
    return StateSpaceModelCT if kind == "ct" else StateSpaceModelDT


def test_hstack_systems(kind):
    """Separate inputs, summed outputs: y = G1 u1 + G2 u2"""
    m1, m2, _ = fixed_models(kind)
    sys = hstack_systems([m1, m2], base_class(kind))
    assert (sys.n, sys.nu, sys.ny) == (m1.n + m2.n, 2, 1)
    assert sys.output_names == m1.output_names
    assert sys.input_names == ["a_u", "b_u"]
    if kind == "dt":
        assert sys.dt == 1.0
    rng = np.random.default_rng(0)
    x, u = rng.normal(size=sys.n), rng.normal(size=2)
    x1, x2 = x[: m1.n], x[m1.n :]
    f1, y1 = eval_model(m1, x1, u[0])
    f2, y2 = eval_model(m2, x2, u[1])
    f, y = eval_model(sys, x, u)
    assert np.allclose(f, np.r_[f1, f2])
    assert np.allclose(y, y1 + y2)


def test_hstack_systems_output_names():
    """Summed outputs keep a name all the systems share, else are named
    after all of them (not after the first)"""
    from cas_models.discrete_time.models import SSModelDTARXSISO

    def path(name, output_name):
        return SSModelDTARXSISO(
            na=1,
            nb=1,
            input_name=f"{name}_flow",
            output_name=output_name,
            name=name,
        )

    same = hstack_systems([path("CRAC1", "y"), path("CRAC2", "y")])
    assert same.output_names == ["y"]
    sys = hstack_systems(
        [path("CRAC1", "y1"), path("CRAC2", "y2")], name="R11"
    )
    assert sys.output_names == ["sum_y1_y2"]
    assert sys.input_names == ["CRAC1_flow", "CRAC2_flow"]
    three = hstack_systems([path("a", "y1"), path("b", "y2"), path("c", "y1")])
    assert three.output_names == ["sum_y1_y2_y1"]


def test_vstack_systems(kind):
    """Shared inputs, stacked outputs: y = [G1 u; G2 u]"""
    m1, m2, _ = fixed_models(kind)
    sys = vstack_systems([m1, m2], base_class(kind))
    assert (sys.n, sys.nu, sys.ny) == (m1.n + m2.n, 1, 2)
    assert sys.input_names == m1.input_names
    assert sys.output_names == ["a_y", "b_y"]
    rng = np.random.default_rng(1)
    x, u = rng.normal(size=sys.n), rng.normal(size=1)
    x1, x2 = x[: m1.n], x[m1.n :]
    f1, y1 = eval_model(m1, x1, u)
    f2, y2 = eval_model(m2, x2, u)
    f, y = eval_model(sys, x, u)
    assert np.allclose(f, np.r_[f1, f2])
    assert np.allclose(y, np.r_[y1, y2])


def test_block_diag_systems_fixed(kind):
    """Separate inputs, stacked outputs: y = [G1 u1; G2 u2]"""
    m1, m2, _ = fixed_models(kind)
    sys = block_diag_systems([m1, m2], base_class(kind))
    assert (sys.n, sys.nu, sys.ny) == (m1.n + m2.n, 2, 2)
    rng = np.random.default_rng(2)
    x, u = rng.normal(size=sys.n), rng.normal(size=2)
    x1, x2 = x[: m1.n], x[m1.n :]
    _, y1 = eval_model(m1, x1, u[0])
    _, y2 = eval_model(m2, x2, u[1])
    _, y = eval_model(sys, x, u)
    assert np.allclose(y, np.r_[y1, y2])


def test_stack_dimension_errors():
    """hstack needs equal ny, vstack equal nu, parallel both"""
    m1, _, m3 = fixed_models("ct")  # m3 has 2 inputs, 1 output
    two_out = vstack_systems([m1, m1], StateSpaceModelCT)  # 1 in, 2 out
    with pytest.raises(ValueError, match="same ny for hstack_systems"):
        hstack_systems([m1, two_out], StateSpaceModelCT)
    with pytest.raises(ValueError, match="same nu for vstack_systems"):
        vstack_systems([m1, m3], StateSpaceModelCT)
    with pytest.raises(ValueError, match="same nu for connect_systems_in"):
        connect_systems_in_parallel([m1, m3], StateSpaceModelCT)
    # Unequal nu is fine for hstack, unequal ny for vstack
    assert hstack_systems([m1, m3], StateSpaceModelCT).nu == 3
    assert vstack_systems([m1, two_out], StateSpaceModelCT).ny == 3


def test_negate_and_subtract(kind):
    """-sys negates the outputs; sys1 - sys2 = sys1 + (-sys2)"""
    m1, m2, _ = fixed_models(kind)
    neg = -m1
    assert isinstance(neg, base_class(kind))
    assert neg.name == "-a" and neg.output_names == m1.output_names
    assert neg.n == m1.n and getattr(neg, "dt", None) == getattr(
        m1, "dt", None
    )
    rng = np.random.default_rng(3)
    x, u = rng.normal(size=m1.n), rng.normal(size=1)
    f1, y1 = eval_model(m1, x, u)
    f, y = eval_model(neg, x, u)
    assert np.allclose(f, f1) and np.allclose(y, -y1)

    diff = m1 - m2
    x = rng.normal(size=diff.n)
    x1, x2 = x[: m1.n], x[m1.n :]
    _, y1 = eval_model(m1, x1, u)
    _, y2 = eval_model(m2, x2, u)
    _, y = eval_model(diff, x, u)
    assert np.allclose(y, y1 - y2)


def test_negate_symbolic_params():
    """The negated system keeps the parameters"""
    sys = SSModelCTLinearFOSISO()
    neg = negate_system(sys, StateSpaceModelCT)
    assert list(neg.params) == ["K", "T1"]
    x, u = cas.DM([1.5]), cas.DM([0.3])
    assert np.isclose(
        float(neg.h(0.0, x, u, 2.0, 4.0)), -float(sys.h(0.0, x, u, 2.0, 4.0))
    )
    assert neg.name is None


# model_class left out: the systems' base class (infer_model_class)


def test_infer_model_class():
    from cas_models.discrete_time.models import SSModelDTARXSISO
    from cas_models.transformations import infer_model_class

    ct = [SSModelCTLinearFOSISO(), SSModelCTLinearFONoGainSISO()]
    dt = [
        SSModelDTARXSISO(na=1, nb=1),
        StateSpaceModelDTTFSISO(num=[1], den=[1, -0.5]),
    ]
    assert infer_model_class(ct) is StateSpaceModelCT
    assert infer_model_class(dt) is StateSpaceModelDT
    with pytest.raises(ValueError, match="no systems"):
        infer_model_class([])
    with pytest.raises(ValueError, match="continuous-time and discrete-time"):
        infer_model_class([ct[0], dt[0]])
    with pytest.raises(ValueError, match="system 1 isn't a StateSpaceModelCT"):
        infer_model_class([ct[0], 2.0])


@pytest.mark.parametrize(
    "func",
    [
        block_diag_systems,
        hstack_systems,
        vstack_systems,
        connect_systems_in_parallel,
        connect_systems_in_series,
    ],
)
def test_model_class_optional(func, kind):
    """Without model_class, the same model as with the base class"""
    m1, m2, _ = fixed_models(kind)
    base = base_class(kind)
    inferred, given = func([m1, m2]), func([m1, m2], base)
    assert type(inferred) is base
    attr = base._attr_names
    for f in ("state_func", "output_func"):
        assert (
            getattr(inferred, attr[f]).serialize()
            == getattr(given, attr[f]).serialize()
        )
    assert inferred.input_names == given.input_names
    assert inferred.output_names == given.output_names


def test_model_class_optional_connect_systems_and_negate(kind):
    m1, m2, _ = fixed_models(kind)
    base = base_class(kind)
    connections = {"a_u": "u1", "b_u": "u2", "y": ["a_y", "b_y"]}
    kwargs = dict(
        input_names=["u1", "u2"],
        output_names=["y"],
        keys=["a", "b"],
        verbose_names=True,
    )
    inferred = connect_systems([m1, m2], connections, **kwargs)
    given = connect_systems([m1, m2], connections, base, **kwargs)
    assert type(inferred) is base
    attr = base._attr_names
    assert (
        getattr(inferred, attr["output_func"]).serialize()
        == getattr(given, attr["output_func"]).serialize()
    )
    assert type(negate_system(m1)) is base


def _arx(name, u, y):
    from cas_models.discrete_time.models import SSModelDTARXSISO

    return SSModelDTARXSISO(
        na=1, nb=1, input_name=u, output_name=y, name=name, dt=1.0
    )


def test_stack_given_names():
    """input_names and output_names name the combined system's signals,
    in place of the defaults"""
    a, b = _arx("a", "u", "y"), _arx("b", "u", "y")
    sys = hstack_systems(
        [a, b],
        keys=["CRAC1", "CRAC2"],
        verbose_names=True,
        input_names=["CRAC1_flow", "CRAC2_flow"],
        output_names=["R11"],
    )
    assert sys.input_names == ["CRAC1_flow", "CRAC2_flow"]
    assert sys.output_names == ["R11"]
    assert list(sys.params) == [
        "CRAC1_a_1",
        "CRAC2_a_1",
        "CRAC1_b_1",
        "CRAC2_b_1",
    ]
    sys = vstack_systems([a, b], input_names="flow", output_names=["T1", "T2"])
    assert (sys.input_names, sys.output_names) == (["flow"], ["T1", "T2"])
    sys = block_diag_systems([a, b], input_names=["u1", "u2"])
    assert sys.input_names == ["u1", "u2"]
    assert sys.output_names == ["a_y", "b_y"]  # the default
    sys = connect_systems_in_parallel([a, b], output_names=["total"])
    assert (sys.input_names, sys.output_names) == (["u"], ["total"])


@pytest.mark.parametrize(
    "func, kwargs, match",
    [
        (hstack_systems, {"input_names": ["u"]}, "input_names: give 2 names"),
        (
            hstack_systems,
            {"output_names": ["y1", "y2"]},
            "output_names: give 1 names",
        ),
        (vstack_systems, {"input_names": [1]}, "input_names: give 1 names"),
    ],
)
def test_stack_given_names_errors(func, kwargs, match):
    with pytest.raises(ValueError, match=match):
        func([_arx("a", "u", "y"), _arx("b", "u", "y")], **kwargs)


def test_shared_input_names_checked():
    """A shared input of systems whose input names differ is an error,
    unless input_names names it (+ and - can't: name the inputs the
    same)"""
    a, b = _arx("a", "CRAC1_flow", "y1"), _arx("b", "CRAC2_flow", "y2")
    for combine in (vstack_systems, connect_systems_in_parallel):
        with pytest.raises(ValueError, match="input names differ"):
            combine([a, b])
        assert combine([a, b], input_names=["flow"]).input_names == ["flow"]
    with pytest.raises(ValueError, match="input names differ"):
        a + b
    with pytest.raises(ValueError, match="input names differ"):
        a - b
    same = [_arx("a", "u", "y1"), _arx("b", "u", "y2")]
    assert vstack_systems(same).input_names == ["u"]
    assert (same[0] - same[1]).input_names == ["u"]
    assert hstack_systems([a, b]).input_names == ["CRAC1_flow", "CRAC2_flow"]


def test_name_overrides():
    """Every transformation function takes name, input_names and
    output_names (set_param_values and negate_system too)"""
    import inspect

    from cas_models import transformations
    from cas_models.yaml_utils import CONNECTION_FUNCTIONS

    for f in CONNECTION_FUNCTIONS:
        params = inspect.signature(getattr(transformations, f)).parameters
        assert {"name", "input_names", "output_names"} <= set(params), f
    a, b = _arx("a", "u", "y1"), _arx("b", "y1", "y2")
    sys = connect_systems_in_series(
        [a, b], name="ab", input_names=["flow"], output_names=["T"]
    )
    assert (sys.name, sys.input_names, sys.output_names) == (
        "ab",
        ["flow"],
        ["T"],
    )
    assert connect_systems_in_series([a, b]).input_names == [
        "u"
    ]  # the default
    neg = negate_system(a, name="minus_a", output_names=["neg_y"])
    assert (neg.name, neg.input_names, neg.output_names) == (
        "minus_a",
        ["u"],
        ["neg_y"],
    )
    assert negate_system(a).name == "-a"
    from cas_models.transformations import set_param_values

    fitted = set_param_values(
        a, {"a_1": 0.5, "b_1": 1.0}, name="a_fitted", input_names=["flow"]
    )
    assert (fitted.name, fitted.input_names, fitted.output_names) == (
        "a_fitted",
        ["flow"],
        ["y1"],
    )
    assert set_param_values(a, {"a_1": 0.5}).name == "a"
    with pytest.raises(ValueError, match="output_names: give 1 names"):
        negate_system(a, output_names=["p", "q"])


# linearize


LIN_A = np.array([[0.9, 0.1], [0.0, 0.8]])
LIN_B = np.array([[1.0, 0.0], [0.5, 2.0]])
LIN_C = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
LIN_D = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.0]])


@pytest.mark.parametrize(
    "model_class", [StateSpaceModelCTFromABCD, StateSpaceModelDTFromABCD]
)
def test_linearize_linear(model_class):
    """A linear model's matrices, the same at any operating point."""
    sys = model_class(LIN_A, LIN_B, LIN_C, LIN_D)
    for x, u in [(None, None), ([1.0, -2.0], [3.0, 0.5])]:
        A, B, C, D = linearize(sys, x, u)
        assert A.shape == (2, 2) and B.shape == (2, 2)
        assert C.shape == (3, 2) and D.shape == (3, 2)
        np.testing.assert_allclose(A, LIN_A)
        np.testing.assert_allclose(B, LIN_B)
        np.testing.assert_allclose(C, LIN_C)
        np.testing.assert_allclose(D, LIN_D)


def test_linearize_nonlinear_ct():
    """A pendulum, dx1/dt = x2, dx2/dt = -sin(x1) + u x1, y = x1^2,
    linearized at x = (0.5, 0), u = 2."""
    t = cas.SX.sym("t")
    x = cas.SX.sym("x", 2)
    u = cas.SX.sym("u")
    f = cas.Function(
        "f",
        [t, x, u],
        [cas.vertcat(x[1], -cas.sin(x[0]) + u * x[0])],
        ["t", "x", "u"],
        ["rhs"],
    )
    h = cas.Function("h", [t, x, u], [x[0] ** 2], ["t", "x", "u"], ["y"])
    sys = StateSpaceModelCT(f, h, n=2)
    A, B, C, D = linearize(sys, x=[0.5, 0.0], u=[2.0])
    np.testing.assert_allclose(A, [[0.0, 1.0], [-np.cos(0.5) + 2.0, 0.0]])
    np.testing.assert_allclose(B, [[0.0], [0.5]])
    np.testing.assert_allclose(C, [[1.0, 0.0]])
    np.testing.assert_allclose(D, [[0.0]])


def test_linearize_dt_arx():
    """An ARX model's matrices simulate as the model does."""
    sys = SSModelDTARXSISO(A=[-1.5, 0.56], B=[0.3, 0.1], nk=1)
    A, B, C, D = linearize(sys)
    rng = np.random.default_rng(0)
    x = rng.normal(size=sys.n)
    for u in rng.normal(size=10):
        y_model = float(sys.H(0, x, u))
        x_model = np.array(sys.F(0, x, u)).ravel()
        assert np.isclose(y_model, (C @ x + D @ [u])[0])
        np.testing.assert_allclose(x_model, A @ x + B @ [u])
        x = x_model


def test_linearize_params():
    """A model with parameters needs their values."""
    sys = SSModelCTLinearFOSISO()  # K, T1 symbolic
    with pytest.raises(ValueError, match="values needed"):
        linearize(sys)
    A, B, C, D = linearize(sys, params={"K": 2.0, "T1": 4.0})
    np.testing.assert_allclose(A, [[-0.25]])
    np.testing.assert_allclose(B, [[1.0]])
    np.testing.assert_allclose(C, [[0.5]])
    np.testing.assert_allclose(D, [[0.0]])


def test_linearize_not_a_model():
    with pytest.raises(TypeError):
        linearize("not a model")


# minimal_realization

requires_slycot = pytest.mark.skipif(
    importlib.util.find_spec("slycot") is None, reason="needs slycot"
)


def freq_resp(A, B, C, D, points):
    """The transfer matrices C (sI - A)^-1 B + D at the given points s
    (or z)."""
    n = A.shape[0]
    return [C @ np.linalg.solve(s * np.eye(n) - A, B) + D for s in points]


def check_same_tf(sys, sys_min, params=None):
    """sys and its minimal realization have the same transfer function."""
    points = [0.3j, 1.0 + 2.0j, -0.2 + 0.7j, 5.0]
    for G, G_min in zip(
        freq_resp(*linearize(sys, params=params), points),
        freq_resp(*linearize(sys_min), points),
    ):
        np.testing.assert_allclose(G_min, G, rtol=1e-10, atol=1e-12)


def check_same_as_python_control(sys, sys_min, params=None):
    """The same matrices as python-control's minreal (it calls the same
    SLICOT routine)."""
    import control as ct

    ct_min = ct.ss(*linearize(sys, params=params)).minreal()
    for M, M_ct in zip(
        linearize(sys_min), (ct_min.A, ct_min.B, ct_min.C, ct_min.D)
    ):
        np.testing.assert_allclose(M, M_ct, rtol=1e-12, atol=1e-14)


def matlab_minreal_example():
    """MATLAB's minreal example (help page of dynamicsystem.minreal):
    g = zpk([],1,1); h = tf([2 1],[1 0]); cloop = inv(1+g*h) * g, built
    from state-space models so the pole and zero at 1 don't cancel: 3
    states (poles 1, -0.5 +- 0.866j). MATLAB's minreal(cloop) removes 1:
    s / (s^2 + s + 1)."""
    g = SSModelCTFromABCDSISO(1.0, 1.0, 1.0, 0.0, name="g")  # 1 / (s - 1)
    h = SSModelCTFromABCDSISO(0.0, 1.0, 1.0, 2.0, name="h")  # 2 + 1/s
    gh = connect_systems_in_series([h, g], name="gh")
    T = connect_feedback_system(gh, name="T")  # gh / (1 + gh)
    one = SSModelCTDirectTransmission(nu=1, name="one")
    S = connect_systems_in_parallel(  # 1 - gh / (1 + gh) = (1 + gh)^-1
        [one, negate_system(T)], input_names=["r"], name="S"
    )
    return connect_systems_in_series([S, g], verbose_names=True, name="cloop")


@requires_slycot
@pytest.mark.parametrize(
    "model_class", [StateSpaceModelCTFromABCD, StateSpaceModelDTFromABCD]
)
def test_minimal_realization_uncontrollable(model_class):
    """A second state that the input doesn't reach is removed, CT or DT
    (DT keeps dt)."""
    kwargs = {"dt": 0.5} if model_class is StateSpaceModelDTFromABCD else {}
    A = [[-1.0, 0.0], [0.0, -2.0]]
    if kwargs:
        A = [[0.5, 0.0], [0.0, 0.2]]
    sys = model_class(
        A,
        [[1.0], [0.0]],
        [[1.0, 1.0]],
        [[0.0]],
        name="sys",
        input_names=["u1"],
        output_names=["y1"],
        **kwargs,
    )
    sys_min = minimal_realization(sys)
    assert isinstance(sys_min, model_class)
    assert sys_min.n == 1
    assert sys_min.name == "sys"
    assert sys_min.input_names == ["u1"] and sys_min.output_names == ["y1"]
    if kwargs:
        assert sys_min.dt == 0.5
    np.testing.assert_allclose(linearize(sys_min)[0], [[A[0][0]]])
    check_same_tf(sys, sys_min)
    check_same_as_python_control(sys, sys_min)


@requires_slycot
def test_minimal_realization_matlab_example():
    """MATLAB's example: 3 states to 2, s / (s^2 + s + 1)."""
    cloop = matlab_minreal_example()
    assert cloop.n == 3
    np.testing.assert_allclose(
        np.sort_complex(np.linalg.eigvals(linearize(cloop)[0])),
        np.sort_complex([1.0, -0.5 - 0.75**0.5 * 1j, -0.5 + 0.75**0.5 * 1j]),
    )
    cloop_min = minimal_realization(cloop, name="cloopmin")
    assert cloop_min.n == 2
    assert cloop_min.name == "cloopmin"
    A, B, C, D = linearize(cloop_min)
    np.testing.assert_allclose(
        np.sort_complex(np.linalg.eigvals(A)),
        np.sort_complex([-0.5 - 0.75**0.5 * 1j, -0.5 + 0.75**0.5 * 1j]),
    )
    # s / (s^2 + s + 1) at a few points
    for s, G in zip(
        [0.3j, 1.0 + 2.0j, 5.0], freq_resp(A, B, C, D, [0.3j, 1.0 + 2.0j, 5.0])
    ):
        np.testing.assert_allclose(G, [[s / (s**2 + s + 1)]], rtol=1e-12)
    check_same_tf(cloop, cloop_min)
    check_same_as_python_control(cloop, cloop_min)


@requires_slycot
@pytest.mark.parametrize("stack", [vstack_systems, hstack_systems])
def test_minimal_realization_mimo(stack):
    """The same 2-state model twice, with a shared input and two outputs
    (vstack: ny > nu) or two inputs and summed outputs (hstack: nu > ny),
    has 4 states, 2 of them redundant (TB01PD's workspace padding)."""
    systems = [
        StateSpaceModelDTFromABCD(
            [[0.9, 0.1], [0.0, 0.8]],
            [[1.0], [0.5]],
            [[1.0, 0.0]],
            [[0.0]],
            dt=1.0,
            name=name,
            input_names=["u"],
            output_names=["y"],
        )
        for name in ("a", "b")
    ]
    if stack is vstack_systems:
        sys = stack(systems, output_names=["y1", "y2"])
    else:
        sys = stack(systems, input_names=["u1", "u2"])
    assert sys.n == 4
    sys_min = minimal_realization(sys)
    assert sys_min.n == 2
    assert (sys_min.nu, sys_min.ny) == (sys.nu, sys.ny)
    assert sys_min.input_names == sys.input_names
    assert sys_min.output_names == sys.output_names
    check_same_tf(sys, sys_min)
    check_same_as_python_control(sys, sys_min)


@requires_slycot
def test_minimal_realization_already_minimal():
    sys = StateSpaceModelCTFromABCD(LIN_A - 1.0, LIN_B, LIN_C, LIN_D)
    sys_min = minimal_realization(sys)
    assert sys_min.n == 2
    check_same_tf(sys, sys_min)
    check_same_as_python_control(sys, sys_min)


@requires_slycot
def test_minimal_realization_static():
    """No states: the same gain."""
    sys = SSModelCTDirectTransmission(D=[[1.0, 2.0]])
    sys_min = minimal_realization(sys)
    assert sys_min.n == 0
    np.testing.assert_allclose(linearize(sys_min)[3], [[1.0, 2.0]])


@requires_slycot
def test_minimal_realization_params():
    """A model with parameters needs their values; the result is numeric."""
    K, T1 = cas.SX.sym("K"), cas.SX.sym("T1")
    sys = StateSpaceModelCTFromABCD(
        [[-1 / T1, 0.0], [0.0, -2.0]], [[K / T1], [0.0]], [[1.0, 1.0]], [[0.0]]
    )
    with pytest.raises(ValueError, match="values needed"):
        minimal_realization(sys)
    params = {"K": 2.0, "T1": 4.0}
    sys_min = minimal_realization(sys, params=params)
    assert sys_min.n == 1 and not sys_min.params
    check_same_tf(sys, sys_min, params=params)


@requires_slycot
def test_minimal_realization_nonlinear():
    t = cas.SX.sym("t")
    x = cas.SX.sym("x", 1)
    u = cas.SX.sym("u")
    f = cas.Function("f", [t, x, u], [-x + u**2], ["t", "x", "u"], ["rhs"])
    h = cas.Function("h", [t, x, u], [x], ["t", "x", "u"], ["y"])
    with pytest.raises(ValueError, match="isn't linear"):
        minimal_realization(StateSpaceModelCT(f, h, n=1))
    # An offset isn't linear either
    f = cas.Function("f", [t, x, u], [-x + u + 1.0], ["t", "x", "u"], ["rhs"])
    with pytest.raises(ValueError, match="isn't linear"):
        minimal_realization(StateSpaceModelCT(f, h, n=1))


@requires_slycot
def test_minimal_realization_gasf35unst():
    """MathWorks' 25-state example model gasf35unst (minreal help page;
    its matrices A, B, C, D from reduce.mat's ss object, and Am, Bm, Cm,
    Dm of MATLAB's minreal(gasf35unst): 14 states, "11 states removed";
    saved from MATLAB with ssdata, converted to .npz, exactly). Badly scaled
    (|A| ~ 8e8) with ten poles near -0.0568, equal to 7-8 digits.

    Exact reductions keep the frequency response: SLICOT's default
    tolerance (python-control's too) removes 6 states, tol 1e-8 (or any
    from 1e-12 to 3e-8) 8. Octave's minreal (control package) gives the
    same, 19 and 17 states (at sqrt(eps)), errors 2.3e-10 and 1.5e-10.
    The reference is python-control, not MATLAB:
    MATLAB's minreal uses its own algorithm, with a tolerance that isn't
    comparable with TB01PD's (sqrt(eps) here gives 17 states). Its
    reduction to 14 states is approximate: its low-frequency gain is 4x
    the original's (7587 against 1837). That's checked below only to
    record the difference, not as a target."""
    data = np.load(Path(__file__).parent / "data" / "gasf35unst.npz")
    sys = StateSpaceModelCTFromABCD(data["A"], data["B"], data["C"], data["D"])
    w = np.logspace(-5, 3, 41)
    s = 1j * w
    H = np.array(freq_resp(data["A"], data["B"], data["C"], data["D"], s))
    H_matlab = np.array(
        freq_resp(data["Am"], data["Bm"], data["Cm"], data["Dm"], s)
    )
    assert data["Am"].shape == (14, 14)
    assert np.max(np.abs(H_matlab[:, 0, 0] / H[:, 0, 0] - 1)) > 1.0

    for tol, n in [(0.0, 19), (1e-8, 17)]:
        sys_min = minimal_realization(sys, tol=tol)
        assert sys_min.n == n
        H_min = np.array(freq_resp(*linearize(sys_min), s))
        assert np.max(np.abs(H_min[:, 0, 0] / H[:, 0, 0] - 1)) < 1e-8
    check_same_as_python_control(sys, minimal_realization(sys))


def test_rename():
    G = SSModelCTFromABCDSISO(
        A=-1.0, B=1.0, C=2.0, D=0.0, name="G", input_name="u", output_name="y"
    )
    names = (G.name, G.input_names, G.output_names, G.state_names)
    G2 = G.rename("plant", input_names=["fuel"], output_names={"y": "T"})
    assert G2 is not G
    assert G2.name == "plant"
    assert G2.input_names == ["fuel"]
    assert G2.output_names == ["T"]
    assert G2.state_names == G.state_names
    # The original is unchanged
    assert (G.name, G.input_names, G.output_names, G.state_names) == names
    # Same class, functions and parameter symbols (shallow copy)
    assert type(G2) is type(G)
    assert G2.f is G.f and G2.h is G.h and G2.params is G.params
    # None keeps the names, one string is a single name
    G3 = G.rename(output_names="T")
    assert G3.name == "G" and G3.output_names == ["T"]
    assert G3.input_names == ["u"]
    assert G.rename(state_names=["x_a"]).state_names == ["x_a"]
    # The method is rename_system
    G4 = rename_system(G, "plant", input_names=["fuel"], output_names=["T"])
    assert G4.__dict__ == G2.__dict__ | {"_recipe": G4._recipe}


def test_rename_chained_and_subclass():
    G1 = SSModelDTARXSISO(na=1, nb=1, dt=1.0, name="G1")
    G2 = SSModelDTARXSISO(na=2, nb=1, dt=1.0, name="G2")
    # Chained after a connection
    sys = (G2 * G1).rename("plant", input_names=["fuel"])
    assert isinstance(sys, StateSpaceModelDT)
    assert (sys.name, sys.input_names) == ("plant", ["fuel"])
    # A subclass's own attributes are kept
    R = G2.rename("R").rename(output_names=["T"])
    assert type(R) is SSModelDTARXSISO
    assert (R.na, R.nb, R.dt) == (2, 1, 1.0)
    assert (R.name, R.output_names) == ("R", ["T"])
    assert G2.name == "G2" and G2.output_names == ["y"]
    # The renamed model simulates the same
    nT = 5
    t = np.arange(nT + 1, dtype=float)
    U = np.ones((nT, 1))
    p = [0.5] * len(G2.params)
    sim = make_n_step_simulation_function_from_model(G2, nT)
    sim_R = make_n_step_simulation_function_from_model(R, nT)
    assert np.array_equal(sim(t, U, [0, 0], *p)[1], sim_R(t, U, [0, 0], *p)[1])


def test_rename_errors():
    G = SSModelCTFromABCDSISO(A=-1.0, B=1.0, C=2.0, D=0.0)
    with pytest.raises(ValueError, match="input_names: give 1 names"):
        G.rename(input_names=["a", "b"])
    with pytest.raises(ValueError, match=r"output_names: 'z' not in \['y'\]"):
        G.rename(output_names={"z": "T"})
    with pytest.raises(ValueError, match="state_names: new names must be"):
        G.rename(state_names={"x": 1})
