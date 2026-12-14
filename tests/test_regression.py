"""Regression tests: the solvers must keep reproducing known-good answers.

Substrate inhibition (SI) has an analytical optimum -- on the singular arc S is held
at S* = sqrt(Ks*Ki) by F = sigma(S*)*XV/(S_F - S*) -- so each SI test checks that the
indirect PMP machinery (AD costates, AD Lie-bracket singular feed, shooting) lands on
that analytical solution. Setups mirror the PMP scripts in scripts/substrate_inhibition/.

Substrate + product inhibition (SPI) has no closed form; its test pins the converged
nominal hybrid solve (the value cached in feed_nominal_balanced.npz).

Tolerances are a few times the errors measured when the tests were written
(2026-12-14), so a real change in the physics or the numerics trips them.

    uv run pytest tests/test_regression.py            # fast tests (a few minutes)
    uv run pytest tests/test_regression.py -m slow    # the long solves
"""
import jax

jax.config.update("jax_enable_x64", True)

import diffrax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pytest
from scipy.optimize import fsolve

from singulax.substrate_inhibition.analytical import (
    analytical_sol_bang, analytical_sol_batch, analytical_sol_singular,
    calculate_real_feed, states_analytical_sol, states_analytical_sol_bang,
    volume_cond,
)
from singulax.substrate_inhibition.Fsin import get_Fsin, get_Fsin_unconstrained
from singulax.substrate_inhibition.odes import get_phi, vector_field
from singulax.substrate_inhibition.shooting import (
    loss_fn, loss_fn_batch, solve_and_get_residuals,
    solve_and_get_residuals_batch,
)

# ---- SI problem data shared by all three cases (as in the scripts) ----------
KS, KI = 0.1, 100.0
S_STAR = float(jnp.sqrt(KS * KI))
S_F, F_MAX, F_MIN, T_END = 150.0, 2.0, 0.0, 9.0

#: lambda_V(tf) of the singular+batch extremal. The bang+singular+batch case ends
#: with the same batch from the same V_max, so it must find the same value.
L4_TF_BATCH = -16.535986


def _pid(rtol=1e-8, atol=1e-8):
    return diffrax.PIDController(rtol=rtol, atol=atol, dtmin=1e-10)


def _feed_analytical(y, V_max):
    """The closed-form singular feed at y = [XV, log SV, PV, V, ...]."""
    return calculate_real_feed(jnp.array([y[0], jnp.exp(y[1]), y[2], y[3]]),
                               (S_F, V_max, KS, KI))


def _volume_event():
    return diffrax.Event(volume_cond, optx.Newton(1e-6, 1e-6, optx.rms_norm))


# =============================================================================
# SI case 1: pure singular arc (scripts/.../singular_arc/pmp_si_sing.py)
# =============================================================================
V_MAX_SING = 5.0
X0_SING = jnp.array([10.0, jnp.log(S_STAR), 0.0, 1.0])   # starts AT S*
ARGS_SING = (T_END, X0_SING, S_F, V_MAX_SING, F_MIN, F_MAX)
FSIN_ARGS_SING = (S_F, V_MAX_SING, F_MIN, F_MAX)


@pytest.fixture(scope="module")
def x_tf_sing():
    """Analytical final state x(tf) of the pure singular arc."""
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(states_analytical_sol), diffrax.Dopri5(),
        t0=0.0, t1=T_END, dt0=0.01, y0=X0_SING, args=(S_F, V_MAX_SING),
        stepsize_controller=_pid(1e-10, 1e-10))
    return sol.ys[-1]


def test_si_singular_analytical_solution_is_a_pmp_extremal(x_tf_sing):
    """Integrating the PMP system (AD costates + AD singular feed) BACKWARD from
    the analytical x(tf) must land on x0: the shooting residual is ~0 there."""
    res = solve_and_get_residuals(x_tf_sing, ARGS_SING)
    assert float(jnp.max(jnp.abs(res))) < 5e-6       # measured 5.8e-7


def test_si_singular_ad_feed_equals_analytical_feed(x_tf_sing):
    """Along the PMP trajectory the Lie-bracket feed equals sigma(S*)XV/(S_F-S*),
    phi stays ~0 and S stays at S*."""
    ytf = jnp.concatenate([x_tf_sing, jnp.array([0.0, 0.0, 1.0, 0.0])])
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, y, a: vector_field(
            t, y, (S_F, get_Fsin(y, FSIN_ARGS_SING)))),
        diffrax.Kvaerno5(), t0=T_END, t1=0.0, dt0=-0.01, y0=ytf,
        stepsize_controller=_pid(1e-10, 1e-10), max_steps=100_000,
        saveat=diffrax.SaveAt(ts=jnp.linspace(T_END, 0.0, 50)))
    ys = sol.ys
    F_ad = jax.vmap(lambda y: get_Fsin(y, FSIN_ARGS_SING))(ys)
    F_an = jax.vmap(lambda y: _feed_analytical(y, V_MAX_SING))(ys)
    S = jnp.exp(ys[:, 1]) / ys[:, 3]

    assert float(jnp.max(jnp.abs(F_ad - F_an)) / jnp.max(F_an)) < 1e-7   # 2.3e-10
    assert float(jnp.max(jnp.abs(jax.vmap(get_phi)(ys)))) < 1e-4        # 5.6e-6
    assert float(jnp.max(jnp.abs(S / S_STAR - 1))) < 1e-6               # 1.3e-8


def test_si_singular_shooting_recovers_analytical_final_state(x_tf_sing):
    """BFGS on the backward-shooting loss, started 2 % off, converges back to the
    analytical x(tf)."""
    sol = optx.minimise(loss_fn, optx.BFGS(rtol=1e-8, atol=1e-10),
                        x_tf_sing * 1.02, args=ARGS_SING, max_steps=500,
                        throw=False)
    rel_err = jnp.abs(sol.value / x_tf_sing - 1)
    assert float(jnp.max(rel_err)) < 1e-6                               # 6.3e-8


# =============================================================================
# SI case 2: singular arc -> batch
# (scripts/.../singular_arc_and_batch/pmp_si_sing_and_batch.py)
# =============================================================================
V_MAX_BATCH = 4.0
X0_BATCH = X0_SING
FSIN_ARGS_BATCH = (S_F, V_MAX_BATCH, F_MIN, F_MAX)


@pytest.fixture(scope="module")
def sing_batch():
    """Analytical switch time and x(tf), then the PMP shoot for lambda_V(tf)."""
    s = diffrax.diffeqsolve(
        diffrax.ODETerm(states_analytical_sol), diffrax.Kvaerno5(),
        t0=0.0, t1=T_END, dt0=0.01, y0=X0_BATCH, event=_volume_event(),
        stepsize_controller=_pid(), args=(S_F, V_MAX_BATCH))
    t_sw, x_sw = s.ts.squeeze(), s.ys[-1]
    e = diffrax.diffeqsolve(
        diffrax.ODETerm(states_analytical_sol), diffrax.Kvaerno5(),
        t0=t_sw, t1=T_END, dt0=0.01, y0=x_sw, stepsize_controller=_pid(),
        args=(S_F, V_MAX_BATCH), max_steps=10**6)
    x_tf = e.ys[-1]

    args = (T_END, X0_BATCH, S_F, x_tf, t_sw, V_MAX_BATCH, F_MIN, F_MAX)
    sol = optx.minimise(loss_fn_batch, optx.BFGS(rtol=1e-10, atol=1e-12),
                        -0.1, args=args, max_steps=500, throw=False)
    return dict(t_sw=t_sw, x_tf=x_tf, l4=sol.value, args=args)


def test_si_sing_batch_switch_condition_is_met(sing_batch):
    """The shoot drives phi(t_switch) to zero and finds the known lambda_V(tf)."""
    phi = solve_and_get_residuals_batch(sing_batch["l4"], sing_batch["args"])
    assert float(jnp.abs(phi[0])) < 1e-8
    assert float(sing_batch["l4"]) == pytest.approx(L4_TF_BATCH, rel=1e-5)


def test_si_sing_batch_pmp_trajectory_matches_analytical(sing_batch):
    """Backward PMP (batch, then AD singular feed) reproduces the analytical
    trajectory: lands on x0, AD feed = analytical feed, phi ~ 0 on the arc.

    Looser than case 1 by design: the shoot has ONE unknown and enforces
    phi(t_switch) = 0 but not phidot, so the costate is slightly off the
    singular surface and the backward singular arc drifts a little."""
    t_sw, l4 = sing_batch["t_sw"], sing_batch["l4"]
    ytf = jnp.concatenate([sing_batch["x_tf"], jnp.array([0.0, 0.0, 1.0, l4])])
    b1 = diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, y, a: vector_field(t, y, (S_F, 0.0))),
        diffrax.Kvaerno5(), t0=T_END, t1=t_sw, dt0=-0.01, y0=ytf,
        stepsize_controller=_pid(), max_steps=10**6)
    fs = lambda y: get_Fsin_unconstrained(y, FSIN_ARGS_BATCH)
    b2 = diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, y, a: vector_field(t, y, (S_F, fs(y)))),
        diffrax.Kvaerno5(), t0=t_sw, t1=0.0, dt0=-0.01, y0=b1.ys[-1],
        stepsize_controller=_pid(), max_steps=10**6,
        saveat=diffrax.SaveAt(ts=jnp.linspace(t_sw, 0.0, 40)))
    ys = b2.ys
    F_ad = jax.vmap(fs)(ys)
    F_an = jax.vmap(lambda y: _feed_analytical(y, jnp.inf))(ys)

    x0_pmp = ys[-1, :4]
    assert float(x0_pmp[0]) == pytest.approx(10.0, rel=1e-5)            # 9.7e-7
    assert float(jnp.exp(x0_pmp[1]) / x0_pmp[3]) == pytest.approx(
        S_STAR, rel=3e-2)                                               # 0.9 %
    assert abs(float(x0_pmp[2])) < 1e-4                                 # 4.9e-6
    assert float(x0_pmp[3]) == pytest.approx(1.0, rel=1e-3)             # 1.9e-4
    assert float(jnp.max(jnp.abs(F_ad - F_an)) / jnp.max(F_an)) < 3e-4  # 4.5e-5
    assert float(jnp.max(jnp.abs(jax.vmap(get_phi)(ys)))) < 2e-2        # 3.7e-3


# =============================================================================
# SI case 3: bang -> singular arc -> batch
# (scripts/.../bang_singular_arc_and_batch/pmp_ana_si_bang_sing_batch.py)
# =============================================================================
V_MAX_BANG = 4.0
X0_BANG = jnp.array([10.0, jnp.log(1e-6), 0.0, 1.0])   # starts starved: S0 = 1e-6


def _bang_residuals(guess):
    """phi(t1), phi(t_full) for guess = [t1, lambda_V(tf)]: states forward under
    the analytical feeds, costates backward under the AD PMP system. Solver
    settings are the script's; the 1e-12 backward tolerance is essential."""
    t1, l4 = guess[0], guess[1]
    pid8 = diffrax.PIDController(rtol=1e-8, atol=1e-8, dtmin=1e-10)
    pid12 = diffrax.PIDController(rtol=1e-12, atol=1e-12)
    end = diffrax.SaveAt(t1=True)

    y1 = diffrax.diffeqsolve(
        diffrax.ODETerm(states_analytical_sol_bang), diffrax.Kvaerno5(),
        t0=0.0, t1=t1, dt0=0.01, y0=X0_BANG, stepsize_controller=pid8,
        saveat=end, args=(S_F, F_MAX)).ys[0]
    t_full = diffrax.diffeqsolve(
        diffrax.ODETerm(states_analytical_sol), diffrax.Kvaerno5(),
        t0=t1, t1=T_END, dt0=0.01, y0=y1, event=_volume_event(),
        stepsize_controller=pid8, args=(S_F, V_MAX_BANG)).ts.squeeze()
    y_full = diffrax.diffeqsolve(
        diffrax.ODETerm(states_analytical_sol), diffrax.Kvaerno5(),
        t0=t1, t1=t_full, dt0=0.01, y0=y1, stepsize_controller=pid8,
        saveat=end, args=(S_F, V_MAX_BANG), max_steps=10**6).ys[0]
    y_end = diffrax.diffeqsolve(
        diffrax.ODETerm(states_analytical_sol), diffrax.Kvaerno5(),
        t0=t_full, t1=T_END, dt0=0.01, y0=y_full, stepsize_controller=pid8,
        saveat=end, args=(S_F, V_MAX_BANG), max_steps=10**6).ys[0]

    y_tf = jnp.concatenate([y_end[:4], jnp.array([0.0, 0.0, 1.0, l4])])
    back = dict(solver=diffrax.Kvaerno5(), dt0=-0.01, saveat=end,
                stepsize_controller=pid12, max_steps=10**6, throw=False)
    y_full_b = diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, y, a: analytical_sol_batch(t, y, S_F)),
        t0=T_END, t1=t_full, y0=y_tf, **back).ys[0]
    y1_b = diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, y, a: analytical_sol_singular(t, y, S_F)),
        t0=t_full, t1=t1, y0=y_full_b, **back).ys[0]
    return jnp.array([get_phi(y1_b), get_phi(y_full_b)])


def _bang_residuals_np(g):
    """fsolve wrapper: a diverged trial point returns a large residual."""
    try:
        r = np.asarray(_bang_residuals(jnp.asarray(g)))
        return r if np.all(np.isfinite(r)) else np.array([1e6, 1e6])
    except Exception:                                          # noqa: BLE001
        return np.array([1e6, 1e6])


@pytest.mark.slow
def test_si_bang_sing_batch_switch_conditions_are_met():
    """fsolve from the script's guess drives phi(t1) and phi(t_full) to zero, at
    the known t1 and the SAME lambda_V(tf) as the singular+batch case. (~5 min)"""
    g, _, ier, msg = fsolve(_bang_residuals_np, [0.01, -16.0],
                            full_output=True, xtol=1e-8)
    assert ier == 1, msg
    res = np.asarray(_bang_residuals(jnp.asarray(g)))
    assert np.max(np.abs(res)) < 1e-5                    # measured 2.7e-7
    assert g[0] == pytest.approx(0.011114, rel=1e-3)
    assert g[1] == pytest.approx(L4_TF_BATCH, rel=1e-5)


# =============================================================================
# SPI: nominal balanced model, full two-stage hybrid
# =============================================================================
#: PV(tf) of the converged nominal solve (feed_nominal_balanced.npz, ||res|| 1.8e-12)
PV_NOMINAL_BALANCED = 566.5408276239918


@pytest.mark.slow
def test_spi_nominal_hybrid_reproduces_cached_solution():
    """solve_hybrid on the BALANCED model, with the configuration the Monte Carlo
    study uses, converges to the cached nominal answer."""
    from singulax.substrate_product_inhibition.hybrid import ProblemConfig, solve_hybrid
    from singulax.substrate_product_inhibition.kinetics import BALANCED

    cfg = ProblemConfig(F_init=0.5, ls_max_steps=10000, ipopt_max_iter=20000)
    r = solve_hybrid(BALANCED, cfg)
    assert r.ok, r.status
    assert tuple(r.structure) == (2, 0, 1, 0)
    assert r.res_norm < 1e-9
    assert r.PV == pytest.approx(PV_NOMINAL_BALANCED, rel=1e-5)
