# BRIDGE_SESSION_3.py
# Millennium Bridge model using solve_ivp + crowd ramp.
# Produces 3 stacked plots: N(t), A(t), R(t) with dashed line at tc where N first reaches Nc.

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# ----------------------------
# Helpers
# ----------------------------
def order_parameter(theta: np.ndarray) -> float:
    return float(np.abs(np.mean(np.exp(1j * theta))))


def bridge_amplitude(X: float, V: float, Omega_bridge: float) -> float:
    return float(np.sqrt(X**2 + (V / Omega_bridge) ** 2))


def bridge_phase(X: float, V: float, Omega_bridge: float) -> float:
    # Psi = atan2(X, V/Omega)  (matches earlier code you used)
    return float(np.arctan2(X, V / Omega_bridge))


# ----------------------------
# ODE system
# ----------------------------
def bridge_system(t, y, omega_ped, params):
    """
    y = [X, V, theta_1, ..., theta_N]
    omega_ped: array length N
    params = (M, B, K, G, C, Omega_bridge, alpha)
    """
    M, B, K, G, C, Omega_bridge, alpha = params

    X = y[0]
    V = y[1]
    theta = y[2:]

    # Bridge amplitude and phase
    A = bridge_amplitude(X, V, Omega_bridge)
    Psi = bridge_phase(X, V, Omega_bridge)

    # Pedestrians
    dtheta = omega_ped + C * A * np.sin(Psi - theta + alpha)

    # Bridge forcing from pedestrians
    forcing = G * np.sum(np.sin(theta))

    # Bridge (second order -> first order)
    dX = V
    dV = (forcing - B * V - K * X) / M

    return np.concatenate(([dX, dV], dtheta))


# ----------------------------
# Simulation with crowd ramp (piecewise solve_ivp)
# ----------------------------
def simulate_bridge_with_ramp(
    # crowd ramp
    N0=20, dN=10, Nmax=200, dT=10.0, T_total=200.0,
    # frequencies
    Omega_bridge=1.0, sigma_Omega=0.4,
    # bridge params
    M=1.0, B=1.0, K=1.0,
    # coupling params (chosen to make Nc land mid-ramp)
    G=0.06, C=0.10, alpha=0.0,
    # solver sampling
    points_per_interval=150,
    seed=2,
):
    rng = np.random.default_rng(seed)

    # Critical crowd size:
    # Nc = 2 B Omega / (pi G C P(Omega))
    # For Normal(mean=Omega, std=sigma): P(Omega) = 1/(sqrt(2pi)*sigma)
    P_at_Omega = 1.0 / (np.sqrt(2.0 * np.pi) * sigma_Omega)
    Nc = (2.0 * B * Omega_bridge) / (np.pi * G * C * P_at_Omega)

    # tc: first interval start where N(t) >= Nc
    tc = None
    k = 0
    while True:
        t_k = k * dT
        N_k = min(N0 + k * dN, Nmax)
        if N_k >= Nc:
            tc = t_k
            break
        if N_k >= Nmax or t_k > T_total:
            tc = None
            break
        k += 1

    # initial bridge state
    X = 0.0
    V = 0.0

    # initial pedestrians
    N_current = N0
    theta = rng.uniform(0.0, 2 * np.pi, size=N_current)
    omega = rng.normal(loc=Omega_bridge, scale=sigma_Omega, size=N_current)

    params = (M, B, K, G, C, Omega_bridge, alpha)

    # storage
    all_t, all_N, all_A, all_R = [], [], [], []

    t0 = 0.0
    while t0 < T_total - 1e-12:
        t1 = min(t0 + dT, T_total)

        # build initial state vector for this interval
        y0 = np.concatenate(([X, V], theta))

        # time points to store
        t_eval = np.linspace(t0, t1, points_per_interval, endpoint=True)

        sol = solve_ivp(
            fun=bridge_system,
            t_span=(t0, t1),
            y0=y0,
            t_eval=t_eval,
            args=(omega, params),
            rtol=1e-6,
            atol=1e-8,
        )

        # record
        for i, tt in enumerate(sol.t):
            X_i = sol.y[0, i]
            V_i = sol.y[1, i]
            theta_i = sol.y[2:, i]

            all_t.append(tt)
            all_N.append(N_current)
            all_A.append(bridge_amplitude(X_i, V_i, Omega_bridge))
            all_R.append(order_parameter(theta_i))

        # update end state
        X = float(sol.y[0, -1])
        V = float(sol.y[1, -1])
        theta = np.mod(sol.y[2:, -1], 2 * np.pi)

        # ramp: add pedestrians at the end of interval
        if N_current < Nmax and t1 < T_total - 1e-12:
            N_next = min(N_current + dN, Nmax)
            add = N_next - N_current
            if add > 0:
                theta_new = rng.uniform(0.0, 2 * np.pi, size=add)
                omega_new = rng.normal(loc=Omega_bridge, scale=sigma_Omega, size=add)
                theta = np.concatenate([theta, theta_new])
                omega = np.concatenate([omega, omega_new])
                N_current = N_next

        t0 = t1

    return (
        np.array(all_t),
        np.array(all_N),
        np.array(all_A),
        np.array(all_R),
        float(Nc),
        tc,
        dict(
            N0=N0, dN=dN, Nmax=Nmax, dT=dT, T_total=T_total,
            Omega_bridge=Omega_bridge, sigma_Omega=sigma_Omega,
            M=M, B=B, K=K, G=G, C=C, alpha=alpha
        )
    )


# ----------------------------
# Run + plot
# ----------------------------
if __name__ == "__main__":
    t, N_t, A_t, R_t, Nc, tc, used = simulate_bridge_with_ramp()

    print("=== Parameters used ===")
    for k, v in used.items():
        print(f"{k} = {v}")
    print(f"\nTheoretical Nc ≈ {Nc:.2f}")
    if tc is None:
        print("tc not reached (N never exceeded Nc within T_total).")
    else:
        print(f"tc ≈ {tc:.2f} (first time interval start with N(t) >= Nc)")

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    # N(t)
    axes[0].plot(t, N_t)
    axes[0].set_ylabel("N(t)")
    axes[0].grid(True)

    # A(t)
    axes[1].plot(t, A_t)
    axes[1].set_ylabel("A(t)")
    axes[1].grid(True)

    # R(t)
    axes[2].plot(t, R_t)
    axes[2].set_ylabel("R(t)")
    axes[2].set_xlabel("t")
    axes[2].grid(True)

    # vertical line at tc with label
    if tc is not None:
        for ax in axes:
            ax.axvline(tc, linestyle="--")
        ymax = axes[0].get_ylim()[1]
        axes[0].text(tc + 1.0, 0.95 * ymax, "N = Nc", rotation=90, va="top")

    fig.suptitle("Millennium Bridge model: crowd ramp and onset of synchrony")
    plt.tight_layout()
    plt.show()