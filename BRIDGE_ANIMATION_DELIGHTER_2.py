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
    return float(np.arctan2(X, V / Omega_bridge))


# ----------------------------
# ODE system
# ----------------------------
def bridge_system(t, y, omega_ped, params):
    M, B, K, G, C, Omega_bridge, alpha = params
    X = y[0]
    V = y[1]
    theta = y[2:]

    A = bridge_amplitude(X, V, Omega_bridge)
    Psi = bridge_phase(X, V, Omega_bridge)

    dtheta = omega_ped + C * A * np.sin(Psi - theta + alpha)

    forcing = G * np.sum(np.sin(theta))
    dX = V
    dV = (forcing - B * V - K * X) / M

    return np.concatenate(([dX, dV], dtheta))


# ----------------------------
# Simulation with ramp + recording (same as your solve_ivp version)
# ----------------------------
def simulate_bridge_with_ramp_record(
    N0=20, dN=10, Nmax=200, dT=10.0, T_total=200.0,
    Omega_bridge=1.0, sigma_Omega=0.4,
    M=1.0, B=1.0, K=1.0,
    G=0.06, C=0.10, alpha=0.0,
    points_per_interval=150,
    seed=2,
):
    rng = np.random.default_rng(seed)

    # Nc formula
    P_at_Omega = 1.0 / (np.sqrt(2.0 * np.pi) * sigma_Omega)
    Nc = (2.0 * B * Omega_bridge) / (np.pi * G * C * P_at_Omega)

    # tc: first interval start where N >= Nc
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

    params = (M, B, K, G, C, Omega_bridge, alpha)

    # initial state
    X = 0.0
    V = 0.0
    N_current = N0
    theta = rng.uniform(0.0, 2*np.pi, size=N_current)
    omega = rng.normal(loc=Omega_bridge, scale=sigma_Omega, size=N_current)

    # recorded time series
    all_t, all_X, all_V, all_A, all_R, all_N = [], [], [], [], [], []
    theta_frames = []  # store theta snapshots each saved point

    t0 = 0.0
    while t0 < T_total - 1e-12:
        t1 = min(t0 + dT, T_total)
        y0 = np.concatenate(([X, V], theta))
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

        for i, tt in enumerate(sol.t):
            X_i = sol.y[0, i]
            V_i = sol.y[1, i]
            th_i = np.mod(sol.y[2:, i], 2*np.pi)

            all_t.append(tt)
            all_X.append(X_i)
            all_V.append(V_i)
            all_A.append(bridge_amplitude(X_i, V_i, Omega_bridge))
            all_R.append(order_parameter(th_i))
            all_N.append(N_current)
            theta_frames.append(th_i.copy())

        # update end state
        X = float(sol.y[0, -1])
        V = float(sol.y[1, -1])
        theta = np.mod(sol.y[2:, -1], 2*np.pi)

        # ramp pedestrians
        if N_current < Nmax and t1 < T_total - 1e-12:
            N_next = min(N_current + dN, Nmax)
            add = N_next - N_current
            if add > 0:
                theta_new = rng.uniform(0.0, 2*np.pi, size=add)
                omega_new = rng.normal(loc=Omega_bridge, scale=sigma_Omega, size=add)
                theta = np.concatenate([theta, theta_new])
                omega = np.concatenate([omega, omega_new])
                N_current = N_next

        t0 = t1

    return (
        np.array(all_t),
        np.array(all_X),
        np.array(all_V),
        np.array(all_A),
        np.array(all_R),
        np.array(all_N),
        theta_frames,
        float(Nc),
        tc,
        dict(
            N0=N0, dN=dN, Nmax=Nmax, dT=dT, T_total=T_total,
            Omega_bridge=Omega_bridge, sigma_Omega=sigma_Omega,
            M=M, B=B, K=K, G=G, C=C, alpha=alpha,
        )
    )


# ----------------------------
# Make 4 snapshots
# ----------------------------
if __name__ == "__main__":
    t, X, V, A, R, N_t, theta_frames, Nc, tc, used = simulate_bridge_with_ramp_record()

    print("Nc =", Nc, "tc =", tc)

    # Choose 4 snapshot times:
    # early, just before tc, just after tc, late
    if tc is None:
        snapshot_times = [t[0], t[len(t)//3], t[2*len(t)//3], t[-1]]
    else:
        snapshot_times = [10.0, max(tc - 10.0, 0.0), tc + 20.0, t[-1]]

    # Find indices closest to those times
    idxs = [int(np.argmin(np.abs(t - ts))) for ts in snapshot_times]

    # Visual settings
    L = 10.0
    maxN = int(np.max(N_t))
    x_positions_full = np.linspace(0.2, L - 0.2, maxN)
    X_scale = 1.0
    ped_scale = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes = axes.ravel()

    for ax, idx in zip(axes, idxs):
        tt = t[idx]
        Xf = X[idx]
        Af = A[idx]
        Rf = R[idx]
        Nf = int(N_t[idx])
        th = theta_frames[idx]

        deck_y = X_scale * Xf
        xs = x_positions_full[:Nf]
        ys = deck_y + ped_scale * np.sin(th[:Nf])

        ax.set_title(f"t={tt:.1f}, N={Nf}, A={Af:.2f}, R={Rf:.2f}")
        ax.set_xlim(0, L)
        ax.set_ylim(-2.0, 2.0)
        ax.set_xlabel("Bridge span")
        ax.set_ylabel("Lateral displacement")

        # deck
        ax.plot([0, L], [deck_y, deck_y], linewidth=3)
        # pedestrians
        ax.scatter(xs, ys, s=18, alpha=0.7)

        # mark tc if relevant
        if tc is not None:
            ax.text(0.02, 0.95, f"tc≈{tc:.1f}", transform=ax.transAxes, va="top")

    plt.tight_layout()
    plt.savefig("bridge_4_snapshots.png", dpi=300, bbox_inches="tight")
    plt.show()

    # Optional: also save a trace plot with markers at snapshot times
    plt.figure(figsize=(10, 4))
    plt.plot(t, R, label="R(t)")
    plt.plot(t, A / (np.max(A) + 1e-12), label="A(t) scaled")
    for idx in idxs:
        plt.axvline(t[idx], linestyle="--", linewidth=1)
    if tc is not None:
        plt.axvline(tc, linestyle="--", linewidth=2, label="tc")
    plt.xlabel("t")
    plt.ylabel("R(t) and scaled A(t)")
    plt.title("Markers show the four snapshot times")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("bridge_traces_with_snapshots.png", dpi=300, bbox_inches="tight")
    plt.show()