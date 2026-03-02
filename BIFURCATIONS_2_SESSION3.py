import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.stats import cauchy

def kuramoto_ode_meanfield(t, theta, omega, K):
    theta = np.mod(theta, 2 * np.pi)
    z = np.mean(np.exp(1j * theta))
    r = np.abs(z)
    phi = np.angle(z)
    return omega + K * r * np.sin(phi - theta)

def order_parameter(theta):
    return np.abs(np.mean(np.exp(1j * theta)))

def cauchy_theory_curve(K_values, gamma):
    Kc = 2 * gamma
    r = np.zeros_like(K_values, dtype=float)
    mask = K_values > Kc
    r[mask] = np.sqrt(1.0 - (Kc / K_values[mask]))
    return r, Kc

def r_inf_from_solution(sol, last_n=300):
    r_t = np.array([order_parameter(sol.y[:, i]) for i in range(sol.y.shape[1])])
    return np.mean(r_t[-last_n:])

def empirical_curve_with_errorbars(K_values, omega_sampler, N=200, T=50.0, num_t=2000, last_n=300, repeats=8):
    t_eval = np.linspace(0, T, num_t)
    means, stds = [], []
    for K in K_values:
        r_infs = []
        for _ in range(repeats):
            theta0 = np.random.uniform(0.0, 2*np.pi, size=N)
            omega = omega_sampler(N)
            sol = solve_ivp(
                kuramoto_ode_meanfield,
                (0, T),
                theta0,
                t_eval=t_eval,
                args=(omega, K),
                rtol=1e-6,
                atol=1e-8,
            )
            r_infs.append(r_inf_from_solution(sol, last_n=last_n))
        r_infs = np.array(r_infs)
        means.append(r_infs.mean())
        stds.append(r_infs.std(ddof=1) if repeats > 1 else 0.0)
    return np.array(means), np.array(stds)

def main():
    # --- parameters ---
    N = 200
    gamma = 1.0
    K_values = np.linspace(0.0, 5.0, 21)

    T = 50.0
    num_t = 2000
    last_n = 300
    repeats = 8

    # --- theory (Cauchy Eq.4) ---
    r_theory, Kc = cauchy_theory_curve(K_values, gamma)

    # --- empirical (Cauchy to match theory) ---
    omega_sampler_cauchy = lambda n: cauchy.rvs(loc=0.0, scale=gamma, size=n)
    mean_c, std_c = empirical_curve_with_errorbars(
        K_values,
        omega_sampler=omega_sampler_cauchy,
        N=N, T=T, num_t=num_t, last_n=last_n, repeats=repeats
    )

    # --- single plot like the example ---
    plt.figure(figsize=(8, 5))
    plt.plot(K_values, r_theory, label="Theoretical", linewidth=2)
    plt.axvline(Kc, linestyle="--", linewidth=2, label="Kc")
    plt.errorbar(K_values, mean_c, yerr=std_c, fmt="o", capsize=3, label="Numerical")

    plt.title("Kuramoto Synchronization Diagram")
    plt.xlabel("Coupling strength K")
    plt.ylabel("Order parameter r")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("Kc =", Kc)

if __name__ == "__main__":
    main()