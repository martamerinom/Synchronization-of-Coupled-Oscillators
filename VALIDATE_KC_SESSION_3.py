import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.stats import cauchy

def kuramoto_ode_meanfield(t, theta, omega, K):
    theta = np.mod(theta, 2*np.pi)
    z = np.mean(np.exp(1j * theta))
    r = np.abs(z)
    phi = np.angle(z)
    return omega + K * r * np.sin(phi - theta)

def order_param_vector(theta):
    z = np.mean(np.exp(1j * theta))
    r = np.abs(z)
    phi = np.angle(z)
    return r, phi

# ---- settings ----
N = 200
gamma = 1.0
Kc = 2 * gamma

# choose values more clearly below/above
K_low  = 0.8 * Kc    # 1.6
K_high = 1.6 * Kc    # 3.2  (strongly above)

# run longer so clustering appears
T = 150
t_eval = np.linspace(0, T, 600)

# same frequencies + initial phases for both panels
omega = cauchy.rvs(loc=0.0, scale=gamma, size=N)
theta0 = np.random.uniform(0.0, 2*np.pi, size=N)

def run_final_theta(K):
    sol = solve_ivp(
        kuramoto_ode_meanfield,
        (0, T),
        theta0,
        t_eval=t_eval,
        args=(omega, K),
        rtol=1e-6,
        atol=1e-8,
    )
    return np.mod(sol.y[:, -1], 2*np.pi)

theta_low  = run_final_theta(K_low)
theta_high = run_final_theta(K_high)

def plot_panel(ax, theta, title):
    x, y = np.cos(theta), np.sin(theta)
    ax.set_title(title)
    ax.set_xlabel("Cos(theta)")
    ax.set_ylabel("Sin(theta)")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.grid(True)
    ax.add_artist(plt.Circle((0, 0), 1, color="lightgray", fill=False))
    ax.scatter(x, y, s=35, alpha=0.6)

    r, phi = order_param_vector(theta)
    cx, cy = r*np.cos(phi), r*np.sin(phi)
    ax.plot([0, cx], [0, cy], color="red", linewidth=2)
    ax.plot([cx], [cy], "ro", markersize=7)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
plot_panel(axes[0], theta_low,  f"K < Kc  (K={K_low:.2f}, Kc={Kc:.2f})")
plot_panel(axes[1], theta_high, f"K > Kc  (K={K_high:.2f}, Kc={Kc:.2f})")
plt.tight_layout()
plt.show()