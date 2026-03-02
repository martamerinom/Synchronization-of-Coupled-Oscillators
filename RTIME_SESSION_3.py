import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

def kuramoto_ode_meanfield(t, theta, omega, K):
    theta = np.mod(theta, 2*np.pi)
    z = np.mean(np.exp(1j * theta))
    r = np.abs(z)
    phi = np.angle(z)
    return omega + K * r * np.sin(phi - theta)

def order_parameter(theta):
    return np.abs(np.mean(np.exp(1j * theta)))

# Parameters from assignment
N = 100
sigma = 1.0                  # normal std for omega
omega = np.random.normal(0.0, sigma, size=N)
theta0 = np.random.uniform(0.0, 2*np.pi, size=N)

T = 50
t_eval = np.linspace(0, T, 800)

# Choose one subcritical and one supercritical K (you can tweak)
K_sub = 2.0  
K_sup = 7.0                  # suggested in PDF【turn1:3†Kuramoto_assignment (9).pdf†L23-L26】

def simulate(K):
    sol = solve_ivp(kuramoto_ode_meanfield, (0, T), theta0, t_eval=t_eval, args=(omega, K))
    r_t = np.array([order_parameter(sol.y[:, i]) for i in range(sol.y.shape[1])])
    return r_t

r_sub = simulate(K_sub)
r_sup = simulate(K_sup)

plt.figure(figsize=(8,5))
plt.plot(t_eval, r_sub, label=f"K={K_sub} (subcritical)")
plt.plot(t_eval, r_sup, label=f"K={K_sup} (supercritical)")
plt.xlabel("t")
plt.ylabel("r(t)")
plt.title("Kuramoto order parameter over time")
plt.grid(True)
plt.legend()
plt.show()