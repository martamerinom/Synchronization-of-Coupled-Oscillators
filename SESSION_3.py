#Kuramoto Model

from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.axes import Axes
from scipy.integrate import solve_ivp
from scipy.stats import cauchy

#initialize oscillators

def initialize_oscillators(num_oscillators: int, sigma: float = 1.0):
    # Assign a random initial phase to each oscillator
    theta =  np.random.uniform(low=0.0, high=2 * np.pi, size=num_oscillators)

    # Assign a random natural frequency to each oscillator
    omega =  np.random.normal(loc=0.0, scale=sigma, size=num_oscillators)
    return theta, omega

#call them:
num_oscillators = 100   # choose how many you want
sigma = 1.0             # choose the std dev you want
theta, omega = initialize_oscillators(num_oscillators, sigma)

#plot oscillators to visualize

x = np.cos(theta)
y = np.sin(theta)

# First, we prepare the figure and axes
fig, ax = plt.subplots(figsize=(6, 6))
# fig is the Figure, a "canvas" where everything is drawn
# ax is the Axes, a "subplot" where we can plot data
# A single figure can have multiple axes (e.g. for subplots)
ax.set_title("Kuramoto Model")  # Title of the plot
ax.set_xlabel("Cos(theta)")  # Name of x-axis
ax.set_ylabel("Sin(theta)")  # Name of y-axis
ax.set_xlim(-1.1, 1.1)  # Limits for x-axis
ax.set_ylim(-1.1, 1.1)  # Limits for y-axis
ax.set_aspect("equal")  # Make the circle look circular
ax.grid(True)  # Show grid lines
# Draw unit circle (optional, but it helps to visualize the boundary)
circle = plt.Circle((0, 0), 1, color="lightgray", fill=False)
ax.add_artist(circle)

# Now we are ready to plot the oscillators as blue dots
ax.scatter(x, y, s=50, color="blue", alpha=0.5)
# s is the size of the dots
# alpha is the transparency (0 is fully transparent, 1 is fully opaque)
# we want the oscillators to be somewhat transparent so we can see overlaps

# Finally, we show the plot and close it to free up memory
#plt.show()
#plt.close()

#Define the ODE


def kuramoto_ode_meanfield(t, theta, omega, coupling_strength=1.0):
    theta = np.mod(theta, 2*np.pi)
    order_param = np.mean(np.exp(1j * theta))
    r = np.abs(order_param)
    phi = np.angle(order_param)
    return omega + coupling_strength * r * np.sin(phi - theta)

def kuramoto_ode_pairwise(t, theta, omega, coupling_strength=1.0):
    theta = np.mod(theta, 2*np.pi)
    N = theta.size
    diff = theta[None, :] - theta[:, None]     # theta_j - theta_i
    coupling = (coupling_strength / N) * np.sum(np.sin(diff), axis=1)
    return omega + coupling

# Parameters
coupling_strength = 0.1 # K Adjust this to see different synchronization behaviors (K)
num_oscillators = 100 #N
sigma = 1.0
t_span = (0, 10) # Time span for the simulation (start, end)

# Initialize oscillators
theta, omega = initialize_oscillators(num_oscillators, sigma=sigma)
# Run the simulation

ode_to_use = kuramoto_ode_meanfield  # choose here for static comparison
sol = solve_ivp(
    ode_to_use,
    t_span,
    theta,
    args=(omega, coupling_strength)
    )

# --- Plot the final state ---
theta_end = np.mod(sol.y[:, -1], 2*np.pi)
x = np.cos(theta_end)
y = np.sin(theta_end)

fig, ax = plt.subplots(figsize=(6, 6))
ax.set_title(f"Kuramoto Model - K = {coupling_strength:g}")
ax.set_xlabel("Cos(theta)")
ax.set_ylabel("Sin(theta)")
ax.set_xlim(-1.1, 1.1)
ax.set_ylim(-1.1, 1.1)
ax.set_aspect("equal")
ax.grid(True)

circle = plt.Circle((0, 0), 1, color="lightgray", fill=False)
ax.add_artist(circle)

ax.scatter(x, y, s=50, color="blue", alpha=0.5)
#plt.show()

#Animate the phases

# Remember to include / import the following functions
# that you have created earlier:
# initialize_oscillators()
# kuramoto_ode()

coupling_strength = 3.0  # K
num_oscillators = 100  # Number of oscillators
omega_std = 0.5  # Standard deviation of the natural frequencies
sigma = 1.0  # Scale of the initial phases
dt = 0.1  # Time step for the integration time

# Initialize oscillators (phase and natural frequency)
theta, omega = initialize_oscillators(
    num_oscillators,
    sigma=sigma
)
t_span = (0, dt)
# For the animation, we use a small time span
# But you can go higher for the static imagine
# t_span = (0, 100)

# Initialize the figure and axes
fig, ax_phase = plt.subplots(figsize=(6, 6))

# Define the labels and size of this plot
ax_phase.set_title("Kuramoto Model")
ax_phase.set_xlabel("Cos(theta)")
ax_phase.set_ylabel("Sin(theta)")
ax_phase.set_xlim(-1.1, 1.1)
ax_phase.set_ylim(-1.1, 1.1)
ax_phase.set_aspect("equal")
ax_phase.grid(True)

# Draw unit circle (optional, but it helps to visualize the boundary)
circle = plt.Circle((0, 0), 1, color="lightgray", fill=False)
ax_phase.add_artist(circle)

# Initialize scatter plot for oscillators
scatter = ax_phase.scatter([], [], s=50, color="blue", alpha=0.25)
# [] means we are starting with an empty array of points,
# which we will update in the animation loop
# s is the size of the dots, and alpha is the transparency

# Initialize line for the phase centroid (order parameter)
(centroid_line,) = ax_phase.plot([], [], color="red", linewidth=2)
(centroid_point,) = ax_phase.plot([], [], "ro", markersize=8)
# Same idea here:
# we start with empty data and update it in the animation loop

ode_to_use = kuramoto_ode_meanfield   # or kuramoto_ode_pairwise

def update_function(frame: int):
    global theta

    # Step the ODE forward by dt
    sol = solve_ivp(
        ode_to_use,
        (0, dt),
        theta,
        args=(omega, coupling_strength),
    )
    theta = np.mod(sol.y[:, -1], 2*np.pi)

    # Oscillator positions on unit circle
    x = np.cos(theta)
    y = np.sin(theta)
    scatter.set_offsets(np.column_stack([x, y]))

    # ----- ORDER PARAMETER (centroid) -----
    order_param = np.mean(np.exp(1j * theta))
    r = np.abs(order_param)
    phi = np.angle(order_param)

    # red line from origin to (r cos(phi), r sin(phi))
    cx, cy = r * np.cos(phi), r * np.sin(phi)
    centroid_line.set_data([0, cx], [0, cy])
    centroid_point.set_data([cx], [cy])

    # IMPORTANT: return all updated artists when blit=True
    return scatter, centroid_line, centroid_point

from matplotlib.animation import FuncAnimation

ani = FuncAnimation(
    fig,
    update_function,
    frames=200,
    interval=100,
    blit=True,
)
plt.show()
























