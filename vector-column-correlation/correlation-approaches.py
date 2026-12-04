# import numpy as np
# # import pandas as pd
# import matplotlib.pyplot as plt
# import time

# # import seaborn as sns
# # import scipy.stats as stats

# layers = 12
# total_bathymetry = 100

# layer_thickness = total_bathymetry / layers
# vector_z_positions = []
# for i in range(1, layers + 1):
#     vector_z_positions.append(i * layer_thickness - (layer_thickness / 2))
# vector_z_positions.append(0)
# print(vector_z_positions)

# grid_x = 10
# x_coord = 5
# grid_y = 10
# y_coord = 5


# # parameterize random but small fluctuating vector langths
# v_0 = np.array([x_coord, y_coord, vector_z_positions[0]])
# v_1 = np.array([x_coord, y_coord, vector_z_positions[1]])
# v_2 = np.array([x_coord, y_coord, vector_z_positions[2]])
# v_3 = np.array([x_coord, y_coord, vector_z_positions[3]])
# v_4 = np.array([x_coord, y_coord, vector_z_positions[4]])
# v_5 = np.array([x_coord, y_coord, vector_z_positions[5]])
# v_6 = np.array([x_coord, y_coord, vector_z_positions[6]])
# v_7 = np.array([x_coord, y_coord, vector_z_positions[7]])
# v_8 = np.array([x_coord, y_coord, vector_z_positions[8]])
# v_9 = np.array([x_coord, y_coord, vector_z_positions[9]])
# v_10 = np.array([x_coord, y_coord, vector_z_positions[10]])
# v_11 = np.array([x_coord, y_coord, vector_z_positions[11]])
# v_12 = np.array([x_coord, y_coord, vector_z_positions[12]])



# # rotate the vectors by a random theta and phi
# theta = np.random.uniform(0, 2 * np.pi, size=(grid_x, grid_y, layers)) 
# phi = np.random.uniform(0, np.pi, size=(grid_x, grid_y, layers))

# create a graphical representation of the the stacked vectors



# TIDAL APPROXIMATE


# ===== / / ======
import numpy as np
# import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3D projection)
from matplotlib.animation import FuncAnimation

# import seaborn as sns
# import scipy.stats as stats

layers = 12
total_bathymetry = 100

layer_thickness = total_bathymetry / layers
vector_z_positions = []
for i in range(1, layers + 1):
    vector_z_positions.append(i * layer_thickness - (layer_thickness / 2))
vector_z_positions.append(0)  # extra vector at the surface -> 13 total
vector_z_positions = np.array(vector_z_positions)
n_vectors = len(vector_z_positions)
print(vector_z_positions)

x_coord = 5
y_coord = 5

# tail positions for the column: fixed (x, y), one tail per depth layer
tails = np.column_stack([
    np.full(n_vectors, x_coord, dtype=float),
    np.full(n_vectors, y_coord, dtype=float),
    vector_z_positions,
])

# rng used for both the initial angles and the random-walk updates
rng = np.random.default_rng()

# spherical angles describing each vector's direction
theta = rng.uniform(0, 2 * np.pi, size=n_vectors)
phi = rng.uniform(0, np.pi, size=n_vectors)

# parameterize random but small fluctuating vector lengths
base_magnitude = layer_thickness * 0.8
magnitude = np.full(n_vectors, base_magnitude)

# step sizes for the per-frame random walk / fluctuation (tune to taste)
theta_step = 0.05
phi_step = 0.02
magnitude_fluct = base_magnitude * 0.1

# tidal sine-wave bias applied to phi (tune to taste)
frames_per_tidal_cycle = 56  # animation frames per full tidal oscillation
tide_amplitude = 0.01
tide_noise_std = 0.05  # noise riding on top of the tidal sinusoid


def spherical_to_cartesian(theta, phi, r):
    """Convert spherical angles + magnitude to (dx, dy, dz) vector components."""
    dx = r * np.sin(phi) * np.cos(theta)
    dy = r * np.sin(phi) * np.sin(theta)
    dz = r * np.cos(phi)
    return dx, dy, dz


def step_state(frame):
    """Advance theta/phi via a random walk, let the magnitude fluctuate, and bias phi with a noised tidal sine wave."""
    global theta, phi, magnitude
    tide_phase = 2 * np.pi * frame / frames_per_tidal_cycle  # advances with frame -> actually oscillates over time
    tide_signal = np.sin(tide_phase) + rng.normal(0, tide_noise_std)  # noised sinusoid representing the tide
    theta = (theta + rng.normal(0, theta_step, size=n_vectors)) % (2 * np.pi)
    phi += tide_amplitude * tide_signal  # ADD SINUSOIDAL BIAS
    phi = np.clip(phi + rng.normal(0, phi_step, size=n_vectors), 0, np.pi)
    # decay magnitude with actual depth (vector_z_positions), not loop index:
    # z=0 (surface, appended last) keeps the full base_magnitude; z=total_bathymetry (deepest) decays to ~0
    depth_fraction = vector_z_positions / total_bathymetry
    magnitude = base_magnitude * (1 - np.log(depth_fraction)) + rng.normal(0, magnitude_fluct, size=n_vectors)
    magnitude = np.clip(magnitude, 0, None)


# create a graphical representation of the stacked vectors
fig = plt.figure()
ax = fig.add_subplot(projection="3d")
ax.set_xlim(x_coord - total_bathymetry / 2, x_coord + total_bathymetry / 2)
ax.set_ylim(y_coord - total_bathymetry / 2, y_coord + total_bathymetry / 2)
ax.set_zlim(0, total_bathymetry)
ax.invert_zaxis()  # surface (z=0) at the top, bathymetry (z=100) at the bottom
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("depth")

quiver_artist = [None]  # mutable holder so update() can remove/replace the Line3DCollection


def draw_vectors():
    if quiver_artist[0] is not None:
        quiver_artist[0].remove()
    dx, dy, dz = spherical_to_cartesian(theta, phi, magnitude)
    quiver_artist[0] = ax.quiver(
        tails[:, 0], tails[:, 1], tails[:, 2],
        dx, dy, dz,
        color="tab:blue",
    )


def update(frame):
    step_state(frame)
    draw_vectors() # add another updated item for the tide (sin) value
    return quiver_artist


draw_vectors()
anim = FuncAnimation(fig, update, interval=200, blit=False, cache_frame_data=False)
plt.show()

# TIDAL APPROXIMATE - in actuality the vector magnitude will decrease with vertical distance from the surface, and the vector direction 
# will be biased by a sinusoidal tide


