import numpy as np

nx = 2001 # Number of spatial points
t_max = 1.0 # Total simulation time
nu = 0.01 / np.pi # Viscosity

x = np.linspace(-1.0, 1.0, nx) # The spatial grid
dx = x[1] - x[0] # Step size

# Safe time step (CFL condition)
dt_conv = dx / 1.0
dt_diff = 0.5 * (dx ** 2) / nu
dt = min(dt_conv,dt_diff) * 0.4 
nt = int(round(t_max / dt))
dt = t_max / nt

# Initial wave at t = 0
u = -np.sin(np.pi * x)
u[0] = 0.0
u[-1] = 0.0

history = [u.copy()]

for _ in range(nt):

    u_next = np.zeros_like(u)

    # First derivative (slope): look left if flowing right, look right if flowing left
    du_dx = np.where(
        u[1:-1] >= 0,
        (u[1:-1] - u[:-2]) / dx,
        (u[2:] - u[1:-1]) / dx
    )
    
    # Second derivative (curvature): compares each point to both neighbors
    d2u_dx2 = (u[2:] - 2 * u[1:-1] + u[:-2]) / (dx ** 2)
    
    # Burgers' equation update for all middle points
    u_next[1:-1] = u[1:-1] + dt * (nu * d2u_dx2 - u[1:-1] * du_dx)
    
    # Lock the two walls at zero
    u_next[0] = 0.0
    u_next[-1] = 0.0
    
    u = u_next # Move to the new time step
    history.append(u.copy()) # Save a snapshot of this step

U = np.array(history) # Convert list of frames into a 2D grid (time x space)
t_array = np.linspace(0.0, t_max, nt + 1) # Matching array of time values

np.savez("data/ground_truth.npz", u=U, x=x, t=t_array) # Save answer key to disk

print(f"Final U shape = {U.shape}, any NaN? {np.isnan(U).any()}")
print("Saved data/ground_truth.npz successfully.")