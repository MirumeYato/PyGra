"""
acc_calc_lib.py

This module provides various implementations of gravitational acceleration computations 
for an N-body system. Each function demonstrates a different approach or level of 
optimization (e.g., pure Python/NumPy, Numba-accelerated, etc.).

Calculations of the acceleration of each body provided according to Newton's Law solution.

Functions
---------
get_acc_std(pos, mass, G, softening):
    A conventional, vectorized NumPy-based approach to compute N-body accelerations.
    
get_acc_numba(pos, mass, G, softening):
    The same calculation but JIT-compiled with Numba for potential speedup.
    
Examples
--------
>>> import numpy as np
>>> from debug.acc_calc_lib.py import get_acc_std
>>> positions = np.random.rand(10,3)
>>> masses = np.random.rand(10)
>>> G = 1.0
>>> softening = 0.01
>>> accelerations = get_acc_std(positions, masses, G, softening)
>>> print(accelerations)
[[ ... ] 
 ...
 [ ... ]]
    
Notes
-----
- These functions assume the input arrays are correctly shaped.
- Softening is added to the squared distance to avoid singularities 
  (i.e. avoiding division by zero when r -> 0).
"""

from __future__ import annotations

import numpy as np

import numpy.typing as npt
from typing import Type, Union

#===============================#
# PreDefined types
FloatArray = npt.NDArray[np.float64]

#standart acceleration function
def get_acc_classic(
    pos: FloatArray, 
    mass: FloatArray, 
    G: np.float64, 
    softening: np.float64
) -> FloatArray:
    """
    NumPy-vectorized version or classic
    ----------

    Compute gravitational accelerations of each body due to all others.

    Parameters
    ----------
    pos : (N, 3) FloatArray
        Positions of N particles in 3D space.
    mass : (N, 1) FloatArray
        Masses of each particle.
    G : np.float64
        Gravitational constant.
    softening : np.float64
        Softening length for short-distance interactions.

    Returns
    -------
    acc : (N, 3) FloatArray
        Acceleration of each particle due to all others.
    """
    # positions r = [x,y,z] for all particles N 
    x = pos[:, 0:1]
    y = pos[:, 1:2]
    z = pos[:, 2:3]

    # matrix that stores all pairwise particle separations: r_j - r_i
    dx = x.T - x # Optimiztion: such operation optimazed very well
    dy = y.T - y
    dz = z.T - z

    # matrix that stores 1/r^3 for all particle pairwise particle separations
    #inv_r3 = ne.evaluate("dx*dx + dy*dy + dz*dz + softening*softening") # softening - for halo particles
    inv_r3 = dx*dx + dy*dy + dz*dz + softening*softening # softening - for halo particles
    #check your distance parameter (if it is too big, than there would be calculation problems)

    #inv_r3_coal=inv_r3[inv_r3==softening*softening]
    inv_r3_pos = inv_r3[inv_r3>0.0]
    # Optimiztion: most time spend here.
    inv_r3[inv_r3>0.0] = np.power(inv_r3_pos, (-1.5))

    ax = G * (dx * inv_r3) @ mass # Optimiztion: most time spend here.
    ay = G * (dy * inv_r3) @ mass
    az = G * (dz * inv_r3) @ mass
    
    # pack together the acceleration components
    # Optimiztion: most time spend here. Its easier not stack like this.
    acc = np.hstack((ax, ay, az))

    return acc

# Optimize some calculation and adding type annotations
def get_acc_opt(
    pos: FloatArray, 
    mass: FloatArray, 
    G: np.float64, 
    softening: np.float64
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
    """
    Optimized classic NumPy-vectorized version
    ----------

    Compute gravitational accelerations of each body due to all others.

    Parameters
    ----------
    pos : (N, 3) FloatArray
        Positions of N particles in 3D space.
    mass : (N, 1) FloatArray
        Masses of each particle.
    G : np.float64
        Gravitational constant.
    softening : np.float64
        Softening length for short-distance interactions.

    Returns
    -------
    ax, ay, az : tuple[FloatArray, FloatArray, FloatArray]
        Acceleration of each particle due to all others. Such way of return
        is faster. np.hstack - takes too much time, that is crutial in big simulations
    """
    n = pos.shape[0]
    # positions r = [x,y,z] for all particles N 
    x: FloatArray = pos[:, 0:1]
    y: FloatArray = pos[:, 1:2]
    z: FloatArray = pos[:, 2:3]

    # matrix that stores all pairwise particle separations: r_j - r_i
    dx: FloatArray = x.T - x
    dy: FloatArray = y.T - y
    dz: FloatArray = z.T - z

    # calculate the softening radius for each particle
    # Optimiztion: easier to operate with matrixes.
    softening_vec: FloatArray = np.full((n,n), softening)

    # matrix that stores 1/r^3 for all particle pairwise particle separations
    inv_r3: FloatArray = (dx**2 + dy**2 + dz**2 + softening_vec**2)**(-1.5)
    #It is better to zero initializate diogonal, but in not really needed 
    # (dx*inv_r3) - will do the same

    # 1.option: inv_r3-=np.diag(inv_r3)*np.diag(np.ones(n))
    # 2.option: inv_r3[dx**2 + dy**2 + dz**2 == 0.]=0.

    # calculate the acceleration components using broadcasting
    # Optimization: better than usual matrix prod.
    ax: FloatArray = G * np.sum(dx * inv_r3 * mass, axis = 1)[:, np.newaxis]
    ay: FloatArray = G * np.sum(dy * inv_r3 * mass, axis = 1)[:, np.newaxis]
    az: FloatArray = G * np.sum(dz * inv_r3 * mass, axis = 1)[:, np.newaxis]

    # pack together the acceleration components
    # Optimiztion: most time spend here. Its easier not stack like this.
    #a: FloatArray = np.hstack((ax, ay, az))

    return ax, ay, az

""" multitasc function optimization """

import numba as nb
from numba import njit, prange

@njit(
    nb.types.Tuple((nb.float64[:], nb.float64[:], nb.float64[:]))(
        nb.float64[:, :],  # pos
        nb.float64[:],     # mass
        nb.float64,        # G
        nb.float64         # softening
    ),
    parallel=True
)
def get_acc_nb_sym(
    pos: np.ndarray,
    mass: np.ndarray,
    G: np.float64,
    softening: np.float64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Multiflow CPU version with using symmetrization 
    ----------
    Compute the gravitational acceleration on each particle using a pairwise
    symmetrical approach, parallelized with Numba.

    Parameters
    ----------
    pos : (N, 3) FloatArray
        Positions of N particles in 3D space.
    mass : (N, 1) FloatArray
        Masses of each particle.
    G : np.float64
        Gravitational constant.
    softening : np.float64
        Softening length for short-distance interactions.

    Returns
    -------
    ax, ay, az : tuple[FloatArray, FloatArray, FloatArray]
        The x, y, and z components of the acceleration for each particle.
    """
    n = pos.shape[0]

    # Extract coordinates for all particles
    x = pos[:, 0]
    y = pos[:, 1]
    z = pos[:, 2]

    # Allocate arrays for acceleration
    ax = np.empty((n), dtype=np.float64)
    ay = np.empty((n), dtype=np.float64)
    az = np.empty((n), dtype=np.float64)

    # Allocate arrays for pairwise distances and inverse distances
    dx = np.empty((n, n), dtype=np.float64)
    dy = np.empty((n, n), dtype=np.float64)
    dz = np.empty((n, n), dtype=np.float64)
    inv_r3 = np.empty((n, n), dtype=np.float64)

    # calculate the softening radius
    softening_vec = np.full(n, softening)
    m_ones = np.ones(n)

    # Fill pairwise distances in the upper triangle and mirror them
    # to the lower triangle (symmetrization)
    for i in prange(n - 1):
        # Compute separations in x, y, z for the upper triangle
        dx[i, i + 1:] = x[i + 1:] - x[i] * m_ones[i + 1:]
        dy[i, i + 1:] = y[i + 1:] - y[i] * m_ones[i + 1:]
        dz[i, i + 1:] = z[i + 1:] - z[i] * m_ones[i + 1:]

        # Mirror them in the lower triangle
        dx[i + 1:, i] = -dx[i, i + 1:]
        dy[i + 1:, i] = -dy[i, i + 1:]
        dz[i + 1:, i] = -dz[i, i + 1:]

        # Diagonal element
        dx[i, i] = 0.0
        dy[i, i] = 0.0
        dz[i, i] = 0.0

        # Compute inverse of distance^3 in the upper triangle
        inv_r3[i, i + 1:] = (dx[i, i + 1:]**2 + 
                             dy[i, i + 1:]**2 + 
                             dz[i, i + 1:]**2 +
                             softening_vec[i + 1:]**2) ** -1.5

        # Mirror inverse distances
        inv_r3[i + 1:, i] = inv_r3[i, i + 1:]
        inv_r3[i, i] = 0.0

    # Final diagonal element (for the nth particle)
    dx[n - 1, n - 1] = 0.0
    dy[n - 1, n - 1] = 0.0
    dz[n - 1, n - 1] = 0.0
    inv_r3[n - 1, n - 1] = 0.0

    # Compute acceleration components via matrix multiplication
    ax = G * np.dot((dx * inv_r3), mass)
    ay = G * np.dot((dy * inv_r3), mass)
    az = G * np.dot((dz * inv_r3), mass)

    return ax, ay, az

@njit(
    nb.types.Tuple((nb.float64[:, :], nb.float64[:, :], nb.float64[:, :]))(
        nb.float64[:, :],  # pos
        nb.float64[:],     # mass
        nb.float64,        # G
        nb.float64         # softening
    ),
    parallel=True
)
def get_acc_numba(
    pos: np.ndarray,
    mass: np.ndarray,
    G: np.float64,
    softening: np.float64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Classical Multiflow CPU version (the speedest way)
    ----------
    Compute the gravitational acceleration on each particle using a classical
    approach, parallelized with Numba.

    Parameters
    ----------
    pos : (N, 3) FloatArray
        Positions of N particles in 3D space.
    mass : (N, 1) FloatArray
        Masses of each particle.
    G : np.float64
        Gravitational constant.
    softening : np.float64
        Softening length for short-distance interactions.

    Returns
    -------
    ax, ay, az : tuple[FloatArray, FloatArray, FloatArray]
        The x, y, and z components of the acceleration for each particle.
    """
    n = pos.shape[0]

    # Extract coordinates for all particles
    x = pos[:, 0]
    y = pos[:, 1]
    z = pos[:, 2]

    # Allocate arrays for acceleration
    ax = np.empty((n, 1), dtype=np.float64)
    ay = np.empty((n, 1), dtype=np.float64)
    az = np.empty((n, 1), dtype=np.float64)

    # Allocate arrays for pairwise distances and inverse distances
    dx = np.empty((n, n), dtype=np.float64)
    dy = np.empty((n, n), dtype=np.float64)
    dz = np.empty((n, n), dtype=np.float64)
    inv_r3 = np.empty((n, n), dtype=np.float64)

    # calculate the softening radius
    softening_vec = np.full(n, softening)
    m_ones = np.ones(n)

    # Main paralleled loop
    for i in prange(n):
        # matrix that stores all pairwise particle separations: r_j - r_i
        dx[i, :] = x - x[i] * m_ones
        dy[i, :] = y - y[i] * m_ones
        dz[i, :] = z - z[i] * m_ones

        # matrix that stores 1/r^3 for all particle pairwise particle separations
        inv_r3[i, :] = (dx[i, :]**2 + 
                        dy[i, :]**2 + 
                        dz[i, :]**2 + 
                        softening_vec**2) ** -1.5
        
        # Diogonal init
        inv_r3[i, i] = 0.0

        # Сalculate the acceleration components using broadcasting and parallelization
        ax[i] = G * np.sum(dx[i, :] * inv_r3[i, :] * mass)
        ay[i] = G * np.sum(dy[i, :] * inv_r3[i, :] * mass)
        az[i] = G * np.sum(dz[i, :] * inv_r3[i, :] * mass)

    return ax, ay, az

# The optimized way to multitask with using symmetrization 
@njit(
    nb.types.Tuple((nb.float64[:], nb.float64[:], nb.float64[:]))(
        nb.float64[:, :],  # pos
        nb.float64[:],     # mass
        nb.float64,        # G
        nb.float64         # softening
    ),
    parallel=True
)
def get_acc_nb_sym_opt(
    pos: np.ndarray,
    mass: np.ndarray,
    G: np.float64,
    softening: np.float64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Optimized Multiflow CPU version with using symmetrization
    ----------
    Compute the gravitational acceleration on each particle using a pairwise
    symmetrical approach, parallelized with Numba.

    Parameters
    ----------
    pos : (N, 3) FloatArray
        Positions of N particles in 3D space.
    mass : (N, 1) FloatArray
        Masses of each particle.
    G : np.float64
        Gravitational constant.
    softening : np.float64
        Softening length for short-distance interactions.

    Returns
    -------
    ax, ay, az : tuple[FloatArray, FloatArray, FloatArray]
        The x, y, and z components of the acceleration for each particle.
    """
    n = pos.shape[0]

    # Extract coordinates for all particles
    x = pos[:, 0]
    y = pos[:, 1]
    z = pos[:, 2]

    # Allocate arrays for acceleration
    ax = np.empty((n), dtype=np.float64)
    ay = np.empty((n), dtype=np.float64)
    az = np.empty((n), dtype=np.float64)

    # Allocate arrays for pairwise distances and inverse distances
    dx = np.zeros((n, n), dtype=np.float64) # Optimization: 
    dy = np.zeros((n, n), dtype=np.float64) # less rows of code, but more time
    dz = np.zeros((n, n), dtype=np.float64)
    inv_r3_up_triangle = np.zeros((n, n), dtype=np.float64)

    # calculate the softening radius
    softening_vec = np.full(n, softening)
    m_ones = np.ones(n)

    # Fill pairwise distances in the upper triangle and mirror them
    # to the lower triangle (symmetrization)
    for i in prange(n - 1):
        # Compute separations in x, y, z for the upper triangle
        dx[i, i + 1:] = x[i + 1:] - x[i] * m_ones[i + 1:]
        dy[i, i + 1:] = y[i + 1:] - y[i] * m_ones[i + 1:]
        dz[i, i + 1:] = z[i + 1:] - z[i] * m_ones[i + 1:]

        # matrix that stores 1/r^3 for all particle pairwise particle separations
        inv_r3_up_triangle[i, i + 1:] = (dx[i, i + 1:]**2 + 
                                         dy[i, i + 1:]**2 + 
                                         dz[i, i + 1:]**2 + 
                                         softening_vec[i + 1:]**2) ** -1.5
        
    # Get symmetric matrix due to sum them (transpose makes lower triangle from upper triangle)
    inv_r3 = inv_r3_up_triangle + inv_r3_up_triangle.T

    # calculate the acceleration components using numpy matrix prod
    ax = G * np.dot(((dx - dx.T) * inv_r3), mass) # Optimization:
    ay = G * np.dot(((dy - dy.T) * inv_r3), mass) # dx-dx.T is symmetrization optimization
    az = G * np.dot(((dz - dz.T) * inv_r3), mass)

    return ax, ay, az

"""
    GPU approuch to multiflow acceleration calculation
"""

import torch
    
def get_acc_torch2(pos, mass, G, softening, device='cuda'):
    """
    Computes the O(N^2) gravitational acceleration of each body,
    using PyTorch for vectorized pairwise interactions.

    Parameters
    ----------
    pos : (N, 3) array
        Positions of N particles in 3D space.
    mass : (N, 1) array
        Masses of each particle.
    G : np.float64
        Gravitational constant.
    softening : np.float64
        Softening length for short-distance interactions.

    Returns
    -------
    (ax, ay, az) each of shape (N,)


    Usage
    -------
    >>> import torch

    >>> # Convert to tensors on the chosen device
    >>> pos_t = torch.tensor(pos, dtype=torch.float64, device=device)
    >>> mass_t = torch.tensor(mass, dtype=torch.float64, device=device)

    >>> ax, ay, az = get_acc_torch2(pos_t, mass_t, G, softening)
    
    >>> # Optionally move back to CPU numpy arrays:
    >>> ax_cpu = ax.cpu().numpy()
    >>> ay_cpu = ay.cpu().numpy()
    >>> az_cpu = az.cpu().numpy()
    """

    # Shape: (N, N, 3)
    diff = pos.unsqueeze(0) - pos.unsqueeze(1)

    # r^2 + softening^2, shape (N, N)
    dist_sq = diff.square().sum(dim=2)
    dist_sq.add_(softening**2)  # in-place add

    # Now dist_sq = (r^2 + soft^2). We want 1 / r^3 = dist_sq^(-1.5)
    dist_sq.pow_(-1.5)

    # Avoid infinite self-acceleration: fill diagonal with 0
    dist_sq.fill_diagonal_(0.0)

    # Expand to (N, N, 1) so multiplication w/ diff is broadcasted along last dim
    inv_r3_3d = dist_sq.unsqueeze(2)  # (N, N, 1)
    mass_3d = mass.unsqueeze(0).unsqueeze(2)  # (1, N, 1)

    # Multiply each vector difference by (mass_j / r^3), sum over j
    # shape: (N, N, 3) → sum over dimension=1 → (N, 3)
    acc = diff * inv_r3_3d * mass_3d
    acc = acc.sum(dim=1)
    acc.mul_(G)

    # Return as separate x,y,z components (N,) each
    return acc[:, 0], acc[:, 1], acc[:, 2]

def get_acc_torch(pos, mass, G, softening, device='cuda'):
    """
    Compute gravitational acceleration of each body using PyTorch.
    Moves data to GPU if available and uses vectorized pairwise operations.

    Parameters
    ----------
    pos : (N, 3) array
        Positions of N particles in 3D space.
    mass : (N, 1) array
        Masses of each particle.
    G : np.float64
        Gravitational constant.
    softening : np.float64
        Softening length for short-distance interactions.

    Returns
    -------
    (ax, ay, az) each of shape (N,)


    Usage
    -------
    >>> import torch

    >>> # Convert to tensors on the chosen device
    >>> pos_t = torch.tensor(pos, dtype=torch.float64, device=device)
    >>> mass_t = torch.tensor(mass, dtype=torch.float64, device=device)

    >>> ax, ay, az = get_acc_torch(pos_t, mass_t, G, softening)
    
    >>> # Optionally move back to CPU numpy arrays:
    >>> ax_cpu = ax.cpu().numpy()
    >>> ay_cpu = ay.cpu().numpy()
    >>> az_cpu = az.cpu().numpy()
    """
    # Expand to (N, N, 3) for pairwise differences
    # pos_t[:, None, :] -> (N, 1, 3)
    # pos_t[None, :, :] -> (1, N, 3)
    # difference -> (N, N, 3)
    diff = pos[None, :, :] - pos[:, None, :]
    
    # Squared distances + softening^2, shape (N, N)
    dist_sq = (diff**2).sum(dim=2) + softening**2
    inv_r3 = dist_sq.pow(-1.5)  # (N, N)

    # For j == i, distance=0. We set inv_r3=0 to avoid inf
    # A quick way is to fill diagonal with zeros:
    diag_idx = torch.arange(dist_sq.shape[0], device=device)
    inv_r3[diag_idx, diag_idx] = 0.0

    # Multiply each row by mass_j, shape (N, N)
    # (Because diff[:,:,0] is (N, N), mass_t is (N,) -> broadcast to (1, N))
    # We sum across dimension=1 (which is j).
    ax = G * (diff[:, :, 0] * inv_r3 * mass).sum(dim=1)
    ay = G * (diff[:, :, 1] * inv_r3 * mass).sum(dim=1)
    az = G * (diff[:, :, 2] * inv_r3 * mass).sum(dim=1)

    # Return tensored acc
    return ax, ay, az

from numba import cuda

@cuda.jit
def get_acc_kernel(pos, mass, G, softening, ax, ay, az):
    """
    Compute gravitational acceleration on each particle, naive O(N^2) approach.
    pos: (N, 3) array of positions
    mass: (N,) array of masses
    ax, ay, az: (N,) arrays for acceleration results
    """

    i = cuda.grid(1)  # 1D mapping from block+thread to index
    n = pos.shape[0]
    if i < n:
        # Coordinates for particle i
        xi = pos[i, 0]
        yi = pos[i, 1]
        zi = pos[i, 2]
        
        # Temporary accumulators for ax, ay, az
        ax_i = 0.0
        ay_i = 0.0
        az_i = 0.0
        
        # Loop over all other particles
        for j in range(n):
            if j != i:
                dx = pos[j, 0] - xi
                dy = pos[j, 1] - yi
                dz = pos[j, 2] - zi
                r2 = dx * dx + dy * dy + dz * dz + softening * softening
                inv_r3 = 1.0 / (r2 ** 1.5)
                
                # Accumulate
                m_j = mass[j]
                ax_i += dx * inv_r3 * m_j
                ay_i += dy * inv_r3 * m_j
                az_i += dz * inv_r3 * m_j
        
        # Multiply by G
        ax[i] = G * ax_i
        ay[i] = G * ay_i
        az[i] = G * az_i

def get_acc_numba_gpu(pos, mass, G, softening):
    # Convert input to numpy arrays if not already
    pos = np.asarray(pos, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)

    n = pos.shape[0]

    # Allocate device arrays
    d_pos = cuda.to_device(pos)
    d_mass = cuda.to_device(mass)

    d_ax = cuda.device_array(n, dtype=np.float64)
    d_ay = cuda.device_array(n, dtype=np.float64)
    d_az = cuda.device_array(n, dtype=np.float64)

    # Choose a block and grid size. For example, 256 threads per block
    threads_per_block = 256
    blocks = (n + threads_per_block - 1) // threads_per_block

    # Launch kernel
    get_acc_kernel[blocks, threads_per_block](d_pos, d_mass, G, softening, d_ax, d_ay, d_az)

    # Copy result back to host
    ax = d_ax.copy_to_host()
    ay = d_ay.copy_to_host()
    az = d_az.copy_to_host()

    # Return Nx1 shape to match your original code
    return ax.reshape(n, 1), ay.reshape(n, 1), az.reshape(n, 1)

"""
    There are ways to write this function in C or C++ and than call it in python,
    but actually this way is bad. Reason is translation of
    data from C to python. We provided the example of usage of this method below
"""

# Python function for distanve matrix calculation 
# it is mach slower than another ways 
# especially x.T-x is faster in 10 times

# njit and cfunc from numba do not do here any improve for speedup
#@cfunc(nb.float64[:,:](nb.float64[:]))

def m_dist(x):
    n = x.shape[0]
    dist_matrix = np.empty((n, n),dtype = np.float64) 
    # initialize distance matrix to a square of zeros
    for i in range(n):
        dist_matrix[i, i] = 0. 
        for j in range(i + 1, n):
            dist_matrix[i, j] = x[j] - x[i] 
            # for the symmetric part, no computation
            dist_matrix[j, i] = -dist_matrix[i, j]
    return dist_matrix

# Fast enough calculation but not faster than usual x.T-x
import ctypes
def m_dist_c(arr = [1.0, 2.0, 3.0]):
    n = arr.shape[0]
    # Load the shared library
    lib = ctypes.CDLL('./lib_math_func.so')

    # Define the argument and return types of the C function
    lib.m_dist.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    lib.m_dist.restype = ctypes.POINTER(ctypes.POINTER(ctypes.c_double))

    # Call the C function with the appropriate arguments
    c_arr = (ctypes.c_double * n)(*arr)
    result = lib.m_dist(c_arr, n)

    return result

# Transcription data from C to python
# Unfortunately can be optimized by numba    
def c_to_ndarray_std(res_c,n):
    res = np.empty((n, n),dtype = np.float64)
    for i in range(n):
        for j in range(i, n):
            res[i, j] = res_c[i][j]
            res[j, i] = res_c[j][i]
    return res 

# Transcription data from C to python
def c_to_ndarray_short(res_c,n):
    # Convert the result to a Python list
    return np.array([res_c[i][j] for i in range(n) for j in range(n)]).reshape(n, n)

