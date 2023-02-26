import numba as nb
import numpy as np
from numba import njit, prange

# The usuall and the speedest way to multitask  
@njit(nb.float64[:, :](
    nb.float64[:, :], nb.float64[:], nb.float64, nb.float64), parallel=True)
def getAcc_numba(pos: nb.float64[:, :], mass: nb.float64[:],G: nb.float64, 
softening: nb.float64) -> nb.float64[:, :]:

    n=pos.shape[0]
    # positions r = [x,y,z] for all particles N
    x:nb.float64[:] = pos[:, 0]
    y:nb.float64[:] = pos[:, 1]
    z:nb.float64[:] = pos[:, 2]
    # accelerarion a = [ax,ay,az] init for all particles N x N
    ax:nb.float64[:, :] = np.empty((n, 1), dtype=np.float64)
    ay:nb.float64[:, :] = np.empty((n, 1), dtype=np.float64)
    az:nb.float64[:, :] = np.empty((n, 1), dtype=np.float64)
    # distsnces dpos = [dx,dy,dz] init for all particles N x N
    dx:nb.float64[:, :] = np.empty((n, n), dtype=np.float64)
    dy:nb.float64[:, :] = np.empty((n, n), dtype=np.float64)
    dz:nb.float64[:, :] = np.empty((n, n), dtype=np.float64)
    # inverse distsnces init N x N
    inv_r3:nb.float64[:, :] = np.empty((n, n), dtype=np.float64)
    # calculate the softening radius
    softening_vec:nb.float64[:] = np.full(n, softening)
    m_ones:nb.float64[:] = np.ones(n)

    # main paralleled loop
    for i in prange(n):
        # matrix that stores all pairwise particle separations: r_j - r_i
        dx[i,:] = x-x[i]*m_ones
        dy[i,:] = y-y[i]*m_ones
        dz[i,:] = z-z[i]*m_ones

        # matrix that stores 1/r^3 for all particle pairwise particle separations
        inv_r3[i,:] = np.sqrt(dx[i,:]**2 + dy[i,:]**2 + dz[i,:]**2 + softening_vec**2)**(-3)
        # Diogonal init
        inv_r3[i,i]=0.

        # calculate the acceleration components using broadcasting and parallelization
        ax[i] = G * np.sum(dx[i,:] * inv_r3[i,:] * mass)
        ay[i] = G * np.sum(dy[i,:] * inv_r3[i,:] * mass)
        az[i] = G * np.sum(dz[i,:] * inv_r3[i,:] * mass)

    return np.hstack((ax.reshape(n,1),ay.reshape(n,1),az.reshape(n,1)))


# The usuall and the speedest way to multitask  
@njit(nb.float64[:](
    nb.float64[:, :], nb.float64[:], nb.float64, nb.float64), parallel=True)
def getPE_numba(pos: nb.float64[:, :], mass: nb.float64[:],G: nb.float64, 
softening: nb.float64) -> nb.float64[:]:

    n=pos.shape[0]
    # positions r = [x,y,z] for all particles N
    x:nb.float64[:] = pos[:, 0]
    y:nb.float64[:] = pos[:, 1]
    z:nb.float64[:] = pos[:, 2]
    # distsnces dpos = [dx,dy,dz] init for all particles N x N
    dx:nb.float64[:, :] = np.empty((n, n), dtype=np.float64)
    dy:nb.float64[:, :] = np.empty((n, n), dtype=np.float64)
    dz:nb.float64[:, :] = np.empty((n, n), dtype=np.float64)
    # calculate the softening radius
    softening_vec:nb.float64[:] = np.full(n, softening)
    m_ones:nb.float64[:] = np.ones(n)
    # accelerarion a = [ax,ay,az] init for all particles N x N
    PE:nb.float64[:] = np.empty(n, dtype=np.float64)
    # inverse distsnces init N x N
    inv_r3:nb.float64[:, :] = np.empty((n, n), dtype=np.float64)
    # calculate the softening radius
    softening_vec:nb.float64[:] = np.full(n, softening)

    # main paralleled loop
    for i in prange(n):
        # matrix that stores all pairwise particle separations: r_j - r_i
        dx[i,:] = x-x[i]*m_ones
        dy[i,:] = y-y[i]*m_ones
        dz[i,:] = z-z[i]*m_ones
        
        # matrix that stores 1/r^3 for all particle pairwise particle separations
        inv_r3[i,:] = 1/np.sqrt((dx[i,:]**2 + dy[i,:]**2 + dz[i,:]**2 + softening_vec**2))
        # Diogonal init
        inv_r3[i,i]=0.

        # calculate the acceleration components using broadcasting and parallelization
        PE[i] = G * np.sum(mass[i]*inv_r3[i,:] * mass)

    return PE