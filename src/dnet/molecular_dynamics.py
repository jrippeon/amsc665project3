import numpy as np

N= 7

def pairwise_distances(x):
    '''
    Return an (..., N, N) array of pairwise distances, given input x of shape (..., 2N)
    '''
    X,Y= x[..., :N], x[..., N:]
    # pairwise distances
    dx= X[..., :, None] - X[..., None, :]
    dy= Y[..., :, None] - Y[..., None, :]

    return dx, dy

def V_and_dV(x):
    '''
    Potential energy function (and derivative) of 7 atoms in Lennard-Jones pair potential

    INPUT:
    x = [x_1, ..., x_7, y_1, ..., y_7], of shape (14,)

    OUTPUT:
    V scalar
    dV of shape (14,)
    '''

    dx, dy= pairwise_distances(x)
    r2= dx**2 + dy**2

    # this will fix the divide by zeros on the diagonal
    idx= np.arange(N)
    r2[..., idx, idx]= np.inf
    # np.fill_diagonal(r2, np.inf)
    ir6= (r2**-3)

    ## potential

    # triu(..., 1) only sums the things above the first diagonal, i.e. with j > i
    V= 4 * np.sum(np.triu(ir6**2 - ir6, 1), axis=(-1, -2))

    ## gradient

    c= 4 * (-12 * ir6**2 + 6 * ir6) / r2


    gx= np.sum(c * dx, axis=-1)
    gy= np.sum(c * dy, axis=-1)

    dV= np.concatenate([gx, gy], axis=-1)
    return V, dV

# def V(x):
#     '''
#     Just the potential energy function
#     '''
#     dx, dy= pairwise_distances(x)
#     r2= dx**2 + dy**2
#     ir6= r2**-3

def sorted_coord_numbers(x):
    '''
    Return the coordination numbers in sorted order
    '''
    dx, dy= pairwise_distances(x)
    r2= dx**2 + dy**2
    summand= 1 / (1 + r2**4 / (1.5**8)) # algebrically simplified to remove singularity
    idx= np.arange(N)
    summand[..., idx, idx]= 0 # we don't sum over the diagonal elements
    c= summand.sum(axis=-1)
    c.sort(axis=-1)
    return c



def euler_maruyama_step(x, dt, beta, rng, N_steps=1):
    '''
    Steps of the overdamped Langevin system with inverse temp beta
    '''
    for _ in range(N_steps):
        V, dV= V_and_dV(x)
        x= x - dV * dt + np.sqrt(2 * dt / beta) * rng.standard_normal(2*N)
    return x

def recenter(x):
    x_new= x.reshape(2, N)
    x_center= x_new.mean(axis=1)
    x_new -= x_center[:, None]
    return x_new.reshape(2*N)

def wraparound(x, size):
    x_new= x + size
    x_new= np.mod(x_new, 2*size)
    x_new -= size
    return x_new