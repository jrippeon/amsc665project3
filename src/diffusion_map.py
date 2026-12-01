import numpy as np
from scipy.spatial.distance import pdist

def dist_squared_matrix(x):
    '''
    Given x of shape (n, d), return (n, n) matrix of pairwise squared distances in the euclidian norm
    '''

    d= x[:, None, :] - x[None, :, :]
    return (d**2).sum(axis=-1)

def kernel_knn(x, epsilon, k):
    ker= np.exp(-dist_squared_matrix(x) / (2 * epsilon))