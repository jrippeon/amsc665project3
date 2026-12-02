import numpy as np, scipy.sparse as sp
from scipy.spatial import KDTree

def knn(x, k):
    '''
    Returns the squared distances to and indices of the nearest neighbors of each point
    '''
    d, idx= KDTree(x).query(x, k=k)
    return d**2, idx

def dmap(d2, idx, epsilon, n_evecs=4, tol=0):
    n, k= idx.shape
    # row indices for building the sparse matrix
    row_indices= np.repeat(np.arange(n), k)
    # array formed as (data, (row, col))
    K= sp.csr_array((np.exp(-d2.ravel() / (2*epsilon)), (row_indices, idx.ravel())), shape=(n, n))
    # make symmetric
    K= (K + K.T) / 2

    rho= K.mean(axis=1)
    K_tilde= K @ sp.diags_array(1/rho)
    row_sums= K_tilde.sum(axis=1)
    P= sp.diags_array(1/row_sums) @ K_tilde

    lam, v= sp.linalg.eigs(P, k=n_evecs, which='LR', tol=tol)
    # this should be purely real, but we'll make sure
    lam= lam.real
    v= v.real

    # sort the eigenvalues 
    order= np.argsort(lam)[::-1]
    lam, v= lam[order], v[:, order]

    return lam, v

def dmap2(d2, idx, epsilon, n_evecs=4, tol=0):
    n, k = idx.shape
    rows = np.repeat(np.arange(n), k)
    K = sp.csr_array((np.exp(-d2.ravel()/(2*epsilon)), (rows, idx.ravel())), shape=(n, n))
    K = K.maximum(K.T)
    q = K.sum(axis=1)                                     # plain 1D ndarray now
    Kt = sp.diags_array(1/q) @ K @ sp.diags_array(1/q)
    s = Kt.sum(axis=1)
    S = sp.diags_array(s**-0.5) @ Kt @ sp.diags_array(s**-0.5)
    print(f'starting eigendecomp')
    lam, v = sp.linalg.eigsh(S, k=n_evecs, which='LA', tol=tol)
    print(f'finished eigendecomp')
    order = np.argsort(lam)[::-1]
    lam, v = lam[order], v[:, order]
    r = v / np.sqrt(s)[:, None]
    return lam, r / r[0, 0]

# I was running out of memory so I had Claude make one that wouldn't break 
def dmap_lean(d2, idx, epsilon, n_evecs=4, dtype=np.float32, cutoff=1e-8, tol=1e-6):
    n, k = idx.shape
    w = np.exp(-np.asarray(d2, dtype=dtype) / (2*epsilon)).ravel()
    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    cols = np.asarray(idx, dtype=np.int32).ravel()
    keep = w > cutoff                          # drop weights that are numerically zero
    w, rows, cols = w[keep] / 2, rows[keep], cols[keep]
    # (K + K.T)/2 in one step: duplicate (i, j) entries are summed on conversion
    K = sp.coo_array((np.concatenate([w, w]),
                      (np.concatenate([rows, cols]), np.concatenate([cols, rows]))),
                     shape=(n, n)).tocsr()
    del w, rows, cols, keep
    rho = K.sum(axis=1) / n
    K.data /= rho[K.indices]                   # right-normalize in place: column j / rho_j
    s = K.sum(axis=1)
    K.data /= np.repeat(s, np.diff(K.indptr))  # row-normalize in place: K is now P
    lam, v = sp.linalg.eigs(K, k=n_evecs, which='LR', tol=tol)
    ...                                        # .real, sort, fix_signs as before
    return lam, v