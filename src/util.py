import numpy as np

# some Claude-authored utility functions I was too lazy to do myself


def thin_by_grid(y, n_bins=100):
    '''y: (n, 3) embedding coordinates. Returns indices of points to keep.'''
    lo, hi = y.min(axis=0), y.max(axis=0)
    cells = np.floor((y - lo) / (hi - lo) * n_bins).clip(max=n_bins - 1).astype(int)
    _, keep = np.unique(cells, axis=0, return_index=True)
    return keep

def fix_signs(v):
    '''Flip each eigenvector (column) so its third moment is positive.'''
    s = np.sign(np.sum(v**3, axis=0))
    s[s == 0] = 1
    return v * s