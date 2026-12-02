import numpy as np


def setA(n_x, n_y):

    N = 2**(n_x + n_y)

    # Construction de la matrice A
    M = np.random.default_rng(42).standard_normal((N, N))

    A = M.T @ M + np.eye(N)

    return A
