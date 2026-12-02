import numpy as np

from matrix import setA
from vqls import VQLS

n_x = 2
n_y = 3

A = setA(n_x, n_y)

x_quantum, psi_opt, result, history = VQLS(
    A, n_x, n_y, reps=5
)

print("Energy:", result.fun)
print("Solution:", x_quantum)
