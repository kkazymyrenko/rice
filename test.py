import matplotlib.pyplot as plt

from matrix import setA

n_x = 2
n_y = 2

n = n_x + n_y
N = 2**n

# Real symmetric positive definite matrix

rng = np.random.default_rng(123)

M = rng.standard_normal((N, N))

A = M.T @ M + np.eye(N)

# better option to create A inside a separate file
A = setA(n_x, n_y)

x_quantum, psi_opt, result, history = VQLS(
    A,
    n_x,
    n_y,
    reps=5,
    maxiter=2000
)

# Variational quantum solution

x_quantum, psi_opt, result, history = VQLS(
    A,
    n_x,
    n_y,
    reps=5,
    maxiter=2000
)

# Exact solution

b = np.kron(
    np.eye(1, 2**n_x, 0).flatten(),
    np.ones(2**n_y) / np.sqrt(2**n_y)
)

x_exact = np.linalg.solve(A, b)

# Exact minimum of the cost function

E_exact = -np.vdot(b, x_exact).real

# Comparison

print("Optimization success:", result.success)
print("Number of iterations:", result.nit)

print("Variational energy:", result.fun)
print("Exact energy:", E_exact)

print("Relative error:",
      np.linalg.norm(x_quantum - x_exact)
      / np.linalg.norm(x_exact))

print("Relative residual:",
      np.linalg.norm(A @ x_quantum - b)
      / np.linalg.norm(b))

# Fidelity

x_exact_normalized = x_exact / np.linalg.norm(x_exact)

fidelity = np.abs(
    np.vdot(x_exact_normalized, psi_opt)
)**2

print("Fidelity:", fidelity)

# Convergence

plt.plot(history, label="VQLS")
plt.axhline(E_exact, linestyle="--", label="Exact")

plt.xlabel("Iteration")
plt.ylabel("Cost function")
plt.legend()
plt.grid()
plt.show()

# Comparison of solution vectors

plt.plot(x_exact, "o-", label="Exact solution")
plt.plot(x_quantum.real, "x--", label="VQLS solution")

plt.xlabel("Index")
plt.ylabel("Amplitude")
plt.legend()
plt.grid()
plt.show()
