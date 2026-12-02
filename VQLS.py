import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import real_amplitudes
from qiskit.quantum_info import Statevector

from scipy.optimize import minimize


def VQLS(AA, n_x, n_y, reps=3, maxiter=1000, seed=42):

    n = n_x + n_y
    N = 2**n

    AA = np.asarray(A)

    assert AA.shape == (N, N)
    assert np.allclose(AA, AA.conj().T)
    assert np.allclose(AA.imag, 0), "Real matrix required"

    # --------------------------------------------------
    # 1. Preparation of |b>
    # --------------------------------------------------

    b_circuit = QuantumCircuit(n)

    for q in range(n_y):
        b_circuit.h(q)

    b = Statevector.from_instruction(b_circuit).data

    # --------------------------------------------------
    # 2. Variational ansatz |psi(theta)>
    # --------------------------------------------------

    ansatz = real_amplitudes(
        num_qubits=n,
        reps=reps,
        entanglement="linear"
    )

    n_params = ansatz.num_parameters

    def get_state(theta):

        circuit = ansatz.assign_parameters(theta)

        psi = Statevector.from_instruction(circuit).data

        return psi

    # --------------------------------------------------
    # 3. Cost function
    # --------------------------------------------------

    def cost(theta):

        psi = get_state(theta)

        overlap = np.real(np.vdot(b, psi))

        expectation = np.real(np.vdot(psi, A @ psi))

        E = -overlap**2 / expectation / 2.

        return E

    # --------------------------------------------------
    # 4. Classical optimization
    # --------------------------------------------------

    rng = np.random.default_rng(seed)

    theta_0 = rng.uniform(-np.pi, np.pi, n_params)

    history = [cost(theta_0)]

    def callback(theta):
        history.append(cost(theta))

    result = minimize(
        cost,
        theta_0,
        method="BFGS",
        callback=callback,
        options={
            "maxiter": maxiter,
            "gtol": 1e-8
        }
    )

    # --------------------------------------------------
    # 5. Optimal quantum state
    # --------------------------------------------------

    theta_opt = result.x

    psi_opt = get_state(theta_opt)

    # --------------------------------------------------
    # 6. Reconstruction of the non-normalized solution
    # --------------------------------------------------

    overlap = np.real(np.vdot(b, psi_opt))

    expectation = np.real(np.vdot(psi_opt, A @ psi_opt))

    alpha = overlap / expectation

    x_quantum = alpha * psi_opt

    return x_quantum, psi_opt, result, history
