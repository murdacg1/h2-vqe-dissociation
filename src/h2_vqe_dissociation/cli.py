import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from qiskit.primitives import StatevectorEstimator
from qiskit_algorithms import VQE, NumPyMinimumEigensolver
from qiskit_algorithms.optimizers import SLSQP
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import ParityMapper
from qiskit_nature.units import DistanceUnit


def compute_dissociation_curve(distances: np.ndarray, basis: str = "sto-3g"):
    """Compute RHF, VQE (UCCSD), and Exact FCI energies across H-H distances."""
    rhf_energies = []
    vqe_energies = []
    exact_energies = []

    estimator = StatevectorEstimator()
    optimizer = SLSQP(maxiter=100)
    exact_solver = NumPyMinimumEigensolver()

    print(f"{'R (A)':>6} | {'RHF (Ha)':>14} | {'VQE (Ha)':>14} | {'Exact FCI (Ha)':>14}")
    print("-" * 58)

    for r in distances:
        driver = PySCFDriver(
            atom=f"H 0.0 0.0 0.0; H 0.0 0.0 {r}",
            basis=basis,
            charge=0,
            spin=0,
            unit=DistanceUnit.ANGSTROM,
        )
        problem = driver.run()
        rhf_e = float(problem.reference_energy)
        rhf_energies.append(rhf_e)

        # ParityMapper with num_particles tapers 2 qubits via Z2 symmetry
        mapper = ParityMapper(num_particles=problem.num_particles)
        qubit_op = mapper.map(problem.hamiltonian.second_q_op())

        hf_state = HartreeFock(
            num_spatial_orbitals=problem.num_spatial_orbitals,
            num_particles=problem.num_particles,
            qubit_mapper=mapper,
        )
        ansatz = UCCSD(
            num_spatial_orbitals=problem.num_spatial_orbitals,
            num_particles=problem.num_particles,
            qubit_mapper=mapper,
            initial_state=hf_state,
        )

        vqe = VQE(estimator, ansatz, optimizer, initial_point=[0.0] * ansatz.num_parameters)
        vqe_e = float(problem.interpret(vqe.compute_minimum_eigenvalue(qubit_op)).total_energies[0])
        exact_e = float(problem.interpret(exact_solver.compute_minimum_eigenvalue(qubit_op)).total_energies[0])

        vqe_energies.append(vqe_e)
        exact_energies.append(exact_e)

        print(f"{r:6.2f} | {rhf_e:14.8f} | {vqe_e:14.8f} | {exact_e:14.8f}")

    return np.array(rhf_energies), np.array(vqe_energies), np.array(exact_energies)


def plot_curve(
    distances: np.ndarray,
    rhf_energies: np.ndarray,
    vqe_energies: np.ndarray,
    exact_energies: np.ndarray,
    basis: str,
    output_path: Path,
    show: bool = True,
):
    """Plot and save the H2 dissociation curve."""
    plt.figure(figsize=(8, 5))
    plt.plot(distances, rhf_energies, "--", color="#d95f02", linewidth=2, label="Classical RHF (Single-Reference)")
    plt.plot(distances, exact_energies, "-", color="#1b9e77", linewidth=2.5, label=f"Exact FCI ({basis.upper()})")
    plt.plot(distances, vqe_energies, "o", color="#7570b3", markersize=6, label="Qiskit VQE (UCCSD, 2 Qubits)")

    min_idx = int(np.argmin(exact_energies))
    plt.axvline(distances[min_idx], color="gray", linestyle=":", alpha=0.7)
    plt.annotate(
        f"Equilibrium (~{distances[min_idx]:.2f} Å)",
        xy=(distances[min_idx], exact_energies[min_idx]),
        xytext=(distances[min_idx] + 0.35, exact_energies[min_idx] - 0.03),
        arrowprops=dict(arrowstyle="->", color="gray"),
    )

    plt.title(f"H₂ Dissociation Curve ({basis.upper()}): Classical RHF vs. Qiskit VQE", fontsize=13)
    plt.xlabel("Internuclear Distance R (Å)", fontsize=11)
    plt.ylabel("Total Energy (Hartree)", fontsize=11)
    plt.legend(frameon=True)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"\nSaved plot to {output_path.resolve()}")

    if show:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Compute and plot the H2 dissociation curve using Qiskit VQE.")
    parser.add_argument("--r-min", type=float, default=0.4, help="Minimum H-H distance in Angstroms (default: 0.4)")
    parser.add_argument("--r-max", type=float, default=3.0, help="Maximum H-H distance in Angstroms (default: 3.0)")
    parser.add_argument("--points", type=int, default=20, help="Number of grid points (default: 20)")
    parser.add_argument("--basis", type=str, default="sto-3g", help="PySCF basis set (default: sto-3g)")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("h2_dissociation_curve.png"),
        help="Output PNG path (default: h2_dissociation_curve.png)",
    )
    parser.add_argument("--no-show", action="store_true", help="Save figure without opening an interactive window")
    args = parser.parse_args()

    distances = np.linspace(args.r_min, args.r_max, args.points)
    rhf, vqe, exact = compute_dissociation_curve(distances, basis=args.basis)
    plot_curve(distances, rhf, vqe, exact, basis=args.basis, output_path=args.output, show=not args.no_show)


if __name__ == "__main__":
    main()
