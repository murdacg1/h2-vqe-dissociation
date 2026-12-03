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

HARTREE_TO_KJMOL = 2625.4996394799
HARTREE_TO_KCALMOL = 627.5094740631


def compute_monomer_energy(basis: str = "sto-3g") -> float:
    """Compute the exact ground-state energy of a single isolated H atom in the chosen basis."""
    driver = PySCFDriver(
        atom="H 0.0 0.0 0.0",
        basis=basis,
        charge=0,
        spin=1,  # 1 unpaired electron (doublet)
        unit=DistanceUnit.ANGSTROM,
    )
    problem = driver.run()
    # For a 1-electron system, ROHF/UHF reference energy is exact in the given basis
    return float(problem.reference_energy)


def compute_dissociation_curve(distances: np.ndarray, basis: str = "sto-3g"):
    """Compute RHF, VQE (UCCSD), Exact FCI total energies, and interaction energies."""
    rhf_energies = []
    vqe_energies = []
    exact_energies = []

    e_monomer = compute_monomer_energy(basis=basis)
    e_separated = 2.0 * e_monomer

    estimator = StatevectorEstimator()
    optimizer = SLSQP(maxiter=100)
    exact_solver = NumPyMinimumEigensolver()

    print(f"Isolated monomer reference: 2 * E(H) = {e_separated:.8f} Ha ({basis.upper()})\n")
    header = (
        f"{'R (A)':>6} | {'RHF (Ha)':>12} | {'VQE (Ha)':>12} | {'FCI (Ha)':>12} | "
        f"{'dE_int (Ha)':>12} | {'dE (kJ/mol)':>12} | {'dE (kcal/mol)':>13}"
    )
    print(header)
    print("-" * len(header))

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
        exact_e = float(
            problem.interpret(exact_solver.compute_minimum_eigenvalue(qubit_op)).total_energies[0]
        )

        de_ha = vqe_e - e_separated
        de_kj = de_ha * HARTREE_TO_KJMOL
        de_kcal = de_ha * HARTREE_TO_KCALMOL

        vqe_energies.append(vqe_e)
        exact_energies.append(exact_e)

        print(
            f"{r:6.2f} | {rhf_e:12.8f} | {vqe_e:12.8f} | {exact_e:12.8f} | "
            f"{de_ha:12.8f} | {de_kj:12.3f} | {de_kcal:13.3f}"
        )

    rhf_arr = np.array(rhf_energies)
    vqe_arr = np.array(vqe_energies)
    exact_arr = np.array(exact_energies)

    interaction_dict = {
        "e_monomer_ha": e_monomer,
        "rhf_ha": rhf_arr - e_separated,
        "vqe_ha": vqe_arr - e_separated,
        "exact_ha": exact_arr - e_separated,
        "rhf_kjmol": (rhf_arr - e_separated) * HARTREE_TO_KJMOL,
        "vqe_kjmol": (vqe_arr - e_separated) * HARTREE_TO_KJMOL,
        "exact_kjmol": (exact_arr - e_separated) * HARTREE_TO_KJMOL,
        "rhf_kcalmol": (rhf_arr - e_separated) * HARTREE_TO_KCALMOL,
        "vqe_kcalmol": (vqe_arr - e_separated) * HARTREE_TO_KCALMOL,
        "exact_kcalmol": (exact_arr - e_separated) * HARTREE_TO_KCALMOL,
    }

    min_idx = int(np.argmin(interaction_dict["vqe_kjmol"]))
    print(
        f"\nEquilibrium well depth (VQE): "
        f"{interaction_dict['vqe_kjmol'][min_idx]:.2f} kJ/mol | "
        f"{interaction_dict['vqe_kcalmol'][min_idx]:.2f} kcal/mol "
        f"({interaction_dict['vqe_ha'][min_idx]:.6f} Ha) at R = {distances[min_idx]:.3f} A"
    )

    return rhf_arr, vqe_arr, exact_arr, interaction_dict


def plot_curve(
    distances: np.ndarray,
    rhf_energies: np.ndarray,
    vqe_energies: np.ndarray,
    exact_energies: np.ndarray,
    interaction: dict,
    basis: str,
    output_path: Path,
    units: str = "kjmol",
    show: bool = True,
):
    """Plot total energy and interaction energy in the selected unit system."""
    unit_label = "kJ/mol" if units == "kjmol" else "kcal/mol"
    rhf_int = interaction[f"rhf_{units}"]
    exact_int = interaction[f"exact_{units}"]
    vqe_int = interaction[f"vqe_{units}"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8.5), sharex=True)

    # Panel 1: Total Energy (Hartree)
    ax1.plot(distances, rhf_energies, "--", color="#d95f02", linewidth=2, label="Classical RHF")
    ax1.plot(
        distances, exact_energies, "-", color="#1b9e77", linewidth=2.5, label=f"Exact FCI ({basis.upper()})"
    )
    ax1.plot(distances, vqe_energies, "o", color="#7570b3", markersize=5.5, label="Qiskit VQE (UCCSD)")
    ax1.axhline(
        2.0 * interaction["e_monomer_ha"], color="black", linestyle=":", alpha=0.6, label="2 × E(H) Limit"
    )

    min_idx = int(np.argmin(exact_energies))
    ax1.axvline(distances[min_idx], color="gray", linestyle=":", alpha=0.6)
    ax1.set_ylabel("Total Energy (Hartree)", fontsize=11)
    ax1.set_title(f"H₂ Dissociation & Interaction Energy ({basis.upper()})", fontsize=13)
    ax1.legend(frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Interaction Energy dE_int = E(H2) - 2E(H)
    ax2.plot(distances, rhf_int, "--", color="#d95f02", linewidth=2, label="Classical RHF ΔE_int")
    ax2.plot(distances, exact_int, "-", color="#1b9e77", linewidth=2.5, label="Exact FCI ΔE_int")
    ax2.plot(distances, vqe_int, "o", color="#7570b3", markersize=5.5, label="Qiskit VQE ΔE_int")
    ax2.axhline(0.0, color="black", linestyle="-", linewidth=0.9, alpha=0.6)
    ax2.axvline(distances[min_idx], color="gray", linestyle=":", alpha=0.6)

    well_depth = vqe_int[min_idx]
    offset_y = 40.0 if units == "kjmol" else 10.0
    ax2.annotate(
        f"Well depth: {well_depth:.1f} {unit_label}\n(R ≈ {distances[min_idx]:.2f} Å)",
        xy=(distances[min_idx], well_depth),
        xytext=(distances[min_idx] + 0.45, well_depth + offset_y),
        arrowprops=dict(arrowstyle="->", color="gray"),
    )

    ax2.set_xlabel("Internuclear Distance R (Å)", fontsize=11)
    ax2.set_ylabel(f"Interaction Energy ΔE_int ({unit_label})", fontsize=11)
    ax2.legend(frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Saved plot to {output_path.resolve()}")

    if show:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Compute and plot H2 dissociation and interaction energies.")
    parser.add_argument(
        "--r-min", type=float, default=0.4, help="Minimum H-H distance in Angstroms (default: 0.4)"
    )
    parser.add_argument(
        "--r-max", type=float, default=3.0, help="Maximum H-H distance in Angstroms (default: 3.0)"
    )
    parser.add_argument("--points", type=int, default=20, help="Number of grid points (default: 20)")
    parser.add_argument("--basis", type=str, default="sto-3g", help="PySCF basis set (default: sto-3g)")
    parser.add_argument(
        "--units",
        type=str,
        choices=["kjmol", "kcalmol"],
        default="kjmol",
        help="Plot units for interaction energy: 'kjmol' or 'kcalmol' (default: kjmol)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("h2_dissociation_curve.png"),
        help="Output PNG path (default: h2_dissociation_curve.png)",
    )
    parser.add_argument(
        "--no-show", action="store_true", help="Save figure without opening an interactive window"
    )
    args = parser.parse_args()

    distances = np.linspace(args.r_min, args.r_max, args.points)
    rhf, vqe, exact, interaction = compute_dissociation_curve(distances, basis=args.basis)
    plot_curve(
        distances=distances,
        rhf_energies=rhf,
        vqe_energies=vqe,
        exact_energies=exact,
        interaction=interaction,
        basis=args.basis,
        output_path=args.output,
        units=args.units,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
