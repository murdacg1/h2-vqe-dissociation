"""Quantum SAPT (SAPT(VQE)) prototype for the Helium dimer (He2) in aug-cc-pVDZ.

Solves a single correlated He monomer via Qiskit VQE to extract its correlated
1-RDM for first-order electrostatics and exchange, and adds second-order
dispersion and exchange-dispersion to resolve the attractive van der Waals well.
"""

import warnings

import numpy as np
from pyscf import gto, scf
from qiskit.primitives import StatevectorEstimator
from qiskit_algorithms import VQE
from qiskit_algorithms.optimizers import SLSQP
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import ParityMapper
from qiskit_nature.second_q.operators import FermionicOp
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
from qiskit_nature.units import DistanceUnit
from scipy.sparse import SparseEfficiencyWarning

warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)

HARTREE_TO_KJMOL = 2625.4996394799
ANGSTROM_TO_BOHR = 1.8897259886


def solve_monomer_vqe(atom_str: str, basis: str = "aug-cc-pvdz", active_orbitals: int = 5):
    """Run Qiskit VQE on a single He monomer and measure its correlated 1-RDM."""
    driver = PySCFDriver(atom=atom_str, basis=basis, charge=0, spin=0, unit=DistanceUnit.ANGSTROM)
    full_problem = driver.run()

    transformer = ActiveSpaceTransformer(num_electrons=2, num_spatial_orbitals=active_orbitals)
    problem = transformer.transform(full_problem)

    mapper = ParityMapper(num_particles=problem.num_particles)
    qubit_op = mapper.map(problem.hamiltonian.second_q_op())

    hf = HartreeFock(problem.num_spatial_orbitals, problem.num_particles, mapper)
    ansatz = UCCSD(problem.num_spatial_orbitals, problem.num_particles, mapper, initial_state=hf)

    estimator = StatevectorEstimator()
    vqe = VQE(estimator, ansatz, SLSQP(maxiter=100), initial_point=[0.0] * ansatz.num_parameters)
    vqe_result = vqe.compute_minimum_eigenvalue(qubit_op)
    opt_circuit = ansatz.assign_parameters(vqe_result.optimal_parameters)

    # Measure active-space spin-summed 1-RDM elements <a^\dagger_p a_q>
    n_act = problem.num_spatial_orbitals
    rdm1_act = np.zeros((n_act, n_act))
    for p in range(n_act):
        for q in range(p, n_act):
            ferm_op = FermionicOp(
                {f"+_{p} -_{q}": 1.0, f"+_{p + n_act} -_{q + n_act}": 1.0},
                num_spin_orbitals=2 * n_act,
            )
            pauli_obs = mapper.map(ferm_op)
            val = float(estimator.run([(opt_circuit, pauli_obs)]).result()[0].data.evs)
            rdm1_act[p, q] = rdm1_act[q, p] = val

    mol = gto.M(atom=atom_str, basis=basis, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run()
    c_act = mf.mo_coeff[:, :n_act]
    rdm1_ao = c_act @ rdm1_act @ c_act.T
    return mol, mf, rdm1_ao, qubit_op.num_qubits


def compute_sapt_he2(distance_angstrom: float, mol_a, mf_a, rdm1_a, basis: str = "aug-cc-pvdz"):
    """Compute E_elst^(1), E_exch^(1), E_disp^(20), and E_exch-disp^(20) for He2."""
    mol_b = gto.M(atom=f"He 0.0 0.0 {distance_angstrom}", basis=basis, unit="Angstrom", verbose=0)
    mf_b = scf.RHF(mol_b).run()
    rdm1_b = rdm1_a.copy()

    dimer = gto.M(
        atom=f"He 0.0 0.0 0.0; He 0.0 0.0 {distance_angstrom}",
        basis=basis,
        unit="Angstrom",
        verbose=0,
    )
    nao = mol_a.nao
    s_full = dimer.intor("int1e_ovlp")
    s_ab = s_full[:nao, nao:]

    # Cross-nuclear attraction integrals
    dimer.set_rinv_origin(mol_b.atom_coord(0))
    v_b_on_a = -mol_b.atom_charge(0) * dimer.intor("int1e_rinv")[:nao, :nao]

    dimer.set_rinv_origin(mol_a.atom_coord(0))
    v_a_on_b = -mol_a.atom_charge(0) * dimer.intor("int1e_rinv")[nao:, nao:]

    # Intermonomer 2-electron repulsion integrals
    eri_full = dimer.intor("int2e")
    eri_aabb = eri_full[:nao, :nao, nao:, nao:]
    eri_abba = eri_full[:nao, nao:, nao:, :nao]

    # 1. First-order Electrostatics (using VQE correlated 1-RDMs)
    e_nuc_nuc = (mol_a.atom_charge(0) * mol_b.atom_charge(0)) / (distance_angstrom * ANGSTROM_TO_BOHR)
    e_elst = (
        e_nuc_nuc
        + np.einsum("pq,pq->", rdm1_a, v_b_on_a)
        + np.einsum("rs,rs->", rdm1_b, v_a_on_b)
        + np.einsum("pq,rs,pqrs->", rdm1_a, rdm1_b, eri_aabb)
    )

    # 2. First-order Exchange-Repulsion in S^2 approximation (using VQE correlated 1-RDMs)
    j_b_on_a = v_b_on_a + np.einsum("rs,pqrs->pq", rdm1_b, eri_aabb)
    j_a_on_b = v_a_on_b + np.einsum("pq,pqrs->rs", rdm1_a, eri_aabb)
    p_a = 0.5 * rdm1_a
    p_b = 0.5 * rdm1_b

    e_exch = -2.0 * (
        np.einsum("pq,qs,sr,rp->", p_a, s_ab, p_b, j_b_on_a @ s_ab)
        + np.einsum("rs,sq,qp,pr->", p_b, s_ab.T, p_a, j_a_on_b @ s_ab.T)
        + np.einsum("pq,rs,psrq->", p_a, p_b, eri_abba)
    )

    # 3. Second-order Dispersion E_disp^(20) & Exchange-Dispersion E_exch-disp^(20)
    occ_a = mf_a.mo_occ > 0
    vir_a = ~occ_a
    occ_b = mf_b.mo_occ > 0
    vir_b = ~occ_b

    c_oa, c_va = mf_a.mo_coeff[:, occ_a], mf_a.mo_coeff[:, vir_a]
    c_ob, c_vb = mf_b.mo_coeff[:, occ_b], mf_b.mo_coeff[:, vir_b]
    eps_oa, eps_va = mf_a.mo_energy[occ_a], mf_a.mo_energy[vir_a]
    eps_ob, eps_vb = mf_b.mo_energy[occ_b], mf_b.mo_energy[vir_b]

    eri_iajb = np.einsum("pi,qa,rj,sb,pqrs->iajb", c_oa, c_va, c_ob, c_vb, eri_aabb, optimize=True)
    denom = (
        eps_va[None, :, None, None]
        + eps_vb[None, None, None, :]
        - eps_oa[:, None, None, None]
        - eps_ob[None, None, :, None]
    )
    t_iajb = eri_iajb / denom
    e_disp = -4.0 * np.sum(eri_iajb * t_iajb)

    s_oa_vb = c_oa.T @ s_ab @ c_vb
    s_va_ob = c_va.T @ s_ab @ c_ob
    eri_ibja = np.einsum("pi,sb,rj,qa,pqrs->ibja", c_oa, c_vb, c_ob, c_va, eri_abba, optimize=True)
    v_exch_disp = eri_ibja.transpose(0, 3, 2, 1)

    e_exch_disp = 2.0 * np.sum(t_iajb * v_exch_disp) - 2.0 * np.einsum(
        "iajb,ib,ja->", t_iajb, s_oa_vb, s_va_ob, optimize=True
    )

    return (
        float(e_elst) * HARTREE_TO_KJMOL,
        float(e_exch) * HARTREE_TO_KJMOL,
        float(e_disp + e_exch_disp) * HARTREE_TO_KJMOL,
    )


def main():
    print("Solving single He monomer via Qiskit VQE (aug-cc-pVDZ, 5-orbital active space)...")
    mol_he, mf_he, rdm1_he, n_qubits = solve_monomer_vqe(
        "He 0.0 0.0 0.0", basis="aug-cc-pvdz", active_orbitals=5
    )
    print(f"Monomer VQE complete using {n_qubits} qubits (vs. 34 qubits for full dimer).\n")

    header = (
        f"{'R (A)':>6} | {'E_elst (kJ/mol)':>15} | {'E_exch (kJ/mol)':>15} | "
        f"{'E_disp+exch (kJ/mol)':>20} | {'E_int Total (kJ/mol)':>20}"
    )
    print(header)
    print("-" * len(header))

    distances = [2.2, 2.5, 2.8, 2.97, 3.2, 3.6, 4.2, 5.0]
    energies = []
    for r in distances:
        elst, exch, disp = compute_sapt_he2(r, mol_he, mf_he, rdm1_he, basis="aug-cc-pvdz")
        total = elst + exch + disp
        energies.append(total)
        print(f"{r:6.2f} | {elst:15.5f} | {exch:15.5f} | {disp:20.5f} | {total:20.5f}")

    min_idx = int(np.argmin(energies))
    print(
        f"\nBound van der Waals minimum found: {energies[min_idx]:.4f} kJ/mol "
        f"at R = {distances[min_idx]:.2f} A"
    )


if __name__ == "__main__":
    main()
