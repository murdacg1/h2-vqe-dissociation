"""Full SAPT(VQE) energy decomposition prototype for the Helium dimer (He2).

Includes:
- First-order Electrostatics E_elst^(1) & Exchange E_exch^(1) (from VQE 1-RDM)
- Second-order Induction E_ind^(20) & Exchange-Induction E_exch-ind^(20)
- Second-order Dispersion E_disp^(20) & Exchange-Dispersion E_exch-disp^(20)
- Higher-order Hartree-Fock delta_HF correction
"""

import warnings

from scipy.sparse import SparseEfficiencyWarning

warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)

import numpy as np  # noqa: E402
from pyscf import gto, scf  # noqa: E402
from qiskit.primitives import StatevectorEstimator  # noqa: E402
from qiskit_algorithms import VQE  # noqa: E402
from qiskit_algorithms.optimizers import SLSQP  # noqa: E402
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock  # noqa: E402
from qiskit_nature.second_q.drivers import PySCFDriver  # noqa: E402
from qiskit_nature.second_q.mappers import ParityMapper  # noqa: E402
from qiskit_nature.second_q.operators import FermionicOp  # noqa: E402
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer  # noqa: E402
from qiskit_nature.units import DistanceUnit  # noqa: E402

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


def compute_full_sapt_he2(distance_angstrom: float, mol_a, mf_a, rdm1_a, basis: str = "aug-cc-pvdz"):
    """Compute full SAPT decomposition including Induction, Exchange-Induction, and delta_HF."""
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

    eri_full = dimer.intor("int2e")
    eri_aabb = eri_full[:nao, :nao, nao:, nao:]
    eri_abba = eri_full[:nao, nao:, nao:, :nao]

    # 1. First-order Electrostatics (VQE correlated 1-RDMs)
    e_nuc_nuc = (mol_a.atom_charge(0) * mol_b.atom_charge(0)) / (distance_angstrom * ANGSTROM_TO_BOHR)
    e_elst = (
        e_nuc_nuc
        + np.einsum("pq,pq->", rdm1_a, v_b_on_a)
        + np.einsum("rs,rs->", rdm1_b, v_a_on_b)
        + np.einsum("pq,rs,pqrs->", rdm1_a, rdm1_b, eri_aabb)
    )

    # 2. First-order Exchange-Repulsion in S^2 approximation (VQE correlated 1-RDMs)
    omega_b_on_a = v_b_on_a + np.einsum("rs,pqrs->pq", rdm1_b, eri_aabb)
    omega_a_on_b = v_a_on_b + np.einsum("pq,pqrs->rs", rdm1_a, eri_aabb)
    p_a = 0.5 * rdm1_a
    p_b = 0.5 * rdm1_b

    e_exch = -2.0 * (
        np.einsum("pq,qs,sr,rp->", p_a, s_ab, p_b, omega_b_on_a @ s_ab)
        + np.einsum("rs,sq,qp,pr->", p_b, s_ab.T, p_a, omega_a_on_b @ s_ab.T)
        + np.einsum("pq,rs,psrq->", p_a, p_b, eri_abba)
    )

    # Occupied & virtual orbitals for second-order response terms
    occ_a, vir_a = mf_a.mo_occ > 0, ~(mf_a.mo_occ > 0)
    occ_b, vir_b = mf_b.mo_occ > 0, ~(mf_b.mo_occ > 0)
    c_oa, c_va = mf_a.mo_coeff[:, occ_a], mf_a.mo_coeff[:, vir_a]
    c_ob, c_vb = mf_b.mo_coeff[:, occ_b], mf_b.mo_coeff[:, vir_b]
    eps_oa, eps_va = mf_a.mo_energy[occ_a], mf_a.mo_energy[vir_a]
    eps_ob, eps_vb = mf_b.mo_energy[occ_b], mf_b.mo_energy[vir_b]

    # 3. Second-order Induction E_ind^(20) & Exchange-Induction E_exch-ind^(20)
    w_b_ia = c_oa.T @ omega_b_on_a @ c_va
    w_a_jb = c_ob.T @ omega_a_on_b @ c_vb
    t_ind_a = -w_b_ia / (eps_va[None, :] - eps_oa[:, None])
    t_ind_b = -w_a_jb / (eps_vb[None, :] - eps_ob[:, None])
    e_ind = 2.0 * np.sum(w_b_ia * t_ind_a) + 2.0 * np.sum(w_a_jb * t_ind_b)

    # Exchange-induction S^2 coupling via intermonomer exchange & overlap
    s_oa_ob = c_oa.T @ s_ab @ c_ob
    s_va_ob = c_va.T @ s_ab @ c_ob
    s_oa_vb = c_oa.T @ s_ab @ c_vb
    k_b_ia = np.einsum("pi,qa,rs,psrq->ia", c_oa, c_va, p_b, eri_abba, optimize=True)
    k_a_jb = np.einsum("rj,sb,pq,psrq->jb", c_ob, c_vb, p_a, eri_abba, optimize=True)

    v_exch_ind_a = (
        -k_b_ia
        - np.einsum("ij,ja->ia", s_oa_ob, c_ob.T @ omega_b_on_a @ c_va)
        - np.einsum("aj,ij->ia", s_va_ob, c_oa.T @ omega_b_on_a @ c_ob)
    )
    v_exch_ind_b = (
        -k_a_jb
        - np.einsum("ji,ib->jb", s_oa_ob.T, c_oa.T @ omega_a_on_b @ c_vb)
        - np.einsum("bi,ji->jb", s_oa_vb.T, c_ob.T @ omega_a_on_b @ c_oa)
    )
    e_exch_ind = 2.0 * np.sum(t_ind_a * v_exch_ind_a) + 2.0 * np.sum(t_ind_b * v_exch_ind_b)

    # 4. Second-order Dispersion E_disp^(20) & Exchange-Dispersion E_exch-disp^(20)
    eri_iajb = np.einsum("pi,qa,rj,sb,pqrs->iajb", c_oa, c_va, c_ob, c_vb, eri_aabb, optimize=True)
    denom = (
        eps_va[None, :, None, None]
        + eps_vb[None, None, None, :]
        - eps_oa[:, None, None, None]
        - eps_ob[None, None, :, None]
    )
    t_iajb = eri_iajb / denom
    e_disp = -4.0 * np.sum(eri_iajb * t_iajb)

    eri_ibja = np.einsum("pi,sb,rj,qa,pqrs->ibja", c_oa, c_vb, c_ob, c_va, eri_abba, optimize=True)
    e_exch_disp = 2.0 * np.sum(t_iajb * eri_ibja.transpose(0, 3, 2, 1)) - 2.0 * np.einsum(
        "iajb,ib,ja->", t_iajb, s_oa_vb, s_va_ob, optimize=True
    )

    # 5. Higher-order delta_HF correction (using counterpoise-corrected dimer RHF)
    dimer_cp_a = gto.M(
        atom=f"He 0.0 0.0 0.0; ghost:He 0.0 0.0 {distance_angstrom}",
        basis=basis,
        unit="Angstrom",
        verbose=0,
    )
    e_hf_dimer = scf.RHF(dimer).run().e_tot
    e_hf_mono_cp = scf.RHF(dimer_cp_a).run().e_tot
    e_int_hf = e_hf_dimer - 2.0 * e_hf_mono_cp

    # HF-level first-order terms for consistent delta_HF subtraction
    rdm1_hf = mf_a.make_rdm1()
    p_hf = 0.5 * rdm1_hf
    omega_hf_b = v_b_on_a + np.einsum("rs,pqrs->pq", rdm1_hf, eri_aabb)
    omega_hf_a = v_a_on_b + np.einsum("pq,pqrs->rs", rdm1_hf, eri_aabb)
    e_elst_hf = (
        e_nuc_nuc
        + np.einsum("pq,pq->", rdm1_hf, v_b_on_a)
        + np.einsum("rs,rs->", rdm1_hf, v_a_on_b)
        + np.einsum("pq,rs,pqrs->", rdm1_hf, rdm1_hf, eri_aabb)
    )
    e_exch_hf = -2.0 * (
        np.einsum("pq,qs,sr,rp->", p_hf, s_ab, p_hf, omega_hf_b @ s_ab)
        + np.einsum("rs,sq,qp,pr->", p_hf, s_ab.T, p_hf, omega_hf_a @ s_ab.T)
        + np.einsum("pq,rs,psrq->", p_hf, p_hf, eri_abba)
    )
    delta_hf = e_int_hf - (e_elst_hf + e_exch_hf + e_ind + e_exch_ind)

    return {
        "elst": float(e_elst) * HARTREE_TO_KJMOL,
        "exch": float(e_exch) * HARTREE_TO_KJMOL,
        "ind_tot": float(e_ind + e_exch_ind) * HARTREE_TO_KJMOL,
        "disp_tot": float(e_disp + e_exch_disp) * HARTREE_TO_KJMOL,
        "delta_hf": float(delta_hf) * HARTREE_TO_KJMOL,
    }


def main():
    print("Solving single He monomer via Qiskit VQE (aug-cc-pVDZ, 5-orbital active space)...")
    mol_he, mf_he, rdm1_he, n_qubits = solve_monomer_vqe(
        "He 0.0 0.0 0.0", basis="aug-cc-pvdz", active_orbitals=5
    )
    print(f"Monomer VQE complete using {n_qubits} qubits.\n")

    header = (
        f"{'R (A)':>6} | {'E_elst':>9} | {'E_exch':>9} | {'E_ind+ex':>9} | "
        f"{'E_disp+ex':>10} | {'delta_HF':>9} | {'E_total (kJ/mol)':>16}"
    )
    print(header)
    print("-" * len(header))

    distances = [2.2, 2.5, 2.8, 2.97, 3.2, 3.6, 4.2, 5.0]
    totals = []
    for r in distances:
        c = compute_full_sapt_he2(r, mol_he, mf_he, rdm1_he, basis="aug-cc-pvdz")
        tot = c["elst"] + c["exch"] + c["ind_tot"] + c["disp_tot"] + c["delta_hf"]
        totals.append(tot)
        print(
            f"{r:6.2f} | {c['elst']:9.5f} | {c['exch']:9.5f} | {c['ind_tot']:9.5f} | "
            f"{c['disp_tot']:10.5f} | {c['delta_hf']:9.5f} | {tot:16.5f}"
        )

    min_idx = int(np.argmin(totals))
    print(f"\nBound van der Waals minimum: {totals[min_idx]:.4f} kJ/mol at R = {distances[min_idx]:.2f} A")


if __name__ == "__main__":
    main()
