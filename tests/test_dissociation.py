import matplotlib
import numpy as np
import pytest

# Force non-interactive backend so tests run cleanly in headless CI
matplotlib.use("Agg")

from h2_vqe_dissociation.cli import compute_dissociation_curve, plot_curve


def test_equilibrium_energy_matches_exact_fci():
    """Verify VQE reproduces Exact FCI near the STO-3G equilibrium bond length (~0.735 A)."""
    distances = np.array([0.735])
    rhf, vqe, exact = compute_dissociation_curve(distances, basis="sto-3g")

    # Known STO-3G exact energy at R = 0.735 A is ~ -1.1373 Ha
    assert exact[0] == pytest.approx(-1.1373, abs=1e-3)
    # VQE with UCCSD must match Exact FCI within 1e-6 Hartree (sub-microHartree)
    assert vqe[0] == pytest.approx(exact[0], abs=1e-6)
    # Variational principle: VQE energy cannot drop below Exact FCI
    assert vqe[0] >= exact[0] - 1e-9


def test_dissociation_limit_fixes_rhf_failure():
    """Verify VQE captures static correlation at 2.5 A where RHF fails badly."""
    distances = np.array([2.5])
    rhf, vqe, exact = compute_dissociation_curve(distances, basis="sto-3g")

    # At stretched distance, RHF overestimates energy by > 0.15 Ha
    assert rhf[0] - exact[0] > 0.15
    # VQE tracks Exact FCI cleanly across bond breaking
    assert vqe[0] == pytest.approx(exact[0], abs=1e-6)


def test_plot_curve_creates_png(tmp_path):
    """Verify headless plotting writes a non-empty PNG file."""
    distances = np.array([0.5, 0.735, 1.5])
    rhf, vqe, exact = compute_dissociation_curve(distances, basis="sto-3g")
    output_file = tmp_path / "test_h2_curve.png"

    plot_curve(
        distances=distances,
        rhf_energies=rhf,
        vqe_energies=vqe,
        exact_energies=exact,
        basis="sto-3g",
        output_path=output_file,
        show=False,
    )

    assert output_file.exists()
    assert output_file.stat().st_size > 0
