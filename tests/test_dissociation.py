import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from h2_vqe_dissociation.cli import compute_dissociation_curve, plot_curve


def test_equilibrium_energy_and_well_depth():
    """Verify VQE reproduces Exact FCI and interaction energy in kJ/mol and kcal/mol."""
    distances = np.array([0.735])
    rhf, vqe, exact, interaction = compute_dissociation_curve(distances, basis="sto-3g")

    assert exact[0] == pytest.approx(-1.1373, abs=1e-3)
    assert vqe[0] == pytest.approx(exact[0], abs=1e-6)
    assert vqe[0] >= exact[0] - 1e-9

    # In STO-3G, well depth is ~ -0.2041 Ha (~ -535.9 kJ/mol, ~ -128.1 kcal/mol)
    assert interaction["vqe_ha"][0] == pytest.approx(-0.2041, abs=1e-3)
    assert interaction["vqe_kjmol"][0] == pytest.approx(-535.9, abs=2.0)
    assert interaction["vqe_kcalmol"][0] == pytest.approx(-128.1, abs=0.5)


def test_dissociation_interaction_energy_vanishes():
    """Verify VQE interaction energy approaches 0 at 3.0 A while RHF fails."""
    distances = np.array([3.0])
    rhf, vqe, exact, interaction = compute_dissociation_curve(distances, basis="sto-3g")

    assert interaction["vqe_kjmol"][0] == pytest.approx(0.0, abs=0.5)
    assert interaction["vqe_kcalmol"][0] == pytest.approx(0.0, abs=0.15)
    assert interaction["rhf_kjmol"][0] > 400.0


@pytest.mark.parametrize("units", ["kjmol", "kcalmol"])
def test_plot_curve_creates_png(tmp_path, units):
    """Verify headless two-panel plotting writes a non-empty PNG file for both units."""
    distances = np.array([0.5, 0.735, 1.5])
    rhf, vqe, exact, interaction = compute_dissociation_curve(distances, basis="sto-3g")
    output_file = tmp_path / f"test_h2_{units}.png"

    plot_curve(
        distances=distances,
        rhf_energies=rhf,
        vqe_energies=vqe,
        exact_energies=exact,
        interaction=interaction,
        basis="sto-3g",
        output_path=output_file,
        units=units,
        show=False,
    )

    assert output_file.exists()
    assert output_file.stat().st_size > 0
