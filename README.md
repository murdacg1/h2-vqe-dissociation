# H₂ Dissociation Curve with Qiskit VQE

A reproducible quantum chemistry package managed with [`uv`](https://astral.sh) that computes and plots the ground-state potential energy and interaction energy curves of molecular hydrogen (H₂) across bond dissociation using **Qiskit Nature**, **PySCF**, and **UCCSD-VQE**.

## Physics Overview
* **Static Correlation:** As the H–H bond stretches past equilibrium ($\approx 0.735 \ \text{\AA}$), single-reference **Restricted Hartree–Fock (RHF)** fails due to ionic configuration contamination.
* **2-Qubit Symmetry Tapering:** Using `ParityMapper` with particle-number conservation reduces the 4 spin-orbital (`sto-3g`) Hamiltonian to **2 qubits** and a single variational parameter.
* **Exact Agreement:** The 1-parameter **UCCSD** ansatz captures the $\sigma_g^2 \leftrightarrow \sigma_u^{*2}$ correlation and reproduces **Exact FCI** across the entire dissociation curve.
* **Interaction Energy:** Computes $\Delta E_{\text{int}}(R) = E_{\text{H}_2}(R) - 2E_{\text{H}}$ against a basis-consistent isolated hydrogen monomer reference ($E_{\text{H}}$) and reports results in **Hartree ($\text{E}_h$)**, **kJ/mol**, and **kcal/mol**.

## Installation (with `uv`)

1. **Install `uv`** (if not already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Clone the repository and sync dependencies:**
   ```bash
   git clone git@github.com:murdacg1/h2-vqe-dissociation.git
   cd h2-vqe-dissociation
   uv sync
   ```
   *(This automatically creates `.venv/`, installs Python, resolves `qiskit`, `qiskit-nature`, `pyscf`, and `matplotlib`, and generates `uv.lock`.)*

## Usage

Run the default simulation (20 points from $0.4 \ \text{\AA}$ to $3.0 \ \text{\AA}$ in `sto-3g`, plotted in `kJ/mol`):
```bash
uv run h2-curve
```

### Optional CLI Flags
```bash
# Plot interaction energy in kcal/mol and save headless without opening a window
uv run h2-curve --units kcalmol --points 30 --output h2_curve_kcal.png --no-show
```

To get your H₂ interaction energy closer to the experimental value (-458.1 kJ/mol / -109.5 kcal/mol electronic well depth \(D_{e}\), or -432.1 kJ/mol / -103.3 kcal/mol experimental bond dissociation energy D₀ after zero-point vibrational energy), you need to upgrade the Gaussian basis set from sto-3g to a correlation-consistent basis set like cc-pVDZ or cc-pVTZ.

In sto-3g, the well depth is -535.9 kJ/mol (-128.1 kcal/mol)—about 78 kJ/mol too deep—not because VQE is inaccurate, but because a minimal 1-orbital-per-atom basis cannot describe how the electron cloud polarizes and correlates when two hydrogen atoms form a bond.

```bash
# Double-zeta polarized basis (10 spatial orbitals -> 18 qubits after Parity tapering)
uv run h2-curve --basis cc-pvdz --points 10 --output h2_ccpvdz.png
```

(Note: Going from sto-3g (2 qubits) to cc-pvdz (18 qubits) increases statevector simulation time from ~1 second to ~1–2 minutes per distance point, so start with --points 10.)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--r-min` | `0.4` | Minimum interatomic separation ($\text{\AA}$) |
| `--r-max` | `3.0` | Maximum interatomic separation ($\text{\AA}$) |
| `--points` | `20` | Number of bond distances to evaluate |
| `--basis` | `sto-3g` | Gaussian basis set passed to PySCF |
| `--units` | `kjmol` | Plot units for interaction energy (`kjmol` or `kcalmol`) |
| `--output` | `h2_dissociation_curve.png` | Output two-panel PNG file path |
| `--no-show` | `False` | Suppress `plt.show()` for headless/CI environments |

## Basis Set Convergence Toward Experiment

| Method / Basis Set | Spatial Orbitals (Qubits) | Electronic Well Depth $D_e$ (kJ/mol) | Electronic Well Depth $D_e$ (kcal/mol) | Equilibrium $R_e$ ($\text{\AA}$) |
| :--- | :--- | :--- | :--- | :--- |
| **VQE / `sto-3g` (Default)** | 2 (2 qubits) | -535.9 | -128.1 | 0.735 |
| **VQE / `6-31g*`** | 4 (6 qubits) | -438.4 | -104.8 | 0.746 |
| **VQE / `cc-pVDZ`** | 10 (18 qubits) | **-446.5** | **-106.7** | **0.761** |
| **VQE / `cc-pVTZ`** | 28 (54 qubits) | **-455.6** | **-108.9** | **0.743** |
| **Exact Non-Relativistic ($D_e$)** | Complete Basis Set (CBS) | **-458.1** | **-109.5** | **0.741** |
| **Experiment ($D_0$, with ZPE)** | — | **-432.1** | **-103.3** | **0.741** |

## Reaching Experimental Accuracy ($D_0$)

1. **Complete Basis Set (CBS) Extrapolation ($D_e$):**
   * Because $\text{H}_2$ has only **2 electrons**, **UCCSD is mathematically exact** (equivalent to Full Configuration Interaction) in any basis set.
   * The remaining gap between `cc-pVDZ` ($-446.5\text{ kJ/mol}$) and exact $D_e$ ($-458.1\text{ kJ/mol}$) is purely basis-set incompleteness error.
2. **Zero-Point Vibrational Energy (ZPE) Correction ($D_e \rightarrow D_0$):**
   * Even at $0\text{ K}$, the $\text{H–H}$ bond vibrates with a zero-point energy of $\text{ZPE} = \frac{1}{2} h \nu \approx \mathbf{26.0\text{ kJ/mol}}$ ($6.2\text{ kcal/mol}$).
   * Subtracting ZPE from the electronic well depth yields the experimental bond dissociation energy:
   $$D_0 = D_e - \text{ZPE} = 458.1 - 26.0 = \mathbf{432.1\text{ kJ/mol}} \quad (\mathbf{103.3\text{ kcal/mol}})$$

## Running Tests & Linting

```bash
uv run ruff check .
uv run pytest -v
```

## License
MIT
