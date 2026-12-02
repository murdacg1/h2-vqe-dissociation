# H₂ Dissociation Curve with Qiskit VQE

A reproducible quantum chemistry package managed with [`uv`](https://astral.sh) that computes and plots the ground-state potential energy curve of molecular hydrogen (H₂) across bond dissociation using **Qiskit Nature**, **PySCF**, and **UCCSD-VQE**.

## Physics Overview
* **Static Correlation:** As the H–H bond stretches past equilibrium ($\approx 0.735 \ \text{\AA}$), single-reference **Restricted Hartree–Fock (RHF)** fails due to ionic configuration contamination.
* **2-Qubit Symmetry Tapering:** Using `ParityMapper` with particle-number conservation reduces the 4 spin-orbital (`sto-3g`) Hamiltonian to **2 qubits** and a single variational parameter.
* **Exact Agreement:** The 1-parameter **UCCSD** ansatz captures the $\sigma_g^2 \leftrightarrow \sigma_u^{*2}$ correlation and reproduces **Exact FCI** across the entire dissociation curve.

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

Run the default simulation (20 points from $0.4 \ \text{\AA}$ to $3.0 \ \text{\AA}$ in `sto-3g`):
```bash
uv run h2-curve
```

### Optional CLI Flags
```bash
# Run headless (save PNG without opening GUI window) with 30 grid points
uv run h2-curve --points 30 --output dissociation.png --no-show
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--r-min` | `0.4` | Minimum interatomic separation ($\text{\AA}$) |
| `--r-max` | `3.0` | Maximum interatomic separation ($\text{\AA}$) |
| `--points` | `20` | Number of bond distances to evaluate |
| `--basis` | `sto-3g` | Gaussian basis set passed to PySCF |
| `--output` | `h2_dissociation_curve.png` | Output image file path |
| `--no-show` | `False` | Suppress `plt.show()` for headless/CI environments |

## License
MIT
