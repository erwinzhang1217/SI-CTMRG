# SI-CTMRG — fast CTMRG via subspace iteration

This repository provides the implementation accompanying the manuscript
*Fast two-dimensional tensor-network contraction via subspace iteration*,
which introduces **subspace-iteration CTMRG (SI-CTMRG)** — a QR-based projector
construction that replaces the large truncated SVD in CTMRG with an SVD of a much
smaller matrix.

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.9 and CUDA 12.1 on an NVIDIA H100. A GPU is recommended for
the optimization; the smoke test runs on CPU.

## Quick start

```bash
# tiny end-to-end smoke test (CPU, seconds)
python tests/test_smoke.py

# run the small D=4 example from the shipped initial tensor
# (converges to E/bond ~ -0.1832, i.e. E/site ~ -0.5496 at chi=80)
python run_optimization.py                 # uses config_default.yaml
python run_optimization.py my_config.yaml  # or your own config
```

## Repository layout

```
.
├── *.py                      # SI-CTMRG codebase (see "Code overview")
├── tests/test_smoke.py       # tiny end-to-end CPU smoke test
├── config_default.yaml       # small runnable default configuration
├── initial_state_D4_triHeis.pt  # initial tensor for the default D=4 example
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Running the CTMRG benchmark

The optimizer that produced the paper's results:

```bash
# runs the small D=4 example in config_default.yaml out of the box;
# pass your own YAML to override, e.g. for the larger paper benchmarks
python run_optimization.py [config.yaml]
```

Requires Python 3.9+, PyTorch (CUDA recommended for GPU runs), `cotengra`,
`numpy`, and `pyyaml`. Results are written under `runs/<experiment>/<date>/`.

### Code overview

| File | Purpose |
|---|---|
| `run_optimization.py` | Entry point: loads config, initialises tensor, runs optimizer |
| `ctmrg_optimizer.py` | Optimizer wrapper with environment recycling and fixed-point backward pass |
| `ctm_onesite.py` | CTM iteration: all-direction moves, recycling, checkpointing |
| `projector_methods.py` | The three projector methods compared in the paper. `svd` is **standard CTMRG** (full truncated SVD); `nystrom_iter_faster` and `nystrom_recycle_fast` are **SI-CTMRG** (subspace iteration — QR + small SVD), the latter adding environment recycling. |
| `ops.py` | Differentiable linear-algebra primitives (QR, SVD, SYMEIG) and fixed-point gradient |
| `generic_obs.py` | Physical observables (energy, correlators) for generic 2×2 and triangular Heisenberg |
| `QRCTM.py` | Low-level CTM contractions (enlarged corners, QR-based moves) |
| `sym.py` | Symmetry operations (C4v, reflections, rotations) on local tensors |
| `lbfgs_with_hook.py` | L-BFGS optimizer with a per-step callback hook |
| `config.py` | YAML config loader with variable interpolation and filename rendering |
| `utils.py` | Utilities: device detection, tensor expansion, timing, chunked einsum |
| `ipeps_io.py` | iPEPS state I/O — loads pre-optimized tensors in the peps-torch JSON format (adapted from [peps-torch](https://github.com/jurajHasik/peps-torch); see Acknowledgments) |
| `config_default.yaml` | Default benchmark configuration |

## Data availability

The final figures are included in the paper. The raw benchmark data behind
them — per-(D, chi) optimization
logs, wall-clock timing traces, optimized-state tensors, and the
finite-correlation-length-scaling analysis — is **available from the authors on
request**. All results can also be regenerated from scratch by running the
optimization with the appropriate `D`/`chi`/`projector_method` settings (see
"Running the CTMRG benchmark").

## Citation

If you use this code or data, please cite the accompanying paper (see
[`CITATION.cff`](CITATION.cff); the arXiv/DOI will be added on publication):

> Y. Zhang and P. Corboz, *Fast two-dimensional tensor-network contraction via
> subspace iteration* (2026).

## Acknowledgments

`ipeps_io.py` is adapted from Juraj Hasik's [peps-torch](https://github.com/jurajHasik/peps-torch)
workflow; it lets SI-CTMRG load pre-optimized iPEPS tensors (e.g. the
triangular-Heisenberg benchmark states) in the peps-torch JSON format without
re-running the peps-torch optimization. Canonical benchmark state files are in
[jurajHasik/j1j2_ipeps_states](https://github.com/jurajHasik/j1j2_ipeps_states).

## License

Released under the [MIT License](LICENSE).
