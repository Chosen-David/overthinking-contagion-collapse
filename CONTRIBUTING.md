# Contributing & Reproducibility Guide

Thank you for your interest in **overthink-cure**!

## Development Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Verification Checklist Before Committing

Run all checks on CPU (`CUDA_VISIBLE_DEVICES=""`) before opening a merge request:

```bash
bash -n scripts/reproduce_main.sh
python3 -m py_compile src/overthink_cure/*.py tests/*.py examples/*.py
pytest -v
python3 examples/quickstart_diagnostics.py
```

## Code & Artifact Standards

- Keep all scripts hardware-agnostic (no hardcoded host paths, usernames, cluster addresses, or device SKUs).
- Preserve strict `<think>...</think>` parsing semantics and `float64` precision in `compute_stop_shielded_rkl`.
- Do not modify archived paper result files under `results/` without documenting provenance; refresh `SHA256SUMS.json` whenever tracked files change.
- Exclude temporary build/test caches (`__pycache__/`, `.pytest_cache/`, `*.egg-info/`) from commits and release archives.
