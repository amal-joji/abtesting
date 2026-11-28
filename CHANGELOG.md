# Changelog

All notable changes to this project will be documented in this file.

## [0.2.0] - 2026-11-28
### Added
- Configurable simulation parameters (`n_users`, `control_retention_rate`, `treatment_retention_rate`, `seed`, `alpha`) with type hints.
- Structured metrics dictionary return value from `run_ab_test`.
- Sample Ratio Mismatch (SRM) chi-square check (`check_sample_ratio_mismatch`).
- Command-line interface via `argparse` (`--users`, `--control-rate`, `--treatment-rate`, `--alpha`, `--seed`).
- Unit test suite in `tests/test_ab.py`.
- `requirements.txt` and Python `.gitignore`.
