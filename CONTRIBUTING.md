# Contributing to `cross-frc-coadd`

Contributions, bug reports, benchmark datasets, and workflow integrations are welcome.

## Reporting bugs and asking for support

- Open an issue on [GitHub Issues](https://github.com/roma-derski/cross-frc-coadd/issues) to report bugs, request features, or ask usage questions.
- When reporting an issue, include your Python, NumPy, and SciPy versions, the command or API call you ran, and a minimal reproducible stack (or the JSON output from `--json`).

## Setting up a development environment

1. Clone the repository and install all development and benchmark dependencies in editable mode:

   ```bash
   git clone https://github.com/roma-derski/cross-frc-coadd.git
   cd cross-frc-coadd
   pip install -e ".[dev,benchmarks]"
   ```

2. Run the full automated test suite:

   ```bash
   pytest -v
   ```

## Submitting changes

1. Branch from `develop` (keep `main` reserved for tagged releases).
2. Keep core runtime dependencies inside `src/cross_frc_coadd/` strictly limited to NumPy and SciPy; import optional dependencies (`astropy`, `matplotlib`) lazily with clear installation hints.
3. Add or update unit tests under `tests/` covering new behavior and edge cases.
4. Ensure `pytest -v` passes and check that any documentation or benchmark changes match the current codebase.
5. Open a pull request against `develop` with a concise description of the change and test results.
