# Contributing to Polysoma

Thank you for your interest in contributing to **Polysoma**!

## Tech Stack

- Python >=3.11 computational bioinformatics and translation biophysics platform (Ribo-seq, TASEP, Gillespie SSA)

## Getting Started

1. Fork the repository and create a topic branch from the default branch:
   ```bash
   git checkout -b feat/your-feature
   ```
2. Set up your local development environment:
   ```bash
   pip install -e .
   ```
3. Run verification before opening a pull request:
   ```bash
   flake8 && pytest
   ```

## Guidelines

- Ensure biophysical units, stochastic simulation seeds, and numerical tolerances are explicitly documented in tests.
- Keep pull requests focused on a single logical change.
- Follow existing formatting and lint conventions in the repository.
- Add or update tests whenever you fix a bug or introduce new behavior.
