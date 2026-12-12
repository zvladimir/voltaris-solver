# Changelog

All notable changes to this project are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-12

### Added

- DC operating point (`solve_op`) with `gmin` stepping, a line search and a residual-based stop.
- Transient analysis (`solve_tran`) with backward Euler at discontinuities, the trapezoid rule
  elsewhere, adaptive steps and interpolation onto a regular output grid.
- Parameter continuation (`solve_continuation`) with pseudo-arclength steps and fold detection.
- Elements: resistor, capacitor, inductor, diode, voltage source, current source, probe and
  first-order lag.
- Expressions over node voltages, branch currents and time, with automatic differentiation.
- Sparse LU with a reusable symbolic analysis (`faer`).
- Cooperative cancellation through a shared `AtomicBool`.
- Validation of malformed expressions, duplicate element names and invalid element parameters.

[0.1.0]: https://github.com/zvladimir/voltaris-solver/releases/tag/v0.1.0
