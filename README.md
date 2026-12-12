# voltaris-solver

[![CI](https://github.com/zvladimir/voltaris-solver/actions/workflows/ci.yml/badge.svg)](https://github.com/zvladimir/voltaris-solver/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A standalone circuit solver in Rust. It computes the DC operating point and the transient
response of a circuit by Newton iteration on the modified nodal equations. Derivatives come from
automatic differentiation of the element expressions, and every step uses a sparse LU
decomposition (`faer`).

The crate has no application dependencies: you build a `Circuit` (elements and expressions) and
call `solve_op`, `solve_tran` or `solve_continuation`. It was written for the Voltaris circuit
editor, and it is meant to be useful to any project that needs a small SPICE-like solver.

## Features

- **Operating point** — `solve_op`, with `gmin` stepping and a line search for hard circuits.
- **Transient analysis** — `solve_tran`, with backward Euler at discontinuities and the
  trapezoid rule elsewhere, adaptive time steps, and interpolation onto a regular output grid.
- **Continuation** — `solve_continuation` follows a parameter from 0 to 1 and reports the fold
  when the circuit cannot supply the full demand (useful for constant-power loads).
- **Sparse and fast** — symbolic LU analysis is reused across Newton iterations, and the
  Jacobian pattern is derived from the expressions.
- **Cancellable** — a shared `AtomicBool` stops every solver loop, so a UI thread can enforce a
  time limit or a cancel button.
- **No `unsafe`** — the crate forbids unsafe code.

### Supported elements

| Element | Notes |
| --- | --- |
| Resistor | finite, non-zero resistance |
| Capacitor | open in DC, integrated in transient |
| Inductor | short in DC, integrated in transient |
| Diode | exponential law with an optional sharp knee and no reverse leak |
| Voltage source | DC, linear ramp, or an expression |
| Current source | expression over node voltages, branch currents and time |
| Probe | zero-volt source that measures a branch current |
| Lag | first-order lag, useful for control loops |

Expressions support `+ - * / **`, comparisons, `condition ? a : b`, and `min`, `max`, `abs`,
`sqrt`, `exp`, `ln`, `pow`, `pwl`.

## Install

The crate is not published to crates.io yet. Depend on it from Git:

```toml
[dependencies]
voltaris-solver = { git = "https://github.com/zvladimir/voltaris-solver" }
```

From a checkout of this repository, use a path dependency:

```toml
[dependencies]
voltaris-solver = { path = "../voltaris-solver" }
```

The minimum supported Rust version is **1.85**.

## Example

[`examples/voltage_divider.rs`](examples/voltage_divider.rs) computes the output of a 12 V
divider with 10 Ω and 20 Ω resistors:

```rust
use voltaris_solver::{solve_op, Circuit, Element, Options, SourceValue, GROUND};

fn main() -> Result<(), voltaris_solver::SolveError> {
    let circuit = Circuit {
        elements: vec![
            Element::VoltageSource {
                name: "V1".into(),
                p: "input".into(),
                n: GROUND.into(),
                value: SourceValue::Dc(12.0),
            },
            Element::Resistor {
                name: "R1".into(),
                a: "input".into(),
                b: "output".into(),
                r: 10.0,
            },
            Element::Resistor {
                name: "R2".into(),
                a: "output".into(),
                b: GROUND.into(),
                r: 20.0,
            },
        ],
        ..Circuit::default()
    };

    let solution = solve_op(&circuit, &Options::default())?;
    assert!((solution.values["output"] - 8.0).abs() < 1e-9);
    Ok(())
}
```

Run it with:

```sh
cargo run --locked --example voltage_divider
# Output voltage: 8.000 V
```

The full API is documented in the source; build and open it locally with:

```sh
cargo doc --open
```

## Limitations

- Only DC operating point, transient and parameter continuation are implemented; there is no AC
  or small-signal analysis.
- The element set is deliberately small: no MOSFETs, BJTs, switches, transmission lines or
  subcircuits.
- There is no netlist parser; circuits are built in code with `Circuit` and `Element`.
- The solver is not a drop-in replacement for ngspice. It aims at the circuits Voltaris needs
  (power converters and their control loops), not at full SPICE compatibility.

## Development

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo run --locked --example voltage_divider
```

CI runs the same checks on every push and pull request. See [CONTRIBUTING.md](CONTRIBUTING.md)
for the short version of how to send a change.

## License

Licensed under the MIT License. See [LICENSE](LICENSE).
