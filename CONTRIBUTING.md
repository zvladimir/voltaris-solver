# Contributing

Thanks for taking a look at `voltaris-solver`.

## Reporting a bug

Open an issue with:

- what you built (a minimal `Circuit` if possible),
- what you expected and what happened,
- the Rust version (`rustc --version`) and the crate revision.

A small failing test is the most useful report.

## Sending a change

1. Fork the repository and create a branch.
2. Keep the change focused, and add a test for a bug fix or a new element.
3. Run the same checks as CI:

   ```sh
   cargo fmt --check
   cargo clippy --locked --all-targets -- -D warnings
   cargo test --locked --all-targets
   RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
   ```

4. Open a pull request with a short description of the problem and the solution.

By contributing, you agree that your contribution is licensed under the MIT License (see
[LICENSE](LICENSE)).
