//! Sparse linear solves with a fixed pattern: the symbolic analysis (ordering, fill-in) is done
//! once per pattern and reused by every Newton iteration and every step of a continuation.

use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::Lu;
use faer::sparse::linalg::solvers::SymbolicLu;
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef, Triplet};
use faer::Mat;

use crate::SolveError;

pub(crate) struct Linear {
    n: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    symbolic: Option<SymbolicLu<usize>>,
}

/// The analysis of the last pattern this thread used: the next calculation of the same circuit
/// (new parameters, the same structure) starts from it.
type Analysed = (Vec<usize>, Vec<usize>, SymbolicLu<usize>);
thread_local! {
    static LAST: std::cell::RefCell<Option<Analysed>> = const { std::cell::RefCell::new(None) };
}

impl Linear {
    /// A solver for an `n` by `n` matrix whose entries are among `positions` (row, column).
    pub(crate) fn new(n: usize, mut positions: Vec<(usize, usize)>) -> Self {
        // faer's default is a thread pool; for matrices of this size its start-up costs several
        // times more than the factorization, and the application calculates cases in parallel
        // itself.
        static SEQUENTIAL: std::sync::Once = std::sync::Once::new();
        SEQUENTIAL.call_once(|| faer::set_global_parallelism(faer::Par::Seq));
        let mut linear = Self {
            n,
            col_ptr: Vec::new(),
            row_idx: Vec::new(),
            symbolic: None,
        };
        linear.set_pattern(&mut positions);
        let reused = LAST.with(|last| {
            last.borrow().as_ref().and_then(|(ptr, idx, symbolic)| {
                (*ptr == linear.col_ptr && *idx == linear.row_idx).then(|| symbolic.clone())
            })
        });
        linear.symbolic = reused;
        linear
    }

    fn set_pattern(&mut self, positions: &mut Vec<(usize, usize)>) {
        // Column by column, rows ascending.
        positions.sort_unstable_by_key(|&(r, c)| (c, r));
        positions.dedup();
        self.col_ptr = vec![0; self.n + 1];
        self.row_idx = Vec::with_capacity(positions.len());
        for &(r, c) in positions.iter() {
            self.col_ptr[c + 1] += 1;
            self.row_idx.push(r);
        }
        for c in 0..self.n {
            self.col_ptr[c + 1] += self.col_ptr[c];
        }
        self.symbolic = None;
    }

    /// Position of the entry in the values, if the pattern has it.
    fn position(&self, row: usize, col: usize) -> Option<usize> {
        let (start, end) = (self.col_ptr[col], self.col_ptr[col + 1]);
        self.row_idx[start..end]
            .binary_search(&row)
            .ok()
            .map(|k| start + k)
    }

    /// Adds the positions that the pattern lacks (it should not happen: the pattern is made from
    /// what the expressions depend on) and forgets the analysis.
    fn grow(&mut self, jac: &[Triplet<usize, usize, f64>]) {
        let mut positions: Vec<(usize, usize)> = (0..self.n)
            .flat_map(|c| {
                self.row_idx[self.col_ptr[c]..self.col_ptr[c + 1]]
                    .iter()
                    .map(move |&r| (r, c))
            })
            .collect();
        positions.extend(jac.iter().map(|t| (t.row, t.col)));
        self.set_pattern(&mut positions);
    }

    /// Solves `J y = rhs` for the matrix given as triplets (duplicates add up).
    pub(crate) fn solve(
        &mut self,
        jac: &[Triplet<usize, usize, f64>],
        rhs: &[f64],
    ) -> Result<Vec<f64>, SolveError> {
        let n = self.n;
        let mut values = vec![0.0; self.row_idx.len()];
        for t in jac {
            match self.position(t.row, t.col) {
                Some(k) => values[k] += t.val,
                None => {
                    self.grow(jac);
                    return self.solve(jac, rhs);
                }
            }
        }
        let pattern =
            SymbolicSparseColMatRef::new_checked(n, n, &self.col_ptr, None, &self.row_idx);
        if self.symbolic.is_none() {
            let symbolic = SymbolicLu::try_new(pattern).map_err(|_| SolveError::Singular)?;
            LAST.with(|last| {
                *last.borrow_mut() =
                    Some((self.col_ptr.clone(), self.row_idx.clone(), symbolic.clone()));
            });
            self.symbolic = Some(symbolic);
        }
        let matrix = SparseColMatRef::new(pattern, &values);
        let symbolic = self.symbolic.clone().expect("analysed above");
        let lu = Lu::try_new_with_symbolic(symbolic, matrix).map_err(|_| SolveError::Singular)?;
        let mut y = Mat::<f64>::from_fn(n, 1, |i, _| rhs[i]);
        lu.solve_in_place(y.as_mut());
        let y: Vec<f64> = (0..n).map(|i| y[(i, 0)]).collect();
        if y.iter().all(|v| v.is_finite()) {
            Ok(y)
        } else {
            Err(SolveError::Singular)
        }
    }
}
