//! The working operating point by continuation in the parameter.
//!
//! Continuation in the parameter of a circuit (see [`Circuit::parameter`]): a source is scaled by
//! `λ`. At `λ = 0` the operating point is easy to find (in a circuit whose source is a demand, it
//! is the circuit with no load). Then `λ` rises from 0 to 1 and the solution is followed along
//! the path it takes, one predictor-corrector step after another with the length of the step along
//! the path (pseudo-arclength) as the parameter, so the path can be followed past a point where
//! `λ` turns back. That point is the fold: the circuit cannot give more, and the `λ` there is
//! the share of the parameter that can be reached.

use crate::Circuit;
use crate::{
    assemble, newton, robust_newton, solution, solve_linear, start, start_from_zero, weight,
    Constraint, Options, Solution, SolveError, System,
};

/// Where following the parameter from 0 to 1 got.
#[derive(Debug, Clone, PartialEq)]
pub enum ContinuationOutcome {
    /// The working operating point at `λ = 1`.
    Reached(Solution),
    /// The path turns back at `reached` (0 to 1) of the parameter. `end` is what Newton finds at
    /// `λ = 1` from there, if it finds anything.
    Turned {
        /// The share of the parameter that can be reached before the fold.
        reached: f64,
        /// A solution at `λ = 1` found from the fold, if any.
        end: Option<Solution>,
    },
}

/// First step along the path, as a share of the parameter range.
const FIRST_STEP: f64 = 0.05;
/// Iterations a corrector may take before the step is cut.
const STEP_ITERATIONS: usize = 25;
/// How far the corrector may move from the predictor, in steps: `SLACK` plus `BEND` times the
/// change of direction along the step; and the least cosine between the directions of the path at
/// the two ends of a step (60 degrees).
const SLACK: f64 = 0.1;
const BEND: f64 = 2.0;
const MIN_TURN: f64 = 0.5;
const MAX_STEPS: usize = 4000;
/// A step cannot get shorter than this (in the weighted metric) before the path is given up.
const MIN_STEP: f64 = 1e-7;

fn dot(sys: &System, a: &[f64], b: &[f64]) -> f64 {
    (0..sys.size()).map(|i| weight(sys, i) * a[i] * b[i]).sum()
}

/// A point of the path and the direction it goes on in (unit length).
struct Point {
    x: Vec<f64>,
    tangent: Vec<f64>,
}

/// The unknown that changes most along `tangent` (in the weighted metric): fixing it gives the
/// steps along the path.
fn pin_of(sys: &System, tangent: &[f64]) -> usize {
    (0..sys.size())
        .max_by(|&a, &b| {
            (weight(sys, a) * tangent[a] * tangent[a])
                .total_cmp(&(weight(sys, b) * tangent[b] * tangent[b]))
        })
        .expect("a system has unknowns")
}

/// The tangent at `x`, going the way of `previous`; `pin` is an unknown that changes along it.
fn tangent_at(
    sys: &System,
    x: &[f64],
    pin: usize,
    previous: &[f64],
    options: &Options,
) -> Result<Vec<f64>, SolveError> {
    let constraint = Constraint {
        index: pin,
        value: x[pin],
    };
    let (_, jac, _) = assemble(sys, x, options, Some(&constraint));
    let mut rhs = vec![0.0; sys.size()];
    *rhs.last_mut().expect("a system has unknowns") = 1.0;
    let mut t = solve_linear(sys, &jac, &rhs)?;
    let length = dot(sys, &t, &t).sqrt();
    if !(length.is_finite() && length > 0.0) {
        return Err(SolveError::Singular);
    }
    t.iter_mut().for_each(|v| *v /= length);
    if dot(sys, &t, previous) < 0.0 {
        t.iter_mut().for_each(|v| *v = -*v);
    }
    Ok(t)
}

/// One step of length `h` along the path from `from`: the predictor goes straight on, the
/// corrector brings it back to the path with the most changing unknown held at its predicted
/// value. Returns the new point and the number of iterations.
fn step(
    sys: &System,
    from: &Point,
    h: f64,
    options: &Options,
) -> Result<(Point, usize), SolveError> {
    let predicted: Vec<f64> = from
        .x
        .iter()
        .zip(&from.tangent)
        .map(|(x, t)| x + h * t)
        .collect();
    let pin = pin_of(sys, &from.tangent);
    let mut x = predicted.clone();
    let constraint = Constraint {
        index: pin,
        value: predicted[pin],
    };
    let iterations = newton(sys, &mut x, Some(&constraint), options)?;
    let tangent = tangent_at(sys, &x, pin, &from.tangent, options)?;
    // A corrector that lands farther from the predictor than the bending of the path explains
    // (about `h` times the change of direction) has jumped to another branch: the step was too
    // long. So has one that ends where the path points another way altogether.
    let moved: Vec<f64> = x.iter().zip(&predicted).map(|(a, b)| a - b).collect();
    let bent: Vec<f64> = tangent
        .iter()
        .zip(&from.tangent)
        .map(|(a, b)| a - b)
        .collect();
    let allowed = (SLACK + BEND * dot(sys, &bent, &bent).sqrt()) * h;
    if dot(sys, &moved, &moved).sqrt() > allowed || dot(sys, &tangent, &from.tangent) < MIN_TURN {
        return Err(SolveError::Singular);
    }
    Ok((Point { x, tangent }, iterations))
}

/// Newton at `λ = 1` from `x`; when that fails, from the start values of the circuit and from
/// all zero (the state past a fold is wherever the circuit collapses to).
fn at_full(sys: &System, circuit: &Circuit, x: &[f64], options: &Options) -> Option<Solution> {
    let k = sys.parameter?;
    let patient = Options {
        max_iterations: options.max_iterations.max(150),
        ..options.clone()
    };
    let full = Constraint {
        index: k,
        value: 1.0,
    };
    let starts = [
        x.to_vec(),
        start(sys, circuit, &patient),
        start_from_zero(sys, &patient),
    ];
    starts.into_iter().find_map(|mut x| {
        x[k] = 1.0;
        let iterations = robust_newton(sys, &mut x, Some(&full), &patient).ok()?;
        Some(solution(sys, &x, iterations))
    })
}

/// Follows the working operating point of `circuit` (with a [`Circuit::parameter`]) from `λ = 0` to `λ = 1`.
pub fn solve_continuation(
    circuit: &Circuit,
    options: &Options,
) -> Result<ContinuationOutcome, SolveError> {
    crate::check_options(options)?;
    let sys = crate::build_system(circuit, false)?;
    let k = sys
        .parameter
        .ok_or_else(|| SolveError::UnknownName("the parameter source".into()))?;
    let mut x = start(&sys, circuit, options);
    robust_newton(
        &sys,
        &mut x,
        Some(&Constraint {
            index: k,
            value: 0.0,
        }),
        options,
    )?;
    let mut tangent = vec![0.0; sys.size()];
    tangent[k] = 1.0 / weight(&sys, k).sqrt();
    let mut at = Point { x, tangent };

    // A step that does not settle quickly is too long: it is cut, not iterated on.
    let stepping = Options {
        max_iterations: STEP_ITERATIONS,
        ..options.clone()
    };
    let options = &stepping;
    let first = FIRST_STEP * weight(&sys, k).sqrt();
    let mut h = first;
    for _ in 0..MAX_STEPS {
        if options.stopped() {
            return Err(SolveError::Cancelled);
        }
        // Close enough to the end: the step that lands on the `λ = 1` (by the prediction).
        let rate = at.tangent[k];
        if rate > 0.0 && at.x[k] + h * rate >= 1.0 {
            h = (1.0 - at.x[k]) / rate;
        }
        match step(&sys, &at, h, options) {
            Ok((next, iterations)) => {
                if next.tangent[k] < 0.0 {
                    return Ok(fold(&sys, circuit, at, h, options));
                }
                if next.x[k] >= 1.0 - 1e-6 {
                    // On the path, at the `λ = 1`: only the last decimals are left.
                    if let Some(met) = at_full(&sys, circuit, &next.x, options) {
                        return Ok(ContinuationOutcome::Reached(met));
                    }
                }
                at = next;
                if iterations <= 4 {
                    h *= 1.6;
                } else if iterations > 10 {
                    h *= 0.6;
                }
            }
            Err(_) => {
                h /= 2.0;
                if h < MIN_STEP {
                    return Ok(short(&sys, circuit, &at.x, options));
                }
            }
        }
    }
    Ok(short(&sys, circuit, &at.x, options))
}

fn short(sys: &System, circuit: &Circuit, x: &[f64], options: &Options) -> ContinuationOutcome {
    let k = sys.parameter.expect("a parameter system");
    ContinuationOutcome::Turned {
        reached: x[k].clamp(0.0, 1.0),
        end: at_full(sys, circuit, x, options),
    }
}

/// The path turns back within `h` of `at`: finds the turning point by bisection on the length.
fn fold(
    sys: &System,
    circuit: &Circuit,
    at: Point,
    h: f64,
    options: &Options,
) -> ContinuationOutcome {
    let k = sys.parameter.expect("a parameter system");
    let (mut lo, mut hi) = (0.0, h);
    let mut best = at.x.clone();
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        match step(sys, &at, mid, options) {
            Ok((p, _)) if p.tangent[k] > 0.0 => {
                lo = mid;
                best = p.x;
            }
            _ => hi = mid,
        }
    }
    short(sys, circuit, &best, options)
}
