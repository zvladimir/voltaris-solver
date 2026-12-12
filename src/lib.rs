//! A standalone circuit solver: the operating point, transient response and parameter
//! continuation of a [`Circuit`] by Newton iteration on the modified nodal equations, with the
//! derivatives from automatic differentiation of the element expressions and a sparse LU for
//! every step.
//!
//! Unknowns: the voltage of every node except ground, then the current of every voltage source,
//! probe and inductor (from its positive node through it). Equation `k < nodes` is the sum of
//! the currents that leave node `k`; the others are the voltage constraints of the branches.
//! Results are keyed like ngspice's `.op`: a node name, or `<element>#branch`.
//!
//! The crate depends on no other Voltaris crate: the circuit description ([`Circuit`],
//! [`Element`], [`Expr`]) lives here, and callers build it.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(missing_debug_implementations)]

mod circuit;
mod continuation;
mod dual;
mod eval;
mod expr;
mod linear;
mod tran;

pub use circuit::{
    branch, Circuit, Element, SourceValue, DIODE_I_MAX, DIODE_REVERSE_FADE, GROUND, THERMAL_VOLTAGE,
};
pub use continuation::{solve_continuation, ContinuationOutcome};
pub use expr::{call, i, max, min, num, v, BinOp, Expr};
pub use tran::{solve_tran, TranOptions, TranSolution};

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use faer::sparse::Triplet;

use eval::{compile, Compiled, Names};

/// Conductance from every node to ground, so that a floating node has a solution.
const GMIN: f64 = 1e-12;
/// Leak of the node of a lag element, as in the netlist.
const R_LEAK: f64 = 1e9;
/// A residual (amperes or volts) below this needs no more iterations.
const RESIDUAL_TOL: f64 = 1e-11;
/// A residual below this share of the size of its equation is small (see [`assemble`]).
const RESIDUAL_REL: f64 = 1e-8;
/// From this iteration on a small residual ends the iteration even if the steps are not small.
const LATE_ITERATION: usize = 12;

/// Why a solve did not produce a result.
#[derive(Debug, Clone, PartialEq)]
pub enum SolveError {
    /// An expression names a node, element or function that does not exist.
    UnknownName(String),
    /// The circuit, an expression or the options are not usable as written.
    BadInput(String),
    /// The equations have no unique solution (a loop of voltage sources, say).
    Singular,
    /// Newton iteration did not settle within the limit.
    NoConvergence {
        /// The iteration limit that was reached.
        iterations: usize,
    },
    /// A value became infinite or not a number.
    NotFinite,
    /// A transient step stayed too hard however short it was made.
    StepFailed {
        /// The time the step started from.
        time: f64,
    },
    /// The caller asked to stop.
    Cancelled,
    /// A transient analysis would need more steps than allowed.
    TooManySteps,
}

impl fmt::Display for SolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownName(n) => write!(f, "unknown name {n}"),
            Self::BadInput(m) => write!(f, "bad input: {m}"),
            Self::Singular => f.write_str("the equations are singular"),
            Self::NoConvergence { iterations } => {
                write!(f, "no convergence in {iterations} iterations")
            }
            Self::NotFinite => f.write_str("a value is not finite"),
            Self::StepFailed { time } => write!(f, "no convergence at t = {time:e} s"),
            Self::Cancelled => f.write_str("cancelled"),
            Self::TooManySteps => f.write_str("too many steps"),
        }
    }
}

impl std::error::Error for SolveError {}

/// Solver options shared by the operating point, continuation and transient analyses.
///
/// The transient analysis sets [`time`](Self::time) and [`params`](Self::params) for every step;
/// callers normally only adjust [`reltol`](Self::reltol), [`max_iterations`](Self::max_iterations)
/// and [`stop`](Self::stop).
#[derive(Debug, Clone)]
pub struct Options {
    /// The time at which expressions are evaluated.
    pub time: f64,
    /// Conductance from every node to ground; keeps a floating node solvable.
    pub gmin: f64,
    /// Values of the internal parameter slots used by transient analysis. Most callers leave this
    /// empty: the solver fills it while integrating.
    pub params: std::sync::Arc<[f64]>,
    /// Relative tolerance on a Newton step: below it the point has settled.
    pub reltol: f64,
    /// Greatest number of Newton iterations before the solve gives up.
    pub max_iterations: usize,
    /// Try `gmin` stepping when Newton does not converge.
    pub gmin_stepping: bool,
    /// Set by another thread to make every loop of the solver return [`SolveError::Cancelled`]
    /// at its next iteration (a time limit, the user pressing cancel).
    pub stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl Options {
    /// Whether the caller asked to stop.
    pub(crate) fn stopped(&self) -> bool {
        self.stop
            .as_ref()
            .is_some_and(|s| s.load(std::sync::atomic::Ordering::Relaxed))
    }
}

/// Rejects options that would make a loop meaningless (a negative or infinite `gmin`, a NaN
/// tolerance) instead of running with them.
pub(crate) fn check_options(options: &Options) -> Result<(), SolveError> {
    if !(options.gmin >= 0.0 && options.gmin.is_finite()) {
        return Err(SolveError::BadInput(
            "gmin must be finite and not negative".into(),
        ));
    }
    if !(options.reltol >= 0.0 && options.reltol.is_finite()) {
        return Err(SolveError::BadInput(
            "reltol must be finite and not negative".into(),
        ));
    }
    if !options.time.is_finite() {
        return Err(SolveError::BadInput(
            "the evaluation time must be finite".into(),
        ));
    }
    Ok(())
}

impl Default for Options {
    fn default() -> Self {
        Self {
            time: 0.0,
            gmin: GMIN,
            params: std::sync::Arc::from(Vec::new()),
            reltol: 1e-6,
            max_iterations: 150,
            gmin_stepping: true,
            stop: None,
        }
    }
}

/// The operating point of a circuit.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// Node voltages by name and branch currents as `<element>#branch`.
    pub values: BTreeMap<String, f64>,
    /// Newton iterations taken to reach the point.
    pub iterations: usize,
}

/// The equations of a circuit, ready to be evaluated at any point.
pub(crate) struct System {
    /// The unknown that is the parameter, if the circuit has a parameter source; its equation is the
    /// last one.
    parameter: Option<usize>,
    pub(crate) node_names: Vec<String>,
    pub(crate) branch_names: Vec<String>,
    /// `residual[row] += expr(x)`.
    terms: Vec<(usize, Compiled)>,
    /// Nodes that an element fixes to a value: where Newton starts for them.
    starts: Vec<(usize, Compiled)>,
    /// Capacitors and inductors, in a transient analysis.
    dynamics: Vec<Dynamic>,
    /// Number of [`Compiled::Param`] slots.
    pub(crate) n_params: usize,
    /// Sparse solver with the pattern of the Jacobian found so far.
    linear: std::cell::RefCell<linear::Linear>,
}

impl System {
    pub(crate) fn nodes(&self) -> usize {
        self.node_names.len()
    }

    /// Number of unknowns, which is also the number of equations.
    pub(crate) fn size(&self) -> usize {
        self.node_names.len() + self.branch_names.len() + usize::from(self.parameter.is_some())
    }
}

fn node_set(elements: &[Element]) -> Vec<String> {
    let mut names = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut add = |n: &String| {
        if n != GROUND && seen.insert(n.clone()) {
            names.push(n.clone());
        }
    };
    for e in elements {
        match e {
            Element::Comment(_) => {}
            Element::Resistor { a, b, .. }
            | Element::Capacitor { a, b, .. }
            | Element::Inductor { a, b, .. }
            | Element::Probe { a, b, .. } => {
                add(a);
                add(b);
            }
            Element::Diode { a, k, .. } => {
                add(a);
                add(k);
            }
            Element::VoltageSource { p, n, .. } => {
                add(p);
                add(n);
            }
            Element::CurrentSource { from, to, .. } => {
                add(from);
                add(to);
            }
            Element::Lag { node, .. } => add(node),
        }
    }
    names
}

/// The slots of [`Compiled::Param`] before the states: `1 / h` (backward Euler) or `2 / h`
/// (trapezoid), and 1 for the trapezoid, 0 for backward Euler.
pub(crate) const P_ALPHA: usize = 0;
pub(crate) const P_TRAP: usize = 1;
const P_STATES: usize = 2;

/// A capacitor or an inductor in a transient analysis, with two numbers of memory at `slot`.
pub(crate) struct Dynamic {
    /// Capacitor: nodes. Inductor: nodes and the unknown of its current.
    a: Option<usize>,
    b: Option<usize>,
    inductor: Option<usize>,
    slot: usize,
    /// Capacitor: the current that leaves `a`, from the state of the step before.
    current: Compiled,
}

/// Rejects circuits that the solver cannot interpret: duplicate element names, element values
/// that would make an equation meaningless, and a parameter that is not a DC voltage source.
fn validate_circuit(circuit: &Circuit) -> Result<(), SolveError> {
    let mut names = HashSet::new();
    for element in &circuit.elements {
        let name = match element {
            Element::Comment(_) => continue,
            Element::Resistor { name, r, .. } => {
                if !(*r != 0.0 && r.is_finite()) {
                    return Err(SolveError::BadInput(format!(
                        "resistor {name} needs a finite, non-zero resistance"
                    )));
                }
                name
            }
            Element::Capacitor { name, c, .. } => {
                if !c.is_finite() {
                    return Err(SolveError::BadInput(format!(
                        "capacitor {name} needs a finite capacitance"
                    )));
                }
                name
            }
            Element::Inductor { name, l, .. } => {
                if !l.is_finite() {
                    return Err(SolveError::BadInput(format!(
                        "inductor {name} needs a finite inductance"
                    )));
                }
                name
            }
            Element::Diode { name, is, n, .. } => {
                if !(*is > 0.0 && is.is_finite()) {
                    return Err(SolveError::BadInput(format!(
                        "diode {name} needs a finite, positive saturation current"
                    )));
                }
                if !(*n > 0.0 && n.is_finite()) {
                    return Err(SolveError::BadInput(format!(
                        "diode {name} needs a finite, positive emission coefficient"
                    )));
                }
                name
            }
            Element::VoltageSource { name, value, .. } => {
                match value {
                    SourceValue::Dc(value) if !value.is_finite() => {
                        return Err(SolveError::BadInput(format!(
                            "source {name} needs a finite voltage"
                        )))
                    }
                    SourceValue::Ramp { rise, value } => {
                        if !(*rise > 0.0 && rise.is_finite()) {
                            return Err(SolveError::BadInput(format!(
                                "the ramp of source {name} needs a finite, positive rise time"
                            )));
                        }
                        if !value.is_finite() {
                            return Err(SolveError::BadInput(format!(
                                "source {name} needs a finite voltage"
                            )));
                        }
                    }
                    SourceValue::Dc(_) | SourceValue::Expr(_) => {}
                }
                name
            }
            Element::Lag { name, tau, .. } => {
                if !(*tau > 0.0 && tau.is_finite()) {
                    return Err(SolveError::BadInput(format!(
                        "lag {name} needs a finite, positive time constant"
                    )));
                }
                name
            }
            Element::CurrentSource { name, .. } | Element::Probe { name, .. } => name,
        };
        if !names.insert(name) {
            return Err(SolveError::BadInput(format!(
                "element name {name} is used more than once"
            )));
        }
    }
    if let Some(parameter) = &circuit.parameter {
        match circuit
            .elements
            .iter()
            .find(|e| matches!(e, Element::VoltageSource { name, .. } if name == parameter))
        {
            None => {
                return Err(SolveError::BadInput(format!(
                    "the parameter source {parameter} does not exist"
                )))
            }
            Some(Element::VoltageSource {
                value: SourceValue::Dc(_),
                ..
            }) => {}
            Some(_) => {
                return Err(SolveError::BadInput(format!(
                    "the parameter source {parameter} must be a DC voltage source"
                )))
            }
        }
    }
    Ok(())
}

pub(crate) fn build_system(circuit: &Circuit, dynamic: bool) -> Result<System, SolveError> {
    validate_circuit(circuit)?;
    let node_names = node_set(&circuit.elements);
    let nodes: HashMap<String, usize> = node_names
        .iter()
        .enumerate()
        .map(|(k, n)| (n.clone(), k))
        .collect();
    let mut branch_names = Vec::new();
    for e in &circuit.elements {
        if let Element::VoltageSource { name, .. }
        | Element::Probe { name, .. }
        | Element::Inductor { name, .. } = e
        {
            branch_names.push(name.clone());
        }
    }
    // A node named like the current of an element (a node `V1#branch` next to the source `V1`)
    // would give two different results under one key.
    for name in &branch_names {
        let key = branch(name);
        if nodes.contains_key(&key) {
            return Err(SolveError::BadInput(format!(
                "node {key} has the same name as the current of {name}"
            )));
        }
    }
    let branches: HashMap<String, usize> = branch_names
        .iter()
        .enumerate()
        .map(|(k, n)| (n.clone(), node_names.len() + k))
        .collect();
    let names = Names {
        nodes: &nodes,
        branches: &branches,
    };
    let parameter_source = circuit.parameter.as_deref();
    let parameter = parameter_source.map(|_| node_names.len() + branch_names.len());

    let node = |n: &String| Compiled::Unknown(nodes.get(n).copied());
    let row = |n: &String| nodes.get(n).copied();
    let num = Compiled::Num;
    let sub = |a: Compiled, b: Compiled| Compiled::Bin(BinOp::Sub, Box::new(a), Box::new(b));
    let mul = |a: Compiled, b: Compiled| Compiled::Bin(BinOp::Mul, Box::new(a), Box::new(b));
    let div = |a: Compiled, b: Compiled| Compiled::Bin(BinOp::Div, Box::new(a), Box::new(b));
    let neg = |a: Compiled| Compiled::Neg(Box::new(a));

    let mut terms: Vec<(usize, Compiled)> = Vec::new();
    let mut dynamics: Vec<Dynamic> = Vec::new();
    let mut params = P_STATES;
    let mut starts: Vec<(usize, Compiled)> = Vec::new();
    // A current `i` flowing out of node `a` and into node `b`.
    let flow =
        |terms: &mut Vec<(usize, Compiled)>, a: Option<usize>, b: Option<usize>, i: Compiled| {
            if let Some(a) = a {
                terms.push((a, i.clone()));
            }
            if let Some(b) = b {
                terms.push((b, neg(i)));
            }
        };

    for e in &circuit.elements {
        match e {
            Element::Comment(_) => {}
            // Open in a static analysis.
            Element::Capacitor { a, b, c, .. } => {
                if dynamic {
                    let (current, slot) = (cap_current(&node(a), &node(b), *c, params), params);
                    params += 2;
                    flow(&mut terms, row(a), row(b), current.clone());
                    dynamics.push(Dynamic {
                        a: row(a),
                        b: row(b),
                        inductor: None,
                        slot,
                        current,
                    });
                }
            }
            Element::Resistor { a, b, r, .. } => {
                let i = div(sub(node(a), node(b)), num(*r));
                flow(&mut terms, row(a), row(b), i);
            }
            Element::Diode { a, k, is, n, .. } => {
                let i = Compiled::Diode {
                    vd: Box::new(sub(node(a), node(k))),
                    is: *is,
                    n: *n,
                };
                flow(&mut terms, row(a), row(k), i);
            }
            Element::CurrentSource {
                from, to, value, ..
            } => {
                flow(&mut terms, row(from), row(to), compile(value, &names)?);
            }
            Element::Lag {
                node: n,
                input,
                tau,
                ..
            } => {
                let lag = div(sub(node(n), compile(input, &names)?), num(*tau));
                if let Some(k) = row(n) {
                    starts.push((k, compile(input, &names)?));
                }
                flow(&mut terms, row(n), None, lag);
                flow(&mut terms, row(n), None, div(node(n), num(R_LEAK)));
                if dynamic {
                    // A capacitor of 1 F from the node to ground.
                    let ground = Compiled::Unknown(None);
                    let (current, slot) = (cap_current(&node(n), &ground, 1.0, params), params);
                    params += 2;
                    flow(&mut terms, row(n), None, current.clone());
                    dynamics.push(Dynamic {
                        a: row(n),
                        b: None,
                        inductor: None,
                        slot,
                        current,
                    });
                }
            }
            Element::VoltageSource { name, p, n, value } => {
                let k = branches[name];
                let target = match value {
                    // The parameter is an unknown of the system, so a path can be followed in it.
                    SourceValue::Dc(x) if Some(name.as_str()) == parameter_source => {
                        mul(Compiled::Unknown(parameter), num(*x))
                    }
                    SourceValue::Dc(x) => num(*x),
                    SourceValue::Ramp { rise, value } => {
                        // min(1, t / rise) * value
                        let ramp = Expr::Call(
                            "min".into(),
                            vec![Expr::Num(1.0), Expr::Time / Expr::Num(*rise)],
                        );
                        mul(compile(&ramp, &names)?, num(*value))
                    }
                    SourceValue::Expr(x) => compile(x, &names)?,
                };
                if let (Some(kp), None) = (row(p), row(n)) {
                    starts.push((kp, target.clone()));
                }
                flow(&mut terms, row(p), row(n), Compiled::Unknown(Some(k)));
                terms.push((k, sub(sub(node(p), node(n)), target)));
            }
            Element::Inductor { name, a, b, l } if dynamic => {
                // v = L di/dt, with the state of the step before at `slot`.
                let k = branches[name];
                let slot = params;
                params += 2;
                let p = |i| Compiled::Param(i);
                let i_now = Compiled::Unknown(Some(k));
                let di = sub(i_now.clone(), p(slot));
                let rhs = sub(
                    mul(num(*l), mul(p(P_ALPHA), di)),
                    mul(p(P_TRAP), p(slot + 1)),
                );
                flow(&mut terms, row(a), row(b), i_now);
                terms.push((k, sub(sub(node(a), node(b)), rhs)));
                dynamics.push(Dynamic {
                    a: row(a),
                    b: row(b),
                    inductor: Some(k),
                    slot,
                    current: Compiled::Num(0.0),
                });
            }
            Element::Probe { name, a, b } | Element::Inductor { name, a, b, .. } => {
                let k = branches[name];
                flow(&mut terms, row(a), row(b), Compiled::Unknown(Some(k)));
                terms.push((k, sub(node(a), node(b))));
            }
        }
    }
    let size = node_names.len() + branch_names.len() + usize::from(parameter.is_some());
    // Where the Jacobian can have entries: whatever an equation depends on, in any branch.
    let mut positions: Vec<(usize, usize)> = (0..node_names.len()).map(|k| (k, k)).collect();
    let mut deps = Vec::new();
    for (row, expr) in &terms {
        deps.clear();
        expr.dependencies(&mut deps);
        positions.extend(deps.iter().map(|&d| (*row, d)));
    }
    if let Some(k) = parameter {
        // The equation that fixes the parameter; the ones that fix another unknown are added to the
        // pattern when the continuation first needs them.
        positions.push((size - 1, k));
    }
    Ok(System {
        dynamics,
        n_params: params,
        linear: std::cell::RefCell::new(linear::Linear::new(size, positions)),
        parameter,
        node_names,
        branch_names,
        terms,
        starts,
    })
}

/// The extra equation of a system with a parameter: one unknown is fixed. With the parameter itself it
/// is a point of the path at a given parameter; with another unknown (the one that changes most
/// along the path there) it is a step along the path, and the parameter is free to turn back.
pub(crate) struct Constraint {
    pub(crate) index: usize,
    pub(crate) value: f64,
}

/// Weight of unknown `i` in the length of a step along the path: a volt counts as a volt, and the
/// whole parameter range (0 to 1) as [`parameter_scale`] volts.
pub(crate) fn weight(sys: &System, i: usize) -> f64 {
    if sys.parameter == Some(i) {
        let w = parameter_scale(sys);
        w * w
    } else {
        1.0
    }
}

/// The length of the whole parameter range along the path, in volts. The path is as long as the
/// voltages of all nodes together change, which grows with the size of the circuit; a range of
/// fixed length would make the steps in the parameter tiny for a big one.
pub(crate) fn parameter_scale(sys: &System) -> f64 {
    50.0_f64.max(10.0 * (sys.size() as f64).sqrt())
}

type Triplets = Vec<Triplet<usize, usize, f64>>;

/// What [`assemble`] gives: the residual, the Jacobian, and per equation the sum of the sizes of
/// the terms (to say what a small residual is).
type Assembled = (Vec<f64>, Triplets, Vec<f64>);

/// Residual and Jacobian (as triplets) at `x`. The last equation of a system with a parameter is the
/// `constraint`.
pub(crate) fn assemble(
    sys: &System,
    x: &[f64],
    options: &Options,
    constraint: Option<&Constraint>,
) -> Assembled {
    let (time, gmin) = (options.time, options.gmin);
    let mut f = vec![0.0; sys.size()];
    let mut scale = vec![0.0; sys.size()];
    let mut jac = Vec::with_capacity(sys.terms.len() * 3 + sys.nodes());
    for (row, expr) in &sys.terms {
        let d = expr.eval(x, time, &options.params);
        f[*row] += d.v;
        if *row < sys.nodes() {
            scale[*row] += d.v.abs();
        }
        for &(col, val) in &d.d {
            jac.push(Triplet {
                row: *row,
                col,
                val,
            });
        }
    }
    for k in 0..sys.nodes() {
        f[k] += gmin * x[k];
        scale[k] += (gmin * x[k]).abs();
        jac.push(Triplet {
            row: k,
            col: k,
            val: gmin,
        });
    }
    if let (Some(_), Some(c)) = (sys.parameter, constraint) {
        let row = sys.size() - 1;
        f[row] = x[c.index] - c.value;
        scale[row] = x[c.index].abs() + c.value.abs();
        jac.push(Triplet {
            row,
            col: c.index,
            val: 1.0,
        });
    }
    // The size of an equation: for a node, the currents in it (the terms). A branch equation is
    // one term made of voltages, and its size is the voltages in it.
    for t in &jac {
        if t.row >= sys.nodes() && t.col < sys.nodes() {
            scale[t.row] += (t.val * x[t.col]).abs();
        }
    }
    (f, jac, scale)
}

/// The current into a capacitor `c` from `a` to `b`: `alpha c (v - v_before) - trap i_before`
/// (backward Euler: `c / h (v - v_before)`; trapezoid: `2 c / h (v - v_before) - i_before`).
fn cap_current(a: &Compiled, b: &Compiled, c: f64, slot: usize) -> Compiled {
    use BinOp::{Mul, Sub};
    let bin = |op, x, y| Compiled::Bin(op, Box::new(x), Box::new(y));
    let v = bin(Sub, a.clone(), b.clone());
    let dv = bin(Sub, v, Compiled::Param(slot));
    let charge = bin(
        Mul,
        Compiled::Num(c),
        bin(Mul, Compiled::Param(P_ALPHA), dv),
    );
    bin(
        Sub,
        charge,
        bin(Mul, Compiled::Param(P_TRAP), Compiled::Param(slot + 1)),
    )
}

/// The memory slot of the state of each capacitor (its voltage) and inductor (its current), and
/// whether it is an inductor. The error of a step is judged on these.
pub(crate) fn state_slots(sys: &System) -> Vec<(usize, bool)> {
    sys.dynamics
        .iter()
        .map(|d| (d.slot, d.inductor.is_some()))
        .collect()
}

/// What the capacitors and inductors remember after a step that ended at `x`; `params` are those
/// the step was taken with. The first two slots are left alone.
pub(crate) fn remember(sys: &System, x: &[f64], time: f64, params: &[f64]) -> Vec<f64> {
    let mut next = params.to_vec();
    let v = |a: Option<usize>, b: Option<usize>| a.map_or(0.0, |k| x[k]) - b.map_or(0.0, |k| x[k]);
    for d in &sys.dynamics {
        let voltage = v(d.a, d.b);
        match d.inductor {
            None => {
                next[d.slot] = voltage;
                next[d.slot + 1] = d.current.eval(x, time, params).v;
            }
            Some(k) => {
                next[d.slot] = x[k];
                next[d.slot + 1] = voltage;
            }
        }
    }
    next
}

/// Largest absolute value; infinite when any is not finite.
fn norm(f: &[f64]) -> f64 {
    f.iter().fold(0.0, |m, v| {
        if v.is_finite() {
            m.max(v.abs())
        } else {
            f64::INFINITY
        }
    })
}

/// Solves `J y = rhs` with the (reused) analysis of the system.
pub(crate) fn solve_linear(
    sys: &System,
    jac: &[Triplet<usize, usize, f64>],
    rhs: &[f64],
) -> Result<Vec<f64>, SolveError> {
    sys.linear.borrow_mut().solve(jac, rhs)
}

/// Where Newton starts: the guess of the circuit, then the nodes an element fixes (a converter's
/// efficiency, a source), which depend on each other and on the guess: a few passes bring them to
/// values a division can be taken by.
pub(crate) fn start(sys: &System, circuit: &Circuit, options: &Options) -> Vec<f64> {
    let mut x = vec![0.0; sys.size()];
    for (k, name) in sys.node_names.iter().enumerate() {
        if let Some(&v) = circuit.guess.get(name) {
            x[k] = v;
        }
    }
    settle_starts(sys, x, options)
}

/// Like [`start`], from all zero (nothing is known of the circuit).
pub(crate) fn start_from_zero(sys: &System, options: &Options) -> Vec<f64> {
    settle_starts(sys, vec![0.0; sys.size()], options)
}

fn settle_starts(sys: &System, mut x: Vec<f64>, options: &Options) -> Vec<f64> {
    for _ in 0..4 {
        for (k, expr) in &sys.starts {
            let v = expr.eval(&x, options.time, &options.params).v;
            if v.is_finite() {
                x[*k] = v;
            }
        }
    }
    x
}

/// Newton iteration from `x` (replaced by the result); returns the number of iterations.
pub(crate) fn newton(
    sys: &System,
    x: &mut Vec<f64>,
    constraint: Option<&Constraint>,
    options: &Options,
) -> Result<usize, SolveError> {
    let (mut f, mut jac, mut scale) = assemble(sys, x, options, constraint);
    for iteration in 1..=options.max_iterations {
        if options.stopped() {
            return Err(SolveError::Cancelled);
        }
        let residual = norm(&f);
        if !residual.is_finite() {
            return Err(SolveError::NotFinite);
        }
        // The equations hold as well as they can be evaluated: rounding noise, or small against
        // the currents in the equation (a node with almost no conductance has a big step for a
        // residual of no importance). A last resort: it can leave such a node far from its
        // voltage, so the steps are given time to settle first.
        if iteration > LATE_ITERATION
            && f.iter()
                .zip(&scale)
                .all(|(f, s)| f.abs() <= RESIDUAL_REL * s + RESIDUAL_TOL)
        {
            return Ok(iteration);
        }
        let minus_f: Vec<f64> = f.iter().map(|v| -v).collect();
        let dx = solve_linear(sys, &jac, &minus_f)?;
        // Halve the step while it makes the residual worse.
        let before = norm(&f);
        let mut alpha = 1.0;
        let mut next;
        loop {
            let trial: Vec<f64> = x.iter().zip(&dx).map(|(x, d)| x + alpha * d).collect();
            next = assemble(sys, &trial, options, constraint);
            if norm(&next.0) <= before || alpha < 0.01 {
                *x = trial;
                break;
            }
            alpha *= 0.5;
        }
        // The whole step, not the part the line search allowed: when it is below the tolerances,
        // the point is the solution however the residual looks (kinks make it jump).
        let settled = dx.iter().zip(x.iter()).enumerate().all(|(k, (d, x))| {
            let abs = if k < sys.nodes() { 1e-9 } else { 1e-12 };
            d.abs() <= options.reltol * x.abs() + abs
        });
        (f, jac, scale) = next;
        if settled {
            return Ok(iteration);
        }
    }
    Err(SolveError::NoConvergence {
        iterations: options.max_iterations,
    })
}

/// Like [`newton`]; when that fails, `gmin` stepping: with a large conductance from every node to
/// ground the equations are easy, and each solution is the start for a tenth of the conductance,
/// down to the real one.
pub(crate) fn robust_newton(
    sys: &System,
    x: &mut Vec<f64>,
    constraint: Option<&Constraint>,
    options: &Options,
) -> Result<usize, SolveError> {
    let first = x.clone();
    let error = match newton(sys, x, constraint, options) {
        Ok(n) => return Ok(n),
        Err(e) if !options.gmin_stepping => return Err(e),
        Err(e) => e,
    };
    *x = first;
    let mut g = 1e-2;
    let mut total = 0;
    while g > options.gmin {
        let o = Options {
            gmin: g,
            ..options.clone()
        };
        match newton(sys, x, constraint, &o) {
            Ok(n) => total += n,
            Err(_) => return Err(error),
        }
        g /= 10.0;
    }
    newton(sys, x, constraint, options)
        .map(|n| total + n)
        .map_err(|_| error)
}

/// Results by name: node voltages and `<element>#branch` currents.
pub(crate) fn solution(sys: &System, x: &[f64], iterations: usize) -> Solution {
    let mut values = BTreeMap::new();
    for (k, name) in sys.node_names.iter().enumerate() {
        values.insert(name.clone(), x[k]);
    }
    for (k, name) in sys.branch_names.iter().enumerate() {
        values.insert(branch(name), x[sys.nodes() + k]);
    }
    Solution { values, iterations }
}

/// The operating point of `circuit`, starting from its voltage guess. A circuit with a parameter
/// (see [`Circuit::parameter`]) is solved at `λ = 1`.
///
/// # Example
///
/// ```
/// use voltaris_solver::{solve_op, Circuit, Element, Options, SourceValue, GROUND};
///
/// let circuit = Circuit {
///     elements: vec![
///         Element::VoltageSource {
///             name: "V1".into(),
///             p: "in".into(),
///             n: GROUND.into(),
///             value: SourceValue::Dc(12.0),
///         },
///         Element::Resistor {
///             name: "R1".into(),
///             a: "in".into(),
///             b: "out".into(),
///             r: 10.0,
///         },
///         Element::Resistor {
///             name: "R2".into(),
///             a: "out".into(),
///             b: GROUND.into(),
///             r: 20.0,
///         },
///     ],
///     ..Circuit::default()
/// };
///
/// let solution = solve_op(&circuit, &Options::default())?;
/// assert!((solution.values["out"] - 8.0).abs() < 1e-9);
/// # Ok::<(), voltaris_solver::SolveError>(())
/// ```
pub fn solve_op(circuit: &Circuit, options: &Options) -> Result<Solution, SolveError> {
    check_options(options)?;
    let sys = build_system(circuit, false)?;
    let mut x = start(&sys, circuit, options);
    let full = sys.parameter.map(|index| Constraint { index, value: 1.0 });
    let iterations = robust_newton(&sys, &mut x, full.as_ref(), options)?;
    Ok(solution(&sys, &x, iterations))
}

#[cfg(test)]
mod tests;
