//! Transient analysis: the circuit in time, with capacitors, inductors and first-order lags
//! replaced at every step by their companion models.
//!
//! The first step and the first after a break in a source (the corners of a piecewise-linear
//! waveform, the end of a start-up ramp) use backward Euler, which is stable whatever happened;
//! the others use the trapezoid rule, which is more accurate. The step follows the distance of
//! the new point from the line through the two before it, and steps never cross a break.

use std::collections::BTreeMap;

use crate::{branch, Circuit, Element, Expr, SourceValue};

use crate::{
    build_system, remember, robust_newton, start, start_from_zero, state_slots, Options,
    SolveError, P_ALPHA, P_TRAP,
};

/// The time span, output spacing and accuracy of a transient analysis.
#[derive(Debug, Clone)]
pub struct TranOptions {
    /// The end of the simulated interval, in seconds.
    pub t_stop: f64,
    /// Distance between recorded points; also the longest step.
    pub t_step: f64,
    /// Start from zero: every capacitor and inductor empty, no operating point first.
    pub uic: bool,
    /// Largest error of a step relative to the value (with [`Self::abstol`]).
    pub reltol: f64,
    /// Smallest error that counts, in volts or amperes.
    pub abstol: f64,
}

impl TranOptions {
    /// Options for a run from 0 to `t_stop`, with a recorded point every `t_step`. With `uic`,
    /// the run starts from zero instead of the operating point.
    pub fn new(t_stop: f64, t_step: f64, uic: bool) -> Self {
        Self {
            t_stop,
            t_step,
            uic,
            reltol: 1e-4,
            abstol: 1e-6,
        }
    }
}

/// The recorded points: values of every node and branch at `times`.
#[derive(Debug, Clone)]
pub struct TranSolution {
    /// The simulation time of every row.
    pub times: Vec<f64>,
    /// Node names, then `<element>#branch` names, for the recorded vectors.
    pub names: Vec<String>,
    /// One row per time.
    pub rows: Vec<Vec<f64>>,
    /// Accepted steps (the points are interpolated between them).
    pub steps: usize,
    /// Why the run stopped before `t_stop`, if it did; the points up to then are kept.
    pub stopped: Option<SolveError>,
}

impl TranSolution {
    /// The values at point `i` of the named vectors that exist.
    pub fn row(&self, i: usize, keys: &[String]) -> BTreeMap<String, f64> {
        let index: BTreeMap<&str, usize> = self
            .names
            .iter()
            .enumerate()
            .map(|(k, n)| (n.as_str(), k))
            .collect();
        keys.iter()
            .filter_map(|key| {
                index
                    .get(key.as_str())
                    .map(|&k| (key.clone(), self.rows[i][k]))
            })
            .collect()
    }
}

const MAX_STEPS: usize = 300_000;
/// How many steps in a row may be the shortest before the run is given up.
const MAX_CRAWL: usize = 200;

/// The times at which a source of the circuit has a corner, up to `t_stop`, sorted.
fn breakpoints(circuit: &Circuit, t_stop: f64) -> Vec<f64> {
    fn walk(e: &Expr, out: &mut Vec<f64>) {
        match e {
            Expr::Num(_) | Expr::V(_) | Expr::I(_) | Expr::Time => {}
            Expr::Neg(a) => walk(a, out),
            Expr::Bin(_, a, b) => {
                walk(a, out);
                walk(b, out);
            }
            Expr::Cond(c, a, b) => {
                walk(c, out);
                walk(a, out);
                walk(b, out);
            }
            Expr::Call(name, args) => {
                if name == "pwl" && matches!(args.first(), Some(Expr::Time)) {
                    out.extend(args[1..].iter().step_by(2).filter_map(Expr::as_num));
                }
                args.iter().for_each(|a| walk(a, out));
            }
        }
    }
    let mut out = Vec::new();
    for e in &circuit.elements {
        match e {
            Element::VoltageSource { value, .. } => match value {
                SourceValue::Dc(_) => {}
                SourceValue::Ramp { rise, .. } => out.push(*rise),
                SourceValue::Expr(x) => walk(x, &mut out),
            },
            Element::CurrentSource { value, .. } => walk(value, &mut out),
            Element::Lag { input, .. } => walk(input, &mut out),
            _ => {}
        }
    }
    out.retain(|t| t.is_finite() && *t > 0.0 && *t < t_stop);
    out.sort_by(f64::total_cmp);
    out.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * t_stop);
    out
}

/// The circuit over `[0, t_stop]`. `cancel` is asked between steps.
///
/// If [`Circuit::record`] is empty, every node voltage and branch current is recorded; otherwise
/// only the named keys that are present in the circuit are.
pub fn solve_tran(
    circuit: &Circuit,
    tran: &TranOptions,
    options: &Options,
    cancel: &dyn Fn() -> bool,
) -> Result<TranSolution, SolveError> {
    crate::check_options(options)?;
    if !(tran.t_stop >= 0.0 && tran.t_stop.is_finite()) {
        return Err(SolveError::BadInput(
            "t_stop must be finite and not negative".into(),
        ));
    }
    if !(tran.t_step > 0.0 && tran.t_step.is_finite()) {
        return Err(SolveError::BadInput(
            "t_step must be finite and positive".into(),
        ));
    }
    if !(tran.reltol >= 0.0 && tran.reltol.is_finite()) {
        return Err(SolveError::BadInput(
            "reltol must be finite and not negative".into(),
        ));
    }
    if !(tran.abstol >= 0.0 && tran.abstol.is_finite()) {
        return Err(SolveError::BadInput(
            "abstol must be finite and not negative".into(),
        ));
    }
    let sys = build_system(circuit, true)?;
    let mut params = vec![0.0; sys.n_params];

    // Time 0: the steady state (with alpha = trap = 0 the companion models are an open capacitor
    // and a short inductor), or all zero.
    let mut x;
    if tran.uic {
        // Every capacitor and inductor empty: with a huge `alpha` they hold their (zero) state,
        // and the rest of the circuit settles around them. The state itself stays zero.
        x = start_from_zero(&sys, options);
        let mut held = params.clone();
        held[P_ALPHA] = 1e12;
        let at_zero = Options {
            time: 0.0,
            params: held.into(),
            ..options.clone()
        };
        let mut settled = x.clone();
        if robust_newton(&sys, &mut settled, None, &at_zero).is_ok() {
            x = settled;
        }
    } else {
        let at_zero = Options {
            time: 0.0,
            params: params.clone().into(),
            ..options.clone()
        };
        x = start(&sys, circuit, &at_zero);
        robust_newton(&sys, &mut x, None, &at_zero)?;
        params = remember(&sys, &x, 0.0, &params);
    }

    let all_names: Vec<String> = sys
        .node_names
        .iter()
        .cloned()
        .chain(sys.branch_names.iter().map(|b| branch(b)))
        .collect();
    let selected: Vec<usize> = if circuit.record.is_empty() {
        (0..all_names.len()).collect()
    } else {
        circuit
            .record
            .iter()
            .map(|name| {
                all_names
                    .iter()
                    .position(|candidate| candidate == name)
                    .ok_or_else(|| SolveError::UnknownName(name.clone()))
            })
            .collect::<Result<_, _>>()?
    };
    let names: Vec<String> = selected.iter().map(|&k| all_names[k].clone()).collect();
    let outputs = (tran.t_stop / tran.t_step).round() as usize;
    let mut out = TranSolution {
        times: vec![0.0],
        names,
        rows: vec![selected.iter().map(|&k| x[k]).collect()],
        steps: 0,
        stopped: None,
    };
    let breaks = breakpoints(circuit, tran.t_stop);
    let mut next_break = 0;
    let h_max = tran.t_step;
    let h_min = tran.t_stop * 1e-9;
    let h_start = (tran.t_step.min(breaks.first().copied().unwrap_or(f64::MAX)) / 20.0)
        .min(tran.t_stop / 100.0)
        .max(h_min);

    let stepping = Options {
        max_iterations: 50,
        ..options.clone()
    };
    let (mut t, mut h) = (0.0_f64, h_start);
    // The states before the ones in `params` and the length of the step between them, for the
    // prediction; none right after a break. The error of a step is judged on the states of the
    // capacitors and inductors: the other unknowns follow them at once, and can jump.
    let slots = state_slots(&sys);
    let mut before: Option<(Vec<f64>, f64)> = None;
    let mut steps_since_break = 0;
    let mut recorded = 1; // output points done, counting time 0
                          // Steps in a row at (nearly) the shortest step: the run is not getting anywhere.
    let mut crawling = 0;
    while t < tran.t_stop * (1.0 - 1e-12) {
        if cancel() || options.stopped() {
            out.stopped = Some(SolveError::Cancelled);
            break;
        }
        if out.steps >= MAX_STEPS {
            out.stopped = Some(SolveError::TooManySteps);
            break;
        }
        h = h.clamp(h_min, h_max).min(tran.t_stop - t);
        // Do not step over a break: end exactly on it.
        let mut at_break = false;
        if let Some(&b) = breaks.get(next_break) {
            if t + h >= b - 1e-12 * tran.t_stop {
                h = b - t;
                at_break = true;
            }
        }
        let trapezoid = steps_since_break >= 1;
        params[P_ALPHA] = if trapezoid { 2.0 / h } else { 1.0 / h };
        params[P_TRAP] = f64::from(u8::from(trapezoid));
        let attempt = Options {
            time: t + h,
            params: params.clone().into(),
            ..stepping.clone()
        };
        let mut x_new = x.clone();
        if robust_newton(&sys, &mut x_new, None, &attempt).is_err() {
            h /= 4.0;
            if h >= h_min {
                continue;
            }
            // Not even a very short step has a solution near the last point: the working solution
            // is gone (a supply that can carry no more, in a circuit without capacitors to make
            // the change gradual). Look for another one from the start values of the circuit.
            h = h_min;
            params[P_ALPHA] = 1.0 / h;
            params[P_TRAP] = 0.0;
            let jump = Options {
                time: t + h,
                params: params.clone().into(),
                ..stepping.clone()
            };
            let landed = [start(&sys, circuit, &jump), start_from_zero(&sys, &jump)]
                .into_iter()
                .find_map(|mut candidate| {
                    robust_newton(&sys, &mut candidate, None, &jump)
                        .is_ok()
                        .then_some(candidate)
                });
            match landed {
                Some(found) => {
                    x_new = found;
                    steps_since_break = 0;
                    before = None;
                }
                None => {
                    out.stopped = Some(SolveError::StepFailed { time: t });
                    break;
                }
            }
        }
        // How far the new states are from where the line through the two before them would put
        // them, in units of the tolerance.
        let next_params = remember(&sys, &x_new, t + h, &params);
        let mut ratio: f64 = 0.0;
        if let (Some((old, h_prev)), true) = (&before, trapezoid) {
            for &(slot, inductor) in &slots {
                let (now, new) = (params[slot], next_params[slot]);
                let predicted = now + (now - old[slot]) * h / h_prev;
                let floor = if inductor {
                    tran.abstol * 1e-3
                } else {
                    tran.abstol
                };
                let tolerance = tran.reltol * new.abs().max(now.abs()) + floor;
                ratio = ratio.max((new - predicted).abs() / tolerance);
            }
        }
        // The prediction is a first-order guess of a second-order method: a few times too
        // pessimistic.
        let ratio = ratio / 8.0;
        if ratio > 1.0 && h > 2.0 * h_min {
            h *= (0.9 / ratio.sqrt()).clamp(0.2, 0.9);
            continue;
        }
        // Accepted: record the output points inside (t, t + h] by linear interpolation.
        while recorded <= outputs {
            let at = recorded as f64 * tran.t_step;
            if at > t + h + 1e-12 * tran.t_stop {
                break;
            }
            let theta = ((at - t) / h).clamp(0.0, 1.0);
            let row: Vec<f64> = selected
                .iter()
                .map(|&k| x[k] + theta * (x_new[k] - x[k]))
                .collect();
            out.times.push(at.min(tran.t_stop));
            out.rows.push(row);
            recorded += 1;
        }
        crawling = if h <= 4.0 * h_min { crawling + 1 } else { 0 };
        if crawling > MAX_CRAWL {
            out.stopped = Some(SolveError::StepFailed { time: t });
            break;
        }
        before = Some((std::mem::replace(&mut params, next_params), h));
        x = x_new;
        t += h;
        out.steps += 1;
        if at_break {
            next_break += 1;
            before = None;
            steps_since_break = 0;
            // What follows a corner can change quickly.
            h = h_start;
        } else {
            steps_since_break += 1;
            h *= (0.9 / ratio.max(1e-3).sqrt()).clamp(0.5, 2.0);
        }
    }
    Ok(out)
}
