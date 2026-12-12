//! Circuit expressions with their names resolved to unknowns, evaluated with derivatives.

use std::collections::HashMap;

use crate::{BinOp, Expr, DIODE_I_MAX, DIODE_REVERSE_FADE, THERMAL_VOLTAGE};

use crate::dual::Dual;
use crate::SolveError;

/// An expression whose names are positions in the vector of unknowns.
#[derive(Debug, Clone)]
pub enum Compiled {
    Num(f64),
    /// An unknown, or `None` for the ground node.
    Unknown(Option<usize>),
    Time,
    /// A number the caller sets before each evaluation: the step of integration and what the
    /// capacitors and inductors remember of the step before.
    Param(usize),
    Neg(Box<Compiled>),
    Bin(BinOp, Box<Compiled>, Box<Compiled>),
    Cond(Box<Compiled>, Box<Compiled>, Box<Compiled>),
    Call(Func, Vec<Compiled>),
    /// Current of a diode with saturation current `is` and emission coefficient `n` at the
    /// voltage `vd` across it.
    Diode {
        vd: Box<Compiled>,
        is: f64,
        n: f64,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum Func {
    Min,
    Max,
    Abs,
    Sqrt,
    Exp,
    Ln,
    Pow,
    Pwl,
}

/// Where the names of an expression are.
pub struct Names<'a> {
    /// Node name → unknown (ground is not in the map).
    pub nodes: &'a HashMap<String, usize>,
    /// Element name → unknown of its current.
    pub branches: &'a HashMap<String, usize>,
}

pub fn compile(e: &Expr, names: &Names) -> Result<Compiled, SolveError> {
    let sub = |x: &Expr| compile(x, names).map(Box::new);
    Ok(match e {
        Expr::Num(x) => Compiled::Num(*x),
        Expr::V(n) => Compiled::Unknown(if n == crate::GROUND {
            None
        } else {
            Some(
                *names
                    .nodes
                    .get(n)
                    .ok_or_else(|| SolveError::UnknownName(format!("v({n})")))?,
            )
        }),
        Expr::I(n) => Compiled::Unknown(Some(
            *names
                .branches
                .get(n)
                .ok_or_else(|| SolveError::UnknownName(format!("i({n})")))?,
        )),
        Expr::Time => Compiled::Time,
        Expr::Neg(a) => Compiled::Neg(sub(a)?),
        Expr::Bin(op, a, b) => Compiled::Bin(*op, sub(a)?, sub(b)?),
        Expr::Cond(c, a, b) => Compiled::Cond(sub(c)?, sub(a)?, sub(b)?),
        Expr::Call(name, args) => {
            let f = match name.as_str() {
                "min" => Func::Min,
                "max" => Func::Max,
                "abs" => Func::Abs,
                "sqrt" => Func::Sqrt,
                "exp" => Func::Exp,
                "ln" => Func::Ln,
                "pow" => Func::Pow,
                "pwl" => Func::Pwl,
                other => return Err(SolveError::UnknownName(format!("{other}()"))),
            };
            check_arity(name, f, args.len())?;
            Compiled::Call(
                f,
                args.iter()
                    .map(|a| compile(a, names))
                    .collect::<Result<_, _>>()?,
            )
        }
    })
}

/// Rejects a call that would later index past its arguments or silently ignore some of them.
fn check_arity(name: &str, function: Func, arguments: usize) -> Result<(), SolveError> {
    let valid = match function {
        Func::Min | Func::Max => arguments >= 2,
        Func::Abs | Func::Sqrt | Func::Exp | Func::Ln => arguments == 1,
        Func::Pow => arguments == 2,
        Func::Pwl => arguments >= 3 && arguments % 2 == 1,
    };
    if valid {
        Ok(())
    } else {
        let expected = match function {
            Func::Min | Func::Max => "at least 2 arguments",
            Func::Abs | Func::Sqrt | Func::Exp | Func::Ln => "1 argument",
            Func::Pow => "2 arguments",
            Func::Pwl => "an odd number of at least 3 arguments",
        };
        Err(SolveError::BadInput(format!(
            "{name}() takes {expected}, not {arguments}"
        )))
    }
}

/// Largest exponent given to `exp`: beyond it the value would overflow.
const EXP_MAX: f64 = 600.0;

impl Compiled {
    /// Every unknown the expression may depend on, in any branch of a condition.
    pub fn dependencies(&self, out: &mut Vec<usize>) {
        match self {
            Self::Num(_) | Self::Unknown(None) | Self::Time | Self::Param(_) => {}
            Self::Unknown(Some(k)) => out.push(*k),
            Self::Neg(a) => a.dependencies(out),
            Self::Bin(_, a, b) => {
                a.dependencies(out);
                b.dependencies(out);
            }
            Self::Cond(c, a, b) => {
                c.dependencies(out);
                a.dependencies(out);
                b.dependencies(out);
            }
            Self::Call(_, args) => args.iter().for_each(|a| a.dependencies(out)),
            Self::Diode { vd, .. } => vd.dependencies(out),
        }
    }

    /// Value and derivatives at the unknowns `x`, time `t` and parameters `p`.
    pub fn eval(&self, x: &[f64], t: f64, p: &[f64]) -> Dual {
        match self {
            Self::Num(n) => Dual::constant(*n),
            Self::Unknown(None) => Dual::constant(0.0),
            Self::Unknown(Some(k)) => Dual::unknown(*k, x[*k]),
            Self::Time => Dual::constant(t),
            Self::Param(k) => Dual::constant(p[*k]),
            Self::Neg(a) => a.eval(x, t, p).neg(),
            Self::Bin(op, a, b) => {
                let (a, b) = (a.eval(x, t, p), b.eval(x, t, p));
                let flag = |c: bool| Dual::constant(if c { 1.0 } else { 0.0 });
                match op {
                    BinOp::Add => a.add(&b),
                    BinOp::Sub => a.sub(&b),
                    BinOp::Mul => a.mul(&b),
                    BinOp::Div => a.div(&b),
                    BinOp::Pow => a.pow(&b),
                    BinOp::Lt => flag(a.v < b.v),
                    BinOp::Le => flag(a.v <= b.v),
                    BinOp::Gt => flag(a.v > b.v),
                    BinOp::Ge => flag(a.v >= b.v),
                    BinOp::Eq => flag(a.v == b.v),
                    BinOp::Ne => flag(a.v != b.v),
                }
            }
            Self::Cond(c, a, b) => {
                if c.eval(x, t, p).v != 0.0 {
                    a.eval(x, t, p)
                } else {
                    b.eval(x, t, p)
                }
            }
            Self::Call(f, args) => {
                let a: Vec<Dual> = args.iter().map(|a| a.eval(x, t, p)).collect();
                call(*f, &a)
            }
            Self::Diode { vd, is, n } => diode(&vd.eval(x, t, p), *is, *n),
        }
    }
}

fn diode(vd: &Dual, is: f64, n: f64) -> Dual {
    let nvt = n * THERMAL_VOLTAGE;
    let v_max = nvt * (DIODE_I_MAX / is + 1.0).ln();
    let (i, di) = if vd.v <= v_max {
        let e = (vd.v / nvt).exp();
        (is * (e - 1.0), is * e / nvt)
    } else {
        let e = (v_max / nvt).exp();
        (is * (e - 1.0 + e * (vd.v - v_max) / nvt), is * e / nvt)
    };
    // The leak of a junction in reverse, `-Is`, is made to fade: it is 0.14 A for a diode that
    // drops 50 mV at 1 A (an ideal-diode controller), and a blocked diode must not carry it.
    // The factor is 1 with the diode forward-biased and 0 in reverse.
    let x = vd.v / DIODE_REVERSE_FADE;
    let (s, ds) = if x >= 0.0 {
        let e = (-x).exp();
        (
            1.0 / (1.0 + e),
            e / ((1.0 + e) * (1.0 + e)) / DIODE_REVERSE_FADE,
        )
    } else {
        let e = x.exp();
        (
            e / (1.0 + e),
            e / ((1.0 + e) * (1.0 + e)) / DIODE_REVERSE_FADE,
        )
    };
    vd.chain(i * s, di * s + i * ds)
}

fn call(f: Func, a: &[Dual]) -> Dual {
    match f {
        // A kink has no derivative; either side's slope will do (the first one wins a tie).
        Func::Min => a
            .iter()
            .skip(1)
            .fold(a[0].clone(), |m, d| if d.v < m.v { d.clone() } else { m }),
        Func::Max => a
            .iter()
            .skip(1)
            .fold(a[0].clone(), |m, d| if d.v > m.v { d.clone() } else { m }),
        Func::Abs => a[0].chain(a[0].v.abs(), if a[0].v < 0.0 { -1.0 } else { 1.0 }),
        Func::Sqrt => {
            let r = a[0].v.max(0.0).sqrt();
            a[0].chain(r, 0.5 / r.max(1e-150))
        }
        Func::Exp => {
            let e = a[0].v.min(EXP_MAX).exp();
            a[0].chain(e, if a[0].v > EXP_MAX { 0.0 } else { e })
        }
        Func::Ln => {
            let v = a[0].v.max(1e-300);
            a[0].chain(v.ln(), 1.0 / v)
        }
        Func::Pow => a[0].pow(&a[1]),
        Func::Pwl => pwl(&a[0], &a[1..]),
    }
}

/// `pwl(x, x0, y0, x1, y1, …)`: linear interpolation; the end segments are extended.
fn pwl(x: &Dual, points: &[Dual]) -> Dual {
    let n = points.len() / 2;
    let px = |k: usize| points[2 * k].v;
    let py = |k: usize| points[2 * k + 1].v;
    if n == 0 {
        return Dual::constant(0.0);
    }
    if n == 1 {
        return Dual::constant(py(0));
    }
    // Segment [k, k + 1] that holds x, or the first / last one outside the table.
    let k = (0..n - 1).find(|&k| x.v < px(k + 1)).unwrap_or(n - 2);
    let width = px(k + 1) - px(k);
    let slope = if width == 0.0 {
        0.0
    } else {
        (py(k + 1) - py(k)) / width
    };
    x.chain(py(k) + slope * (x.v - px(k)), slope)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{call as c, num, v};

    fn eval(e: &Expr, x: &[f64]) -> Dual {
        let nodes: HashMap<String, usize> = [("a".to_owned(), 0), ("b".to_owned(), 1)].into();
        let branches = HashMap::new();
        compile(
            e,
            &Names {
                nodes: &nodes,
                branches: &branches,
            },
        )
        .unwrap()
        .eval(x, 0.0, &[])
    }

    #[test]
    fn pwl_interpolates_and_extends_its_end_segments() {
        let e = c(
            "pwl",
            vec![
                v("a"),
                num(0.0),
                num(0.0),
                num(1.0),
                num(2.0),
                num(3.0),
                num(2.0),
            ],
        );
        for (x, y, slope) in [
            (0.5, 1.0, 2.0),
            (2.0, 2.0, 0.0),
            (-1.0, -2.0, 2.0),
            (5.0, 2.0, 0.0),
        ] {
            let r = eval(&e, &[x, 0.0]);
            assert!((r.v - y).abs() < 1e-12, "{x}: {}", r.v);
            assert!((r.d.first().map_or(0.0, |d| d.1) - slope).abs() < 1e-12);
        }
    }

    #[test]
    fn malformed_calls_are_rejected_instead_of_panicking() {
        let nodes = HashMap::new();
        let branches = HashMap::new();
        let names = Names {
            nodes: &nodes,
            branches: &branches,
        };
        for (name, args) in [
            ("min", Vec::new()),
            ("max", vec![num(1.0)]),
            ("abs", Vec::new()),
            ("sqrt", vec![num(1.0), num(2.0)]),
            ("exp", Vec::new()),
            ("ln", Vec::new()),
            ("pow", vec![num(1.0)]),
            ("pwl", vec![num(1.0), num(2.0)]),
        ] {
            let e = c(name, args);
            assert!(
                matches!(compile(&e, &names), Err(SolveError::BadInput(_))),
                "{name}"
            );
        }
    }

    #[test]
    fn conditions_choose_a_branch_with_its_derivative() {
        let e = Expr::Cond(
            Box::new(Expr::Bin(BinOp::Gt, Box::new(v("a")), Box::new(num(1.0)))),
            Box::new(v("a") * 2.0),
            Box::new(v("b")),
        );
        assert_eq!(eval(&e, &[2.0, 7.0]).d, vec![(0, 2.0)]);
        assert_eq!(eval(&e, &[0.0, 7.0]).d, vec![(1, 1.0)]);
    }
}
