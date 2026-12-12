//! Expressions of circuit elements: arithmetic over node voltages, element currents and time.

use std::fmt;
use std::ops::{Add, Div, Mul, Sub};

/// A binary operator in an [`Expr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Division.
    Div,
    /// Exponentiation (`**`).
    Pow,
    /// Less than.
    Lt,
    /// Less than or equal.
    Le,
    /// Greater than.
    Gt,
    /// Greater than or equal.
    Ge,
    /// Equal (exact comparison).
    Eq,
    /// Not equal (exact comparison).
    Ne,
}

impl BinOp {
    fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Pow => "**",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::Eq => "==",
            Self::Ne => "!=",
        }
    }

    /// Binding strength; a higher number binds tighter.
    fn precedence(self) -> u8 {
        match self {
            Self::Lt | Self::Le | Self::Gt | Self::Ge | Self::Eq | Self::Ne => 1,
            Self::Add | Self::Sub => 2,
            Self::Mul | Self::Div => 3,
            Self::Pow => 4,
        }
    }
}

/// An expression over node voltages, element currents and time.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// A constant.
    Num(f64),
    /// Voltage of a node.
    V(String),
    /// Current through an element that has one (a voltage source or a probe).
    I(String),
    /// Simulation time in seconds (0 in a static calculation).
    Time,
    /// Negation.
    Neg(Box<Expr>),
    /// A binary operation.
    Bin(BinOp, Box<Expr>, Box<Expr>),
    /// `condition ? then : otherwise`; only the chosen branch is evaluated.
    Cond(Box<Expr>, Box<Expr>, Box<Expr>),
    /// `min max abs sqrt exp ln pow`, and `pwl(x, x0, y0, x1, y1, …)`: linear interpolation that
    /// extrapolates the end segments.
    Call(String, Vec<Expr>),
}

/// A constant expression.
pub fn num(x: f64) -> Expr {
    Expr::Num(x)
}

/// The voltage of a node.
pub fn v(node: impl Into<String>) -> Expr {
    Expr::V(node.into())
}

/// The current through a voltage source, probe or inductor.
pub fn i(element: impl Into<String>) -> Expr {
    Expr::I(element.into())
}

/// A call to a built-in function; see [`Expr::Call`] for the names.
pub fn call(name: &str, args: Vec<Expr>) -> Expr {
    Expr::Call(name.into(), args)
}

/// The smaller of two expressions.
pub fn min(a: Expr, b: Expr) -> Expr {
    call("min", vec![a, b])
}

/// The larger of two expressions.
pub fn max(a: Expr, b: Expr) -> Expr {
    call("max", vec![a, b])
}

macro_rules! operator {
    ($trait:ident, $method:ident, $op:ident) => {
        impl $trait for Expr {
            type Output = Expr;
            fn $method(self, rhs: Expr) -> Expr {
                Expr::Bin(BinOp::$op, Box::new(self), Box::new(rhs))
            }
        }
        impl $trait<f64> for Expr {
            type Output = Expr;
            fn $method(self, rhs: f64) -> Expr {
                Expr::Bin(BinOp::$op, Box::new(self), Box::new(Expr::Num(rhs)))
            }
        }
    };
}
operator!(Add, add, Add);
operator!(Sub, sub, Sub);
operator!(Mul, mul, Mul);
operator!(Div, div, Div);

impl Expr {
    /// The number, if the expression is just one.
    pub fn as_num(&self) -> Option<f64> {
        match self {
            Self::Num(x) => Some(*x),
            _ => None,
        }
    }

    /// Whether the text of the expression never needs brackets around it.
    fn is_atom(&self) -> bool {
        match self {
            Self::Num(x) => *x >= 0.0,
            Self::V(_)
            | Self::I(_)
            | Self::Time
            | Self::Call(..)
            | Self::Neg(_)
            | Self::Cond(..) => true,
            Self::Bin(..) => false,
        }
    }

    fn write(&self, f: &mut fmt::Formatter<'_>, parent: u8, right: bool) -> fmt::Result {
        match self {
            Self::Num(x) if *x < 0.0 && parent > 0 => write!(f, "({x})"),
            Self::Num(x) => write!(f, "{x}"),
            Self::V(n) => write!(f, "v({n})"),
            Self::I(n) => write!(f, "i({n})"),
            Self::Time => f.write_str("time"),
            Self::Neg(a) => {
                f.write_str("(-")?;
                a.write(f, 5, false)?;
                f.write_str(")")
            }
            Self::Cond(c, a, b) => {
                f.write_str("(")?;
                c.write(f, 0, false)?;
                f.write_str(" ? ")?;
                a.write(f, 0, false)?;
                f.write_str(" : ")?;
                b.write(f, 0, false)?;
                f.write_str(")")
            }
            Self::Call(n, args) => {
                write!(f, "{n}(")?;
                for (k, a) in args.iter().enumerate() {
                    if k > 0 {
                        f.write_str(",")?;
                    }
                    a.write(f, 0, false)?;
                }
                f.write_str(")")
            }
            Self::Bin(op, a, b) => {
                let p = op.precedence();
                // Operators associate to the left, so an equal one on the right needs brackets;
                // a power or a comparison gets them on both sides whenever there is an operator.
                let strict = matches!(op, BinOp::Pow) || p == 1;
                let bracket = parent > p || (parent == p && (right || strict));
                if bracket {
                    f.write_str("(")?;
                }
                let around = if p == 1 { " " } else { "" };
                let child = |x: &Expr, right: bool, f: &mut fmt::Formatter<'_>| {
                    if strict && !x.is_atom() {
                        f.write_str("(")?;
                        x.write(f, 0, false)?;
                        f.write_str(")")
                    } else {
                        x.write(f, p, right)
                    }
                };
                child(a, false, f)?;
                write!(f, "{around}{}{around}", op.symbol())?;
                child(b, true, f)?;
                if bracket {
                    f.write_str(")")?;
                }
                Ok(())
            }
        }
    }
}

/// SPICE-compatible text: no spaces around arithmetic, brackets only where needed.
impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write(f, 0, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brackets_only_where_needed() {
        let e = min(num(1.0), max(num(0.0), (v("a") - 9.0) / 0.2 + 0.5));
        assert_eq!(e.to_string(), "min(1,max(0,(v(a)-9)/0.2+0.5))");
        // a / (b * c) differs from a / b * c
        let e = v("a") / (v("b") * v("c"));
        assert_eq!(e.to_string(), "v(a)/(v(b)*v(c))");
        let e = v("a") / v("b") * v("c");
        assert_eq!(e.to_string(), "v(a)/v(b)*v(c)");
        let e = v("a") - (v("b") - v("c"));
        assert_eq!(e.to_string(), "v(a)-(v(b)-v(c))");
        assert_eq!((num(-2.0) * v("a")).to_string(), "(-2)*v(a)");
        assert_eq!(
            call("pwl", vec![Expr::Time, num(-1.0), num(2.0)]).to_string(),
            "pwl(time,-1,2)"
        );
    }

    #[test]
    fn conditions_and_powers_are_bracketed() {
        let e = Expr::Cond(
            Box::new(Expr::Bin(BinOp::Gt, Box::new(v("a")), Box::new(num(1.0)))),
            Box::new(num(2.0)),
            Box::new(num(3.0)),
        );
        assert_eq!(e.to_string(), "(v(a) > 1 ? 2 : 3)");
        let p = Expr::Bin(BinOp::Pow, Box::new(v("a") + 1.0), Box::new(num(2.0)));
        assert_eq!((p * 2.0).to_string(), "(v(a)+1)**2*2");
    }
}
