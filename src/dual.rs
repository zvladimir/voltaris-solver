//! Numbers with their derivatives with respect to the unknowns of the circuit (forward-mode
//! automatic differentiation). Few unknowns appear in one expression, so the derivatives are a
//! sorted sparse list.

/// A value and its partial derivatives, sorted by unknown.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Dual {
    pub v: f64,
    pub d: Vec<(usize, f64)>,
}

impl Dual {
    pub fn constant(v: f64) -> Self {
        Self { v, d: Vec::new() }
    }

    /// The unknown number `index`, whose current value is `v`.
    pub fn unknown(index: usize, v: f64) -> Self {
        Self {
            v,
            d: vec![(index, 1.0)],
        }
    }

    /// `ka * a.d + kb * b.d`, merged.
    fn combine(a: &[(usize, f64)], ka: f64, b: &[(usize, f64)], kb: f64) -> Vec<(usize, f64)> {
        let mut out = Vec::with_capacity(a.len() + b.len());
        let (mut x, mut y) = (0, 0);
        while x < a.len() || y < b.len() {
            let take_a = y == b.len() || (x < a.len() && a[x].0 <= b[y].0);
            let take_b = x == a.len() || (y < b.len() && b[y].0 <= a[x].0);
            let (index, value) = match (take_a, take_b) {
                (true, true) => {
                    x += 1;
                    y += 1;
                    (a[x - 1].0, ka * a[x - 1].1 + kb * b[y - 1].1)
                }
                (true, false) => {
                    x += 1;
                    (a[x - 1].0, ka * a[x - 1].1)
                }
                _ => {
                    y += 1;
                    (b[y - 1].0, kb * b[y - 1].1)
                }
            };
            if value != 0.0 {
                out.push((index, value));
            }
        }
        out
    }

    pub fn add(&self, o: &Self) -> Self {
        Self {
            v: self.v + o.v,
            d: Self::combine(&self.d, 1.0, &o.d, 1.0),
        }
    }

    pub fn sub(&self, o: &Self) -> Self {
        Self {
            v: self.v - o.v,
            d: Self::combine(&self.d, 1.0, &o.d, -1.0),
        }
    }

    pub fn mul(&self, o: &Self) -> Self {
        Self {
            v: self.v * o.v,
            d: Self::combine(&self.d, o.v, &o.d, self.v),
        }
    }

    pub fn div(&self, o: &Self) -> Self {
        Self {
            v: self.v / o.v,
            d: Self::combine(&self.d, 1.0 / o.v, &o.d, -self.v / (o.v * o.v)),
        }
    }

    pub fn neg(&self) -> Self {
        self.scale(-1.0)
    }

    pub fn scale(&self, k: f64) -> Self {
        Self {
            v: self.v * k,
            d: self.d.iter().map(|&(i, x)| (i, x * k)).collect(),
        }
    }

    /// `f(self)` given `f` and its derivative at the value.
    pub fn chain(&self, f: f64, df: f64) -> Self {
        Self {
            v: f,
            d: self.d.iter().map(|&(i, x)| (i, x * df)).collect(),
        }
    }

    /// `self ^ e`.
    pub fn pow(&self, e: &Self) -> Self {
        let value = self.v.powf(e.v);
        // d/da a^e = e a^(e-1); d/de a^e = a^e ln a (only where the exponent varies).
        let da = if e.v == 0.0 {
            0.0
        } else {
            e.v * self.v.powf(e.v - 1.0)
        };
        let de = if e.d.is_empty() || self.v <= 0.0 {
            0.0
        } else {
            value * self.v.ln()
        };
        Self {
            v: value,
            d: Self::combine(&self.d, da, &e.d, de),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivatives_follow_the_rules() {
        let x = Dual::unknown(0, 3.0);
        let y = Dual::unknown(1, 4.0);
        // f = x * y / (x - y): df/dx = y (x - y) - x y) / (x - y)^2 = -y^2 / (x - y)^2
        let f = x.mul(&y).div(&x.sub(&y));
        assert!((f.v + 12.0).abs() < 1e-12);
        assert!((f.d[0].1 + 16.0).abs() < 1e-12);
        assert!((f.d[1].1 - 9.0).abs() < 1e-12);
        let p = x.pow(&Dual::constant(2.0));
        assert!((p.v - 9.0).abs() < 1e-12 && (p.d[0].1 - 6.0).abs() < 1e-12);
    }

    #[test]
    fn terms_that_cancel_are_dropped() {
        let x = Dual::unknown(0, 1.0);
        assert!(x.sub(&x).d.is_empty());
    }
}
