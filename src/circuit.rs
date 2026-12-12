//! The circuit the solver calculates: elements joined at named nodes.

use std::collections::BTreeMap;

use crate::Expr;

/// The reference node.
pub const GROUND: &str = "0";

/// What a voltage source puts out.
#[derive(Debug, Clone, PartialEq)]
pub enum SourceValue {
    /// A constant voltage in volts.
    Dc(f64),
    /// Rises linearly from zero to `value` in `rise` seconds, then stays.
    Ramp {
        /// Time from zero to the full value, in seconds.
        rise: f64,
        /// The full value, in volts.
        value: f64,
    },
    /// Any expression; may depend on voltages, currents and time.
    Expr(Expr),
}

/// An element. Names are those of the netlist and unique in the circuit; results refer to them
/// (`<name>#branch` is the current through a voltage source, probe or inductor).
#[derive(Debug, Clone, PartialEq)]
pub enum Element {
    /// A line of text for people reading the netlist.
    Comment(String),
    /// A resistor of `r` ohms between nodes `a` and `b`.
    Resistor {
        /// Element name, unique in the circuit.
        name: String,
        /// First node.
        a: String,
        /// Second node.
        b: String,
        /// Resistance in ohms; must be finite and non-zero.
        r: f64,
    },
    /// A capacitor of `c` farads between nodes `a` and `b`. Open in a static analysis.
    Capacitor {
        /// Element name, unique in the circuit.
        name: String,
        /// First node.
        a: String,
        /// Second node.
        b: String,
        /// Capacitance in farads.
        c: f64,
    },
    /// An inductor of `l` henries between nodes `a` and `b`. A short in a static analysis.
    Inductor {
        /// Element name, unique in the circuit.
        name: String,
        /// First node.
        a: String,
        /// Second node.
        b: String,
        /// Inductance in henries.
        l: f64,
    },
    /// Anode `a`, cathode `k`, saturation current `is`, emission coefficient `n` (1 for a
    /// junction diode; below 1 the knee is sharper, which is how an ideal-diode controller, that
    /// drops a few tens of millivolts and does not leak backwards, is modelled).
    Diode {
        /// Element name, unique in the circuit.
        name: String,
        /// Anode.
        a: String,
        /// Cathode.
        k: String,
        /// Saturation current in amperes; must be positive.
        is: f64,
        /// Emission coefficient; must be positive.
        n: f64,
    },
    /// An ideal voltage source between `p` and `n`.
    VoltageSource {
        /// Element name, unique in the circuit.
        name: String,
        /// Positive node.
        p: String,
        /// Negative node.
        n: String,
        /// The voltage it holds.
        value: SourceValue,
    },
    /// Current `value` flows from node `from` to node `to` through the source.
    CurrentSource {
        /// Element name, unique in the circuit.
        name: String,
        /// Node the current leaves.
        from: String,
        /// Node the current enters.
        to: String,
        /// The current in amperes.
        value: Expr,
    },
    /// A zero-volt source: joins `a` and `b` and measures the current from `a` to `b`.
    Probe {
        /// Element name, unique in the circuit.
        name: String,
        /// First node.
        a: String,
        /// Second node.
        b: String,
    },
    /// First-order lag: the voltage of `node` follows `input` with the time constant `tau`, and
    /// equals it in an operating point. The name is for the caller's reference.
    Lag {
        /// Element name, unique in the circuit.
        name: String,
        /// The node whose voltage follows the input.
        node: String,
        /// What the node follows.
        input: Expr,
        /// Time constant in seconds; must be positive.
        tau: f64,
    },
}

/// A circuit: what the solver reads. Node names are free text; [`GROUND`] is the reference.
#[derive(Debug, Clone, Default)]
pub struct Circuit {
    /// The elements, of any order.
    pub elements: Vec<Element>,
    /// Keys a transient run records: a node name or `<element>#branch`. Empty records every node
    /// voltage and branch current; otherwise only the listed keys are recorded, and an unknown key
    /// is an error. Ground (`"0"`) is not stored: its voltage is always zero.
    pub record: Vec<String>,
    /// Rough voltage of the nodes: where Newton iteration starts.
    pub guess: BTreeMap<String, f64>,
    /// The name of a DC voltage source whose value is scaled by a parameter `λ` from 0 to 1, which
    /// the solver can follow (see `solve_continuation`). A plain operating point holds `λ = 1`.
    pub parameter: Option<String>,
}

/// The key of the current through the voltage source or probe `name` among the results.
pub fn branch(name: &str) -> String {
    format!("{name}#branch")
}

// The law of `Element::Diode`, in numbers. Other programs that write the same diode down (a
// netlist for another simulator) read them from here, so that the two cannot drift apart.

/// Thermal voltage at 27 °C, as in ngspice.
pub const THERMAL_VOLTAGE: f64 = 0.025_864_186;
/// Beyond this current (amperes) the exponential of a diode continues as its tangent. No real
/// circuit gets there, and it keeps Newton steps from overflowing and the curvature moderate, which
/// matters for a diode with a large saturation current (a Schottky of 0.14 A would otherwise be
/// asked for 1e14 A at 0.9 V).
pub const DIODE_I_MAX: f64 = 1e5;
/// Width of the fade of a diode's current around zero volts, in volts: the leak of a junction in
/// reverse is made to fade, and a blocked diode does not carry it.
pub const DIODE_REVERSE_FADE: f64 = 0.003;
