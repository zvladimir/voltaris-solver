use super::*;

fn circuit(elements: Vec<Element>) -> Circuit {
    Circuit {
        elements,
        record: Vec::new(),
        guess: BTreeMap::new(),
        parameter: None,
    }
}

fn r(name: &str, a: &str, b: &str, r: f64) -> Element {
    Element::Resistor {
        name: name.into(),
        a: a.into(),
        b: b.into(),
        r,
    }
}

fn vsource(name: &str, p: &str, value: f64) -> Element {
    Element::VoltageSource {
        name: name.into(),
        p: p.into(),
        n: "0".into(),
        value: SourceValue::Dc(value),
    }
}

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b}");
}

#[test]
fn a_divider() {
    let s = solve_op(
        &circuit(vec![
            vsource("V1", "a", 12.0),
            r("R1", "a", "b", 10.0),
            r("R2", "b", "0", 20.0),
        ]),
        &Options::default(),
    )
    .unwrap();
    close(s.values["b"], 8.0, 1e-9);
    // The current through a source is negative when it delivers.
    close(s.values["V1#branch"], -12.0 / 30.0, 1e-9);
}

#[test]
fn a_diode_drop_follows_the_exponential_law() {
    let s = solve_op(
        &circuit(vec![
            vsource("V1", "a", 5.0),
            Element::Diode {
                name: "D1".into(),
                a: "a".into(),
                k: "b".into(),
                is: 1e-12,
                n: 1.0,
            },
            r("R1", "b", "0", 100.0),
        ]),
        &Options::default(),
    )
    .unwrap();
    let i = s.values["b"] / 100.0;
    close(
        5.0 - s.values["b"],
        0.025_864_186 * (i / 1e-12 + 1.0).ln(),
        1e-6,
    );
}

#[test]
fn a_constant_power_load_finds_the_working_point() {
    // 12 V behind 0.1 Ohm into 60 W: V (12 - V) / 0.1 = 60.
    let mut c = circuit(vec![
        vsource("V1", "a", 12.0),
        r("R1", "a", "b", 0.1),
        Element::CurrentSource {
            name: "I1".into(),
            from: "b".into(),
            to: "0".into(),
            value: num(60.0) / v("b"),
        },
    ]);
    c.guess.insert("b".into(), 12.0);
    let s = solve_op(&c, &Options::default()).unwrap();
    let vb = s.values["b"];
    close(vb * (12.0 - vb) / 0.1, 60.0, 1e-6);
    assert!(vb > 6.0);
}

#[test]
fn a_loop_of_voltage_sources_is_singular() {
    let e = solve_op(
        &circuit(vec![vsource("V1", "a", 1.0), vsource("V2", "a", 2.0)]),
        &Options::default(),
    );
    assert!(
        matches!(
            e,
            Err(SolveError::Singular | SolveError::NoConvergence { .. })
        ),
        "{e:?}"
    );
}

#[test]
fn inductors_are_shorts_and_capacitors_are_open() {
    let s = solve_op(
        &circuit(vec![
            vsource("V1", "a", 10.0),
            Element::Inductor {
                name: "L1".into(),
                a: "a".into(),
                b: "b".into(),
                l: 1e-6,
            },
            Element::Capacitor {
                name: "C1".into(),
                a: "b".into(),
                b: "0".into(),
                c: 1e-6,
            },
            r("R1", "b", "0", 5.0),
        ]),
        &Options::default(),
    )
    .unwrap();
    close(s.values["b"], 10.0, 1e-8);
    close(s.values["L1#branch"], 2.0, 1e-8);
}

fn with_demand(power: f64) -> Circuit {
    let mut c = circuit(vec![
        vsource("V1", "a", 12.0),
        r("R1", "a", "b", 0.1),
        Element::VoltageSource {
            name: "vxdemand".into(),
            p: "xdemand".into(),
            n: "0".into(),
            value: SourceValue::Dc(1.0),
        },
        Element::CurrentSource {
            name: "I1".into(),
            from: "b".into(),
            to: "0".into(),
            value: v("xdemand") * num(power) / crate::max(v("b"), num(0.1)),
        },
    ]);
    c.guess.insert("b".into(), 12.0);
    c.parameter = Some("vxdemand".into());
    c
}

#[test]
fn the_demand_is_followed_to_full_load() {
    let ContinuationOutcome::Reached(s) =
        solve_continuation(&with_demand(60.0), &Options::default()).unwrap()
    else {
        panic!("60 W can be supplied");
    };
    let vb = s.values["b"];
    close(vb * (12.0 - vb) / 0.1, 60.0, 1e-5);
    // The working point is the upper one.
    assert!(vb > 6.0);
}

#[test]
fn the_share_that_can_be_supplied_is_found_at_the_fold() {
    // At most V^2 / 4R = 360 W can be delivered; 720 W asked for gives half.
    match solve_continuation(&with_demand(720.0), &Options::default()).unwrap() {
        ContinuationOutcome::Turned { reached, .. } => close(reached, 0.5, 1e-4),
        other => panic!("{other:?}"),
    }
}

fn run_tran(c: &Circuit, t_stop: f64, t_step: f64, uic: bool) -> TranSolution {
    solve_tran(
        c,
        &TranOptions::new(t_stop, t_step, uic),
        &Options::default(),
        &|| false,
    )
    .unwrap()
}

fn at(s: &TranSolution, i: usize, name: &str) -> f64 {
    let k = s.names.iter().position(|n| n == name).unwrap();
    s.rows[i][k]
}

#[test]
fn an_rc_circuit_charges_along_the_exponential() {
    let c = circuit(vec![
        vsource("V1", "a", 10.0),
        r("R1", "a", "b", 1000.0),
        Element::Capacitor {
            name: "C1".into(),
            a: "b".into(),
            b: "0".into(),
            c: 1e-6,
        },
    ]);
    let s = run_tran(&c, 5e-3, 1e-4, true);
    assert_eq!(s.times.len(), 51);
    for i in 0..s.times.len() {
        let expected = 10.0 * (1.0 - (-s.times[i] / 1e-3).exp());
        close(at(&s, i, "b"), expected, 2e-3 + 1e-3 * expected);
    }
}

#[test]
fn an_rl_circuit_rises_along_the_exponential() {
    let c = circuit(vec![
        vsource("V1", "a", 10.0),
        r("R1", "a", "b", 10.0),
        Element::Inductor {
            name: "L1".into(),
            a: "b".into(),
            b: "0".into(),
            l: 10e-3,
        },
    ]);
    let s = run_tran(&c, 5e-3, 1e-4, true);
    for i in 0..s.times.len() {
        let expected = 1.0 - (-s.times[i] * 10.0 / 10e-3).exp();
        close(at(&s, i, "L1#branch"), expected, 2e-3);
    }
}

#[test]
fn the_steady_state_start_stays_put() {
    let c = circuit(vec![
        vsource("V1", "a", 10.0),
        r("R1", "a", "b", 1000.0),
        Element::Capacitor {
            name: "C1".into(),
            a: "b".into(),
            b: "0".into(),
            c: 1e-6,
        },
        r("R2", "b", "0", 1000.0),
    ]);
    let s = run_tran(&c, 2e-3, 1e-4, false);
    for i in 0..s.times.len() {
        close(at(&s, i, "b"), 5.0, 1e-6);
    }
}

#[test]
fn a_lag_follows_a_step_in_its_input_with_its_time_constant() {
    // The input steps from 0 to 5 V at 1 ms (a corner of the table); tau = 1 ms.
    let input = crate::call(
        "pwl",
        vec![
            Expr::Time,
            num(0.0),
            num(0.0),
            num(1e-3),
            num(0.0),
            num(1.001e-3),
            num(5.0),
            num(1.0),
            num(5.0),
        ],
    );
    let c = circuit(vec![Element::Lag {
        name: "g".into(),
        node: "n".into(),
        input,
        tau: 1e-3,
    }]);
    let s = run_tran(&c, 6e-3, 1e-4, false);
    for i in 0..s.times.len() {
        let t = s.times[i];
        if t > 1.2e-3 {
            let expected = 5.0 * (1.0 - (-(t - 1.0005e-3) / 1e-3).exp());
            close(at(&s, i, "n"), expected, 0.02);
        }
    }
}

#[test]
fn a_transient_can_be_cancelled() {
    let c = circuit(vec![vsource("V1", "a", 1.0), r("R1", "a", "0", 1.0)]);
    let s = solve_tran(
        &c,
        &TranOptions::new(1e-3, 1e-5, true),
        &Options::default(),
        &|| true,
    )
    .unwrap();
    // The points before the stop are kept (here only time 0), with the reason.
    assert_eq!(s.stopped, Some(SolveError::Cancelled));
    assert_eq!(s.times, [0.0]);
}

#[test]
fn every_loop_of_the_solver_gives_up_when_asked_to_stop() {
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let options = Options {
        stop: Some(stop),
        ..Options::default()
    };
    let c = circuit(vec![vsource("V1", "a", 12.0), r("R1", "a", "0", 10.0)]);
    assert_eq!(solve_op(&c, &options).unwrap_err(), SolveError::Cancelled);
    assert_eq!(
        solve_continuation(&with_demand(60.0), &options).unwrap_err(),
        SolveError::Cancelled
    );
    let rc = circuit(vec![
        vsource("V1", "a", 10.0),
        r("R1", "a", "b", 1000.0),
        Element::Capacitor {
            name: "C1".into(),
            a: "b".into(),
            b: "0".into(),
            c: 1e-6,
        },
    ]);
    let s = solve_tran(&rc, &TranOptions::new(1e-3, 1e-5, true), &options, &|| {
        false
    })
    .unwrap();
    assert_eq!(s.stopped, Some(SolveError::Cancelled));
}

/// A diode that drops 50 mV at 1 A (an ideal-diode controller) must not leak backwards: with an
/// emission coefficient of 1 its saturation current would be 0.14 A.
#[test]
fn a_sharp_knee_diode_blocks_in_reverse() {
    let vt = 0.025_864_186;
    let (vf, n) = (0.05_f64, 0.193_f64);
    let is = (-vf / (n * vt)).exp();
    let reverse = solve_op(
        &circuit(vec![
            vsource("V1", "a", -1.0),
            Element::Diode {
                name: "D1".into(),
                a: "a".into(),
                k: "b".into(),
                is,
                n,
            },
            r("R1", "b", "0", 100.0),
        ]),
        &Options::default(),
    )
    .unwrap();
    // The reverse current is tens of microamperes (the leak of n = 1 would be 140 mA).
    assert!(reverse.values["b"].abs() / 100.0 < 1e-4);
    let forward = solve_op(
        &circuit(vec![
            vsource("V1", "a", 1.0),
            Element::Diode {
                name: "D1".into(),
                a: "a".into(),
                k: "b".into(),
                is,
                n,
            },
            r("R1", "b", "0", 0.9),
        ]),
        &Options::default(),
    )
    .unwrap();
    // About 1 A flows and the diode drops about 50 mV.
    let i = forward.values["b"] / 0.9;
    assert!((i - 1.0).abs() < 0.2, "{i}");
}

/// A blocked diode of the ideal-diode kind must not leak: with `Is` of 0.14 A (50 mV at 1 A) the
/// plain exponential carries 0.14 A backwards.
#[test]
fn a_blocked_diode_carries_no_reverse_leak() {
    let is = (-0.05_f64 / 0.025_864_186).exp();
    let s = solve_op(
        &circuit(vec![
            vsource("V1", "a", -1.0),
            Element::Diode {
                name: "D1".into(),
                a: "a".into(),
                k: "b".into(),
                is,
                n: 1.0,
            },
            r("R1", "b", "0", 10.0),
        ]),
        &Options::default(),
    )
    .unwrap();
    assert!(s.values["b"].abs() / 10.0 < 1e-6, "{}", s.values["b"]);
    // Forward is as before: the drop at 1 A is the 50 mV the parameters ask for.
    let f = solve_op(
        &circuit(vec![
            vsource("V1", "a", 1.0),
            Element::Diode {
                name: "D1".into(),
                a: "a".into(),
                k: "b".into(),
                is,
                n: 1.0,
            },
            r("R1", "b", "0", 0.95),
        ]),
        &Options::default(),
    )
    .unwrap();
    let i = f.values["b"] / 0.95;
    assert!((i - 1.0).abs() < 0.03, "{i}");
}

#[test]
fn a_transient_records_only_the_requested_vectors() {
    let mut c = circuit(vec![
        vsource("V1", "a", 1.0),
        r("R1", "a", "b", 1.0),
        r("R2", "b", "0", 1.0),
    ]);
    c.record = vec!["b".into(), "V1#branch".into()];
    let s = run_tran(&c, 1e-3, 1e-4, true);
    assert_eq!(s.names, ["b", "V1#branch"]);
    assert!(s.rows.iter().all(|row| row.len() == 2));
    assert_eq!(s.row(0, &["b".into()]).len(), 1);
}

#[test]
fn an_unknown_record_key_is_an_error() {
    let mut c = circuit(vec![vsource("V1", "a", 1.0), r("R1", "a", "0", 1.0)]);
    c.record = vec!["nowhere".into()];
    let error = solve_tran(
        &c,
        &TranOptions::new(1e-3, 1e-4, true),
        &Options::default(),
        &|| false,
    )
    .unwrap_err();
    assert_eq!(error, SolveError::UnknownName("nowhere".into()));
}

/// A node called like a branch current (`V1#branch`) would otherwise be silently overwritten by
/// the current of the source `V1`, or returned in its place by a filtered transient run.
#[test]
fn a_node_named_like_a_branch_current_is_rejected() {
    let mut c = circuit(vec![
        vsource("V1", "V1#branch", 12.0),
        r("R1", "V1#branch", "0", 10.0),
    ]);
    for result in [
        solve_op(&c, &Options::default()).map(|_| ()),
        solve_tran(
            &c,
            &TranOptions::new(1e-3, 1e-4, true),
            &Options::default(),
            &|| false,
        )
        .map(|_| ()),
    ] {
        assert!(matches!(result, Err(SolveError::BadInput(_))), "{result:?}");
    }
    c.record = vec!["V1#branch".into()];
    let result = solve_tran(
        &c,
        &TranOptions::new(1e-3, 1e-4, true),
        &Options::default(),
        &|| false,
    );
    assert!(matches!(result, Err(SolveError::BadInput(_))), "{result:?}");
}

#[test]
fn duplicate_element_names_are_rejected() {
    let error = solve_op(
        &circuit(vec![
            vsource("V1", "a", 1.0),
            r("R1", "a", "0", 1.0),
            r("R1", "a", "0", 2.0),
        ]),
        &Options::default(),
    )
    .unwrap_err();
    assert!(matches!(error, SolveError::BadInput(_)), "{error:?}");
}

#[test]
fn a_parameter_must_be_a_dc_voltage_source() {
    let mut c = circuit(vec![Element::VoltageSource {
        name: "V1".into(),
        p: "a".into(),
        n: "0".into(),
        value: SourceValue::Ramp {
            rise: 1.0,
            value: 2.0,
        },
    }]);
    c.parameter = Some("V1".into());
    let error = solve_op(&c, &Options::default()).unwrap_err();
    assert!(matches!(error, SolveError::BadInput(_)), "{error:?}");
}

#[test]
fn malformed_expressions_and_values_are_rejected() {
    let error = solve_op(
        &circuit(vec![
            vsource("V1", "a", 1.0),
            Element::CurrentSource {
                name: "I1".into(),
                from: "a".into(),
                to: "0".into(),
                value: call("abs", Vec::new()),
            },
        ]),
        &Options::default(),
    )
    .unwrap_err();
    assert!(matches!(error, SolveError::BadInput(_)), "{error:?}");

    let error = solve_op(
        &circuit(vec![Element::VoltageSource {
            name: "V1".into(),
            p: "a".into(),
            n: "0".into(),
            value: SourceValue::Ramp {
                rise: 0.0,
                value: 2.0,
            },
        }]),
        &Options::default(),
    )
    .unwrap_err();
    assert!(matches!(error, SolveError::BadInput(_)), "{error:?}");
}

#[test]
fn impossible_options_are_rejected() {
    let c = circuit(vec![vsource("V1", "a", 1.0), r("R1", "a", "0", 1.0)]);
    let options = Options {
        gmin: -1.0,
        ..Options::default()
    };
    let error = solve_op(&c, &options).unwrap_err();
    assert!(matches!(error, SolveError::BadInput(_)), "{error:?}");
}
