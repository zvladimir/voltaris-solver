use voltaris_solver::{solve_op, Circuit, Element, Options, SourceValue, GROUND};

fn main() -> Result<(), voltaris_solver::SolveError> {
    let circuit = Circuit {
        elements: vec![
            Element::VoltageSource {
                name: "V1".into(),
                p: "input".into(),
                n: GROUND.into(),
                value: SourceValue::Dc(12.0),
            },
            Element::Resistor {
                name: "R1".into(),
                a: "input".into(),
                b: "output".into(),
                r: 10.0,
            },
            Element::Resistor {
                name: "R2".into(),
                a: "output".into(),
                b: GROUND.into(),
                r: 20.0,
            },
        ],
        ..Circuit::default()
    };

    let solution = solve_op(&circuit, &Options::default())?;
    println!("Output voltage: {:.3} V", solution.values["output"]);
    Ok(())
}
