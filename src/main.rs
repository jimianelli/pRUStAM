use ebs_pollock_rust::{comparison, objective_gradient, population_series, refit, verify, Fixture};
use std::fmt::Write;
use std::path::Path;
use std::process::ExitCode;

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let command = args.next().ok_or("usage: ebs_pollock_rust {verify|evaluate|tables|series|refit} SNAPSHOT.tsv [ARGUMENTS]")?;
    let path = args.next().ok_or("missing Model 26.0 snapshot path")?;
    let directory = args.next();
    let prefix = args.next();
    if args.next().is_some() || (command != "tables" && prefix.is_some())
        || (!matches!(command.as_str(), "tables" | "refit") && directory.is_some())
    {
        return Err("too many arguments".into());
    }
    let fixture = Fixture::read(path)?;
    match command.as_str() {
        "verify" => {
            println!("{:<23} {:>7} {:>15} {:>15}", "Quantity", "Cells", "Max absolute", "Max scaled");
            let mut passed = true;
            for row in verify(&fixture) {
                let tolerance = if row.quantity == "gradient" { 1e-7 } else { 1e-8 };
                println!("{:<23} {:>7} {:>15.6e} {:>15.6e}", row.quantity, row.cells,
                         row.max_absolute, row.max_scaled);
                passed &= row.max_scaled <= tolerance;
            }
            if !passed {
                return Err("hindcast parity tolerances exceeded".into());
            }
            println!("PASS: native 1964–2026 hindcast objective, gradient, and predictions");
        }
        "evaluate" => {
            let p = fixture.parameters();
            let (nll, gradient) = objective_gradient(&fixture, p);
            let score = gradient.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            if !nll.is_finite() || gradient.iter().any(|x| !x.is_finite()) {
                return Err("non-finite Model 26.0 objective or gradient".into());
            }
            println!("Objective {:.13}, max gradient {:.9e}, parameters {}",
                     nll, score, gradient.len());
        }
        "series" => {
            let rows = population_series(&fixture)?;
            println!("year,engine,ssb,recruitment");
            for row in rows {
                println!("{},{},{:.17e},{:.17e}", row.year, row.engine, row.ssb, row.recruitment);
            }
        }
        "tables" => {
            let directory = Path::new(directory.as_deref().ok_or("missing output directory")?);
            let prefix = prefix.as_deref().unwrap_or("model26");
            std::fs::create_dir_all(directory).map_err(|err| err.to_string())?;
            let mut side_by_side = String::from("quantity,rust,rceattle,absolute_difference\n");
            for row in comparison(&fixture) {
                writeln!(&mut side_by_side, "\"{}\",{:.17e},{:.17e},{:.17e}",
                         row.quantity, row.rust, row.rceattle, (row.rust - row.rceattle).abs()).unwrap();
            }
            let mut parity = String::from("quantity,cells,max_absolute,max_scaled\n");
            for row in verify(&fixture) {
                writeln!(&mut parity, "\"{}\",{},{:.17e},{:.17e}", row.quantity,
                         row.cells, row.max_absolute, row.max_scaled).unwrap();
            }
            for (kind, contents) in [("comparison", side_by_side), ("parity", parity)] {
                std::fs::write(directory.join(format!("{prefix}_{kind}.csv")), contents)
                    .map_err(|err| err.to_string())?;
            }
        }
        "refit" => {
            let result = refit(&fixture, fixture.parameters())?;
            println!("Initial objective {:.14}", result.initial_objective);
            println!("Initial maximum absolute gradient {:.9e}", result.initial_maximum_gradient);
            println!("Final objective {:.14}", result.objective);
            println!("Final maximum absolute gradient {:.9e}", result.maximum_gradient);
            println!("Minimum diagonal of final unshifted Hessian Cholesky factor {:.9e}",
                     result.min_cholesky_pivot);
            println!("Accepted Newton steps {}", result.iterations);
            if let Some(reference_path) = directory {
                let reference = Fixture::read(reference_path)?;
                let (reference_nll, _) = objective_gradient(&reference, reference.parameters());
                let maximum_difference = result.parameters.iter().zip(reference.parameters())
                    .map(|(x, y)| (x - y).abs()).fold(0.0_f64, f64::max);
                println!("Difference from saved reference objective {:.9e}",
                         result.objective - reference_nll);
                println!("Maximum parameter difference from saved reference {:.9e}", maximum_difference);
                if (result.objective - reference_nll).abs() > 1e-7 || maximum_difference > 1e-5 {
                    return Err("warm-start fit differs from saved reference".into());
                }
            }
            println!("PASS: native Rust warm-start fit and final AD Hessian check");
        }
        _ => return Err(format!("unknown command {command}")),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}
