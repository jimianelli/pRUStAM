//! Gradient-only warm-up for a fresh Newton restart after a failed fit.
use super::{finite_evaluation, max_abs, Bounds, Step};
use crate::{Fixture, GradientEvaluator};
use std::collections::VecDeque;

const MEMORY: usize = 16;
const MAX_STEPS: usize = 2200;
const MAX_BACKTRACKS: usize = 32;
const WARM_GRADIENT: f64 = 0.02;
const CAPPED_STEPS: usize = 4500;
const MAX_COORDINATE_CHANGE: f64 = 0.25;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

struct Correction {
    displacement: Vec<f64>,
    gradient_change: Vec<f64>,
    curvature: f64,
}

impl Correction {
    fn new(displacement: Vec<f64>, gradient_change: Vec<f64>) -> Option<Self> {
        let curvature = dot(&displacement, &gradient_change);
        let scale = dot(&displacement, &displacement).sqrt() * dot(&gradient_change, &gradient_change).sqrt();
        (curvature.is_finite() && curvature > 1e-10 * scale).then_some(Self {
            displacement,
            gradient_change,
            curvature,
        })
    }
}

fn direction(gradient: &[f64], history: &VecDeque<Correction>) -> Vec<f64> {
    // Apply the inverse BFGS matrix implicitly using the recent secant pairs.
    let mut result = gradient.to_vec();
    let mut weights = [0.0; MEMORY];
    for (pair, weight) in history.iter().zip(&mut weights).rev() {
        *weight = dot(&pair.displacement, &result) / pair.curvature;
        for (value, change) in result.iter_mut().zip(&pair.gradient_change) {
            *value -= *weight * change;
        }
    }
    let scale = history.back().map_or(1.0, |pair| {
        let norm_squared = dot(&pair.gradient_change, &pair.gradient_change);
        (pair.curvature / norm_squared).clamp(1e-4, 1e4)
    });
    for value in &mut result {
        *value *= scale;
    }
    for (pair, weight) in history.iter().zip(&weights) {
        let beta = dot(&pair.gradient_change, &result) / pair.curvature;
        for (value, delta) in result.iter_mut().zip(&pair.displacement) {
            *value += (weight - beta) * delta;
        }
    }
    for value in &mut result {
        *value = -*value;
    }
    result
}

fn line_search(
    evaluator: &mut GradientEvaluator<'_>,
    current: &Step,
    direction: &[f64],
    bounds: Option<&Bounds<'_>>,
    coordinate_cap: Option<f64>,
) -> Option<Step> {
    let slope = dot(&current.gradient, direction);
    if !slope.is_finite() || slope >= 0.0 {
        return None;
    }
    let mut scale = bounds.map_or(1.0, |limits| limits.step(&current.point, direction));
    if let Some(cap) = coordinate_cap {
        scale = scale.min(cap / max_abs(direction));
    }
    let roundoff = 64.0 * f64::EPSILON * (1.0 + current.objective.abs());
    for _ in 0..MAX_BACKTRACKS {
        let point: Vec<_> = current.point.iter().zip(direction).map(|(x, d)| x + scale * d).collect();
        if bounds.is_none_or(|limits| limits.contains(&point)) {
            let reduction = current.objective - evaluator.value(&point);
            if (reduction > 0.0 && reduction >= -1e-4 * scale * slope) || reduction.abs() <= roundoff {
                if let Ok((objective, gradient)) = finite_evaluation(evaluator, &point) {
                    let reduction = current.objective - objective;
                    if (reduction > 0.0 && reduction >= -1e-4 * scale * slope)
                        || (reduction.abs() <= roundoff && max_abs(&gradient) < 0.5 * max_abs(&current.gradient))
                    {
                        return Some(Step { point, objective, gradient, scale });
                    }
                }
            }
        }
        scale *= 0.5;
    }
    None
}

pub(super) fn warm_start(
    fixture: &Fixture,
    start: &[f64],
    bounds: Option<&Bounds<'_>>,
) -> Result<(Vec<f64>, usize), String> {
    run_warm_start(fixture, start, bounds, MAX_STEPS, None)
}

pub(super) fn capped_warm_start(
    fixture: &Fixture,
    start: &[f64],
    bounds: Option<&Bounds<'_>>,
) -> Result<(Vec<f64>, usize), String> {
    run_warm_start(fixture, start, bounds, CAPPED_STEPS, Some(MAX_COORDINATE_CHANGE))
}

fn run_warm_start(
    fixture: &Fixture,
    start: &[f64],
    bounds: Option<&Bounds<'_>>,
    step_limit: usize,
    coordinate_cap: Option<f64>,
) -> Result<(Vec<f64>, usize), String> {
    let mut evaluator = GradientEvaluator::new(fixture);
    let (objective, gradient) = finite_evaluation(&mut evaluator, start)?;
    let mut current = Step { point: start.to_vec(), objective, gradient, scale: 1.0 };
    let mut history = VecDeque::with_capacity(MEMORY);
    let mut iterations = 0;
    while iterations < step_limit && max_abs(&current.gradient) > WARM_GRADIENT {
        let search = direction(&current.gradient, &history);
        let mut accepted = line_search(&mut evaluator, &current, &search, bounds, coordinate_cap);
        if accepted.is_none() && !history.is_empty() {
            history.clear();
            let search = direction(&current.gradient, &history);
            accepted = line_search(&mut evaluator, &current, &search, bounds, coordinate_cap);
        }
        let Some(next) = accepted else { break };
        let displacement = next.point.iter().zip(&current.point).map(|(new, old)| new - old).collect();
        let gradient_change = next.gradient.iter().zip(&current.gradient)
            .map(|(new, old)| new - old).collect();
        if let Some(pair) = Correction::new(displacement, gradient_change) {
            if history.len() == MEMORY {
                history.pop_front();
            }
            history.push_back(pair);
        }
        current = next;
        iterations += 1;
    }
    if iterations == 0 {
        Err("L-BFGS warm-up made no progress from the original parameters".into())
    } else {
        Ok((current.point, iterations))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_curvature_pair_satisfies_the_secant_equation() {
        let score_change = [2.0, 7.0];
        let displacement = [1.0, 3.0];
        let pair = Correction::new(displacement.to_vec(), score_change.to_vec()).unwrap();
        let history = VecDeque::from([pair]);
        let search = direction(&score_change, &history);
        for (value, step) in search.iter().zip(displacement) {
            assert!((value + step).abs() < 1e-12);
        }
        assert!(Correction::new(displacement.to_vec(), vec![-2.0, -7.0]).is_none());
    }

}
