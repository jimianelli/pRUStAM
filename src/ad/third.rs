//! Differentiate a Hessian trace without assembling a third-order tensor.
use super::{LocalDerivative, Operation, Replay, CONSTANT};

mod profile;
use profile::{measure, Stage};

#[derive(Clone, Copy)]
enum LocalThird {
    Detached,
    Add(usize, usize),
    Sub(usize, usize),
    Linear { a: usize, first: f64 },
    Unary { a: usize, first: f64, second: f64, third: f64 },
    Product { a: usize, b: usize, left: f64, right: f64 },
    Quotient {
        a: usize,
        b: usize,
        left: f64,
        right: f64,
        ab: f64,
        bb: f64,
        abb: f64,
        bbb: f64,
    },
}

#[derive(Clone, Copy)]
struct Directional<const LANES: usize> {
    first: [f64; LANES],
    second: [f64; LANES],
}

impl<const LANES: usize> Directional<LANES> {
    const ZERO: Self = Self { first: [0.0; LANES], second: [0.0; LANES] };

    #[inline(always)]
    fn from_lanes(mut derivative: impl FnMut(usize) -> (f64, f64)) -> Self {
        let mut result = Self::ZERO;
        for lane in 0..LANES {
            (result.first[lane], result.second[lane]) = derivative(lane);
        }
        result
    }

    // Differentiate A_parent += slope * A_node twice along each lane.
    #[inline(always)]
    fn pullback(
        &mut self,
        node: Self,
        adjoint: f64,
        slope: f64,
        slope_derivatives: impl Fn(usize) -> (f64, f64),
    ) {
        for lane in 0..LANES {
            let (first, second) = slope_derivatives(lane);
            self.first[lane] += slope * node.first[lane] + first * adjoint;
            self.second[lane] += slope * node.second[lane]
                + 2.0 * first * node.first[lane] + second * adjoint;
        }
    }
}

impl LocalThird {
    fn at(op: Operation, x: &[f64], i: usize, local: LocalDerivative) -> Self {
        if matches!(local, LocalDerivative::Detached) {
            return Self::Detached;
        }

        match op {
            Operation::Add(a, b) => Self::Add(a, b),
            Operation::Sub(a, b) => Self::Sub(a, b),
            Operation::Mul(a, b) => Self::Product { a, b, left: x[b], right: x[a] },
            Operation::Div(a, b) => {
                let left = 1.0 / x[b];
                let right = -x[i] * left;
                let ab = -left * left;
                let bb = -2.0 * right * left;
                Self::Quotient {
                    a, b, left, right, ab, bb, abb: -2.0 * ab * left, bbb: -3.0 * bb * left,
                }
            }
            Operation::DivideInto(a, _) => {
                let inverse = 1.0 / x[a];
                let first = -x[i] * inverse;
                let second = -2.0 * first * inverse;
                Self::Unary { a, first, second, third: -3.0 * second * inverse }
            }
            Operation::Exp(a) => Self::Unary { a, first: x[i], second: x[i], third: x[i] },
            Operation::Ln(a) => {
                let first = 1.0 / x[a];
                Self::Unary { a, first, second: -first * first, third: 2.0 * first * first * first }
            }
            _ => match local {
                LocalDerivative::Unary { a, first, .. } => Self::Linear { a, first },
                _ => unreachable!("third-order rule missing"),
            },
        }
    }

    #[inline(always)]
    fn forward<const LANES: usize>(self, tangent: &[Directional<LANES>]) -> Directional<LANES> {
        match self {
            Self::Detached => Directional::ZERO,
            Self::Add(a, b) => {
                let (a, b) = (tangent[a], tangent[b]);
                Directional::from_lanes(|i| (a.first[i] + b.first[i], a.second[i] + b.second[i]))
            }
            Self::Sub(a, b) => {
                let (a, b) = (tangent[a], tangent[b]);
                Directional::from_lanes(|i| (a.first[i] - b.first[i], a.second[i] - b.second[i]))
            }
            Self::Linear { a, first } => {
                let a = tangent[a];
                Directional::from_lanes(|i| (first * a.first[i], first * a.second[i]))
            }
            Self::Unary { a, first, second, .. } => {
                let a = tangent[a];
                Directional::from_lanes(|i| {
                    (first * a.first[i], first * a.second[i] + second * a.first[i] * a.first[i])
                })
            }
            Self::Product { a, b, left, right } => {
                let (a, b) = (tangent[a], tangent[b]);
                Directional::from_lanes(|i| (
                    left * a.first[i] + right * b.first[i],
                    left * a.second[i] + right * b.second[i] + 2.0 * a.first[i] * b.first[i],
                ))
            }
            Self::Quotient { a, b, left, right, ab, bb, .. } => {
                let (a, b) = (tangent[a], tangent[b]);
                Directional::from_lanes(|i| (
                    left * a.first[i] + right * b.first[i],
                    left * a.second[i] + right * b.second[i]
                        + (2.0 * ab * a.first[i] + bb * b.first[i]) * b.first[i],
                ))
            }
        }
    }

    #[inline(always)]
    fn reverse<const LANES: usize>(
        self,
        adjoint: f64,
        node: Directional<LANES>,
        tangent: &[Directional<LANES>],
        out: &mut [Directional<LANES>],
    ) {
        let zero = |_| (0.0, 0.0);
        match self {
            Self::Detached => {}
            Self::Add(a, b) => {
                out[a].pullback(node, adjoint, 1.0, zero);
                out[b].pullback(node, adjoint, 1.0, zero);
            }
            Self::Sub(a, b) => {
                out[a].pullback(node, adjoint, 1.0, zero);
                out[b].pullback(node, adjoint, -1.0, zero);
            }
            Self::Linear { a, first } => out[a].pullback(node, adjoint, first, zero),
            Self::Unary { a, first, second, third } => {
                let input = tangent[a];
                out[a].pullback(node, adjoint, first, |i| (
                    second * input.first[i],
                    second * input.second[i] + third * input.first[i] * input.first[i],
                ));
            }
            Self::Product { a, b, left, right } => {
                let (ta, tb) = (tangent[a], tangent[b]);
                out[a].pullback(node, adjoint, left, |i| (tb.first[i], tb.second[i]));
                out[b].pullback(node, adjoint, right, |i| (ta.first[i], ta.second[i]));
            }
            Self::Quotient { a, b, left, right, ab, bb, abb, bbb } => {
                let (ta, tb) = (tangent[a], tangent[b]);
                out[a].pullback(node, adjoint, left, |i| (
                    ab * tb.first[i], ab * tb.second[i] + abb * tb.first[i] * tb.first[i],
                ));
                out[b].pullback(node, adjoint, right, |i| (
                    ab * ta.first[i] + bb * tb.first[i],
                    ab * ta.second[i] + bb * tb.second[i]
                        + (2.0 * abb * ta.first[i] + bbb * tb.first[i]) * tb.first[i],
                ));
            }
        }
    }
}

impl Replay {
    /// Gradient of half the trace of the Hessian times a fixed matrix
    /// represented as `sum(d d')` over the supplied directions.
    pub(crate) fn hessian_trace_gradient(
        &mut self, p: &[f64], directions: impl IntoIterator<Item = Vec<f64>>,
    ) -> Option<Vec<f64>> {
        self.hessian_trace_gradient_lanes::<4>(p, directions)
    }

    #[cfg(any(test, feature = "laplace-profile"))]
    pub(crate) fn hessian_trace_gradient_scalar(
        &mut self, p: &[f64], directions: impl IntoIterator<Item = Vec<f64>>,
    ) -> Option<Vec<f64>> {
        self.hessian_trace_gradient_lanes::<1>(p, directions)
    }

    fn hessian_trace_gradient_lanes<const LANES: usize>(
        &mut self, p: &[f64], directions: impl IntoIterator<Item = Vec<f64>>,
    ) -> Option<Vec<f64>> {
        let n = self.n;
        let mut result = vec![0.0; n];
        let derivatives = measure(Stage::Prepare, || {
            let prepared = self.prepare_hessian(p)?;
            let derivatives = prepared.derivatives.into_iter().enumerate().map(|(i, op)| {
                LocalThird::at(self.operations[n + i], &self.values, n + i, op)
            }).collect::<Vec<_>>();
            Some(derivatives)
        })?;
        if self.output.index == CONSTANT {
            return Some(result);
        }

        let mut tangent = vec![Directional::<LANES>::ZERO; self.values.len()];
        let mut adjoint = vec![Directional::<LANES>::ZERO; self.values.len()];
        let mut directions = directions.into_iter();
        loop {
            // Each tape operation handles several independent directions. Pad
            // the last batch with zero directions and sum only populated lanes.
            tangent[..n].fill(Directional::ZERO);
            let mut populated = 0;
            for direction in directions.by_ref().take(LANES) {
                assert_eq!(direction.len(), n);
                for (input, first) in tangent[..n].iter_mut().zip(direction) {
                    input.first[populated] = first;
                }
                populated += 1;
            }
            if populated == 0 {
                break;
            }
            measure(Stage::Forward, || {
                for (i, op) in derivatives.iter().copied().enumerate() {
                    tangent[n + i] = op.forward(&tangent);
                }
            });
            measure(Stage::Reverse, || {
                adjoint.fill(Directional::ZERO);
                for (i, op) in derivatives.iter().copied().enumerate().rev() {
                    op.reverse(self.adjoints[n + i], adjoint[n + i], &tangent, &mut adjoint);
                }
            });
            for (out, derivative) in result.iter_mut().zip(&adjoint[..n]) {
                for second in &derivative.second[..populated] {
                    *out += 0.5 * second;
                }
            }
        }
        result.iter().all(|x| x.is_finite()).then_some(result)
    }
}

#[cfg(test)]
mod tests {
    use crate::ad::{Tape, Var};
    use laplace_prototype::Real;

    #[test]
    fn trace_batches_match_one_lane_with_aliases_and_tails() {
        let tape = Tape::new();
        let p = [1.2, 0.8, 0.3];
        let a = tape.independent(p[0]);
        let b = tape.independent(p[1]);
        let c = tape.independent(p[2]);
        let f = ((a + a) * (b * b) - c).exp() * (a / a).ln() + (a / b).exp();
        let mut replay = tape.compile(f, 3);
        let directions: Vec<_> = (0..9).map(|i| {
            let i = i as f64;
            vec![0.4 + 0.1 * i, -0.3 + 0.07 * i, 0.1 - 0.02 * i]
        }).collect();
        for count in [0, 1, 2, 3, 4, 5, 7, 8, 9] {
            let seeds = &directions[..count];
            let scalar = replay.hessian_trace_gradient_scalar(&p, seeds.iter().cloned()).unwrap();
            let batch = replay.hessian_trace_gradient(&p, seeds.iter().cloned()).unwrap();
            assert_eq!(scalar, batch, "direction count {count}");
        }
        assert!(replay.hessian_trace_gradient(&p, [vec![f64::INFINITY, 0.0, 0.0]]).is_none());
    }

    #[test]
    fn trace_gradient_matches_changes_in_curvature() {
        let tape = Tape::new();
        let p = [1.2, 0.8, 0.3];
        let a = tape.independent(p[0]);
        let b = tape.independent(p[1]);
        let c = tape.independent(p[2]);
        let f = (a / b).exp() * (a + b).ln() + c * (Var::c(2.0) / b);
        let mut replay = tape.compile(f, 3);
        let directions = vec![vec![0.4, -0.3, 0.1], vec![0.9, 0.6, -0.4]];
        let actual = replay.hessian_trace_gradient(&p, directions.clone()).unwrap();
        let trace = |replay: &mut super::Replay, p: &[f64]| {
            let hessian = replay.prepare_hessian(p).unwrap();
            let mut scratch = hessian.scratch();
            let mut column = [0.0; 3];
            let mut result = 0.0;
            for j in 0..3 {
                hessian.column(j, &mut scratch, &mut column);
                for d in &directions {
                    result += 0.5 * d[j] * d.iter().zip(column).map(|(a, b)| a * b).sum::<f64>();
                }
            }
            result
        };
        for j in 0..3 {
            let mut low = p;
            let mut high = p;
            low[j] -= 1e-5;
            high[j] += 1e-5;
            let expected = (trace(&mut replay, &high) - trace(&mut replay, &low)) / 2e-5;
            assert!((actual[j] - expected).abs() < 1e-6, "{j}: {} vs {expected}", actual[j]);
        }
    }
}
