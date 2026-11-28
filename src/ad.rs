use crate::Scalar;
use laplace_prototype::Real;
use std::cell::RefCell;
use std::collections::HashMap;
use std::mem::{discriminant, Discriminant};
use std::ops::{Add, Div, Mul, Neg, Sub};

mod third;

const CONSTANT: usize = usize::MAX;

#[derive(Clone, Copy)]
enum Operation {
    Input,
    Add(usize, usize),
    Shift(usize, f64),
    Sub(usize, usize),
    SubtractFrom(usize, f64),
    Mul(usize, usize),
    Scale(usize, f64),
    Div(usize, usize),
    DivideBy(usize, f64),
    DivideInto(usize, f64),
    Neg(usize),
    Exp(usize),
    Ln(usize),
    Abs(usize),
    DetachedMax(usize, usize),
}

impl Operation {
    fn inputs(self) -> [usize; 2] {
        match self {
            Self::Input | Self::DetachedMax(_, _) => [CONSTANT; 2],
            Self::Add(a, b) | Self::Sub(a, b) | Self::Mul(a, b) | Self::Div(a, b) => [a, b],
            Self::Shift(a, _) | Self::SubtractFrom(a, _) | Self::Scale(a, _)
            | Self::DivideBy(a, _) | Self::DivideInto(a, _) | Self::Neg(a)
            | Self::Exp(a) | Self::Ln(a) | Self::Abs(a) => [a, CONSTANT],
        }
    }

    fn reindex(self, indices: &[usize]) -> Self {
        match self {
            Self::Input => Self::Input,
            Self::Add(a, b) => Self::Add(indices[a], indices[b]),
            Self::Shift(a, c) => Self::Shift(indices[a], c),
            Self::Sub(a, b) => Self::Sub(indices[a], indices[b]),
            Self::SubtractFrom(a, c) => Self::SubtractFrom(indices[a], c),
            Self::Mul(a, b) => Self::Mul(indices[a], indices[b]),
            Self::Scale(a, c) => Self::Scale(indices[a], c),
            Self::Div(a, b) => Self::Div(indices[a], indices[b]),
            Self::DivideBy(a, c) => Self::DivideBy(indices[a], c),
            Self::DivideInto(a, c) => Self::DivideInto(indices[a], c),
            Self::Neg(a) => Self::Neg(indices[a]),
            Self::Exp(a) => Self::Exp(indices[a]),
            Self::Ln(a) => Self::Ln(indices[a]),
            Self::Abs(a) => Self::Abs(indices[a]),
            Self::DetachedMax(start, len) => Self::DetachedMax(start, len),
        }
    }

    // Distinguish operand order and the bits of each constant. Inputs are
    // independent parameters, and detached maxima refer to separate lists
    // of operands, so leave both kinds of operation out of this table.
    fn common_expression(self) -> Option<(Discriminant<Self>, usize, u64)> {
        let (left, right) = match self {
            Self::Input | Self::DetachedMax(..) => return None,
            Self::Add(a, b) | Self::Sub(a, b) | Self::Mul(a, b) | Self::Div(a, b) => (a, b as u64),
            Self::Shift(a, c) | Self::SubtractFrom(a, c) | Self::Scale(a, c)
            | Self::DivideBy(a, c) | Self::DivideInto(a, c) => (a, c.to_bits()),
            Self::Neg(a) | Self::Exp(a) | Self::Ln(a) | Self::Abs(a) => (a, 0),
        };
        Some((discriminant(&self), left, right))
    }

    fn value(self, x: &[f64], max_inputs: &[Operand]) -> f64 {
        match self {
            Self::Input => unreachable!("independent values are copied before evaluating the tape"),
            Self::Add(a, b) => x[a] + x[b],
            Self::Shift(a, c) => x[a] + c,
            Self::Sub(a, b) => x[a] - x[b],
            Self::SubtractFrom(a, c) => c - x[a],
            Self::Mul(a, b) => x[a] * x[b],
            Self::Scale(a, c) => x[a] * c,
            Self::Div(a, b) => x[a] / x[b],
            Self::DivideBy(a, c) => x[a] / c,
            Self::DivideInto(a, c) => c / x[a],
            Self::Neg(a) => -x[a],
            Self::Exp(a) => x[a].exp(),
            Self::Ln(a) => x[a].ln(),
            Self::Abs(a) => x[a].abs(),
            Self::DetachedMax(start, len) => max_inputs[start..start + len].iter()
                .fold(f64::NEG_INFINITY, |max, operand| max.max(operand.value(x))),
        }
    }
}

#[derive(Clone, Copy)]
struct Operand {
    index: usize,
    constant: f64,
}

impl Operand {
    fn value(self, values: &[f64]) -> f64 {
        if self.index == CONSTANT { self.constant } else { values[self.index] }
    }

    fn reindex(&mut self, indices: &[usize]) {
        if self.index != CONSTANT {
            self.index = indices[self.index];
        }
    }
}

#[derive(Clone, Copy)]
enum Comparison {
    Less,
    Greater,
    GreaterEqual,
}

impl Comparison {
    fn test(self, left: f64, right: f64) -> bool {
        match self {
            Self::Less => left < right,
            Self::Greater => left > right,
            Self::GreaterEqual => left >= right,
        }
    }
}

struct Guard {
    comparison: Comparison,
    left: Operand,
    right: Operand,
    expected: bool,
}

#[derive(Default)]
struct Trace {
    operations: Vec<Operation>,
    values: Vec<f64>,
    guards: Vec<Guard>,
    max_inputs: Vec<Operand>,
}

pub(crate) struct Tape(RefCell<Trace>);

impl Tape {
    pub(crate) fn new() -> Self {
        Self(RefCell::new(Trace {
            operations: Vec::with_capacity(100_000),
            values: Vec::with_capacity(100_000),
            guards: Vec::new(),
            max_inputs: Vec::new(),
        }))
    }

    fn record(&self, value: f64, op: Operation) -> Var<'_> {
        let mut trace = self.0.borrow_mut();
        let index = trace.operations.len();
        trace.operations.push(op);
        trace.values.push(value);
        Var { value, index, tape: Some(self) }
    }

    pub(crate) fn independent(&self, value: f64) -> Var<'_> {
        self.record(value, Operation::Input)
    }

    pub(crate) fn gradient(&self, value: Var<'_>, n: usize) -> Vec<f64> {
        let trace = self.0.borrow();
        let mut adjoints = vec![0.0; trace.operations.len()];
        reverse(&trace.operations, &trace.values, &mut adjoints, value.index, n);
        adjoints.truncate(n);
        adjoints
    }

    // Retain exactly the nodes feeding the objective or an observed branch
    // predicate. Predictions recorded solely for reporting need no replay.
    pub(crate) fn compile(&self, value: Var<'_>, n: usize) -> Replay {
        let Trace { operations, mut guards, mut max_inputs, values: _ } = self.0.take();
        let mut output = value.operand();
        let mut live = vec![false; operations.len()];
        live[..n].fill(true);
        let mut mark = |index: usize| {
            if index != CONSTANT {
                live[index] = true;
            }
        };
        mark(output.index);
        for guard in &guards {
            mark(guard.left.index);
            mark(guard.right.index);
        }
        for i in (n..operations.len()).rev() {
            if live[i] {
                for index in operations[i].inputs() {
                    if index != CONSTANT {
                        live[index] = true;
                    }
                }
                if let Operation::DetachedMax(start, len) = operations[i] {
                    for input in &max_inputs[start..start + len] {
                        if input.index != CONSTANT {
                            live[input.index] = true;
                        }
                    }
                }
            }
        }
        // By the time a live operation is copied, its operands already have
        // their final indices. An exact repeat therefore shares the first
        // copy's forward value and accumulates on the same reverse adjoint.
        let mut indices = vec![CONSTANT; operations.len()];
        let mut compact = Vec::with_capacity(operations.len());
        let mut common = HashMap::new();
        for (i, (op, keep)) in operations.into_iter().zip(live).enumerate() {
            if !keep {
                continue;
            }
            let op = op.reindex(&indices);
            indices[i] = if let Some(key) = op.common_expression() {
                *common.entry(key).or_insert_with(|| {
                    compact.push(op);
                    compact.len() - 1
                })
            } else {
                compact.push(op);
                compact.len() - 1
            };
        }
        output.reindex(&indices);
        for guard in &mut guards {
            guard.left.reindex(&indices);
            guard.right.reindex(&indices);
        }
        for operand in &mut max_inputs {
            operand.reindex(&indices);
        }
        compact.shrink_to_fit();
        let count = compact.len();
        Replay {
            operations: compact,
            guards,
            max_inputs,
            output,
            n,
            values: vec![0.0; count],
            adjoints: vec![0.0; count],
            forward_valid: false,
        }
    }
}

fn reverse(operations: &[Operation], x: &[f64], adjoints: &mut [f64], output: usize, n: usize) {
    if output == CONSTANT {
        return;
    }
    adjoints[output] = 1.0;
    for i in (n..operations.len()).rev() {
        let score = adjoints[i];
        if score == 0.0 {
            continue;
        }
        match operations[i] {
            Operation::Input => unreachable!(),
            Operation::DetachedMax(_, _) => {}
            Operation::Add(a, b) => {
                adjoints[a] += score;
                adjoints[b] += score;
            }
            Operation::Shift(a, _) => adjoints[a] += score,
            Operation::Sub(a, b) => {
                adjoints[a] += score;
                adjoints[b] += -score;
            }
            Operation::SubtractFrom(a, _) | Operation::Neg(a) => adjoints[a] += -score,
            Operation::Mul(a, b) => {
                adjoints[a] += x[b] * score;
                adjoints[b] += x[a] * score;
            }
            Operation::Scale(a, c) => adjoints[a] += c * score,
            Operation::Div(a, b) => {
                adjoints[a] += (1.0 / x[b]) * score;
                adjoints[b] += (-x[i] / x[b]) * score;
            }
            Operation::DivideBy(a, c) => adjoints[a] += (1.0 / c) * score,
            Operation::DivideInto(a, _) => adjoints[a] += (-x[i] / x[a]) * score,
            Operation::Exp(a) => adjoints[a] += x[i] * score,
            Operation::Ln(a) => adjoints[a] += (1.0 / x[a]) * score,
            Operation::Abs(a) => {
                if x[a] > 0.0 {
                    adjoints[a] += score;
                } else if x[a] < 0.0 {
                    adjoints[a] += -score;
                }
            }
        }
    }
}

// Local first derivatives and adjoint-weighted second derivatives at one
// parameter vector. Once prepared these are shared by all Hessian columns.
#[derive(Clone, Copy)]
enum LocalDerivative {
    Detached,
    Unary { a: usize, first: f64, curvature: f64 },
    Add(usize, usize),
    Sub(usize, usize),
    Product { a: usize, b: usize, left: f64, right: f64, mixed: f64 },
    Quotient { a: usize, b: usize, left: f64, right: f64, mixed: f64, right_curvature: f64 },
}

impl LocalDerivative {
    fn at(op: Operation, x: &[f64], i: usize, score: f64) -> Self {
        let linear = |a, first| Self::Unary { a, first, curvature: 0.0 };
        let curved = |a, first, second| Self::Unary {
            a, first, curvature: if score == 0.0 { 0.0 } else { score * second },
        };
        match op {
            Operation::Input => unreachable!(),
            Operation::DetachedMax(..) => Self::Detached,
            Operation::Add(a, b) => Self::Add(a, b),
            Operation::Sub(a, b) => Self::Sub(a, b),
            Operation::Shift(a, _) => linear(a, 1.0),
            Operation::SubtractFrom(a, _) | Operation::Neg(a) => linear(a, -1.0),
            Operation::Mul(a, b) => Self::Product { a, b, left: x[b], right: x[a], mixed: score },
            Operation::Scale(a, c) => linear(a, c),
            Operation::Div(a, b) => {
                let left = 1.0 / x[b];
                let right = -x[i] / x[b];
                let (mixed, right_curvature) = if score == 0.0 {
                    (0.0, 0.0)
                } else {
                    (-score * left * left, -2.0 * score * right * left)
                };
                Self::Quotient { a, b, left, right, mixed, right_curvature }
            }
            Operation::DivideBy(a, c) => linear(a, 1.0 / c),
            Operation::DivideInto(a, _) => {
                let first = -x[i] / x[a];
                curved(a, first, -2.0 * first / x[a])
            }
            Operation::Exp(a) => curved(a, x[i], x[i]),
            Operation::Ln(a) => {
                let first = 1.0 / x[a];
                curved(a, first, -first * first)
            }
            Operation::Abs(a) => {
                let first = if x[a] > 0.0 { 1.0 } else if x[a] < 0.0 { -1.0 } else { 0.0 };
                linear(a, first)
            }
        }
    }

    fn tangent(self, tangent: &[f64]) -> f64 {
        match self {
            Self::Detached => 0.0,
            Self::Unary { a, first, .. } => first * tangent[a],
            Self::Add(a, b) => tangent[a] + tangent[b],
            Self::Sub(a, b) => tangent[a] - tangent[b],
            Self::Product { a, b, left, right, .. } | Self::Quotient { a, b, left, right, .. } => {
                left * tangent[a] + right * tangent[b]
            }
        }
    }

    // Differentiate the ordinary reverse update. The first term propagates
    // the differentiated adjoint and the second differentiates the local slope.
    fn pullback(self, directional_score: f64, tangent: &[f64], adjoint: &mut [f64]) {
        match self {
            Self::Detached => {}
            Self::Unary { a, first, curvature } => {
                adjoint[a] += first * directional_score + curvature * tangent[a];
            }
            Self::Add(a, b) => {
                adjoint[a] += directional_score;
                adjoint[b] += directional_score;
            }
            Self::Sub(a, b) => {
                adjoint[a] += directional_score;
                adjoint[b] -= directional_score;
            }
            Self::Product { a, b, left, right, mixed } => {
                adjoint[a] += left * directional_score + mixed * tangent[b];
                adjoint[b] += right * directional_score + mixed * tangent[a];
            }
            Self::Quotient { a, b, left, right, mixed, right_curvature } => {
                adjoint[a] += left * directional_score + mixed * tangent[b];
                adjoint[b] += right * directional_score + mixed * tangent[a] + right_curvature * tangent[b];
            }
        }
    }
}

pub(crate) struct HessianPoint {
    n: usize,
    derivatives: Vec<LocalDerivative>,
}

pub(crate) struct HessianScratch {
    tangent: Vec<f64>,
    adjoint: Vec<f64>,
}

impl HessianPoint {
    pub(crate) fn scratch(&self) -> HessianScratch {
        let count = self.n + self.derivatives.len();
        HessianScratch { tangent: vec![0.0; count], adjoint: vec![0.0; count] }
    }

    /// Seed one parameter in the forward pass and differentiate the reverse
    /// pass in that direction. The result is one Hessian column.
    pub(crate) fn column(&self, parameter: usize, scratch: &mut HessianScratch, output: &mut [f64]) {
        assert!(parameter < self.n);
        let HessianScratch { tangent, adjoint } = scratch;
        tangent[..self.n].fill(0.0);
        tangent[parameter] = 1.0;
        for (offset, op) in self.derivatives.iter().copied().enumerate() {
            tangent[self.n + offset] = op.tangent(tangent);
        }
        adjoint.fill(0.0);
        for (offset, op) in self.derivatives.iter().copied().enumerate().rev() {
            op.pullback(adjoint[self.n + offset], tangent, adjoint);
        }
        output.copy_from_slice(&adjoint[..self.n]);
    }
}

pub(crate) struct Replay {
    operations: Vec<Operation>,
    guards: Vec<Guard>,
    max_inputs: Vec<Operand>,
    output: Operand,
    n: usize,
    values: Vec<f64>,
    adjoints: Vec<f64>,
    forward_valid: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum ReplayStage {
    Forward,
    Guards,
    Reverse,
}

impl Replay {
    // Check the branch predicates before accepting the value or running the
    // reverse sweep. A different outcome requires a trace at the new point.
    pub(crate) fn evaluate(&mut self, p: &[f64]) -> Option<(f64, Vec<f64>)> {
        self.evaluate_with(p, |_| ())
    }

    /// Evaluate the value and retain the checked forward sweep for a
    /// subsequent gradient request at this exact parameter vector.
    pub(crate) fn value_at(&mut self, p: &[f64]) -> Option<f64> {
        self.forward_at(p, &mut |_| ())
    }

    pub(crate) fn prepare_hessian(&mut self, p: &[f64]) -> Option<HessianPoint> {
        self.forward_at(p, &mut |_| ())?;
        self.adjoints.fill(0.0);
        reverse(&self.operations, &self.values, &mut self.adjoints, self.output.index, self.n);
        if self.adjoints[..self.n].iter().any(|score| !score.is_finite()) {
            return None;
        }

        // An operation used only by a guard or detached shift has no path to
        // the objective's derivatives. Exclude it from the derivative sweeps.
        let mut active = vec![false; self.operations.len()];
        if self.output.index != CONSTANT {
            active[self.output.index] = true;
        }
        let mut derivatives = vec![LocalDerivative::Detached; self.operations.len() - self.n];
        for i in (self.n..self.operations.len()).rev() {
            if active[i] {
                let op = self.operations[i];
                for parent in op.inputs().into_iter().filter(|&parent| parent != CONSTANT) {
                    active[parent] = true;
                }
                derivatives[i - self.n] = LocalDerivative::at(op, &self.values, i, self.adjoints[i]);
            }
        }
        Some(HessianPoint { n: self.n, derivatives })
    }

    // The ordinary evaluator specializes this to a no-op callback. The
    // fixture profile records time at the same three stage boundaries.
    fn forward_at(&mut self, p: &[f64], finish: &mut impl FnMut(ReplayStage)) -> Option<f64> {
        if self.forward_valid
            && p.len() == self.n
            && p.iter()
                .zip(&self.values[..self.n])
                .all(|(&a, &b)| a.to_bits() == b.to_bits())
        {
            return Some(self.output.value(&self.values));
        }
        self.forward_valid = false;
        if p.len() != self.n || p.iter().any(|x| !x.is_finite()) {
            return None;
        }
        self.values[..self.n].copy_from_slice(p);
        for (i, op) in self.operations.iter().copied().enumerate().skip(self.n) {
            self.values[i] = op.value(&self.values, &self.max_inputs);
        }
        finish(ReplayStage::Forward);
        let objective = self.output.value(&self.values);
        if !objective.is_finite() || self.guards.iter().any(|g| {
            g.comparison.test(g.left.value(&self.values), g.right.value(&self.values)) != g.expected
        }) {
            return None;
        }
        finish(ReplayStage::Guards);
        self.forward_valid = true;
        Some(objective)
    }

    fn evaluate_with(
        &mut self,
        p: &[f64],
        mut finish: impl FnMut(ReplayStage),
    ) -> Option<(f64, Vec<f64>)> {
        let objective = self.forward_at(p, &mut finish)?;
        self.adjoints.fill(0.0);
        reverse(&self.operations, &self.values, &mut self.adjoints, self.output.index, self.n);
        let gradient = &self.adjoints[..self.n];
        let result = gradient.iter().all(|x| x.is_finite()).then(|| (objective, gradient.to_vec()));
        finish(ReplayStage::Reverse);
        if result.is_none() {
            self.forward_valid = false;
        }
        result
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Var<'a> {
    value: f64,
    index: usize,
    tape: Option<&'a Tape>,
}

impl Var<'_> {
    fn operand(self) -> Operand {
        Operand { index: self.index, constant: self.value }
    }

    fn unary(self, value: f64, make: impl FnOnce(usize) -> Operation) -> Self {
        match self.tape {
            Some(tape) => tape.record(value, make(self.index)),
            None => Self::c(value),
        }
    }

    fn compare(self, rhs: Self, comparison: Comparison) -> bool {
        let expected = comparison.test(self.value, rhs.value);
        if let Some(tape) = self.tape.or(rhs.tape) {
            tape.0.borrow_mut().guards.push(Guard {
                comparison, left: self.operand(), right: rhs.operand(), expected,
            });
        }
        expected
    }
}

impl Add for Var<'_> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        let value = self.value + rhs.value;
        match (self.tape, rhs.tape) {
            (Some(tape), Some(_)) => tape.record(value, Operation::Add(self.index, rhs.index)),
            (Some(tape), None) => tape.record(value, Operation::Shift(self.index, rhs.value)),
            (None, Some(tape)) => tape.record(value, Operation::Shift(rhs.index, self.value)),
            (None, None) => Self::c(value),
        }
    }
}

impl Sub for Var<'_> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        let value = self.value - rhs.value;
        match (self.tape, rhs.tape) {
            (Some(tape), Some(_)) => tape.record(value, Operation::Sub(self.index, rhs.index)),
            (Some(tape), None) => tape.record(value, Operation::Shift(self.index, -rhs.value)),
            (None, Some(tape)) => tape.record(value, Operation::SubtractFrom(rhs.index, self.value)),
            (None, None) => Self::c(value),
        }
    }
}

impl Mul for Var<'_> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let value = self.value * rhs.value;
        match (self.tape, rhs.tape) {
            (Some(tape), Some(_)) => tape.record(value, Operation::Mul(self.index, rhs.index)),
            (Some(tape), None) => tape.record(value, Operation::Scale(self.index, rhs.value)),
            (None, Some(tape)) => tape.record(value, Operation::Scale(rhs.index, self.value)),
            (None, None) => Self::c(value),
        }
    }
}

impl Div for Var<'_> {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        let value = self.value / rhs.value;
        match (self.tape, rhs.tape) {
            (Some(tape), Some(_)) => tape.record(value, Operation::Div(self.index, rhs.index)),
            (Some(tape), None) => tape.record(value, Operation::DivideBy(self.index, rhs.value)),
            (None, Some(tape)) => tape.record(value, Operation::DivideInto(rhs.index, self.value)),
            (None, None) => Self::c(value),
        }
    }
}

impl Neg for Var<'_> {
    type Output = Self;

    fn neg(self) -> Self {
        self.unary(-self.value, Operation::Neg)
    }
}

impl Real for Var<'_> {
    fn c(value: f64) -> Self {
        Self { value, index: CONSTANT, tape: None }
    }
    fn exp(self) -> Self {
        self.unary(self.value.exp(), Operation::Exp)
    }
    fn ln(self) -> Self {
        self.unary(self.value.ln(), Operation::Ln)
    }
}

impl Scalar for Var<'_> {
    fn primal(self) -> f64 {
        self.value
    }
    fn abs(self) -> Self {
        self.unary(self.value.abs(), Operation::Abs)
    }
    fn lt(self, rhs: Self) -> bool {
        self.compare(rhs, Comparison::Less)
    }
    fn gt(self, rhs: Self) -> bool {
        self.compare(rhs, Comparison::Greater)
    }
    fn ge(self, rhs: Self) -> bool {
        self.compare(rhs, Comparison::GreaterEqual)
    }
    fn detached_max(values: &[Self]) -> Self {
        let mut largest = f64::NEG_INFINITY;
        let mut tape = None;
        for x in values {
            largest = largest.max(x.value);
            tape = tape.or(x.tape);
        }
        if let Some(tape) = tape {
            let start = {
                let mut trace = tape.0.borrow_mut();
                let start = trace.max_inputs.len();
                trace.max_inputs.extend(values.iter().map(|x| x.operand()));
                start
            };
            tape.record(largest, Operation::DetachedMax(start, values.len()))
        } else {
            Self::c(largest)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn smooth<T: Scalar>(x: T, y: T) -> T {
        let shift = T::detached_max(&[x, y, T::c(-8.0)]);
        let stable_sum = ((x - shift).exp() + (y - shift).exp()).ln() + shift;
        (stable_sum + x.abs() + x * y / T::c(13.0) + T::c(2.0) / y
            - T::c(0.1) * (-x / (y + T::c(1.0)))).exp()
    }

    fn fresh(p: [f64; 2]) -> (f64, Vec<f64>) {
        let tape = Tape::new();
        let [x, y] = p.map(|v| tape.independent(v));
        let y = smooth(x, y);
        (y.primal(), tape.gradient(y, p.len()))
    }

    #[test]
    fn replay_updates_scale_and_absolute_value_without_retaping() {
        let tape = Tape::new();
        let x = tape.independent(0.5);
        let y = tape.independent(2.0);
        let _unrelated_nonfinite_node = (-x).ln();
        let objective = smooth(x, y);
        let mut replay = tape.compile(objective, 2);
        for p in [[0.5, 2.0], [-1.0, 2.0], [2.0, 0.5], [0.0, 2.0]] {
            let (value, g) = replay.evaluate(&p).unwrap();
            let (reference, expected_g) = fresh(p);
            assert_eq!(value, reference);
            assert_eq!(g, expected_g);
            if p[0] != 0.0 {
                for j in 0..p.len() {
                    let mut hi = p;
                    let mut lo = p;
                    hi[j] += 1e-5;
                    lo[j] -= 1e-5;
                    let fd = (smooth(hi[0], hi[1]) - smooth(lo[0], lo[1])) / 2e-5;
                    assert!((g[j] - fd).abs() < 1e-7 * (1.0 + fd.abs()));
                }
            }
        }
    }

    #[test]
    fn replay_rejects_changed_branches() {
        let tape = Tape::new();
        let x = tape.independent(0.5);
        let y = tape.independent(2.0);
        let decision = x + y;
        let f = if decision.ge(Var::c(0.0)) && x.lt(y) && y.gt(Var::c(1.0)) {
            x * x
        } else {
            -x
        };
        let mut replay = tape.compile(f, 2);
        assert_eq!(replay.evaluate(&[0.25, 3.0]), Some((0.0625, vec![0.5, 0.0])));
        assert_eq!(replay.evaluate(&[-2.0, 1.5]), None);
        assert_eq!(replay.evaluate(&[3.0, 2.0]), None);
        assert_eq!(replay.evaluate(&[0.25, 1.0]), None);
        assert_eq!(replay.evaluate(&[0.25, 3.0]), Some((0.0625, vec![0.5, 0.0])));
    }

    #[test]
    fn replay_shares_ordered_operations_and_remaps_guards() {
        fn repeated<T: Scalar>(a: T, b: T) -> T {
            let x = (a + b).exp();
            let y = (a + b).exp();
            let guard = (a + b).exp();
            let shift = T::detached_max(&[y, b]);
            if guard.gt(T::c(2.0)) {
                x / T::c(2.0) + (y - shift).abs() + y * b
            } else {
                -x
            }
        }
        let tape = Tape::new();
        let a = tape.independent(0.25);
        let b = tape.independent(2.0);
        let value = repeated(a, b);
        let eager_nodes = tape.0.borrow().operations.len();
        let mut replay = tape.compile(value, 2);
        assert_eq!(replay.operations.len(), eager_nodes - 4);
        assert_eq!(replay.operations.iter().filter(|op| matches!(op, Operation::Exp(_))).count(), 1);
        for point in [[0.25, 2.0], [0.7, 1.0], [-0.25, 1.5]] {
            let tape = Tape::new();
            let [a, b] = point.map(|v| tape.independent(v));
            let fresh = repeated(a, b);
            let (value, gradient) = replay.evaluate(&point).unwrap();
            assert_eq!(value, fresh.primal());
            for (actual, expected) in gradient.into_iter().zip(tape.gradient(fresh, point.len())) {
                assert!((actual - expected).abs() <= 1e-14 * (1.0 + expected.abs()));
            }
        }
        assert_eq!(replay.evaluate(&[-2.0, 1.5]), None);
    }

    #[test]
    fn replay_reuses_the_checked_forward_values_only_at_the_same_point() {
        let tape = Tape::new();
        let x = tape.independent(0.5);
        let f = if x.lt(Var::c(1.0)) { x * x + x } else { -x };
        let mut replay = tape.compile(f, 1);
        let p = [0.25];
        let mut stages = Vec::new();
        assert_eq!(replay.value_at(&p), Some(0.3125));
        assert_eq!(replay.evaluate_with(&p, |s| stages.push(s)), Some((0.3125, vec![1.5])));
        assert_eq!(stages, [ReplayStage::Reverse]);
        assert_eq!(replay.value_at(&[2.0]), None);
        assert!(!replay.forward_valid);
        stages.clear();
        assert_eq!(replay.evaluate_with(&p, |s| stages.push(s)), Some((0.3125, vec![1.5])));
        assert_eq!(stages, [ReplayStage::Forward, ReplayStage::Guards, ReplayStage::Reverse]);
        assert!(replay.value_at(&[f64::NAN]).is_none());
        assert!(!replay.forward_valid);

        assert_eq!(replay.value_at(&[0.0]), Some(0.0));
        stages.clear();
        assert_eq!(replay.evaluate_with(&[-0.0], |s| stages.push(s)), Some((0.0, vec![1.0])));
        assert_eq!(stages, [ReplayStage::Forward, ReplayStage::Guards, ReplayStage::Reverse]);
    }

    #[test]
    fn hessian_matches_analytic_diagonals_and_mixed_derivatives() {
        for a in [-1.5_f64, 1.5] {
            let b = 0.75_f64;
            let tape = Tape::new();
            let x = tape.independent(a);
            let y = tape.independent(b);
            let linear = if x.gt(Var::c(0.0)) { x - y } else { Var::c(0.5) - y };
            let shift = Var::detached_max(&[x, y]);
            let stabilized = (x - shift).exp().ln() + shift;
            let objective = (x * y).exp() + x.abs().ln() + x / y + Var::c(3.0) / y
                + Var::c(2.0) * (x.abs() * x.abs()) / Var::c(2.0) + linear + stabilized;
            let mut replay = tape.compile(objective, 2);
            let point = replay.prepare_hessian(&[a, b]).unwrap();
            let mut scratch = point.scratch();
            let e = (a * b).exp();
            let mixed = (1.0 + a * b) * e - 1.0 / (b * b);
            let expected = [[b * b * e - 1.0 / (a * a) + 2.0, mixed],
                            [mixed, a * a * e + (2.0 * a + 6.0) / b.powi(3)]];
            let mut column = [0.0; 2];
            for (j, reference) in expected.iter().enumerate() {
                point.column(j, &mut scratch, &mut column);
                for (actual, expected) in column.iter().zip(reference) {
                    assert!((actual - expected).abs() < 1e-12);
                }
            }
            assert!(replay.prepare_hessian(&[-a, b]).is_none());
        }
    }

    #[test]
    fn hessian_propagates_a_changing_adjoint_that_is_zero_at_the_point() {
        let tape = Tape::new();
        let x = tape.independent(0.0);
        let y = tape.independent(3.0);
        let _guard_only = (-x - Var::c(1.0)).ln().gt(Var::c(0.0));
        let product = x * y;
        let mut replay = tape.compile(product * product, 2);
        let point = replay.prepare_hessian(&[0.0, 3.0]).unwrap();
        let mut scratch = point.scratch();
        let mut column = [0.0; 2];
        point.column(0, &mut scratch, &mut column);
        assert_eq!(column, [18.0, 0.0]);
        point.column(1, &mut scratch, &mut column);
        assert_eq!(column, [0.0, 0.0]);
    }

    #[test]
    #[ignore = "requires the local Model 26.0 fixture; reports timed tape stages"]
    fn profile_model26_replay() {
        use std::collections::{BTreeMap, HashMap};
        use std::hint::black_box;
        use std::time::{Duration, Instant};
        const ITERATIONS: usize = 1000;

        let fixture = crate::Fixture::read("local-fixtures/perturbed.tsv").unwrap();
        let p = fixture.parameters();
        let points: Vec<Vec<f64>> = (-4..=4)
            .map(|i| {
                let delta = f64::from(i) * 0.0005;
                p.iter().enumerate().map(|(j, x)| x + delta * ((j + 1) as f64).cos()).collect()
            })
            .collect();
        let tape = Tape::new();
        let objective = crate::trace(&fixture, p, &tape);
        let mut replay = tape.compile(objective, p.len());
        // Canonicalize each operation's inputs through previous equivalent
        // nodes. This estimates how much reuse exact subexpressions offer.
        let mut kinds = BTreeMap::<_, (usize, usize)>::new();
        let mut first = HashMap::new();
        let mut ids = vec![0usize; replay.operations.len()];
        for (i, &op) in replay.operations.iter().enumerate() {
            let id = |j: usize| ids[j] as u64;
            let key = match op {
                Operation::Input => ("input", i as u64, 0),
                Operation::Add(a, b) => ("add", id(a), id(b)),
                Operation::Shift(a, c) => ("shift", id(a), c.to_bits()),
                Operation::Sub(a, b) => ("sub", id(a), id(b)),
                Operation::SubtractFrom(a, c) => ("subtract_from", id(a), c.to_bits()),
                Operation::Mul(a, b) => ("mul", id(a), id(b)),
                Operation::Scale(a, c) => ("scale", id(a), c.to_bits()),
                Operation::Div(a, b) => ("div", id(a), id(b)),
                Operation::DivideBy(a, c) => ("divide_by", id(a), c.to_bits()),
                Operation::DivideInto(a, c) => ("divide_into", id(a), c.to_bits()),
                Operation::Neg(a) => ("neg", id(a), 0),
                Operation::Exp(a) => ("exp", id(a), 0),
                Operation::Ln(a) => ("ln", id(a), 0),
                Operation::Abs(a) => ("abs", id(a), 0),
                Operation::DetachedMax(..) => ("detached_max", i as u64, 0),
            };
            let first_node = *first.entry(key).or_insert(i);
            ids[i] = first_node;
            let counts = kinds.entry(key.0).or_default();
            counts.0 += 1;
            counts.1 += usize::from(first_node != i);
        }
        for point in &points {
            black_box(replay.evaluate(point).expect("warm-up replay"));
        }

        let mut totals = [Duration::ZERO; 3];
        let wall_start = Instant::now();
        for i in 0..ITERATIONS {
            let mut mark = Instant::now();
            let update = |stage| {
                let now = Instant::now();
                let index = match stage {
                    ReplayStage::Forward => 0,
                    ReplayStage::Guards => 1,
                    ReplayStage::Reverse => 2,
                };
                totals[index] += now - mark;
                mark = now;
            };
            black_box(replay.evaluate_with(black_box(&points[i % points.len()]), update)
                .expect("benchmark point should replay"));
        }
        let wall = wall_start.elapsed();
        println!("replayed {ITERATIONS} gradients, {} recorded operations", replay.operations.len());
        println!("stage,seconds,mean_ms");
        for (stage, elapsed) in ["forward", "guards", "reverse", "wall"]
            .into_iter().zip(totals.into_iter().chain([wall]))
        {
            let seconds = elapsed.as_secs_f64();
            println!("{stage},{seconds:.9},{:.6}", seconds * 1000.0 / ITERATIONS as f64);
        }
        println!("opcode,nodes,duplicates");
        for (kind, (nodes, duplicate)) in kinds {
            println!("{kind},{nodes},{duplicate}");
        }
    }
}
