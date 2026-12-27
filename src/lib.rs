//! # math-agent-core
//!
//! One agent runtime, mathematics as plug-in domains.
//!
//! The `lau-*-agents` family asked, once per domain *D*: "what does an agent
//! look like inside *D*?" — and rewrote the agent each time. This crate is the
//! reinvention (SuperInstance/synergy-brainstorming COMBINATIONS #7):
//!
//! ```text
//! agent = runtime ∘ domain
//! ```
//!
//! The domain supplies its state, its step, and — the load-bearing part — its
//! **conservation law**: a scalar invariant that every legal step must
//! preserve. The runtime supplies everything else: an energy budget, an audit
//! trail, and a hard halt the first time the invariant drifts. A domain that
//! cannot state its invariant cannot plug in; that is the point.
//!
//! Three domains ship as proof, ported in spirit from
//! `lau-free-probability-agents`, `lau-information-geometry-agents`, and
//! `lau-optimal-transport-agents`, with their theorems as tests:
//!
//! - [`FreeProbability`] — semicircle law; free convolution adds variances;
//!   invariant: normalised fourth moment `m4 / m2² = 2` (Catalan).
//! - [`InformationGeometry`] — Gaussian family under the Fisher metric;
//!   natural-gradient steps; invariant: `det(g) · σ⁴ = 2`.
//! - [`OptimalTransport`] — particles on a line moving along the
//!   Wasserstein geodesic; invariant: total mass `= 1`.
//!
//! Zero dependencies. Deterministic: same inputs, same audit, on any device.

/// A mathematics domain an agent can live inside.
///
/// Implementors state three things: where they start, how one step moves,
/// and what must never change. Everything else is the runtime's job.
pub trait MathDomain {
    /// Domain state. Cloneable so the runtime can audit before committing.
    type State: Clone;
    /// Human-readable domain name, used in audit records.
    fn name(&self) -> &'static str;
    /// Initial state.
    fn initial(&self) -> Self::State;
    /// One step under scalar input `input` (meaning is domain-defined:
    /// a free summand's scale, a target mean, a geodesic fraction, …).
    fn step(&self, state: &Self::State, input: f64) -> Self::State;
    /// The conservation law: a scalar every legal state must keep equal
    /// (within the runtime's tolerance) to its initial value.
    fn invariant(&self, state: &Self::State) -> f64;
    /// Energy charged per step. Default 1.
    fn step_cost(&self) -> f64 {
        1.0
    }
}

/// Why a run stopped.
#[derive(Debug, Clone, PartialEq)]
pub enum Halt {
    /// All requested steps completed.
    Completed,
    /// Energy budget exhausted before the next step.
    BudgetExhausted { step: usize },
    /// Invariant drifted beyond tolerance; the offending step was NOT committed.
    InvariantDrift { step: usize, expected: f64, got: f64 },
}

/// One audited step.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditRecord {
    pub step: usize,
    pub input: f64,
    pub invariant: f64,
    pub energy_remaining: f64,
}

/// Outcome of a run: final state is in the runtime; this is the receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct RunReport {
    pub domain: &'static str,
    pub halt: Halt,
    pub steps_committed: usize,
    pub energy_spent: f64,
    pub audit: Vec<AuditRecord>,
}

/// The one runtime. Generic over the domain; owns budget, tolerance, audit.
pub struct AgentRuntime<D: MathDomain> {
    domain: D,
    state: D::State,
    invariant0: f64,
    budget: f64,
    tolerance: f64,
    steps_done: usize,
}

impl<D: MathDomain> AgentRuntime<D> {
    /// New runtime with energy `budget` and invariant-drift `tolerance`.
    pub fn new(domain: D, budget: f64, tolerance: f64) -> Self {
        let state = domain.initial();
        let invariant0 = domain.invariant(&state);
        Self { domain, state, invariant0, budget, tolerance, steps_done: 0 }
    }

    pub fn state(&self) -> &D::State {
        &self.state
    }
    pub fn domain(&self) -> &D {
        &self.domain
    }
    pub fn steps_done(&self) -> usize {
        self.steps_done
    }

    /// Run `inputs` in order. Each candidate step is audited *before* it is
    /// committed: if its invariant drifts, the run halts and the state stays
    /// at the last legal value. Budget is charged only for committed steps.
    pub fn run(&mut self, inputs: &[f64]) -> RunReport {
        let mut audit = Vec::new();
        let mut spent = 0.0;
        let mut halt = Halt::Completed;
        for (i, &input) in inputs.iter().enumerate() {
            let cost = self.domain.step_cost();
            if spent + cost > self.budget {
                halt = Halt::BudgetExhausted { step: i };
                break;
            }
            let next = self.domain.step(&self.state, input);
            let inv = self.domain.invariant(&next);
            if !inv.is_finite() || (inv - self.invariant0).abs() > self.tolerance {
                halt = Halt::InvariantDrift { step: i, expected: self.invariant0, got: inv };
                break;
            }
            self.state = next;
            spent += cost;
            self.steps_done += 1;
            audit.push(AuditRecord {
                step: i,
                input,
                invariant: inv,
                energy_remaining: self.budget - spent,
            });
        }
        RunReport {
            domain: self.domain.name(),
            halt,
            steps_committed: audit.len(),
            energy_spent: spent,
            audit,
        }
    }
}

// ---------------------------------------------------------------------------
// Domain 1: free probability (semicircle law)
// ---------------------------------------------------------------------------

/// Free-probability domain. State is the variance σ² of a semicircular
/// element. A step with input `s` freely convolves with an independent
/// semicircular of scale `s`: variances add, σ² ← σ² + s² — the free
/// analogue of the classical CLT variance rule, and the reason the
/// semicircle (not the Gaussian) is the free attractor.
#[derive(Debug, Clone)]
pub struct FreeProbability {
    pub initial_variance: f64,
}

impl FreeProbability {
    pub fn new(initial_variance: f64) -> Self {
        Self { initial_variance }
    }
    /// Semicircle density at `x` for variance `var`: √(4σ²−x²)/(2πσ²).
    pub fn density(var: f64, x: f64) -> f64 {
        let r2 = 4.0 * var;
        if x * x >= r2 || var <= 0.0 {
            0.0
        } else {
            (r2 - x * x).sqrt() / (2.0 * std::f64::consts::PI * var)
        }
    }
    /// Even moment m_{2k} = Catalan(k) · σ^{2k}; odd moments vanish.
    pub fn moment(var: f64, n: usize) -> f64 {
        if n % 2 == 1 {
            return 0.0;
        }
        let k = n / 2;
        catalan(k) as f64 * var.powi(k as i32)
    }
    /// Free cumulants: κ₂ = σ², all others 0 (definition of semicircular).
    pub fn free_cumulant(var: f64, n: usize) -> f64 {
        if n == 2 { var } else { 0.0 }
    }
    /// R-transform R(z) = σ²z; additivity under free convolution is the theorem.
    pub fn r_transform(var: f64, z: f64) -> f64 {
        var * z
    }
    /// Marchenko–Pastur mean and variance for aspect ratio λ ∈ (0,1]:
    /// mean 1, variance λ. (Companion law from the original crate.)
    pub fn marchenko_pastur_mean_var(lambda: f64) -> (f64, f64) {
        (1.0, lambda)
    }
}

fn catalan(k: usize) -> u64 {
    // C(k) = binom(2k,k)/(k+1), exact for the small k used here.
    let mut c: u64 = 1;
    for i in 0..k {
        c = c * (2 * (2 * i + 1) as u64) / (i as u64 + 2);
    }
    c
}

impl MathDomain for FreeProbability {
    type State = f64; // variance σ²
    fn name(&self) -> &'static str {
        "free-probability"
    }
    fn initial(&self) -> f64 {
        self.initial_variance
    }
    fn step(&self, state: &f64, input: f64) -> f64 {
        state + input * input // free convolution adds variances
    }
    fn invariant(&self, state: &f64) -> f64 {
        // m4 / m2² = 2 for every semicircle, whatever σ² becomes.
        Self::moment(*state, 4) / Self::moment(*state, 2).powi(2)
    }
}

// ---------------------------------------------------------------------------
// Domain 2: information geometry (Gaussian family, Fisher metric)
// ---------------------------------------------------------------------------

/// Information-geometry domain. State is a Gaussian belief (μ, σ).
/// A step with input `t` moves μ toward target `t` by a natural-gradient
/// step of size `rate`: the Fisher metric rescales the Euclidean gradient
/// by σ², so a confident (small-σ) belief moves cautiously in μ — geometry,
/// not a learning-rate hack.
#[derive(Debug, Clone)]
pub struct InformationGeometry {
    pub mu0: f64,
    pub sigma0: f64,
    pub rate: f64,
}

impl InformationGeometry {
    pub fn new(mu0: f64, sigma0: f64, rate: f64) -> Self {
        Self { mu0, sigma0, rate }
    }
    /// Fisher metric of N(μ,σ²) in (μ,σ) coordinates: diag(1/σ², 2/σ²).
    pub fn fisher(sigma: f64) -> (f64, f64) {
        (1.0 / (sigma * sigma), 2.0 / (sigma * sigma))
    }
    /// KL(N(μ₁,σ₁²) ‖ N(μ₂,σ₂²)) in nats, closed form.
    pub fn kl(mu1: f64, s1: f64, mu2: f64, s2: f64) -> f64 {
        (s2 / s1).ln() + (s1 * s1 + (mu1 - mu2).powi(2)) / (2.0 * s2 * s2) - 0.5
    }
    /// Differential entropy ½ ln(2πeσ²), nats.
    pub fn entropy(sigma: f64) -> f64 {
        0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E * sigma * sigma).ln()
    }
}

impl MathDomain for InformationGeometry {
    type State = (f64, f64); // (μ, σ)
    fn name(&self) -> &'static str {
        "information-geometry"
    }
    fn initial(&self) -> (f64, f64) {
        (self.mu0, self.sigma0)
    }
    fn step(&self, state: &(f64, f64), input: f64) -> (f64, f64) {
        let (mu, sigma) = *state;
        // Loss L = ½(μ−t)²/σ² (KL to target up to constants); Euclidean grad
        // (μ−t)/σ²; natural grad = g⁻¹∇L with g_μμ = 1/σ² ⇒ (μ−t).
        // So μ ← μ − rate·(μ−t): rate is dimensionless *because* of geometry.
        (mu - self.rate * (mu - input), sigma)
    }
    fn invariant(&self, state: &(f64, f64)) -> f64 {
        let (g_mu, g_sigma) = Self::fisher(state.1);
        g_mu * g_sigma * state.1.powi(4) // det(g)·σ⁴ = 2 identically
    }
}

// ---------------------------------------------------------------------------
// Domain 3: optimal transport (particles on a line, Wasserstein geodesic)
// ---------------------------------------------------------------------------

/// Optimal-transport domain. State is a set of equal-mass particles on ℝ
/// (sorted). A step with input `t ∈ [0,1]` moves every particle the fraction
/// `t` of the way toward the target configuration — displacement
/// interpolation, the constant-speed W₂ geodesic. Mass is the invariant.
#[derive(Debug, Clone)]
pub struct OptimalTransport {
    pub source: Vec<f64>,
    pub target: Vec<f64>,
}

impl OptimalTransport {
    pub fn new(mut source: Vec<f64>, mut target: Vec<f64>) -> Self {
        assert_eq!(source.len(), target.len(), "equal particle counts");
        assert!(!source.is_empty());
        source.sort_by(|a, b| a.partial_cmp(b).unwrap());
        target.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Self { source, target }
    }
    /// Exact 1-D W₂² between equal-mass particle sets: mean squared gap of
    /// the monotone (sorted) coupling — optimal by the rearrangement theorem.
    pub fn w2_squared(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut x = a.to_vec();
        let mut y = b.to_vec();
        x.sort_by(|p, q| p.partial_cmp(q).unwrap());
        y.sort_by(|p, q| p.partial_cmp(q).unwrap());
        x.iter().zip(&y).map(|(p, q)| (p - q).powi(2)).sum::<f64>() / a.len() as f64
    }
    pub fn w2(a: &[f64], b: &[f64]) -> f64 {
        Self::w2_squared(a, b).sqrt()
    }
    /// Exact 1-D W₁: mean absolute gap of the monotone coupling.
    pub fn w1(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut x = a.to_vec();
        let mut y = b.to_vec();
        x.sort_by(|p, q| p.partial_cmp(q).unwrap());
        y.sort_by(|p, q| p.partial_cmp(q).unwrap());
        x.iter().zip(&y).map(|(p, q)| (p - q).abs()).sum::<f64>() / a.len() as f64
    }
    /// Sinkhorn iterations for a discrete coupling between histograms `a`,`b`
    /// over positions `xs`,`ys` with squared-distance cost and entropic
    /// regularisation `eps`. Returns the coupling matrix (row-major).
    /// Row/col sums converge to `a`/`b` — mass conservation as a test.
    pub fn sinkhorn(xs: &[f64], a: &[f64], ys: &[f64], b: &[f64], eps: f64, iters: usize) -> Vec<f64> {
        let (n, m) = (xs.len(), ys.len());
        let k: Vec<f64> = xs
            .iter()
            .flat_map(|x| ys.iter().map(move |y| (-(x - y).powi(2) / eps).exp()))
            .collect();
        let (mut u, mut v) = (vec![1.0; n], vec![1.0; m]);
        for _ in 0..iters {
            for i in 0..n {
                let s: f64 = (0..m).map(|j| k[i * m + j] * v[j]).sum();
                u[i] = if s > 0.0 { a[i] / s } else { 0.0 };
            }
            for j in 0..m {
                let s: f64 = (0..n).map(|i| k[i * m + j] * u[i]).sum();
                v[j] = if s > 0.0 { b[j] / s } else { 0.0 };
            }
        }
        (0..n * m).map(|idx| u[idx / m] * k[idx] * v[idx % m]).collect()
    }
}

impl MathDomain for OptimalTransport {
    type State = Vec<f64>; // particle positions, equal mass 1/n each
    fn name(&self) -> &'static str {
        "optimal-transport"
    }
    fn initial(&self) -> Vec<f64> {
        self.source.clone()
    }
    fn step(&self, state: &Vec<f64>, input: f64) -> Vec<f64> {
        let t = input.clamp(0.0, 1.0);
        state
            .iter()
            .zip(&self.target)
            .map(|(x, y)| x + t * (y - x))
            .collect()
    }
    fn invariant(&self, state: &Vec<f64>) -> f64 {
        // Total mass: n particles × 1/n. Written as a sum so a domain bug
        // that dropped/duplicated a particle would actually move it.
        state.iter().map(|_| 1.0 / self.source.len() as f64).sum()
    }
}

/// Deterministic proving-ground checksum (FNV-1a over quantised outputs of
/// all three domains run through the runtime). Identical on every device;
/// the example prints it, the README records it.
pub fn proving_checksum() -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: f64| {
        let q = (v * 1e9).round() as i64;
        for b in q.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let mut fp = AgentRuntime::new(FreeProbability::new(1.0), 100.0, 1e-9);
    fp.run(&[0.5, 1.0, 2.0, 0.25]);
    mix(*fp.state());
    mix(FreeProbability::density(*fp.state(), 0.3));
    let mut ig = AgentRuntime::new(InformationGeometry::new(0.0, 2.0, 0.25), 100.0, 1e-9);
    ig.run(&[4.0; 8]);
    mix(ig.state().0);
    mix(InformationGeometry::kl(ig.state().0, ig.state().1, 4.0, 2.0));
    let src: Vec<f64> = (0..16).map(|i| i as f64 / 4.0).collect();
    let tgt: Vec<f64> = (0..16).map(|i| 2.0 + (i as f64).sqrt()).collect();
    let mut ot = AgentRuntime::new(OptimalTransport::new(src.clone(), tgt.clone()), 100.0, 1e-9);
    ot.run(&[0.5]);
    mix(OptimalTransport::w2(&src, &tgt));
    for x in ot.state() {
        mix(*x);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() <= eps, "{a} != {b}");
    }

    // --- theorems: free probability ---
    #[test]
    fn semicircle_moments_are_catalan() {
        // m2=σ², m4=2σ⁴, m6=5σ⁶, m8=14σ⁸; odd moments vanish.
        close(FreeProbability::moment(3.0, 2), 3.0, 1e-12);
        close(FreeProbability::moment(3.0, 4), 18.0, 1e-12);
        close(FreeProbability::moment(3.0, 6), 135.0, 1e-9);
        close(FreeProbability::moment(1.0, 8), 14.0, 1e-12);
        close(FreeProbability::moment(3.0, 5), 0.0, 0.0);
    }

    #[test]
    fn free_convolution_adds_variances_and_r_transforms() {
        let mut rt = AgentRuntime::new(FreeProbability::new(1.0), 10.0, 1e-9);
        let rep = rt.run(&[2.0, 3.0]); // σ²: 1 → 5 → 14
        assert_eq!(rep.halt, Halt::Completed);
        close(*rt.state(), 14.0, 1e-12);
        // R-transform additivity: R_{a⊞b} = R_a + R_b.
        close(
            FreeProbability::r_transform(14.0, 0.7),
            FreeProbability::r_transform(5.0, 0.7) + FreeProbability::r_transform(9.0, 0.7),
            1e-12,
        );
        close(FreeProbability::free_cumulant(14.0, 2), 14.0, 0.0);
        close(FreeProbability::free_cumulant(14.0, 4), 0.0, 0.0);
    }

    #[test]
    fn semicircle_density_support_and_peak() {
        close(FreeProbability::density(1.0, 0.0), 1.0 / std::f64::consts::PI, 1e-15);
        close(FreeProbability::density(1.0, 2.0), 0.0, 0.0); // support edge 2σ
        close(FreeProbability::density(1.0, 3.0), 0.0, 0.0);
        let (mean, var) = FreeProbability::marchenko_pastur_mean_var(0.25);
        close(mean, 1.0, 0.0);
        close(var, 0.25, 0.0);
    }

    // --- theorems: information geometry ---
    #[test]
    fn fisher_metric_and_kl() {
        let (g_mu, g_sigma) = InformationGeometry::fisher(2.0);
        close(g_mu, 0.25, 1e-15);
        close(g_sigma, 0.5, 1e-15);
        close(InformationGeometry::kl(1.0, 2.0, 1.0, 2.0), 0.0, 1e-15);
        // KL(N(0,1)‖N(1,1)) = ½.
        close(InformationGeometry::kl(0.0, 1.0, 1.0, 1.0), 0.5, 1e-15);
        // KL is asymmetric.
        assert!(InformationGeometry::kl(0.0, 1.0, 0.0, 2.0)
            != InformationGeometry::kl(0.0, 2.0, 0.0, 1.0));
    }

    #[test]
    fn natural_gradient_converges_geometrically() {
        // rate ½ toward 4: μ_k = 4(1−2⁻ᵏ), independent of σ (the geometry).
        for sigma in [0.1, 1.0, 10.0] {
            let mut rt = AgentRuntime::new(InformationGeometry::new(0.0, sigma, 0.5), 100.0, 1e-9);
            rt.run(&[4.0; 10]);
            close(rt.state().0, 4.0 * (1.0 - 2f64.powi(-10)), 1e-12);
        }
    }

    // --- theorems: optimal transport ---
    #[test]
    fn w2_translation_and_identity() {
        let a = vec![0.0, 1.0, 2.0, 3.0];
        let b: Vec<f64> = a.iter().map(|x| x + 2.5).collect();
        close(OptimalTransport::w2(&a, &b), 2.5, 1e-12); // pure shift
        close(OptimalTransport::w1(&a, &b), 2.5, 1e-12);
        close(OptimalTransport::w2(&a, &a), 0.0, 0.0);
        // Monotone coupling is order-invariant in the inputs.
        close(OptimalTransport::w2(&[3.0, 0.0, 2.0, 1.0], &b), 2.5, 1e-12);
    }

    #[test]
    fn geodesic_is_constant_speed() {
        // W₂(μ₀,μ_t) = t·W₂(μ₀,μ₁) along displacement interpolation.
        let src = vec![0.0, 1.0, 4.0];
        let tgt = vec![1.0, 3.0, 9.0];
        let total = OptimalTransport::w2(&src, &tgt);
        for t in [0.25, 0.5, 0.75] {
            let mut rt =
                AgentRuntime::new(OptimalTransport::new(src.clone(), tgt.clone()), 10.0, 1e-9);
            rt.run(&[t]);
            close(OptimalTransport::w2(&src, rt.state()), t * total, 1e-12);
        }
    }

    #[test]
    fn sinkhorn_conserves_marginals() {
        let xs = [0.0, 1.0, 2.0];
        let a = [0.2, 0.3, 0.5];
        let b = [0.5, 0.3, 0.2];
        let p = OptimalTransport::sinkhorn(&xs, &a, &xs, &b, 0.1, 500);
        for i in 0..3 {
            close((0..3).map(|j| p[i * 3 + j]).sum::<f64>(), a[i], 1e-3);
            close((0..3).map(|j| p[j * 3 + i]).sum::<f64>(), b[i], 1e-6);
        }
    }

    // --- runtime semantics ---
    struct Drifting;
    impl MathDomain for Drifting {
        type State = f64;
        fn name(&self) -> &'static str {
            "drifting"
        }
        fn initial(&self) -> f64 {
            1.0
        }
        fn step(&self, s: &f64, input: f64) -> f64 {
            s + input
        }
        fn invariant(&self, s: &f64) -> f64 {
            *s // claims s is conserved; step breaks it
        }
    }

    #[test]
    fn runtime_halts_on_drift_without_committing() {
        let mut rt = AgentRuntime::new(Drifting, 100.0, 1e-9);
        let rep = rt.run(&[0.0, 1.0, 1.0]);
        assert_eq!(rep.steps_committed, 1);
        assert!(matches!(rep.halt, Halt::InvariantDrift { step: 1, .. }));
        close(*rt.state(), 1.0, 0.0); // last legal state retained
    }

    #[test]
    fn runtime_enforces_budget() {
        let mut rt = AgentRuntime::new(FreeProbability::new(1.0), 2.0, 1e-9);
        let rep = rt.run(&[1.0, 1.0, 1.0]);
        assert_eq!(rep.steps_committed, 2);
        assert_eq!(rep.halt, Halt::BudgetExhausted { step: 2 });
        close(rep.energy_spent, 2.0, 0.0);
    }

    #[test]
    fn checksum_is_deterministic() {
        assert_eq!(proving_checksum(), proving_checksum());
        assert_ne!(proving_checksum(), 0);
    }
}
