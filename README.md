# math-agent-core

**One agent runtime, mathematics as plug-in domains.** `agent = runtime ∘ domain`:
the domain supplies state, step, and its conservation law (a scalar invariant
every legal step must preserve); the runtime supplies the energy budget, the
audit trail, and a hard halt — without committing — the first time the
invariant drifts.

This is combination #7 from
[SuperInstance/synergy-brainstorming](https://github.com/SuperInstance/synergy-brainstorming)
COMBINATIONS.md: the `lau-*-agents` family (~25 crates) asked "what does an
agent look like inside domain *D*?" once per *D* and rewrote the agent each
time. The unasked question: what is an agent, such that a domain is a plug-in
and not a rewrite? The originals stay published and undeleted; this core earns
its place by carrying their theorems as tests.

## Domains shipped (proof, not coverage)

| Domain | Ported from | Step | Invariant audited |
|---|---|---|---|
| `FreeProbability` | lau-free-probability-agents | free convolution: σ² += s² | m₄/m₂² = 2 (Catalan) |
| `InformationGeometry` | lau-information-geometry-agents | natural-gradient move of μ | det(g)·σ⁴ = 2 |
| `OptimalTransport` | lau-optimal-transport-agents | displacement interpolation | total mass = 1 |

Theorems as tests: semicircle moments are Catalan numbers, R-transform
additivity, Marchenko–Pastur mean/variance, Fisher metric + closed-form
Gaussian KL, natural-gradient convergence independent of σ, exact 1-D
W₁/W₂ (monotone coupling), constant-speed Wasserstein geodesic, Sinkhorn
marginal conservation, plus runtime semantics (drift halts uncommitted,
budget enforced).

```rust
use math_agent_core::*;
let mut rt = AgentRuntime::new(FreeProbability::new(1.0), 100.0, 1e-9);
let report = rt.run(&[0.5, 1.0, 2.0]); // freely convolve three summands
assert_eq!(report.halt, Halt::Completed);
```

## Uniqueness search (2026-12-27)

crates.io API checked before building: `math-agent-core`, `agent-math-core`,
`domain-agent-core`, `math-domain-agent`, `lau-agent-core` all 404 (free).
Search "math agent" returns general agent frameworks (autoagents, glow-agent,
temporal-agent-rs) — none is a math-domain trait runtime where each domain
declares a conservation law the runtime audits. That contract is the crate.

## Proving ground

`cargo run --example proving` prints a deterministic FNV-1a checksum over all
three domains run through the runtime. Recorded identical on ProArt (x86_64)
and Thor (aarch64): see `PROVING.md` in this repo.

## Limitations (honest)

- Three domains, chosen for clean parity — not the other ~22 lau domains.
  Adding one is a trait impl; that is the design, but it is not done yet.
- Scalar input per step; domains needing vector inputs must encode them.
- Free probability: semicircle/MP only, no general measures or S-transform
  numerics. Information geometry: Gaussian family only. OT: 1-D exact +
  small dense Sinkhorn, no general linear programming.
- Invariant is one scalar. Domains whose law is vector-valued must reduce it
  (e.g. a norm) and accept the weaker audit.

Zero dependencies. MIT.
