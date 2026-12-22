# RG – Complexity Attack: where the bottleneck lives, and what RG does about it

Battery: `rg_complexity_battery.py`. It has groups CA–CE and seed 22101, and it passes 5/5. The mutation suite catches 6/6, and reruns with `python3 -I` are byte-identical. Timings are printed to stderr and are never stored.

**The critique.** It makes two claims:
1. Forward-only box certificates for LOCKED are exponential in dim X. On a 10⁸-variable weather grid they are impossible.
2. Deterministic LOCKED needs rigorous Lipschitz bounds. Legacy PDE codes (turbulence, shocks, general relativity) do not have them.

## Verdict

**Both claims are true as stated, and both are aimed at a procedure RG does not need in most of the cases named.**

- RG never needs to cover the state space X. It needs only the image of the answer set under the task.
- For linear or linearized laws, that image is an ellipsoid with a closed form. Its cost is driven by the number of records, not by grid size.
- Where no enclosure exists, RG does not pretend to have one. It changes the question:
  - from a deterministic lock to a probabilistic lock on a declared law, whose sample count does not depend on dimension;
  - or to STRUCTURAL WALL, where no amount of compute would help.
- Localization, splitting into blocks, and parallel verification each cut cost, and each has a typed limit.

What stays hard, and is not claimed:
- deterministic exclusion certificates for nonconvex, high-dimensional laws without structure;
- deterministic statements from legacy codes whose own accuracy is uncertified.

## 1. Where the critique holds (confirmed)

| Claim | Test | Result |
|---|---|---|
| Box covers are exponential in dim X | branch-and-bound lock on a linear Gaussian law, dim 1–5 (CA) | 25, 85, 739, 2561, 14219 boxes; growth **×4.98 per dimension** |
| Sampling cannot certify deterministic statements | spike of width 10⁻⁶ on [0,1], 10⁴ samples (CB) | spike never seen; the deterministic claim "f ≤ 1" is **false** |

At ×5 per dimension, a 10⁸-variable cover is out of reach by any margin. This matches what the ladder already records: stratification is doubly exponential, certified chaotic forecasts cost λ/ln2 bits per step, and samples only refute (No-Go on pointwise convergence and sampling).

## 2. How RG actually handles it

### M1. Cover the task, not X. Effective dimension = number of records

For a linear law, or a linearized one on the cell, with Gaussian records and an optional declared energy S:
- **The answer set is an ellipsoid.** Its task interval is t·μ ± √(q·tᵀP⁻¹t), where P is the energy Hessian H plus the record term BᵀB/σ².
- **The cost is two linear solves.** Preconditioned by the energy, H⁻¹P is the identity plus a rank-(number of records) update. So conjugate gradients converge within roughly as many iterations as there are records, whatever the grid size.
- **The certificate needs no Lipschitz constant.** The declared energy is a floor, P ⪰ H. So the solver error has a rigorous bound computed in the H⁻¹ norm, from the residual alone.

| Grid | Records | Result | Rigorous error bound |
|---|---|---|---|
| n = 2000 | 50 | matrix-free equals dense algebra to 1.5·10⁻¹⁰ | mean 6·10⁻⁶ |
| **n = 2²⁰ ≈ 10⁶** | 500 | interval [−0.888, −0.568], truth −0.738 inside; 41 s on 2 cores | mean **2.8·10⁻⁵**; variance term **2·10⁻¹¹** |

This is the cost of one adjoint-based analysis (4D-Var). RG adds the certificate, not the cost.

**Defect found and disclosed.** The first 10⁶ run declared an energy with a 10-cell correlation scale, while the truth varies on a scale of thousands of cells, and its 95% interval missed the truth. The cause was a misspecified declaration, not a numerical error. Once the energy was scaled to the continuum, the truth lies inside.

The lesson: in high dimension the declared energy carries real weight, and RG cannot hide it. It is a declaration and is listed as one.

### M2. Local regularity on the cell, not a global Lipschitz constant

A deterministic enclosure needs a bound only on the record cell (the answer set), not on all of X. Test (CB): a 50-dimensional map

  A x + 0.05·sin x + (quartic term beyond |x| = 10)

has no global Lipschitz constant at all. On a cell of radius 0.3, the remainder of its linearization stays within the curvature bound 0.05·d²/2 in every one of 2000 random displacements (worst ratio **0.86**). The linearized ellipsoid, inflated by this remainder, is therefore a rigorous enclosure.

For codes that cannot supply even a local bound, see M3.

### M3. No enclosure available: change the task, honestly

The deterministic claim "every state in the set gives T in [a, b]" is replaced by:

> **Probabilistic lock at (ε, β):** under a declared law on the cell (a prior, or the answer set's own Gaussian law), P(T ∉ [a, b]) ≤ ε, with confidence 1 − β.

| Case | Rule | Count |
|---|---|---|
| Fixed interval, accepted iff 0 violations in N draws | N = ln(1/β)/ε | **300** for ε = 0.01, β = 0.05 |
| Interval built from the same draws (min/max) | Wilks' two-sided count | **236** for ε = 0.02, β = 0.05 |

Neither count depends on dim X. Measured false-claim acceptance at n = 10 and at **n = 10⁵** is 0.3% and 0%, against β = 5%. True claims are accepted at 23% and 21%. A full 10⁵-dimensional sampling run reproduces the task law (std 1.18 against 1.12).

What the change gives up is exactly the spike: a set of probability 10⁻⁶ that no sample sees. The ladder's rule holds: Monte Carlo integrates a declared target, and samples can only refute deterministic claims. The status says which question was answered. It is a different task, not a weaker LOCKED.

**Defect found and disclosed.** The first version of CE built its interval from the ensemble's min and max, but sized the ensemble with the fixed-interval count (150). An independent check found 3.25% of runs outside, against the claimed 2%. Wilks' count (236) gives 0.75% outside on 2000 independent runs. A new mutation now holds that line.

### M4. Localization falls out of the cone

A local forecast depends only on its domain of dependence.

**Hyperbolic laws (wave equation, leapfrog at CFL 1).**
- The sensitivity of u(x₀, T) to the initial field has support exactly [−300, +300] cells: the discrete cone, with not one cell more.
- On a 3D grid of 10⁸ cells, a 50-cell cone has 1.03·10⁶ variables. That is a factor 100 before anything else is done.

**Parabolic laws (diffusion).** There is no finite cone, but the declared tolerance fixes a radius √(4Dt·ln(1/ε)):
- measured 37 cells, against 37.17 from the formula;
- truncating to that radius changed the forecast by 4.6·10⁻⁸, inside the computed tail bound 3.7·10⁻⁷.

In ensemble data assimilation the localization radius is a tuned knob. Here it is computed from the cone and the tolerance, with an error bound.

Caveat: real atmospheric models mix hyperbolic and parabolic parts and include instantaneous (elliptic) constraints. The cone gives the hyperbolic part exactly. The elliptic part needs the tolerance radius, and both need the code's own propagation to be declared.

### M5. Chaos: no compute crosses the frontier

Lorenz-63, from 10 to 40 bits of initial precision: horizons of 4.5, 12.0, 19.6 and 26.5 time units. That is **1.06 time units per nat** of precision, against 1/λ = 1.10.

Each extra bit buys a constant slice of time; extra hardware buys nothing. Beyond the horizon the deterministic task is a STRUCTURAL WALL, and that is the correct answer, not a computational failure.

The statistical task (the time-mean of z over 20 time units) is LOCKED at (ε = 0.02, β = 0.05):
- interval [23.00, 24.48];
- 236 members;
- 0.75% of 2000 independent runs fall outside.

So weather becomes a wall while climate stays a lock: one law, two tasks, two statuses.

## 3. Division and parallelism

| Device | Effect | Limit | Test (CD) |
|---|---|---|---|
| **Independent blocks** (records see disjoint subsystems) | the joint answer set is the product; block intervals equal joint ones exactly (difference 0); fully parallel | only when records really factor (ladder L3: the joint kernel is the intersection) | exact |
| **Coupled blocks solved separately** | sound outer answer: a LOCKED reached on blocks is valid for the joint task | **loses tightness**: the joint relation is terminal (L116); for a task x₁ − x₂ with correlation 0.9 the half-width is 1.10 exactly, against 4.90 from the marginals | sound, 4.5× wider |
| **Exchange at the interfaces** (Schur complement, domain decomposition) | restores the exact answer; communication only across interfaces | sequential where coupling is strong | standard, not re-benchmarked |
| **Parallel verification** of box certificates | each box is checked independently, with identical verdicts (2 workers, loads 100 and 100) | at 200 cheap boxes, process overhead dominates (2 workers were slower); it pays when one box costs a model run | verdict equal |
| **Search for a box cover** | trivially parallel across subtrees | parallelism divides the work; it cannot remove ×5 per dimension | — |
| **Čech gluing** (wall crossing, second order) | overlap checks are independent | solving the gauge around cycles of the cover is sequential | Universality print, UI |

So parallel computing divides work, and only reductions by dimension remove it. The reductions available are:
- records instead of grid (M1);
- the cone (M4);
- the task instead of the state (M1, M3);
- exact factorization when it exists.

## 4. What remains hard (not claimed)

1. **Deterministic exclusion for nonconvex, high-dimensional laws** without convexity, monotonicity, or a declared local bound. In general this is global optimization, NP-hard. RG returns the probabilistic task (M3) or ESCALATE.
2. **Legacy codes with uncertified accuracy** (turbulence, shocks, numerical relativity). The code is itself a record of the true law with an unknown error. Without a convergence certificate (resolution studies treated as records), even M3 certifies the code, not nature. The status must say so.
3. **Strongly coupled systems** that resist decomposition. Exact answers need interface exchange, and that exchange is not free.
4. **The declaration of the energy and the noise law** carries the weight in high dimension (the M1 defect). A wrong declaration shows up only when the data leave the cell (INCONSISTENT), or through held-out checks.

## Placement

- **M1** is the automation object 𝒜 of *The Record Map* (Part II), with a computable certificate in linearized form.
- **M2** is Layer 4 (lock = image of the cell), with a local bound.
- **M3** is a change of task, which the ladder's status calculus already allows: Monte Carlo on a declared target, with sampling used only to refute deterministic claims.
- **M4** is the cone of Layer 5 / the Foundation, now used as a cost reducer.
- **M5** is the frontier law.
- The division table restates ladder rungs L3 and L116 as cost facts.
