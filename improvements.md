# Improvements

A punch list from reviews of the compressible and incompressible hydraulics
core. Each item is flagged as a **bug** (wrong answer in some regime), a
**gap** (missing feature with real engineering consequence) or **polish**
(cost / clarity / UX). Priorities reflect engineering risk for realistic use
(high-dP gas service, cavitating liquid service, near-choke pipe flow), not
implementation effort.

Finished work is kept as short stubs so that IDs cited from code and the
other docs (R5.2, R7, R12, item 16, §4 …) still resolve. The full write-ups
are in git history; the current behaviour is documented in
[network.md](network.md), [README.md](README.md) and the code docstrings.

## Open items at a glance

| ID | Type | Summary |
|---|---|---|
| R2 follow-on | gap | Geometric throat cannot model strong pressure recovery (low `F_L`) |
| R2.8 deferred | polish | Cache real-gas choke ratio across LM iterations; 1-D P-solve for the K=0 kernel |
| R3 | gap | ISA-75.01 / IEC-60534 valve model (Cv/Kv, `x_T`, expansion factor `Y`) |
| R3.5 forward | polish | Forward `walk_edge` discards `ChokedFlowError.mdot_choked` |
| §1 / Bend | bug | `Bend` still uses the inlet-linearised `compressible_K` |
| R4 | gap | Absolute-pressure floor check in the network walk |
| R5 follow-on | gap | Cavitation check not surfaced during `Network.solve()` |
| R6 | gap | Contraction throat-pressure cavitation warning |
| 8 | gap | Predictive choke diagnostic per slice, not just at segment entry |
| 9 | polish | Warn-vs-fail split for the 0.98 Mach gate |
| 13 | polish | 1 Pa/m dP/dL floor causes false splits on slow slices |
| 14 | polish | `energy_tol` is a fixed absolute value (now cosmetic) |
| 15 | polish | One extra flash per split level |
| 16 / R11 | bug | Tapers modelled as staircases; no warning when friction and area change combine |
| 18 | gap | Ambient heat transfer `U·perim·(T_amb − T)` |
| 19 | polish | No `max_Ma` summary from `Line_Segment.dP_dT` |
| 23 | bug | Reversed `Line_Segment` profiles shift each diameter step by one slice |
| R10 | gap | Implicit trapezoidal integrator (conditional on demand) |
| R12 follow-on | polish | Coarse single-slice profiles near Fanno choke still exhaust split depth |
| R5.8 / R5.9 | gap | Loop-flow formulation / parallel walks (probably unnecessary now) |
| §5 follow-ups 4, 5 | bug | Dead-leg junction T; two save files use gas units in incompressible networks |
| §6 | bug | CoolProp 8.1.0, gases with water: PR / SRK choke flow is slow, and HEOS flashes fail at some cold temperatures |
| 29 | gap | Kinetic energy dropped in node balances |
| 30 | decision | `_area_match` between components is lossless |
| 31 | gap | Forward-walk choke of plain K fittings is a generic failure |
| 32 | gap | Orifice / contraction vena-contracta choke area |
| 39 | bug | `choked_mass_flux` seed probe near the dew line gives a false choke |
| 34–37 | mixed | Generic `Fitting` follow-ups: Valve/CV editors onto the registry, tee split check, negative K, more correlations |
| T1 | gap | Transient model: GUI workflow |
| T2 | gap | Transient model: pipe hold-up (lumped line-pack volumes) |
| T3 | gap | Transient model: vessels coupled to a full `Compressible_Network` |
| T4 | gap | Transient model: 1-D wall conduction, composite walls, fire heat load |
| T5 | gap | Transient model: valve opening / closing ramps |
| T6 | gap | Transient model: 1-D distributed solver for fast transients and ruptures |
| T7 | gap | Transient model: multiphase (two-phase vessel, HEM flow) |
| T8 | gap | Transient model: mixed-convection coefficient while filling |
| T9 | polish | Transient model: stiff equalization tail (slow, small residual drift) |
| T10 | gap | Transient model: orientation-resolved inside coefficient on heads |

---

## 1. Compressible valves: `compressible_K` and `Valve.dP_dT`

Functions: `compressible_K`, `Valve.dP_dT` / `CheckValve.dP_dT`,
`compressible_changing_area_K`, `compressible_dA` in
[compressible_flow.py](compressible_flow.py).

### Status of the original issues

`compressible_K` is a first-order expansion with every coefficient taken at
the inlet. For a large pressure drop it under-predicts |dP| (issue 1),
under-estimates the JT cooling (3), linearises entropy generation at T_in
(4) and can divide by a near-zero denominator (5). `CheckValve` inherited
all of this (7).

- **Valve, CheckValve and Orifice no longer use it** (R2.6). They go through
  `compressible_changing_area_K` or `compressible_dA`, so issues 1, 3, 4, 5
  and 7 are resolved for them.
- **[bug] `Bend.dP_dT` still calls `compressible_K`.** The R1 fallback to
  the rigorous solver covers it above `dPmax` (5% of P_in) or when the
  denominator drops below 0.5. Below that, the linearisation error is small
  but non-zero (the generic `Fitting` bend matches `Bend` to ~1e-4 of dP).
  Switching `Bend` to `compressible_changing_area_K(fs, A, K)` would make
  every K component consistent.
- **Still open, under R3:** valves choke at the vena contracta inside the
  trim (issue 2; ISA-75.01 handles this with `x_T`), and a Crane K
  calibrated on incompressible data is re-used at high-dP gas service with
  no expansion factor `Y` (issue 6).

### Recommendations

- **R1 ✅** `compressible_K` falls back to `compressible_changing_area_K`
  when `|dP|/P_in > dPmax` (default 0.05) or the denominator is below 0.5.
  Covered by `test_K` in [examples.py](examples.py).

- **R1.5 ✅** Real-gas choke detection: `choked_mass_flux` (isentropic
  march) behind a cheap ideal-gas pre-screen in both kernels.
  It raises `ChokedFlowError` (with `mdot_choked`) when the flow exceeds the
  choke limit. `_NoChokeBracketError` means "no Mach 1 found" and is treated
  as not choked.

- **R2 ✅ (geometric throat).** `Base_Valve` / `Base_CheckValve` take
  `minimum_diameter`. Construction warns if the implied
  `Cd_eff = (Di/D_min)²/√K` falls outside [0.3, 1.05]. Covered by
  `test_valve_minimum_diameter_choke` in [examples.py](examples.py).
  **Open follow-on:** a geometric throat cannot model strong downstream
  pressure recovery (low `F_L`). That needs R3.

- **R2.5 ✅** `compressible_dA(fs, A_throat, K, A2, P2)`: isentropic
  acceleration to the throat, then K-dissipative recovery to the outlet
  area. Mode 1 takes `mdot` and solves for `P2`; Mode 2 takes `P2` and
  solves for `mdot`, clamping at the choke and expanding adiabatically
  (`adiabatic_expansion_solver`). Covered by `test_compressible_dA` in
  [examples.py](examples.py).

- **R2.6 ✅** `Valve.dP_dT` and the forward `CheckValve.dP_dT` dispatch on
  the trim. With no constriction they use `compressible_changing_area_K`;
  with `minimum_diameter < Di` they use `compressible_dA`. `Orifice.dP_dT`
  converts its Cd (RHG, or `Cd_override`) to K and calls `compressible_dA`
  with the `Cd·A_bore` throat. The old `compressible_orifice` function has
  since been deleted.

- **R2.7 ✅** Inverse solves `dmdot_dT(fs, P2)` exist on every compressible
  component:
  - All of them delegate to the shared helper `_solve_mdot_for_outlet_P`.
  - `Orifice` and `Bend` wrap it in a Cd(Re) or K(Re) fixed point.
  - The expansion direction of `Contraction_Expansion` raises
    `NotImplementedError`.

  `CheckValve.dmdot_dT` mirrors `Valve.dmdot_dT`: sealing is handled by the
  network, not the component. The brentq upper bound and the reported choke
  are now `_subsonic_mdot_bound` and `_fanno_choke_mdot`; see item 26.

  `Compressible_Network.solve` routes edges with a P-spec downstream node
  through `walk_edge_inverse`. The dispatch rules, the `diff_step=1e-5` FD
  step and the limitations (no opt-out kwarg, forward flow only, no
  expansion-only edges) are documented in [network.md](network.md) §
  "Pressure-driven (inverse-mode) edge dispatch" and § Limitations.
  Kernels take `skip_choke_check=True` inside brentq closures that already
  cap `mdot`. Tests:
  - [examples.py](examples.py): `test_dmdot_dT_roundtrip`,
    `test_dmdot_dT_choke_raises`, `test_orifice_dmdot_dT_vs_dA`, and
    `benchmark_dmdot_dT` for timing;
  - [compressible_network.py](compressible_network.py):
    `_test_inverse_single_relief_valve`,
    `_test_inverse_relief_from_junction`.

- **R2.8 ✅** Kernel flash-count reduction:
  - `compressible_changing_area_K` uses a damped Newton on (P, T) with an
    analytic Jacobian and falls back to hybr. This cut it from ~7–16
    flashes per call to ~2–3.
  - The initial guess uses a linearised constant-area form.
  - `choked_mass_flux` seeds its bracket at the critical pressure ratio,
    with a two-tier tolerance. This cut it from ~150 flashes to ~90.

  On single-edge inverse network solves, a constricted valve went from
  8.6 s to 3.1 s and an orifice from 10.7 s to 2.8 s.
  **Deferred** (revisit if marches still dominate profiles):
  - Cache a real-gas correction ratio `mdot_choked / (G_max_ideal·A)` on
    the FlowState to skip repeated marches across LM iterations. Cache
    invalidation is tricky, because the inlet P and T change on every trial.
  - A 1-D P-solve along the exact isentrope for the K=0 kernel case. The
    inner T root-solve flashes more than the 2-D Newton saves.

- **R3 [larger].** Switch the valve component to an ISA-75.01 /
  IEC-60534-2-1 sizing model parameterised by Cv (or Kv) and `x_T`, with
  an explicit choked-flow branch. Cv and Kv are already accepted, so the
  data is there. `compressible_dA`'s two-stage structure is the natural
  place to host the expansion factor `Y` once `x_T` is wired in.

- **R3.5 [partial].** *Inverse path ✅:* `walk_edge_inverse` sets
  `mdot_solved = exc.mdot_choked`, so the Newton reaches the clamp in one
  step. *Forward path (open):* `walk_edge` catches `ChokedFlowError` only to
  build a smoothed penalty pressure (`(mdot_choked / |mdot|)² · P_outlet`)
  and discards `mdot_choked`. A retreat that snaps `mdot[e_idx]` to
  `0.99 · mdot_choked` on the next residual call would converge in fewer LM
  iterations. See also item 31.

---

## 2. Incompressible valves: cavitation handling

Functions: `Valve.dP` / `CheckValve.dP`, `_valve_cavitation_check` and
`Incompressible_Fluid` in [incompressible.py](incompressible.py);
`_component_signed_dP` in [network.py](network.py). Reference:
[LANL valve cavitation review](https://www.osti.gov/biblio/10155405),
p. 13 ff.

### Three regimes worth distinguishing

1. **Flashing across the valve** (P_out < P_v): downstream is two-phase and
   the model is invalid. Hard error.
2. **Choked cavitating flow**: dP_actual ≥ F_L² · (P_1 − F_F · P_v), with
   F_F ≈ 0.96 − 0.28·√(P_v / P_c). The vena contracta has reached P_v, so
   further dP does not increase the flow, and the network Newton is being
   lied to about dQ/dP. Refuse the working point.
3. **Incipient / damaging cavitation**: σ = (P_1 − P_v) / |dP| below
   ~1/F_L² but not yet choked. The hydraulics are still valid but the trim
   is eroding. Warn.

### Recommendations

- **R4 [tier 1, no API change].** In the network walk, check after each
  component that P_out is above a configurable floor (default 0 Pa
  absolute), and warn or raise. This catches negative absolute pressures and
  invalid inputs that currently slip through silently. It does not detect
  cavitation itself.

- **R5 ✅ (component level).** `Incompressible_Fluid` takes
  `vapor_pressure` and `critical_pressure`; `Base_Valve` and
  `Base_CheckValve` take `F_L` in (0, 1].
  - `_valve_cavitation_check` runs the three-regime gate: flashing and
    choked cavitation raise `RuntimeError`, incipient cavitation raises a
    `UserWarning`.
  - It runs only when `F_L`, the vapor pressure and `P_inlet` are all known.
  - `F_F` falls back to 0.96 without `P_c`.

  Covered by `test_incompressible_valve_cavitation` in
  [examples.py](examples.py).
  **Open follow-on (network surfacing):** `Network.solve()` does not pass
  `P_inlet` to the per-component `dP` calls, so the check fires only on
  direct `dP(..., P_inlet=...)` or `dmdot(...)` calls. R4's floor is the
  natural place to thread `P_inlet` through `_component_signed_dP` and the
  residual loop.

- **R5b ✅** *(formerly numbered R5.5, renamed to avoid clashing with §5's
  R5.5)*. Every incompressible component has
  `dmdot(fluid, P_inlet, P_outlet)`:
  - K-only components and `Contraction_Expansion` (both directions) are
    analytic;
  - `Bend` and `Orifice` use a K(Re) or Cd(Re) fixed point;
  - `Line_Segment` uses brentq.

  The network does not need an inverse walker, because its residual is
  already symmetric in which end is pinned. This work also fixed the dead
  `Orifice.dP` cavitation gate (a sign error). Covered by
  `test_incompressible_dmdot_roundtrip` and
  `test_incompressible_orifice_cavitation` in [examples.py](examples.py).

- **R6 [tier 3, contractions].** `Contraction_Expansion` does *not* need
  `F_L`: for a sharp contraction the throat is the downstream pipe
  cross-section, so Bernoulli gives the throat static pressure. Compute it
  and warn if it falls below P_v.

### What not to do

- **Do not** check only `P_out > 0`. That passes the most damaging cases
  (modest dP at moderate line pressure with a high-P_v liquid such as
  propane near ambient).
- **Do not** auto-estimate `F_L` from a Crane K. There is no defensible
  correlation: published F_L comes from manufacturer testing and varies
  widely between trim styles. Require it explicitly and skip the check when
  it is absent.
- **Do not** make `Valve.dP()` limit dP at the choke point inside the
  component. That breaks the Newton-derivative assumption the network
  solver depends on; the check belongs in the network walk.

---

## 3. Compressible line segment: `compressible_pipe_segment` and `Line_Segment.dP_dT`

Functions: `compressible_pipe_segment`, `Line_Segment.dP_dT` /
`Line_Segment.dmdot_dT` and `_line_segment_choke_diagnostic` in
[compressible_flow.py](compressible_flow.py).

### What is right (preserve)

- The ODE derivation in `compressible_pipe_segment`'s comments is correct.
  Combining energy, continuity, entropy via the thermodynamic identity, and
  rho(H, P) gives the Fanno-with-heat-and-gravity dP/dL. For an ideal gas
  the denominator `v²·A + v²·B/rho − 1` reduces to `Ma² − 1`, the classic
  Fanno denominator.
- The dT formula splits correctly into JT cooling
  (`−(T/rho²)·(drho/dT)_P·dP` = `−mu_JT·dP`), friction heating and external
  heat.
- The splitter (energy residual, relative dP/dL change, Mach change) is
  well motivated.

### Items

8. **[gap, diagnostic]** Choke detection is still mostly reactive. R7 adds
   an ideal-gas check at segment entry, but it skips multi-diameter
   profiles. A per-slice "the choke length for this mdot and inlet state is
   shorter than the remaining slice" test would give an actionable message
   instead of "failed to converge after 8 splits".

9. **[polish, partly addressed]** The 0.98 Mach gate in
   `compressible_pipe_segment` is a discontinuity: Ma_out = 0.97 returns
   silently. The Ma-change splitter (item 10) bounds how far one slice can
   degrade, and the gate is mode-aware (isothermal `Ma_T`). A warn /
   hard-fail split (for example warn at 0.7, fail at 0.95) is still open.
   **Note:** this gate is the feasibility boundary that `_fanno_choke_mdot`
   bisects, so changing it shifts the reported choke flow. Update that
   helper's docstring in tandem.

10. **✅ (R8)** `Ma_change_tol` (default 0.1) is the third splitter metric.

11. **✅** The depth-exceeded message adds a "likely choking (Fanno)" or
    "isothermal choke" hint when the inlet dP/dL denominator of the deepest
    failing slice is within 0.3 of zero.

12. **✅ (R9)** The energy correction now projects at the Heun-corrected P.

13. **[polish, false splits]** `dPdL_avg = max(|dPdL_in|, |dPdL_out|, 1.0)`
    floors at 1 Pa/m. For a slow, near-horizontal slice with a true dP/dL of
    ~0.1 Pa/m, the 5% relative tolerance becomes 0.05 Pa/m absolute, which
    forces needless splits. Scale the floor to a fraction of
    `P_in / total_length` instead.

14. **[polish, tolerance calibration]** `energy_tol = 10 J/kg` is a fixed
    absolute value: conservative for high-Cp fluids, loose for low-Cp dense
    gases. It could be expressed as a fraction of v²/2 or of ΔT·Cp_in. Since
    R12 judges the energy gate on the corrected state, this is cosmetic
    rather than load-bearing.

15. **[polish, perf]** Each split costs one extra CoolProp update to restore
    AS to the inlet before recursing in `compressible_pipe_segment`. This is
    probably unavoidable, but it compounds: ~2 updates per slice plus 1 per
    split level.

16. **[bug, tapered pipes]** A varying diameter is a staircase: each slice
    uses its inlet area for its whole length, then a sharp step at the
    boundary. That misrepresents the friction integral for a real tapered
    reducer. A taper modelled as many small steps also accumulates a
    `contraction_sharp` loss per step (item 21). The staircase is now
    documented in the `Line_Segment` class docstring. **Still open:** warn
    when a slice combines significant friction with a significant area
    change (R11).

17. **✅ Superseded.** This item complained about a K=0 root-find at every
    in-profile step. Steps now use the sharp-edge K (item 21), and R2.8 cut
    a K=0 `_area_match` call to ~2 flashes. The no-root-find
    `compressible_changing_area` would save at most one flash on
    noncircular profiles.

18. **[gap, ambient heat transfer]** Heat is spread uniformly per unit
    length. Real environmental heat transfer is
    q = U · perim · (T_amb − T_fluid) · dL, so a buried line approaches soil
    temperature asymptotically. Today the user must chunk the line and tune
    q per chunk. The network solver does not plumb `q_wall` at all (see
    network.md § Limitations).

19. **[polish, UX]** `Line_Segment.dP_dT` does not report the maximum Ma
    along the segment, so the user must compute v/a from `profile_points`.
    Return `max_Ma_along_segment` or add local Ma to the profile records.

20. **✅ (R12)** Energy split now judged on the corrected state, not the
    Euler predictor (no more spurious near-choke split exhaustion).

21. **✅** In-profile diameter steps use `_sharp_area_change_K` (shared with
    `Contraction_Expansion`), K=0 only for `noncircular` profiles, matching
    the incompressible model. Covered by
    `test_line_segment_step_loss_vs_incompressible` in
    [examples.py](examples.py).

22. **[note, isothermal]** With `isothermal=True`, diameter steps are still
    adiabatic fittings, so T shifts slightly at each step and the following
    slices hold the new T. This is small at low Ma and is documented in the
    `isothermal` kwarg docstring.

23. **[bug, reverse flow]** `network._reversed_component` reverses the
    profile point list, but the slice convention is "slice i uses the
    geometry of point i" (its upstream end). Reversing the list therefore
    moves each diameter step by one slice. For example, forward
    `[(0,2"),(5,4"),(10,4")]` reverses to `[(0,4"),(5,4"),(10,2")]`: 10 m
    of 4" and then a step, instead of 5 m of 4" then 5 m of 2". Incompressible
    dP for that case is −1138 Pa for the shadow against −3074 Pa for the
    physical reverse. This affects both network solvers.

    Fix: reversed slice j should take the geometry of original point
    n−2−j. A step at the original outlet then becomes a step at the
    reversed inlet. Zero-length slices are rejected, so that step needs the
    entry `_area_match` (compressible) or an equivalent (incompressible).

### Recommendations

- **R7 ✅** Predictive ideal-gas choke diagnostic in
  `_line_segment_choke_diagnostic`, run at `Line_Segment.dP_dT` entry. It
  compares the cumulative `Σ f·dL/D` with the closed-form `fLmax/D`: Fanno
  for adiabatic flow, the isothermal choke length for isothermal flow. The
  formulas and derivation are in the docstring. It warns and never raises,
  skips multi-diameter profiles, and runs for `1e-4 < Ma_in < 0.98`.
  Covered by `test_line_segment_choke_diagnostic` in
  [examples.py](examples.py). The isothermal equation number in
  de Nevers §8.4.2 is still to be confirmed against the book.
- **R8 ✅** Ma-change splitter metric (item 10).
- **R9 ✅** Heun (explicit trapezoidal) predictor-corrector. The splitter's
  trial-outlet slope doubles as the corrector slope, so second order costs
  no extra flash in the adiabatic branch. `correction_skip_rel_tol` skips
  the corrected-state flash on near-stagnant slices. The same work fixed
  the isothermal choke gate, which now tests `Ma_T`, not `v/a`. Covered by
  `test_pipe_segment_convergence_order` and `test_isothermal_choke_gate`
  in [examples.py](examples.py). A possible follow-on: loosen
  `dPdL_rel_tol` (0.05 → 0.15) to turn the accuracy gain into fewer splits.
- **R10 [larger, conditional].** Implicit trapezoidal as an option for
  users routinely above Ma 0.5. Needs concrete demand.
- **R11 [cheap, partly done].** The staircase is documented. Still open:
  warn when slices combine friction and diameter change (item 16).
- **R12 ✅** Energy split gate on the corrected state (item 20). Exercised
  by `test_Crane_4_22` in
  [textbook_test_functions.py](textbook_test_functions.py).
  **Open follow-on:** near the Fanno choke, a coarse single-slice profile
  (for example a 10 ft pipe as one 3 m slice) can still need depth > 8 on
  both the energy and the dP/dL gates. That is genuine under-resolution.
  Today's remedy is a finer profile or a higher `max_split_depth`.
  Auto-refining the initial slice length from the R7 diagnostic would close
  it.
- **R13 ✅** `compressible_changing_area` short-circuits to stagnation
  conditions when the asymptotic outlet Mach `C/(A/A*)` is below 1e-6.
  Before this, a huge expansion or a vanishingly small trial `mdot` failed
  to bracket. The raise for a choking contraction is kept.

---

## 4. Self-test runtime ✅

`python compressible_network.py` used to take 10+ minutes. The three fixes:

- `_safe_update_PT` rejects P ≤ 0 and T ≤ 0 immediately.
- The Newton T floor in `compressible_changing_area_K` was raised from
  0.3·T_in to 0.7·T_in. This also fixed the long-standing
  `_test_inverse_relief_from_junction` failure.
- `_build_phase_limits` is memoised; it is also disk-cached since R5.6.

The suite then ran in ~80 s, and ~5 s after the CoolProp 8 upgrade (§6).

---

## 5. `Compressible_Network.solve` speed on large looped networks

*The R5.x IDs in this section are unrelated to §2's R5 (cavitation).*

**Status (2026-10-23):** R5.1–R5.7 are done. The source case was the Karnes
LP gathering model: 68 nodes, 176 unknowns, 9 loops and PR with LGE
viscosity. It went from 62 min (a failed direct solve, then a
caller-written continuation) to **4.7 s** with no guesses (5 iterations,
0 warnings). Node pressures match the original run to < 5e-4 psi. The
benchmark harness and diagnosis are in git history (commit 52b9cf8); the
current design is in [network.md](network.md) § "Speed on large networks".
Regression check: re-run `karnes_cdp_lp` and compare `results_summary.csv`.

- **R5.1 ✅** Plain-float `viscosity_LGE`. `_viscosity_or_LGE` decides once
  per AbstractState whether `AS.viscosity()` is supported.
- **R5.2 ✅** Edge-walk memo inside `residuals()`, keyed on exact inputs.
- **R5.3 ✅** `jac_sparsity`, opt in with `sparse_jacobian=True`. On Karnes
  the dense exact subproblem converged in 5 iterations against 228 for
  `lsmr`.
- **R5.4 ✅** `P_init` and `T_init` accept dicts. The default seed is
  `_linear_theory_guess` (ideal-gas isothermal, `u = P²`). It replaced an
  earlier spanning-tree march that seeded ~480 psi off on parallel-trunk
  loops.
- **R5.5 ✅** Built-in rate continuation (25 → 50 → 100%) with a stall exit
  on the direct attempt.
- **R5.6 ✅** Phase limits and envelope disk-cached at
  `$HYDRAULICS_CACHE_DIR/phase_limits.json`.
- **R5.7 ✅** Component warnings are silenced at LM trial states. That is
  `warnings.catch_warnings` in `walk_edge` / `walk_edge_inverse`. The
  unsilenced readout walk re-raises those that hold at the solution.
  `from_csv(verbose=False)`; per-phase telemetry is in `verbose` output and
  `result`.

Tests: `_test_looped_gathering_defaults`, `_test_continuation_always`,
`_test_phase_limits_disk_cache` and `_test_phase_hint_below_cricondentherm`
in [compressible_network.py](compressible_network.py).

**Cold trial states ✅** (follow-up 2). An unhinted flash below the
cricondentherm could take ~9 s. Three changes fixed this:
- `_safe_update_PT` classifies every state below the cricondentherm from
  the traced dew curve (`_dew_table`): a gas hint, a liquid hint, or an
  immediate refusal.
- `residuals()` turns any escaping `RuntimeError` / `ValueError` into a
  rejected penalty vector.
- Solver stages run inside `_metastable_gas_inside_envelope()`. Post-solve,
  nodes inside the envelope are warned about.

### Still open

- **R5.8 [gap, larger].** A loop-flow (mesh) formulation: iterate only on
  the chord flows (9 on Karnes, against 176 unknowns). Tree flows follow
  from mass balance and pressures from an outward march; the residuals are
  the loop pressure closures. This is the Newton loop method of
  gas-distribution codes. It needs a reverse-flow-aware march,
  pseudo-loops for extra P-spec nodes, and special handling of check
  valves and inverse edges. **Probably unnecessary now.** Revisit only if a
  much larger network is slow: with the dense default, per-evaluation
  node-balance cost grows as nodes², which is where `sparse_jacobian=True`
  or R5.8 would start to pay.
- **R5.9 [polish, optional].** Parallel edge walks in a process pool, with
  one AbstractState per worker. This adds complexity against the
  comprehensibility preference; same "probably unnecessary" caveat.
- **Follow-up 4 [bug]. Zero-flow dead-leg junctions report an arbitrary
  T.** A junction reachable only through ~0-flow edges has a degenerate
  energy balance, because every term is multiplied by |ṁ| ≈ 0.
  `_test_check_valve_junction_sealed`'s `J2` came out at 3.7 K once and
  605 K another time. The sealed-CV indeterminacy warning does not cover
  it, because the node is not behind a sealed seat.
- **Follow-up 5 [bug, data].** The stale `testprofile_*.csv` paths are
  fixed. Still open: `downsample_test.hydnet.json` and
  `downsample_test2.hydnet.hydnet.json` in
  [pipe_network_files/](pipe_network_files/) are incompressible networks
  with `Q_ext` in `mmscf/day`, which the incompressible solver rejects at
  solve time.

---

## 6. CoolProp 7.2.0 → 8.0.0 upgrade (2026-11-13)

No solver code had to change.  8.0.0 rebuilt the Python wrapper on
nanobind and replaced the blind mixture PT flash with a Michelsen
stability test + phase split
([release notes](https://github.com/CoolProp/CoolProp/releases),
[PR #3026](https://github.com/CoolProp/CoolProp/pull/3026)).  Measured
on the 5-component pipeline gas of
`_test_phase_hint_below_cricondentherm`, same machine, both versions:

| | 7.2.0 | 8.0.0 |
|---|---|---|
| CoolProp errors raised as | `ValueError` | `ValueError` |
| `CP.iphase_*`, `CP.PT_INPUTS`, `CP.iP` … | plain `int` | arithmetic enums (`==`, hashing, `int()` still work) |
| `int(CP.PT_INPUTS)`, `int(CP.iDmass)` | 9, 39 | 17, 40 — never hardcode these |
| HEOS flash at 5 MPa / 300 K, hinted / unhinted | 63 µs / 30 ms | 66 µs / 29 ms |
| PR flash at 5 MPa / 300 K, hinted / unhinted | 0.6 µs / 0.4 µs | 0.6 µs / 2.3 ms |
| PR unhinted, 55-state grid 100–330 K, 0.1–9 MPa | 93 s total, 8 failures of ~12 s each | 0.5 s total, no failures |
| HEOS unhinted, same grid | 1.3 s total, worst 0.06 s | 4.3 s total, worst 1.3 s |
| PR unhinted inside the dome | single-phase (metastable) root | two-phase state |
| `PSmass_INPUTS` on a HEOS mixture | `ValueError` | works, 0.4–1.0 s per flash |
| Mixture `T_critical()` | `ValueError` (2 critical points) | same |
| `python compressible_network.py` wall time | 43 s | 5 s |

Self-test and textbook results agree between versions to ~1e-7
relative.

Consequences for the workarounds:

- **Phase hints in `_safe_update_PT`: keep.**  Still ~450× faster than
  an unhinted HEOS flash, and on PR the unhinted flash is now ~4000×
  slower than the hinted one because it runs the stability test.
- **Envelope-table hints / refusal below the cricondentherm: keep.**
  The ~12 s PR pathologies are gone, but an unhinted HEOS flash near
  the envelope got slower (up to 1.3 s).
- **`_metastable_gas_inside_envelope`: now load-bearing on PR too.**
  On 7.2.0 an unhinted PR flash happened to return the gas root inside
  the dome; on 8.0.0 it returns a two-phase state.
- **External T root-solve in `_T_at_P_along_isentrope`: keep.**  PS
  inputs now work but cost 0.4–1.0 s each.
- **Scratch-AS envelope build: keep, but the stated reason is not
  reproduced.**  Five PT updates on the same state after
  `build_phase_envelope` succeeded on both versions for this mixture.
- **Mixture critical point is unavailable** (formerly §5 follow-up 3).
  `T_critical = P_critical = None` for the Karnes gas and for a plain
  95/5 methane/ethane HEOS mixture, so this is the HEOS mixture
  critical-point query failing generally, not a PR issue. Harmless while
  the cricondentherm and cricondenbar are available. No longer queried
  for mixtures (item 40).

**✅ Fixed in CoolProp 8.1.0: 8.0.0 two-phase flash regression in the water-dropout example**
(`composition.test_define_combination`).  The combined stream is 42 mol%
water at 288.7 K; 8.0.0's default flash reports it as single-phase gas
at 350–385 psig while the neighbouring pressures are two-phase.  With
`CP.set_config_int(CP.MIXTURE_STABILITY_ALGORITHM, 0)` (legacy flash)
all rows are two-phase and reproduce the 7.2.0 values.  Where both
converge, the new flash gives ~10 % lower gas water content (e.g.
21.2 vs 23.7 lb/MMscf at 960 psig).  On 8.1.0
every row is two-phase (40.34 lb/MMscf at 350 psig) and the other rows
are unchanged.  At six conditions (50 and 60 °F; 150, 500 and 1000 psig)
a separate fugacity solve agreed within 0.4 % with the 8.0.0 default
flash, not the legacy one.  Not yet checked against a reference chart.

### CoolProp 8.0.0 → 8.1.0 upgrade (2026-12-03)

Sources: [release notes](https://github.com/CoolProp/CoolProp/releases/tag/v8.1.0)
and [changelog](https://coolprop.org/coolprop/changelog.html).  Both
versions were measured on the same machine.

**The answers agree.**  Every self-test, textbook test and example was run
on both versions.  Each difference has a known cause:

| What changed | Cause |
|---|---|
| HEOS viscosity is about 1 % lower. Outlet pressure of a 10,000 ft test pipe moves 0.001 % | New methane viscosity formula (pure methane −0.98 %), and a new nitrogen one |
| Nitrogen vessel test moves 0.1–0.2 K | New nitrogen viscosity and heat conduction. With both held fixed, the versions match |
| Crane 4-21 coke oven gas: gamma 1.3506 → 1.3509 | New hydrogen mixing data |
| Water example at 350–380 psig | A CoolProp bug that is now fixed (see above) |
| Choke flow with 100 ppm water moves up to 0.02 % | 8.1.0 finds a little water condensing at the throat. 8.0.0 missed it |

PR and SRK answers for dry gases did not change.

**Run times.**

| | 8.0.0 | 8.1.0 |
|---|---|---|
| `python transient.py` | 33.7 s | 24.4 s |
| `examples.py`, every function | 207 s | 151 s |
| `python compressible_network.py` (mostly PR) | 19.2 s | 20.1 s |
| `python textbook_test_functions.py` | 9.2 s | 11.3 s (one envelope trace now fails, see below) |
| HEOS flash with no hint, example gas, 270 K and up (median) | 31 ms | 0.2 ms |
| Small network, HEOS, dry gas | 12–18 s | 10–16 s |
| Small network, HEOS, gas with water | over 90 s | 30–34 s |
| Small network, PR, dry gas | 0.4 s | 0.4–0.5 s |

**Code changes.**

- **Viscosity.**  `viscosity()` now raises on two-phase states.  If that
  happened on the first call, HEOS used the rough LGE formula for the rest
  of the session.  `_viscosity_or_LGE` now uses LGE for that call only.
  Test: `_test_viscosity_after_two_phase_state`.
- **Choke search.**  A gas with water has no envelope, so nothing stopped
  the search from trying 120–145 K, where PR and SRK flashes are slow and
  can return NaN.  The search now starts at 0.8× the last temperature, not
  0.5×, and tries slightly warmer if a flash fails.  On 8.1.0, with 6 ppm
  water, this fixed a PR and SRK crash at 1000 psi and cut a PR choke at
  300 psi from 41 s to 3 s.  Answers match the old code.

**Workarounds checked on 8.1.0.  All are still needed.**

| Workaround | Why it stays |
|---|---|
| Phase hints and the envelope | Without them, four of eight network tests ran 4.5–7× slower (all eight passed) |
| Tracing the envelope in a child process | HEOS still hung on 4 of 7 test gases, the same 4 as on 8.0.0 |
| Never asking for a mixture's `T_critical()` | It still fails, after 2.8 s |
| Our own temperature search in `_T_at_P_along_isentrope` | CoolProp's pressure + entropy flash took up to 70 s on PR |
| Backup sound-speed calculation in `choked_mass_flux` | A gas with 100 ppm water still uses it |
| Rejecting P ≤ 0 or T ≤ 0 up front | PR and SRK accept 0 K |
| `_metastable_gas_inside_envelope` | Unhinted flashes inside the dome still return two-phase |

**Still open.**

- With 100 ppm water, PR and SRK choke flow is slower than on 8.0.0 (PR
  7 s → 31 s, SRK 6 s → 38 s).  Flashes near the dew point take 0.2–0.5 s.
  HEOS takes 2–6 s.
- HEOS flashes fail at scattered temperatures from 172 to 232 K for gases
  with water, on both versions.
- The Crane 4-21 gas (50 % hydrogen) has no envelope on 8.1.0.  The HEOS
  trace stops after 7 points (61 on 8.0.0), and the PR trace is rejected
  as implausible.  The test still passes, without hints.

### Viscosity choice and GERG-2008 (2026-12-03)

**HEOS spends most of its time on viscosity.**  For a six-part gas, one
CoolProp viscosity call takes 411 µs and the flash takes 52 µs.  In one
network solve, viscosity took 13.7 of 16.1 s.  So the network solver now
uses the LGE formula for hydrocarbon gas mixtures (`lge_is_valid`):

| Small HEOS network | CoolProp viscosity | LGE | Change in flow |
|---|---|---|---|
| `example_composition.csv` | 10.5 s | 1.1 s | 0.0003 % |
| Random gases, dry | 14.5–16.3 s | 1.7–2.0 s | up to 0.003 % |
| Random gases with water | 32–36 s | 15–17 s | up to 0.002 % |

LGE was 3.7 % low to 5.6 % high against HEOS viscosity for three dry gases
(50–2000 psi, 285–360 K).  Remembering repeated viscosity calls was not
added: 45 % repeat an earlier state, but LGE removes most of the cost.

**GERG2008 is now an option** (`eos="GERG2008"`, and in the GUI).  HEOS is
still the default.

| | HEOS | GERG2008 |
|---|---|---|
| Hinted flash and 6 properties | 27–57 µs | 22–41 µs |
| Failed flashes out of 342, no hints, gas with water | 6–18 | 0 |
| Slowest of those flashes | 0.5 s | 0.1 s |
| Small network, dry gas (both with LGE) | 1.1–2.0 s | 1.4–1.7 s |
| Small network, gas with water (both with LGE) | 15–17 s | 8–9 s |
| Envelope trace hung, 20 random dry gases | 8 | 9 |
| Envelope traced, 6 random gases with water | 0 | 0 |

- It matches HEOS within 0.03 % on density, 0.04 % on sound speed and
  0.12 % on heat capacity (50–2000 psi, 285–360 K).
- It covers 60–700 K and has no benzene.  It has no viscosity or heat
  conduction of its own, so LGE and a scratch HEOS state supply them.
- It spells names in lower case, and HEOS rejects 10 of them.
  `composition.component_names` fixes that.

**Failed hinted flashes** now raise `RuntimeError`, which callers catch.
Before, CoolProp's `ValueError` got through and crashed one GERG2008 choke
calculation.  The liquid hint fails at a few states just below the
cricondentherm on HEOS and GERG2008.  It never gave a wrong answer, so it
stays.

40. **[bug] `_build_phase_limits` could block for minutes on CoolProp 8.0.0 ✅ (2026-11-30).**
    - Two separate causes, each found by timing one query per process:
      - **Mixture `T_critical()`** took 2–36 s and almost always failed. On an 11-component injection gas with 147 ppm water it ran over 150 s. That caused the original ~10-min stall on that gas. Its envelope trace, with or without water, fails in 0.01 s. An earlier note that it hung was a measurement error: unflushed output was lost when the probe was killed.
      - **The HEOS envelope trace** never finished (> 60–120 s) on 7 of 20 random six-component pipeline gases (CLAUDE.md test ranges). It takes ≤ 0.2 s when it works.
    - Fix: each trace now runs in a child process (`phase_envelope_worker.py`) that is killed when its budget runs out. A HEOS state is traced on HEOS (2 s), then on Peng-Robinson (10 s) if HEOS fails. PR traced all 20 random gases in 0.5–0.6 s and agrees with HEOS to ~1.5 K on the cricondentherm and ~1 % on the cricondenbar. A PR or SRK state is traced on its own EOS first (10 s), then HEOS, so the hints match the EOS doing the flashes. SRK's lower dew branch sits ~6 % below HEOS's; PR's ~6 % above. Implausible traces are rejected, such as PR's 5-point envelope for a wet gas. The mixture critical point is no longer queried: above the cricondentherm the `supercritical` and `supercritical_gas` hints give identical densities (5–30 MPa, HEOS and PR). Pure fluids still get theirs.
    - When no envelope can be traced (water in the mixture is the usual cause), `_build_phase_limits` warns once per composition that flashes run unhinted (0.2–15 s each near the dew point).
    - Cache key `v2` → `v3|…|<trace order>|…` (`HEOS>PR`, `PR>HEOS` or `SRK>HEOS`), so stale all-None entries are re-traced. Each disk entry now records the backend that traced it.
    - Latent bug found along the way: `_dew_table` took any single envelope crossing for the bubble branch. Tracers often stop partway down the bubble branch: PR at 184 K for the self-test gas, HEOS at 186 K for `example_composition.csv`. Below that point the lone crossing is the *dew* pressure, so ordinary gas states were hinted **liquid**: a 1-bar gas at 155 K, or anything above 105 Pa at 141–186 K. The resulting liquid root stalled `_test_inverse_relief_from_junction`. Crossings are now classified by position along the polyline (before / after the cricondentherm). Below a truncated bubble branch, P_high is `inf`, so dense states are refused rather than liquid-hinted. Pure fluids get P_low = P_high = P_sat. Test: `_test_dew_table_branches`.
    - Remaining limits of a short trace (cryogenic only): below where the bubble branch stops (~185 K), dense states are refused instead of liquid-hinted. Below the coldest traced point (136 K for PR on the self-test gas, vs 70 K for HEOS), flashes run unhinted (~0.15 s each).
    - Tests: `_test_phase_limits_hang_guard` (HEOS timeout → PR; water warning; an SRK state traced on SRK). A first-time trace now costs ~2 s (child-process CoolProp import), or ~7 s when HEOS times out.

---

## 7. Physics review of `compressible_flow.py` (2026-11-15)

A read-through of the compressible layer against first principles. The pipe
ODEs (adiabatic and isothermal), the Heun corrector, the `compressible_K`
linearisation, the `compressible_changing_area_K` residuals and Jacobian,
`choked_mass_flux`'s stagnation reference, both closed forms in the choke
diagnostic and the LGE constants were re-derived and match the code.

### Fixed

24. **✅ Sharp-contraction K was rescaled the wrong way.**
    `contraction_sharp` quotes K on the downstream head, and the code
    converted with `(A_ds/A_us)²` instead of `(A_us/A_ds)²`. Every
    contraction loss was too small by β⁸. Both models now share one
    `_sharp_area_change_K` each. As a result, `test_Crane_4_21`'s choked
    rate moved from +12.4% to +5.9% against Crane. Covered by
    `test_sharp_contraction_loss` in [examples.py](examples.py).
25. **✅ `choked_mass_flux` could not run at or below the
    cricondentherm.** Its T floor is now `_single_phase_T_floor`, the top of
    the refused dew-table band at the pressure in question. Covered by
    `test_choke_below_cricondentherm` in [examples.py](examples.py) and
    `_test_inverse_orifice_below_cricondentherm` in
    [compressible_network.py](compressible_network.py).
26. **✅ Choke pre-screen and payload for constant-area fittings.**
    - `_choke_pre_screen` returns immediately when `A_throat >= fs.A`.
    - `Valve`, `Bend` and `Contraction_Expansion.dmdot_dT` report
      `_fanno_choke_mdot`, which includes the K loss, rather than the
      nozzle flux.
    - Supersonic-root capture is fixed with `_subsonic_twin_PT`.
    - Inverse brackets use `_subsonic_mdot_bound`.
    - `Bend.dmdot_dT` re-evaluates K(Re) at every trial.

    `test_dmdot_dT_choke_raises` checks that the flow passes at 0.98× the
    choke and fails at 1.05×.
27. **✅ `adiabatic_expansion_solver`** uses the full derivative (including
    the kinetic term) and raises on non-convergence.
28. **✅** The R7 diagnostic's low-Mach cutoff was lowered from 0.01 to
    1e-4; docstrings were refreshed.

### Open

29. **[gap, network] Kinetic energy is dropped at nodes.**
    - The junction energy balance in `Compressible_Network.solve` mixes
      static enthalpies (`walked_h_out`, `h_node`). With unequal areas or
      a flow split the error is Δ(v²/2)/Cp: ~0.2 K at 30 m/s, ~9 K at
      Mach 0.5.
    - An edge's inlet gets `_area_match` from the node area, but its
      walked outlet pressure is compared with the node pressure with no
      area conversion, so a node joining a 2" and a 4" pipe treats the
      two flow directions differently.
    - A source node with no `diameter=` is taken as static at the first
      component's area. For a vessel or header that overstates the
      stagnation pressure by ~6% at inlet Mach 0.3; give reservoir nodes
      a large diameter. A post-solve warning for a P-spec source with an
      inferred area and Mach above ~0.2 would be cheap.

30. **[decision] `_area_match` between components is lossless.** A 2"
    valve feeding a 4" pipe recovers pressure as an ideal diffuser,
    while the same step inside a `Line_Segment` profile carries the
    sharp-edge K (item 21). Either document it, or apply
    `_sharp_area_change_K` for component-to-component steps and keep
    node-to-component isentropic.

31. **[gap] Forward-walk choke of plain K fittings is still a generic
    failure.** Past its limit a plain valve / bend raises
    `RuntimeError("root solver did not converge")`, which `walk_edge`
    turns into the flat `_WALK_FAIL_P_PA` wall rather than the graded
    `ChokedFlowError` penalty. Only contractions and throats raise
    `ChokedFlowError` on the forward path.

32. **[gap, no source yet] Orifice and contraction choke area.**
    `Orifice` chokes at a fixed `Cd·A_bore`; a thin square-edged plate
    does not choke sharply because the vena contracta widens as the
    back-pressure falls, so its choked flow is probably under-predicted.
    `Contraction_Expansion` screens choke at the geometric downstream
    area with no vena contracta allowance. No openly accessible
    reference for the magnitude has been located yet.

39. **[bug] `choked_mass_flux` seed probe near the dew line gives a false
    choke (found 2026-11-29).**
    - **Symptom.** In the adiabatic case of `example_vessel_blowdown_liquid`
      ([examples.py](examples.py)), the orifice flow halves between two
      samples (0.0154 → 0.0075 kg/s at t ≈ 1020–1050 s). At the same step
      the reported choke-exit pressure jumps from 0.63·P to 0.94·P. The
      vessel pressure and temperature curves kink there.
    - **Reproduction.** Use the 1/8" orifice, `Cd_override=0.61`, in a 2"
      Sch 80 nozzle, with reservoir inlet area. The gas is the 92.9/7.1
      methane/ethane HEOS mix (T_cricondentherm = 207.8 K).
      `chain_mdot_for_outlet_P` returns 0.01521 kg/s, choked at 9.15 bar,
      from 14.50 bar / 208.2 K. From 14.22 bar / 207.2 K it returns
      0.00751 kg/s, "choked" at 13.40 bar. The result is the same for any
      `mdot_guess`.
    - **Cause.** The directed bracket walk seeds its first probe at
      `r* · P0`, with r* computed from the inlet's real-gas γ = cp/cv.
      Here that is 1.46, so r* = 0.518 and the probe is at 7.37 bar.
      - Near the dew line cp/cv overstates the isentropic exponent. The
        exponent that governs the choke is n = ρa²/P, which is 1.31 here
        (r* = 0.544).
      - At 7.37 bar the isentrope lies just below `_single_phase_T_floor`
        (175.1 K, the dew-table grid point plus margin), so
        `_T_at_P_along_isentrope` raises `TwoPhaseIsentropeError` from that
        seed evaluation.
      - That error escapes `choked_mass_flux` at every trial flow above
        ~0.0076 kg/s. `chain_mdot_for_outlet_P`'s feasibility bisection
        (`_fanno_choke_mdot`) then reads the failures as a choke.
      - The real throat, near 9 bar on the same isentrope, is
        single-phase. The vessel's own isentrope reaches the dew line only
        at 7.1 bar / 173 K.
    - **Impact.** The choked flow is under-predicted, here by about 2×,
      whenever the r*·P0 probe lands at or just below the single-phase
      floor while the true throat is above it: a cold gas below its
      cricondentherm, expanding toward the dew line. The adiabatic run's
      time to reach the two-phase stop is overstated (34.8 min). The
      pressure where it stops is not, because an adiabatic vessel follows
      one isentrope whatever the flow rate. Runs that stay well above the
      envelope are unaffected (the example's energy_balance and isothermal
      cases).
    - **Fix (proposed).**
      - Seed r* from n = ρa²/P instead of cp/cv. The speed of sound at the
        inlet is a free read.
      - Treat a `TwoPhaseIsentropeError` at a probe as "this P is out of
        scope" and walk upward toward P0, not out of the function. A Mach-1
        point above the floor is still a valid choke. Raise only if no
        sign change exists above the floor.
      - Add a regression test built from the reproduction above to
        `test_choke_below_cricondentherm` ([examples.py](examples.py)) or
        to the `transient.py` self-tests.

33. **✅** Line-number references in §1–§3 were replaced with function
    names.

---

## 8. Generic K-correlation `Fitting` (2026-11-22)

What changed:
- Added `Base_Fitting` / `incompressible.Fitting` / `compressible_flow.Fitting`, backed by the [fitting_correlations.py](fitting_correlations.py) registry.
- The registry covers Crane valves, bends, sharp and conical area changes, Crane tee legs, Hooper 2-K and Darby 3-K.
- Tees are modelled as two leg fittings beside a lossless junction. Each leg carries an assumed `branch_fraction`.
- The existing Bend, Valve, CheckValve, Contraction_Expansion and Orifice classes and their save-file kinds are unchanged.
- This first pass is headless only.

Follow-ups:

34. **[polish] GUI support.** *Mostly done (2026-11-23):*
    - The canvas has a **K-Fitting** node, and both single-fitting calculators have a "Correlation library" category.
    - Both use `KCorrelationEditor` in [gui/widgets/fitting_editors.py](gui/widgets/fitting_editors.py), whose form is generated from the registry.
    - **Still open:** the hand-built Crane valve and check-valve editor pages store only the resulting scalar K, so the correlation and its inputs are lost on save. Valves could move onto `KCorrelationEditor`. Check valves would need a sealing variant, because a generic `Fitting` never seals.

35. **[gap] Tee split consistency check.**
    - A leg's K uses the user-assumed `branch_fraction`, and nothing compares it with the solved split.
    - Cheap step: a post-solve warning when the solved `mdot` ratio of the two leg edges differs from the assumed fraction. This needs the two legs to be paired, for example through a shared tee id.
    - Fuller fix: an outer successive-substitution loop that updates the fraction and re-solves. Either option leaves the Newton residual untouched.

36. **[gap] Negative K is clamped to zero.**
    - Crane tee legs can give K < 0, a small momentum-transfer pressure gain.
    - `compressible_K`, `compressible_changing_area_K` and `compressible_dA` reject K < 0, so `Fitting.K_inlet()` clamps to 0 in both regimes.
    - Supporting negative K would mean revisiting the entropy-generation term in `compressible_changing_area_K` (e_loss < 0 lowers entropy), so the clamp is the deliberate choice for now. The warning reports the ignored gain in Pa.
    - Measured bounds on K_raw in combined-stream heads, over β ∈ [0.3, 1], angles of 30–90° and all splits:
      - diverging run: down to −0.07;
      - diverging branch: never negative;
      - converging branch: down to −0.92;
      - converging run: down to −17.6 (β = 0.3, branch share 0.98).
    - The converging-run case is a real jet-pump effect that the clamp discards entirely. It is the argument for proper negative-K support.

37. **[polish] Entrance / exit and other correlations.**
    - `entrance_*`, `exit_normal`, `contraction_round`, `diffuser_curved`, `helix` and `spiral` are not registered yet. Each is one `register_correlation` entry.
    - Entrances need a `reverse="exit_normal"` counterpart, plus a convention for the pipe diameter, because those functions take no diameter.

---

## 9. Transient vessel model (2026-11-24)

What changed:
- Added [transient.py](transient.py): lumped vessels and constant boundaries joined by quasi-steady chains of compressible components, with four thermal modes and a lumped wall. Also added [vessel_heat.py](vessel_heat.py) for the inside natural-convection coefficient. The design and validation are in [transient.md](transient.md).
- Added `chain_mdot_for_outlet_P` in [compressible_flow.py](compressible_flow.py), the shared pressure-driven chain solve. It handles a choke anywhere in the chain, and `walk_edge_inverse` now uses it.

Fixed alongside:

38. **[bug] Choked multi-component inverse edge returned zero flow ✅ (2026-11-24).**
    - A pressure-driven edge with more than one component (pipe + valve to atmosphere) raised "failed to bracket" in `_solve_mdot_for_outlet_P` whenever the back pressure was below the chain's choke-exit pressure. The edge then fell to the zero-flow penalty.
    - The same thing happened to a single `Orifice` (or throated valve) whose choked outlet would be supersonic. `compressible_dA` raised a plain `RuntimeError` there, and now raises `ChokedFlowError`.
    - Both now return the choked flow. Test: `_test_inverse_multi_component_choke`.

Follow-ups:

T1. **[gap] GUI workflow.** Start screen → composition → a new transient screen. It should reuse the chain editors from the network canvas and plot the results with pyqtgraph.

T2. **[gap] Pipe hold-up.** Split long `Line_Segment`s into lumped-capacitance volumes: internal vessels joined by resistive chains. That covers pipeline blowdown and line-pack with the same machinery. `run()` already warns when a chain's volume exceeds 10 % of a vessel's.

T3. **[gap] Vessels on a full network.** Vessels become time-varying P-spec nodes of a `Compressible_Network`, solved with warm starts at each right-hand-side evaluation.

T4. **[gap] Wall model.** 1-D transient conduction through the wall: thick walls (Biot > 0.1) and composite cylinders, as HydDown does. Also fire heat loads.

T5. **[gap] Valve ramps.** Fraction-open vs time. This is best done after the ISA-75 Cv valve model (R3).

T6. **[gap] Fast transients.** A 1-D distributed solver, finite volume or method of characteristics, for ruptures and short blowdowns where the chain's acoustic time is not small (`run()` warns).

T7. **[gap] Multiphase.**
    - Two-phase vessel: partial phase equilibrium, per [Andreasen & Stegelmann](https://chemrxiv.org/engage/chemrxiv/article-details/68e679b75dd091524f6ba7e3).
    - Homogeneous-equilibrium choked flow through the chain.
    - Then mechanistic pipe-flow regimes.
    - Today a vessel entering the envelope stops the run, and a chain exit inside it only warns.

T8. **[gap] Filling heat transfer.** Filling is mixed convection. [Woodfield et al. 2007](https://www.jstage.jst.go.jp/article/jtst/2/2/2_2_180/_article) give a correlation in Re and Ra; take its form and constants from the paper itself before coding it. Until then, filling uses natural convection and `run()` warns.

T9. **[polish] Stiff equalization tail.**
    - Near equalization the quasi-steady flow law makes the ODEs stiff.
    - RK23 then steps at the equalization time scale and oscillates. The linear band and enthalpy blend (`_LINEAR_DP_REL = 1e-2`, see [transient.md](transient.md)) keep the oscillation from mixing the vessels, but not completely.
    - Two adiabatic vessels left running for 2000 s past equalization drift by about 1.5 K, and the run takes about 100 s.
    - Proper fix: lock equalized nodes with an algebraic constraint. While |dP| is in the band, compute the flow that keeps dP/dt equal on both sides from the heat-transfer terms, instead of from the flow law; unlock when the drive returns.
    - Alternative: an implicit integrator. That needs a right-hand side that survives wild trial states (BDF, Radau and LSODA all hit negative mass or 37 K gas on the fill test).

T10. **[gap] Orientation-resolved inside coefficient on heads.**
    - **Today.** `h_inner="calc"` applies one correlation over the whole inside area. That area includes the curved heads, because `Vessel.cylinder` takes it from `fluids.TANK`. The check in [transient.md](transient.md) § "Inside heat-transfer coefficient" shows this is adequate when both heads face the gas. On a 1 m methane sphere, splitting the area by orientation moves the average h by less than 2 %: the unstable bottom head and the stable top head cancel.
    - **Proposal.** Split each head at a 45° slope:
      - steep band: vertical plate over its own height;
      - flat parts: horizontal plate ([`ht` `Nu_free_horizontal_plate`](https://ht.readthedocs.io/en/latest/ht.conv_free_immersed.html)), facing up or down, with stable or unstable chosen by the sign of T_w − T_gas;
      - Q_in = Σ h_i·A_i·(T_w − T_gas).
    - **Zone areas.** Take them from the head profile. By the 45° measure a 2:1 semi-elliptical head is 64 % flat and a hemispherical head 29 %.
    - **When it pays:**
      - a liquid level covering the bottom head: the gas then sees only the stable top head (low h) and the liquid surface (unstable, high h), and nothing guarantees they cancel;
      - zoned wall temperatures (with T4), for example the top-head metal temperature for a minimum design metal temperature check.
    - **Larger limitation, not addressed here:** gas stratification. Haque I1 measured 188 K at the bottom against 207 K at the top, which a single gas temperature cannot represent whatever h is.

---

## Cross-cutting themes

- **Choke and cavitation detection: current state.**
  - *Compressible fittings:* real-gas choke detection via
    `choked_mass_flux` (R1.5), and the internal-throat choke via
    `minimum_diameter` (R2).
  - *Pipes:* a predictive ideal-gas choke warning at segment entry (R7),
    and the friction-limited choke from `_fanno_choke_mdot`.
  - *Incompressible:* a three-regime cavitation gate on Valve and
    CheckValve (R5) and Orifice (R5b).
  - *Still reactive:* per-slice pipe choke (item 8), forward-walk choke of
    plain K fittings (item 31), and anything at network level (R4, the R5
    follow-on).
- **The network walk is the natural enforcement point** for both the
  cavitation checks and the negative-pressure floor (R4, R5 follow-on).
  Absolute pressures are known there, and it is the cleanest place to
  surface warnings to the GUI.
- **`FlowState` ✅** The compressible layer takes a `FlowState`, which
  bundles the AS at the static state, `mdot`, the local area, `z` and the
  phase limits. See [FlowState.md](FlowState.md) and CLAUDE.md. The same
  work fixed `choked_mass_flux`, which had used static h as stagnation h:
  it undercounted h0 by v²/2. Covered by `test_compressible_K_choke_roundtrip` in
  [examples.py](examples.py).
- **Check valves seal perfectly ✅ (2026-07-14).** The leaky sealing-K
  shadow was replaced by a complementarity condition passing exactly zero
  reverse flow. The incompressible solver uses a Fischer-Burmeister row;
  the compressible solver uses an `mdot / mdot_ref` row. See
  [network.md](network.md) § "Reverse-flow handling" and
  `_test_check_valve_sealed`. `parallel.py` is out of scope: a CV in a
  parallel branch acts as a plain K fitting.
