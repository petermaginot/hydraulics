# Improvements

A consolidated punch list from a review of the
compressible and incompressible hydraulics core. Organized by component, with
each item flagged as a **bug** (wrong answer in some regime), **gap** (missing
feature with real engineering consequence), or **polish** (cost / clarity / UX).
Priorities reflect engineering risk for realistic use cases (high-dP gas
service, cavitating liquid service, near-choke pipe flow), not implementation
effort.

---

## 1. Compressible valves: `compressible_K` and `Valve.dP_dT`

Files: [compressible_flow.py:1135-1242](compressible_flow.py#L1135-L1242),
[compressible_flow.py:378-436](compressible_flow.py#L378-L436),
[compressible_flow.py:474-541](compressible_flow.py#L474-L541).

### Core problem

`compressible_K` is a first-order Taylor expansion: every coefficient
(rho, v, Cp, partial derivatives) is evaluated at the **inlet** and the
resulting linear dP/drho relationship is applied over a *finite* step. The
docstring admits this ("fluid properties are roughly constant across the
fitting"). For a 50% pressure drop, none of those properties are roughly
constant — density nearly halves, velocity nearly doubles, the acceleration
feedback in the denominator strengthens nonlinearly as the gas expands.

### Specific issues

1. **[bug, high-dP]** The acceleration feedback term
   `1 - v^2*(drho/dP)_H / [1 - (v^2/rho)*(drho/dH)_P]` captures the runaway
   "expand -> speed up -> drop more P -> expand more" loop. Linearizing it at
   inlet conditions systematically *under-predicts* |dP| at high dP/P_1.

2. **[bug, choke detection]** The outlet Mach check ([compressible_flow.py:1238-1242](compressible_flow.py#L1238-L1242)) tests the body outlet, not the
   vena contracta inside the trim. Real valves choke at the vena contracta
   when the body outlet is still comfortably subsonic. ISA-75.01 / IEC-60534
   handles this with the `x_T` (terminal pressure-drop ratio) factor; we have
   no analogue. A control valve at 50% dP is almost certainly internally
   choked even when our Ma_out comes back ~0.4.

3. **[bug, dT accuracy]** The flow-work term uses `(1/rho_in)*dP` ([compressible_flow.py:1220](compressible_flow.py#L1220)). The correct integral is
   integral of dP/rho along the process. For a 50% expansion, mean 1/rho is
   ~1.5x inlet, so the JT cooling contribution is under-estimated by 30-50%.
   The one-step Newton correction at lines 1227-1234 polishes T_out *at the
   wrong P_out* and cannot fix P_out itself.

4. **[bug, entropy linearization]** Entropy generation is linearized at T_in.
   Compare to `compressible_changing_area_K` ([compressible_flow.py:1108](compressible_flow.py#L1108)) which uses T_avg. The author already knew this
   mattered.

5. **[bug, denominator singularity]** No guard on the `inner` term or the outer
   `1 - v^2*(drho/dP)_H/inner` going through zero. Both reflect the
   area-Mach singularity algebraically. At high Mach the function can return
   arbitrarily large |dP| from a near-zero denominator with no warning.

6. **[gap, K-factor validity]** K is referenced to inlet velocity head.
   Standard valve K correlations (Crane, Hooper, Idelchik) are calibrated
   against *incompressible* test data assuming rho*v^2 roughly constant
   across the fitting. Re-using the same K at high-dP gas service without an
   expansion-factor Y correction is precisely what the ISA / IEC valve-sizing
   standards exist to fix. Even with perfect numerics, the input model is
   wrong for the regime.

7. **[bug, propagation]** `CheckValve.dP_dT` ([compressible_flow.py:535-541](compressible_flow.py#L535-L541)) inherits all of the above for forward flow.

### Recommendations (ordered)

- **R1 [cheap fix] ✅ DONE.** In `compressible_K`, after computing the linearized dP,
  test |dP|/P_in > ~5-10% or denominator < ~0.5. If either, fall back to
  `compressible_changing_area_K` with A_in = A_out. The valve / check-valve
  `dP_dT` then becomes regime-aware automatically.

  *Implemented:* `compressible_K` now accepts a `dPmax` parameter (default 0.05).
  After computing the linearized `dP`, if `abs(dP)/P_in > dPmax` or
  `denominator < 0.5`, execution delegates to `compressible_changing_area_K`
  with `A_in = A_out = flow_area`. A sign bug in the original condition
  (`dP/P_in > dPmax` — always False for negative dP) was also fixed to
  `abs(dP)/P_in > dPmax`. Covered by `test_K()` in `examples.py`.

  *Subsequent fix (review of R1):* an initial refactor of the dP denominator
  was algebraically wrong — it dropped a term and put the Fanno singularity
  at Ma = 1/sqrt(gamma) (~0.85 for air) instead of Ma = 1. Restored the
  correct two-line form (`inner`/`denominator`). Items 1, 3, 4, 5, 7 below
  are now substantially mitigated by the R1 fallback: at high dP the
  rigorous `compressible_changing_area_K` is invoked, which uses T_avg in
  the entropy balance and a coupled (P, T) root-find that avoids the
  inlet-property linearization.

- **R1.5 [✅ DONE].** Real-gas choked-flow detection via `choked_mass_flux`
  isentropic march with mixture-safe (P,T)+entropy-root EOS
  updates). Both `compressible_K` and `compressible_changing_area_K` now
  carry a cheap ideal-gas `G_max` pre-screen; above the threshold the
  march runs, and a dedicated `ChokedFlowError(RuntimeError)` is raised when 
  `mdot > mdot_choked`. `_NoChokeBracketError` (sentinel) is
  raised when the grid scan finds no Mach=1 — caught and treated as "not
  choked" by the pre-screens; genuine CoolProp / numerical failures
  propagate. Substantially addresses item 5 (the denominator singularity
  is now caught before being evaluated). **Stage-1 caveat closed** by R2
  below: `Valve` / `CheckValve` now accept `minimum_diameter` and route
  it to `compressible_K(A_throat=...)`, which screens the trim throat
  with recovery to the body area.

- **R2 [✅ DONE for geometric throat; F_L recovery still open].** Added
  `minimum_diameter` (geometric throat) on `Base_Valve` / `Base_CheckValve`.
  When supplied, it flows through `Valve.dP_dT` / `CheckValve.dP_dT`
  into `compressible_K` as a new `A_throat=` kwarg.  The throat-area
  choke pre-screen is hoisted above the dP linearization so it fires
  regardless of whether the fast (linearized) or slow
  (`compressible_changing_area_K`) branch runs; `A_outlet` is set to
  the body area so post-throat recovery is modelled.  At construction,
  the implied `Cd_eff = (Di/D_min)^2 / sqrt(K)` is computed and a
  `UserWarning` fires if it falls outside [0.3, 1.05] (impossible
  throat at high end, F_L < 1 territory at low end).  Covered by
  `test_valve_minimum_diameter_choke` in
  [textbook_test_functions.py](textbook_test_functions.py): for a
  methane-rich mixture at 20 bar / 300 K with `D_pipe = 2"`,
  `D_min = 1"`, `K = 20`, `mdot = 4.5 kg/s`, the `minimum_diameter`-aware
  valve raises `ChokedFlowError` at the trim (~1.94 kg/s clamp) while
  the legacy pipe-area-only screen lets the flow pass silently.  **Open
  follow-on**: the geometric throat alone cannot model strong
  downstream pressure recovery (low `F_L`).  R3 (ISA-75.01 / IEC-60534
  with explicit `x_T` or `F_L`) remains the next refinement.

- **R2.5 [partial — `compressible_dA` landed].** New
  [`compressible_dA(fs, A_throat, K, A2, P2)`](compressible_flow.py) — a
  single-entry-point constriction solver that splits the process into an
  isentropic acceleration from inlet to throat (`compressible_changing_area_K(K=0)`)
  followed by a K-dissipative recovery from throat to outlet area
  (`compressible_changing_area_K(e_loss=0.5·K·v_in²)`). The entropy balance on
  the recovery step uses the throat-to-outlet average temperature rather than
  the inlet-to-outlet average, which is more faithful to real geometry since
  most of the entropy generation lives in the post-vena-contracta turbulence.
  Two operating modes:

    - *Mode 1 — dictate `mdot`, solve for `P2`.* Mirrors the existing `dP_dT`
      calling convention.
    - *Mode 2 — dictate `P2`, solve for `mdot`.* Was previously a known gap
      (not yet on this list); now implemented. Runs `choked_mass_flux` to
      bound the answer, computes `P2_choked` via the same two-stage march,
      then either clamps to `mdot_choked` with adiabatic expansion to `P2`
      (`adiabatic_expansion_solver` helper) when `P2 < P2_choked`, or runs a
      1-D `brentq` on `mdot` for the subsonic case. Supersonic outlets on the
      choked branch raise `RuntimeError` (the same supersonic guard already
      present in `compressible_changing_area_K`).

  Substantially mitigates items 1, 3, 4 from §1 for any caller that switches
  from `compressible_K` to `compressible_dA` — properties are taken at the
  *throat*, not the inlet, for the dissipative leg, and the recovery step
  uses the rigorous coupled (P, T) solve. Covered by `test_compressible_dA`
  in [examples.py](examples.py).

  **Open follow-ons:**

    - **R2.6 [✅ DONE].** Switched `Valve.dP_dT` and `Orifice.dP_dT` off
      `compressible_K` / `compressible_orifice` so the production paths
      get the throat-then-recovery split for free.
      **Orifice**: `Orifice.dP_dT` resolves Cd (RHG or `Cd_override`),
      converts to K via `fluids.flow_meter.discharge_coefficient_to_K`, and
      calls `compressible_dA(fs, Cd*A_bore, K=K, A2=A_pipe)`. `compressible_orifice`
      is kept as a legacy function with a note. The K is flow-dependent (RHG
      depends on Re), so it is computed at call time rather than as a static
      property.
      **Valve / CheckValve**: both `Valve.dP_dT` and the forward-flow
      branch of `CheckValve.dP_dT` now dispatch on whether the trim
      carries a geometric constriction.  When `minimum_diameter` is
      `None` or equal to `Di` (no constriction), they delegate to
      `compressible_changing_area_K(fs, A_pipe, K=self.K)` — the
      rigorous coupled (P, T) solve with T_avg entropy balance is
      always used, replacing the inlet-property linearization in
      `compressible_K`.  When `minimum_diameter < Di`, they delegate to
      `compressible_dA(fs, A_throat, K=self.K, A2=A_pipe)` so the
      isentropic acceleration to the throat is separated from the
      K-dissipative recovery to the pipe.  Items 1, 3, 4 from §1 are
      now silently fixed on every valve call rather than only when the
      `dPmax`/denominator gate trips inside `compressible_K`.  The
      `CheckValve` reverse-flow (sealing K) short-circuit is unchanged.
      Covered by `test_valve_minimum_diameter_choke` in
      [textbook_test_functions.py](textbook_test_functions.py) and
      `test_K` in [examples.py](examples.py).
    - **R2.7 [✅ DONE — component-level `dmdot_dT` and network wiring
      both landed].** Every compressible component class now carries a
      `dmdot_dT(fs, P2)` inverse-solve method that mirrors the contract
      of `dP_dT` but takes the downstream pressure as input and mutates
      `fs` to the converged outlet state (with `fs.mdot` holding the
      solved value).  `Compressible_Network.solve` auto-detects edges
      whose downstream node is P-spec and dispatches them through an
      inverse walker (`walk_edge_inverse`) that swaps the standard
      `(walked_P - P_outlet)/P_ref` pipe residual for the local
      `(mdot - mdot_solved)/mdot_ref` form.  Implementation summary:

      The brentq-with-retreat machinery that originally lived inside
      `compressible_dA`'s Mode 2 non-choked branch was extracted into a
      shared private helper, `_solve_mdot_for_outlet_P(fs, P2,
      forward_at_mdot, mdot_choked, ...)`, in
      [compressible_flow.py](compressible_flow.py).  Each component's
      `dmdot_dT` builds an appropriate forward closure and delegates;
      `compressible_dA`'s Mode 2 was refactored to call the same helper
      (no behavior change — `test_compressible_dA` passes byte-identical).

      Per-class dispatch:

        * `Orifice.dmdot_dT`: Cd<->mdot fixed point (Cd from RHG depends
          on Re depends on mdot) wrapping `compressible_dA(..., P2=P2)`.
          Typically converges in 2-3 outer iterations; warns on
          non-convergence at iteration cap.  With `Cd_override` set,
          collapses to a single direct call.
        * `Valve.dmdot_dT` and `CheckValve.dmdot_dT` (forward flow):
          mirror the forward dispatch on `minimum_diameter`.  With a
          throat, forwards directly to `compressible_dA(..., P2=P2)`.
          Without a throat, drives `compressible_changing_area_K(fs,
          A_pipe, K)` via the shared helper.  `CheckValve` on the
          sealing-K shadow raises `ValueError` (the inverse is
          undefined: a sealed valve passes no flow at any P2).
        * `Bend.dmdot_dT`: K(Re)<->mdot fixed point wrapping
          `compressible_K(fs, K)` (Re depends only logarithmically on
          mdot via the friction-factor correlation, so 2-3 outer
          iterations suffice).
        * `Contraction_Expansion.dmdot_dT`: contraction direction uses a
          single helper drive of `compressible_changing_area_K(fs, A_DS,
          K)` (K is geometry-only).  Expansion direction raises
          `NotImplementedError` — for a sharp diffuser the kinetic-energy
          recovery typically dominates K-loss so P_out > P_in,
          reversing the residual sign convention the shared helper
          assumes; the use case (relief discharge to fixed downstream
          pressure) is invariably a constriction, so this was deferred.
        * `Line_Segment.dmdot_dT`: forward closure restores fs.AS, fs.A,
          and fs.z to the inlet snapshot on each call, then re-runs the
          full `dP_dT` slice loop.  Choke bound uses the ideal-gas G_max
          times the minimum profile area; the helper's retreat loop
          discovers the real-gas Fanno choke that friction induces well
          below the isentropic bound.  Returns `profile_points` from the
          final converged solve, matching the forward sibling.  **Update:**
          on the bracket-failure (choked) branch the `ChokedFlowError`
          payload is now the *true Fanno choke* — located by the new
          `_fanno_choke_mdot`, which bisects the forward-solve feasibility
          boundary (the largest mdot the segment passes before its
          `Ma ≥ 0.98` reactive gate fires) — rather than the looser
          `choked_mass_flux` isentropic-nozzle bound at the minimum profile
          area, which ignores wall friction and overstates a pipe's choke.
          The network's single-`Line_Segment`-edge inverse clamp inherits
          the corrected value automatically.  The
          per-iteration ideal-gas Fanno diagnostic is suppressed during
          the inverse drive (it would otherwise fire dozens of times
          with slightly different cumulative integrals, defeating
          Python's dedupe).

      Failure mode across the suite: when the residual bracket cannot
      be established subsonically, components raise `ChokedFlowError`
      with `mdot_choked` populated — directly usable by the planned
      network-solver clamp (R3.5).  Helper widens its retreat-catch to
      include `ValueError` since CoolProp's internal Brent raises that
      class when constant-area K-loss inversion is pushed past the
      Fanno choke.

      Covered by three new tests in [examples.py](examples.py):
      `test_dmdot_dT_roundtrip` (every component recovers its forward
      mdot to <5e-3 relative error; observed errors range 1e-7 for
      constricted Valve to 2e-5 for Line_Segment),
      `test_dmdot_dT_choke_raises` (Plain Valve and Bend both raise
      `ChokedFlowError` with mdot_choked populated when P2 = 1 kPa
      against 100 psi inlet), and `test_orifice_dmdot_dT_vs_dA`
      (regression guard that the Cd fixed point reaches the same answer
      as a direct `compressible_dA` Mode 2 call when `Cd_override`
      eliminates the fixed point — observed drift 0 to machine
      precision).

      **Network-level wiring (`Compressible_Network.solve`).**
      Auto-detection is one line at the top of `solve()`:
      `inverse_of = [self._nodes[e.to_node].P_spec_Pa is not None for e
      in self._edges]`.  The residual function consults `inverse_of[e_idx]`
      twice -- once when choosing between `walk_edge` (forward) and
      `walk_edge_inverse`, and once when assembling the pipe-equation
      residual (`mdot - mdot_solved` for inverse edges, `walked_P -
      P_outlet` for forward).  Mass and energy balances are untouched
      -- they consume the unknown-vector `mdot[e_idx]` and the
      `walked_h_out[e_idx]` populated by both walkers.

      `walk_edge_inverse` itself dispatches on edge shape:

        * **Single-component edge** (the common relief-valve case):
          delegates directly to `component.dmdot_dT(fs, P2=P_target)`.
          This is essential for correctness on components with internal
          throats (Orifice, Valve / CheckValve with `minimum_diameter`):
          the component knows its own throat geometry and routes through
          `compressible_dA` Mode 2's exact bracketing.  An earlier
          implementation that did its own brentq with
          `mdot_choked = G_max * A_min` over component inlet areas
          consistently failed to bracket on constricted Valves and
          Orifices (throat is much smaller than the inlet area), then
          fell through to a penalty `mdot_solved = 0` which LM accepted
          as a trivial solution on single-edge two-P-spec networks.
        * **Multi-component edge**: builds a forward closure that walks
          the entire chain and drives mdot via the shared
          `_solve_mdot_for_outlet_P` helper.  Choke bound uses the cheap
          `_ideal_gas_G_max * A_min` estimate; the helper's retreat
          loop handles overestimates.
        * **Sealed CV on the edge** (highest priority): returns the
          clamped sealed-state outlet and `sealed=True`, identical to
          the forward `walk_edge` sealed-CV path.  The residual
          dispatcher then uses the sealed-edge `mdot / mdot_ref`
          residual rather than the inverse form.
        * **Reverse-flow trial** (`mdot_trial < 0`): not supported on
          inverse edges; returns `mdot_solved = 0` (driving the
          inverse residual toward zero, away from negative territory)
          plus a once-per-solve UserWarning via `_warn_once`.  Relief
          valves are physically forward-only so this is sufficient for
          the canonical use case.
        * **`P_target >= P_in_trial`** (transient infeasibility during
          LM): subsonic flow cannot reduce pressure to that target;
          returns `mdot_solved = 0` plus a once-per-solve UserWarning.
          This guard ignores elevation head, so edges with a downhill
          leg are never dispatched inverse-mode (see network.md,
          "Pressure-driven (inverse-mode) edge dispatch").
        * **ChokedFlowError from `component.dmdot_dT` or the inner
          brentq**: clamps `mdot_solved = exc.mdot_choked`, leaves AS at
          the choked outlet state, returns normally.  The Newton then
          drives `mdot[e_idx]` to the choke value.  This addresses
          R3.5's intent (consume `ChokedFlowError.mdot_choked` to clamp
          the solver) on the inverse path; the forward `walk_edge`
          ChokedFlowError handler still uses its own penalty-pressure
          smoothing, since the forward residual form doesn't have a
          natural place to consume the mdot value.

      **LM finite-difference step.**  When any edge is inverse-mode,
      `solve()` passes `diff_step=1e-5` to `least_squares` (vs the
      default `sqrt(machine_eps) ~ 1.5e-8`).  The cheap brentq tolerance
      inside `walk_edge_inverse` (`xtol_factor=1e-8`) has a noise floor
      that swamps the FD signal at the default step size, stalling LM
      on a non-zero residual.  1e-5 sits well above the brentq noise
      floor with negligible truncation-error penalty.  Forward-only
      networks keep the default step.

      **Energy-balance guard at P-spec outlets.**  An LM trial that
      flips an edge's mdot temporarily negative drives the implicit
      `Q_ext_eff` at a connected P-spec outlet positive (apparent
      "supply" into the network).  Previously the energy-balance loop
      read `node.T_spec_K` to evaluate the supply enthalpy, which crashes
      with `TypeError` on a P-spec-only outlet.  Fixed: the supply
      branch now `pass`-es when `T_spec_K is None`, treating that
      transient configuration as zero supply contribution so LM can
      step away.  At the converged solution the branch never fires
      (real outlets always have `Q_ext_eff < 0`).

      **Choke pre-screen optimization (the perf big win).**  The
      compressible kernels (`compressible_changing_area_K`,
      `compressible_K`) each run a `_choke_pre_screen` that calls
      `choked_mass_flux` -- a real-gas isentropic march that costs
      ~150-200 ms per call on HEOS mixtures (~80 CoolProp PT updates
      grid-scanning an isentrope).  This pre-screen is necessary for
      safety on arbitrary mdot inputs but is redundant inside any
      brentq driver that has already capped `mdot_hi ≤ 0.95 * mdot_choked`
      from a prior choke determination.  Both kernels now accept a
      `skip_choke_check=False` parameter; the brentq closures inside
      `compressible_dA` Mode 2, `Valve.dmdot_dT`, `Bend.dmdot_dT`, and
      `Contraction_Expansion.dmdot_dT` all pass `True`.  In tandem,
      Valve/Bend/Contraction_Expansion `dmdot_dT` switched from the
      expensive real-gas `choked_mass_flux` to a cheap
      `_ideal_gas_G_max * A` for the brentq upper bound (the
      real-gas call is now deferred to the bracket-failure branch
      where the structured `ChokedFlowError` payload is needed).
      Combined effect on a methane-mix benchmark (100 → 90 psi,
      `examples.py`'s `benchmark_dmdot_dT()`):

        * `Valve.dmdot_dT` (plain): 1697 ms → 11 ms (~150x)
        * `Bend.dmdot_dT`: 2922 ms → 18 ms (~160x)
        * Single-edge inverse network solve:
            - Valve plain:        22.2 s → 3.7 s (6.0x)
            - Bend:               12.6 s → 3.3 s (3.8x)
            - Line_Segment 200ft:  9.5 s → 8.9 s (1.1x)
            - Valve constricted:  28.0 s (wrong mdot) → 8.6 s (correct)
            - Orifice:            33.2 s (wrong mdot) → 10.7 s (correct)

      Constricted-throat components (Orifice, constricted Valve) still
      pay ~500-770 ms per forward `dP_dT` because `compressible_dA`
      Mode 1 retains its own upfront `choked_mass_flux` call -- that
      one is load-bearing (used both for the brentq bound and for the
      `P2_choked` branch decision).  Splitting Mode 2's choke logic to
      defer the real-gas call would remove the remaining bottleneck
      but is a deeper restructure.

      **Coverage.**  Three new tests in
      [examples.py](examples.py) at the component level:
      `test_dmdot_dT_roundtrip`, `test_dmdot_dT_choke_raises`,
      `test_orifice_dmdot_dT_vs_dA`.  Three at the network level in
      [compressible_network.py](compressible_network.py):
      `_test_inverse_single_relief_valve`,
      `_test_inverse_relief_from_junction`,
      `_test_inverse_choked_relief`.  All five pre-existing
      network self-tests
      (`_test_single_segment_forward`, `_test_parallel_two_branches`,
      `_test_mixing_junction`, `_test_orifice_subsonic`,
      `_test_orifice_choke`) still pass -- the kernel signature
      additions (`skip_choke_check`) default to the original behavior
      and the energy-balance guard only changes behavior on the
      previously-crashing path.

      **Limitations / known issues.**

        * No opt-out kwarg.  Auto-detection is hard-coded; if a user
          needs an edge with a P-spec downstream to run in forward
          mode anyway (e.g. for diagnostic comparison), they would need
          to patch `inverse_of` manually.  Add `force_forward_edges=[...]`
          to `solve()` if this comes up.
        * Reverse-flow on inverse edges is not modeled.  The penalty
          mdot pushes LM back toward positive flow; an edge that
          legitimately needs to reverse cannot be inverse-mode.  Use
          the forward path (downstream junction instead of P-spec) for
          those edges.
        * `Contraction_Expansion.dmdot_dT` raises `NotImplementedError`
          on the expansion direction (kinetic recovery typically
          dominates K-loss so the residual sign reverses).  An inverse
          edge containing only an expansion would crash.

- **R2.8 [✅ DONE — kernel flash-count reduction].** Cut the EOS-flash
  count of `compressible_changing_area_K` (the kernel every component
  routes through) from ~7-16 to ~2-3 per call, and of the
  `choked_mass_flux` march from ~150 to ~90 per call.  Three changes:

    * **Damped Newton replaces unconditional `scipy.optimize.root(hybr)`.**
      The 2x2 (P, T) system is now driven by a hand-rolled damped Newton
      using the existing analytic Jacobian (partials cached by each
      residual flash, ~1 us).  Each iteration costs exactly one PT flash;
      termination is on scaled residuals < 1e-9 *or* a relative Newton
      step < 1e-9 (the step test catches the K=0 case where the entropy
      residual bottoms out at the double-precision noise floor of
      `AS.smass()`).  Both sit far below the network FD noise floor
      (`diff_step=1e-5`).  Convergence leaves `fs.AS` at the solution, so
      the old redundant final `_safe_flowstate_update_PT` flash is gone
      too.  Per-coordinate trust region (P within a factor of ~2, T above
      0.3*T_in) keeps a bad step from pushing CoolProp into an
      unevaluable state; on any CoolProp failure mid-walk or
      non-convergence at 10 iterations, the solve restarts with hybr
      *from the original guess* — exactly what the old implementation
      always did — so robustness is unchanged.  (An earlier draft fell
      back from the last Newton iterate; that corrupted hybr's start
      point on the sonic-throat recovery path in `compressible_dA` and
      crashed three examples.py tests with negative-pressure flashes.)
    * **Initial-guess physics fix.**  The old K-correction
      `T0 += e_loss/Cp` was wrong: for adiabatic constant-area flow the
      dissipation does not raise T_out (it is already inside the
      conserved stagnation enthalpy; for an ideal gas dT -> 0 as
      dP -> -rho*e_loss).  The guess now uses the linearized
      constant-area forms from `compressible_K`'s derivation (inlet
      partials, zero extra flashes): `dP_K = -e_loss*rho/denom` with the
      acceleration-feedback denominator, `dT_K = (e_loss +
      (1/rho - (dH/dP)_T)*dP_K)/Cp`.  When the denominator falls below
      0.25 (Ma -> 1, e.g. subsonic recovery from a sonic throat) the
      linearization over-shoots, so the historical crude correction is
      kept there.  `Cp_in` and the guess partials are read before the
      choke pre-screen mutates AS (removes a silent ordering dependency).
    * **`choked_mass_flux` directed bracketing + two-tier tolerance.**
      The Mach=1 bracket scan is seeded at the critical pressure ratio
      `(2/(gamma+1))^(gamma/(gamma-1))` (real-gas gamma = cp/cv at the
      inlet, clamped to [1.01, 3.0] against the near-critical cp spike)
      and walks geometrically (factor 1.25) in the direction the first
      sign indicates — 2-5 evaluations vs ~8-10 for the historical
      top-down 40-point log grid, which is retained as a fallback for
      non-monotonic isentropes.  The scan runs the inner
      `_T_at_P_along_isentrope` at a loosened 1e-2 K tolerance (sign
      detection doesn't need micro-Kelvin roots); the final brentq
      polish keeps the tight 1e-6 K default, so the returned throat
      state moves only within the pre-existing brentq xtol
      (~1e-5 relative).  `_ideal_gas_G_max` also switched to the
      real-gas gamma (clamped) per review.

  Measured (example_composition mix, 100 psi / 150 F, scratch counter on
  `_safe_update_PT`): plain K=5 fitting 7 -> 3 flashes, `_area_match`
  +0.1% boundary 6 -> 2, K=20 8 -> 3, choke march 154 -> 87,
  `compressible_dA` Mode 1 287 -> 169, Mode 2 295 -> 138.  Converged
  P_out/T_out unchanged to <= 1e-4 Pa / 1e-6 K on the kernel cases.
  `examples.py`'s `benchmark_dmdot_dT()` single-edge inverse network solves: Valve
  constricted 8.6 s -> 3.1 s, Orifice 10.7 s -> 2.8 s, Valve plain
  3.7 s -> 2.8 s, Line_Segment 200 ft 8.9 s -> 7.8 s.  The "constricted
  components pay ~500-770 ms per forward dP_dT" bottleneck noted under
  R2.7 is also gone (the Mode 1 march now costs ~60% of its old flash
  count and the kernels behind it converge in 1-3 flashes).

  **Deferred (out of scope, revisit if marches still dominate
  profiles):** caching a real-gas correction ratio
  `mdot_choked / (G_max_ideal*A)` on the FlowState to skip repeated
  marches across network LM iterations (cache invalidation is tricky:
  inlet P/T change on every LM trial); and a 1-D P-solve along the
  exact isentrope for the K=0 kernel case (the inner T-root-solve
  flashes more than the 2-D Newton saves).

- **R3 [larger].** Switch the valve component to an ISA-75.01 / IEC-60534-2-1
  sizing model parameterized by Cv (or Kv) and x_T, with explicit choked-flow
  branch. Cv / Kv are already accepted per recent commits; the data is there.
  `compressible_dA`'s two-stage structure is the natural place to host the
  expansion-factor `Y` correction once `x_T` is wired in.

- **R3.5 [partial — inverse-path covered by R2.7; forward path open].**
  Have `compressible_network.walk_edge` catch `ChokedFlowError`
  specifically and consume `mdot_choked` from the exception to clamp
  the solver's `dmdot` step.

  *Inverse-path status:* `walk_edge_inverse` already consumes the
  payload -- on `ChokedFlowError` it sets `mdot_solved = exc.mdot_choked`
  and the `(mdot - mdot_choked)/mdot_ref` residual drives the Newton
  to the clamp value in one step.

  *Forward-path status (still open):* `walk_edge` catches
  `ChokedFlowError` but only to compute a smoothed penalty-pressure
  (`(mdot_choked / abs_mdot)**2 * exc.P_outlet`) that gives LM a
  monotonic gradient back toward subsonic.  The `mdot_choked` value
  itself is discarded.  A more targeted retreat that snaps `mdot[e_idx]`
  to `0.99 * exc.mdot_choked` in the next residual call would converge
  in fewer LM iterations.

---

## 2. Incompressible valves: cavitation handling

Files: [incompressible.py:412-486](incompressible.py#L412-L486),
[incompressible.py:75-119](incompressible.py#L75-L119),
[network.py:1340-1363](network.py#L1340-L1363).

### Core problem

The current `Valve.dP()` is end-to-end lumped via K-factor on pipe velocity
head. It cannot see the vena contracta where actual cavitation occurs.
`Incompressible_Fluid` stores only density and viscosity — no vapor pressure.
So today there is neither a way to detect cavitation nor anything to compare
against if a check were added. The following reference will be useful: (https://www.osti.gov/biblio/10155405)

### Three regimes worth distinguishing

Lumping them produces warnings that either fire too often or miss flashing
entirely:

1. **Flashing across the valve** (P_out < P_v): downstream is two-phase, model
   invalid. Should be a hard error.

2. **Choked cavitating flow**: dP_actual >= F_L^2 * (P_1 - F_F * P_v) with
   F_F approx 0.96 - 0.28*sqrt(P_v / P_c). Vena contracta pressure has
   reached P_v; further dP does not increase mass flow. The Newton-iteration
   in the network solver is being lied to about dQ/dP. Warn loudly and
   probably refuse the working point.

3. **Incipient / damaging cavitation**: sigma = (P_1 - P_v) / |dP| below
   ~1/F_L^2 but not yet choked. Bubbles form and collapse downstream,
   eroding the trim. Hydraulics still valid; equipment being destroyed. Warn.

### Recommendations (staged)

- **R4 [tier 1, cheapest, no API change].** In the network walk, check after
  each component that P_out is above a configurable floor (default 0 Pa
  absolute). Warn or raise (configurable). Catches negative absolute
  pressures and "user gave invalid inputs" cases that currently slip through
  silently. Does *not* catch cavitation specifically but catches the bug
  class you are worried about.

- **R5 [tier 2, cavitation check ✅ DONE — component-level; network surfacing
  still open].** New optional constructor args landed:
  - `Incompressible_Fluid(..., vapor_pressure=None, critical_pressure=None)`
    — `vapor_pressure_si` already existed; `critical_pressure_si` is the
    new slot, consumed only by the `F_F` factor in the choked threshold.
  - `Base_Valve(..., F_L=None)` and `Base_CheckValve(..., F_L=None)` in
    [component_classes.py](component_classes.py), validated to `(0, 1]`,
    round-tripped through `to_dict` / `from_dict`. The compressible side
    ignores `F_L` (it uses `minimum_diameter` for sonic choke); only the
    incompressible Valve / CheckValve read it.

  Implementation: shared module-level helper
  `_valve_cavitation_check(component, fluid, P_inlet, dP_perm)` in
  [incompressible.py](incompressible.py) runs the three-regime gate
  (flashing → `RuntimeError`, choked-cavitating → `RuntimeError`,
  incipient → `UserWarning`) when `F_L`, `vapor_pressure_si`, and
  `P_inlet` are all present. Silent no-op otherwise so existing call
  sites continue to behave identically. `Valve.dP` and `CheckValve.dP`
  gained an optional `P_inlet=None` kwarg (mirroring `Orifice.dP`) so
  the check can fire on the forward path; `Valve.dmdot` and
  `CheckValve.dmdot` (see R5.5) pass `P_inlet` automatically since they
  have it natively.

  `F_F = 0.96 - 0.28 * sqrt(Pv/Pc)` when `critical_pressure_si` is
  supplied; falls back to `F_F = 0.96` (the low-`Pv/Pc` asymptote)
  otherwise. The fallback is conservative — it yields a slightly higher
  choked-cavitation threshold than the true value, so spurious
  early-trips are not introduced when `Pc` is unknown.

  Reference: [LANL valve cavitation review](https://www.osti.gov/biblio/10155405),
  page 13 and following.

  Coverage: `test_incompressible_valve_cavitation` in
  [examples.py](examples.py) exercises the silent path (F_L=None),
  flashing, choked-cavitating, incipient warning, the `CheckValve`
  mirror, and round-trip preservation when F_L is set in the
  non-cavitating regime.

  **Open follow-on:** network-level surfacing. `Network.solve()` does
  not yet pass `P_inlet` into the per-component `dP` call sites, so the
  cavitation check is currently opportunistic — it fires when a caller
  invokes `component.dP(..., P_inlet=...)` or `component.dmdot(...)`
  directly, but not during a network solve. R4's negative-pressure
  floor is the natural place to thread `P_inlet` through; both are
  small additions to `_component_signed_dP` and the residual loop.

- **R5.5 [✅ DONE — `dmdot` on every incompressible component; Orifice.dP
  cavitation sign bug fixed].** Symmetric to the compressible R2.7
  work: every incompressible component class now carries a
  `dmdot(fluid, P_inlet, P_outlet) -> mdot_kg_s` method that mirrors
  the contract of `dP` but takes the downstream pressure as input.
  Most paths are analytic (closed-form rearrangement of the dP
  equation); a couple need a small inner loop:

  - **`Valve` / `CheckValve` / `Contraction_Expansion`:** analytic.
    `Q = A * sqrt(2 * dP_drop / (K * rho))` for the K-only components;
    `Contraction_Expansion` solves the quadratic
    `dP_static = 0.5 * rho * Q^2 * beta` where `beta` is geometry-only
    (handles both contraction and expansion directions — unlike the
    compressible analog which raises `NotImplementedError` on
    expansions for residual-sign reasons that don't apply here).
  - **`Bend`:** K(Re) fixed point — solve Q analytically from K, refresh
    Re and K, iterate. 2–3 iterations typical.
  - **`Orifice`:** Cd(Re) RHG fixed point + cavitation σ check (same
    thresholds the forward path uses).
  - **`Line_Segment`:** 1-D `brentq` on `mdot`, residual is
    `pressure_profile(P0=P_inlet, mdot)[-1]['P_Pa'] - P_outlet`.
    Closed form is infeasible because each slice carries its own
    f(Re), the staircase profile can change area between slices, and
    elevation `-rho*g*dz` is mdot-independent. Bracket: `[1e-9,
    mdot_hi]` with `mdot_hi` from a fully-turbulent `f~0.02` estimate
    using the segment's minimum `D_h` / `A`, expanded up to ~3 decades
    if the initial bracket fails.

  Returns `mdot` in kg/s (not pint, no `fs` to mutate — incompressible
  has no thermodynamic state container).

  Coverage: `test_incompressible_dmdot_roundtrip` in
  [examples.py](examples.py) round-trips every component (analytic
  paths to machine precision ~1e-16, K(Re) fixed point to ~1e-11,
  brentq Line_Segment to ~1e-13).

  **Network not wired** (deliberate, scope-limited): the incompressible
  network's existing residual `(P_from - P_to) + dP(Q) == 0` is already
  symmetric in which end is pinned — unlike the compressible case
  where the forward walk takes `mdot` as input and produces
  `walked_P`. No `walk_edge_inverse` analog is needed for correctness.
  The new `dmdot` methods are useful as standalone analytic helpers
  (post-solve diagnostics, GUI flow-rate-driven workflows, future
  control-loop work).

  **Orifice.dP cavitation sign bug fixed as part of this work.** The
  pre-existing block in `Orifice.dP` gated on `if dP_perm > 0.0`,
  which never fires since `dP_perm <= 0` for forward flow — so the
  Orifice cavitation check was effectively dead code in `dP`
  ([incompressible.py](incompressible.py#L856-L877), formerly L840-L864).
  Three concomitant bugs cleaned up: gating now reads `dP_perm < 0.0`;
  sigma uses `dP_abs = -dP_perm` (was dividing by negative dP_perm,
  giving a negative sigma that always passed the `< sigma_choked`
  test for the wrong reason); the dead `P_out = P_inlet - dP_perm`
  line is gone. Covered by `test_incompressible_orifice_cavitation`.

- **R6 [tier 3, contractions].** `Contraction_Expansion` does *not* need F_L —
  the throat static pressure follows from Bernoulli, since for a sharp
  contraction the throat is the downstream pipe cross-section. Compute
  throat P internally and warn if it falls below P_v.

### What not to do

- **Do not** check only `P_out > 0`. Passes for the most damaging cases
  (modest dP at moderate line pressure with high-P_v liquid like propane near
  ambient).
- **Do not** auto-estimate F_L from a Crane K. No defensible correlation.
  Published F_L comes from valve manufacturer testing and varies wildly
  between trim styles. Better to require F_L explicitly and skip the check
  when absent.
- **Do not** change `Valve.dP()` itself to limit dP at the choke point inside
  the component method. Breaks the Newton-derivative assumption the network
  solver depends on. The check belongs at the network walk.

---

## 3. Compressible line segment: `compressible_pipe_segment` and `Line_Segment.dP_dT`

Files: [compressible_flow.py:1245-1731](compressible_flow.py#L1245-L1731),
[compressible_flow.py:127-300](compressible_flow.py#L127-L300).

### What is right (preserve)

- The ODE derivation in the comments ([compressible_flow.py:1459-1484](compressible_flow.py#L1459-L1484)) is correct: combining energy,
  continuity, entropy-via-thermo-identity, and rho(H,P) gives the
  Fanno-with-heat-and-gravity dP/dL. Sanity check: for ideal gas the
  denominator `v^2*A + v^2*B/rho - 1` reduces algebraically to `Ma^2 - 1`,
  the classic Fanno denominator.
- The dT formula correctly splits into JT cooling
  (`-(T/rho^2)*(drho/dT)_P*dP` = `-mu_JT*dP`), friction heating, and external
  heat. Textbook-correct and a real strength.
- The splitter (energy residual + relative dP/dL change + Mach change as
  of R8) is well motivated and catches most failure modes.

### Central limitation — ✅ RESOLVED by R9 (Heun corrector)

**Was: forward Euler with inlet-only properties.** Every coefficient
(rho, v, Cp, A, B, f, T) was evaluated at the inlet and held constant across
the slice — first-order with O(dL) global accuracy, with the splitter
compensating for the low-order integrator.

*Implemented:* the integrator is now a **Heun (trapezoidal)
predictor-corrector**. The Euler step stands as the predictor; the dP/dL
slope re-evaluated at the trial outlet (already computed for the splitter)
is averaged with the inlet slope for the corrected P_out, and T_out comes
from the stagnation-enthalpy Newton projection extended with a
`d(H_calc)/dP|_T` cross-term to account for P moving from the Euler trial
to the Heun value. **No additional EOS flash**: the corrected-state flash
replaces the final flash the old energy correction always required (still
2 flashes per converged slice). The same trapezoidal average is applied to
the isothermal branch (there it adds one flash over the old single-flash
path, traded for second-order accuracy; near-stagnant slices skip it — see
below). Measured on a methane-mix case at 10 bar with a ~11% single-slice
pressure drop: single-step error fell from ~1e-2 of dP (Euler, ratio-2
convergence confirmed) to 9.2e-5 of dP, with error reduction ~17x per
2x step refinement (first order gives 2x). Covered by
`test_pipe_segment_convergence_order` in
[textbook_test_functions.py](textbook_test_functions.py).

A new `correction_skip_rel_tol` kwarg (default 1e-9) skips the
corrected-state flash when the Heun/Newton correction is negligible
relative to (P_in, T_in) — in practice this fires on near-stagnant slices
(common while the network LM solver probes tiny trial mdots), halving the
flash count on those walks. The threshold is deliberately conservative:
the discarded correction is a signed truncation term that accumulates
across slices, and a skip/no-skip flip must stay below the network
solver's FD noise floor (diff_step=1e-5 on inverse edges).

**New bug found and fixed during this work — isothermal choke gate could
never fire.** Both Mach gates tested `v/a` (isentropic sound speed)
against 0.98, but isothermal flow goes singular at the *isothermal* sound
speed `a_T = sqrt((dP/drho)_T) = a/sqrt(gamma)` for an ideal gas (~0.88·a
at gamma=1.3). The dP/dL denominator blew up before the gate could fire,
surfacing as a misleading depth-exhaustion "failed to converge". The
inlet/outlet gates now test `Ma_T = v*sqrt((drho/dP)_T)` in isothermal
mode, with the choke named in the error message. Covered by
`test_isothermal_choke_gate` in
[textbook_test_functions.py](textbook_test_functions.py). Note for
`_fanno_choke_mdot` users: for isothermal segments the feasibility
boundary it bisects now sits at the (earlier, physical) isothermal choke.

Implicit trapezoidal (A-stability near choke) remains open as R10,
conditional on demand.

### Issues for large dP / near-choke

8. **[gap, diagnostic]** Choke detection is reactive, not predictive. Fanno
   `L_max(Ma_in)` is closed-form for ideal gas and tractable for real gas.
   At each slice we could detect "the choke length for this mdot and inlet
   state is shorter than the remaining slice" and emit an actionable
   diagnostic. Today the user sees "failed to converge after 8 splits" with
   no way to distinguish numerical drift from physical impossibility.

9. **[polish — partially addressed]** The 0.98 Mach gate (in
   `compressible_pipe_segment`) is a discontinuity. Ma_out = 0.97 returns
   silently as if all is well. The Ma-change splitter metric (item 10) now
   bounds how badly a single slice can degrade before splitting, and the
   gate itself is now mode-aware (isothermal Ma_T — see the resolved
   "Central limitation" section above), but the warn-vs-fail threshold
   split (warn at 0.7, hard-fail at 0.95) remains open. **Note:** this gate
   is load-bearing as the *feasibility boundary* that `_fanno_choke_mdot`
   bisects to report a pipe's Fanno choke (`Line_Segment.dmdot_dT`), so
   changing its threshold also shifts the reported choke mass flow — update
   that helper's docstring in tandem (it now documents the mode-dependence).

10. **[gap, splitter blind spot] ✅ DONE (R8).**
    `abs(Ma_out_trial - Ma_in) > Ma_change_tol` (default 0.1) is now the
    third splitter metric in both branches, exposed as `Ma_change_tol` on
    `compressible_pipe_segment`, `Line_Segment.dP_dT`, and
    `Line_Segment.dmdot_dT`, and reported in the depth-exceeded message.
    Costs one `speed_sound()` call at the already-flashed trial state.

11. **[bug, error reporting] ✅ DONE.** The depth-exceeded message now
    appends a choke-origin hint when the dP/dL denominator at the deepest
    failing slice's *inlet* is near its singular zero (within 0.3, i.e.
    Ma ≳ 0.84): "likely choking (Fanno)" in the adiabatic branch, "likely
    reaching the isothermal choke (v = a_T)" in the isothermal branch. The
    inlet denominator is used rather than the trial-outlet one because the
    deepest slice's inlet sits hard against the singularity while its trial
    outlet may be unevaluable (NaN).

12. **[polish, energy correction] ✅ RESOLVED by R9.** The Heun corrector
    fixes P_out with the trapezoidal slope average, and the Newton step now
    projects onto the energy manifold *at the corrected P* via the
    `d(H_calc)/dP|_T` cross-term — the fixup is the corrector, not a
    band-aid applied at the wrong pressure.

### Issues with the splitter machinery

13. **[polish, false splits]** `dPdL_avg = max(|dPdL_in|, |dPdL_out|, 1.0)`
    floors at 1 Pa/m. For low-velocity near-horizontal slices with true
    dP/dL ~ 0.1 Pa/m, the 5% relative tol becomes 0.05 Pa/m absolute -
    very tight, forces unnecessary splitting. Scale the floor to something
    like a fraction of `P_in / total_length` instead.

14. **[polish, tolerance calibration]** `energy_tol = 10 J/kg` is a fixed
    absolute value. Conservative for high-Cp fluids (water vapor), loose
    for low-Cp dense gases. Express as a fraction of v^2/2 or as DT*Cp_in.
    *Largely defused by R12:* the energy criterion is now measured on the
    Heun+Newton **corrected** state (O(dL^4) error), not the Euler predictor
    (O(dL^2)), so the fixed 10 J/kg threshold is no longer the binding gate on
    high-Mach slices — the dP/dL-change and Mach-change metrics size the slice
    and the corrected energy error sits orders of magnitude under tol. Scaling
    the absolute value is now cosmetic rather than load-bearing.

20. **[bug, near-choke false splits] ✅ DONE (R12).** The energy split metric
    was evaluated on the **Euler predictor** state but the function *returns*
    the Heun+Newton **corrected** state. On a strongly-accelerating slice
    (Ma~0.6) the predictor stagnation-enthalpy error (O(dL^2)) could exceed
    `energy_tol` while the delivered corrected error (O(dL^4)) was ~4600x
    smaller — forcing recursive splits that exhausted `max_split_depth` and
    raised a spurious "slice failed to converge" (easily misread as a choke).
    Fixed: the energy criterion is now judged on the corrected state. See R12.

15. **[polish, perf]** Each split costs one extra CoolProp update to restore
    AS to inlet ([compressible_flow.py:1594](compressible_flow.py#L1594)).
    Probably unavoidable but compounds: ~3 updates per slice baseline + 1
    per split level.

### `Line_Segment.dP_dT` issues

16. **[bug, tapered pipes]** Staircase representation of varying diameter
    ([compressible_flow.py:268](compressible_flow.py#L268)): each slice uses
    `flow_area=area_in` for the whole length, then a step-change at the
    boundary via `compressible_changing_area_K`
    ([compressible_flow.py:284](compressible_flow.py#L284)). For a
    profile representing a real tapered reducer this misrepresents the
    friction integral. Fine for typical pipelines (discrete diameter
    transitions), wrong for tapers. At minimum document this; ideally warn
    when a slice has both significant friction *and* significant area change.

17. **[polish, perf]** The boundary correction calls
    `compressible_changing_area_K` with K=0, which runs a root finder
    ([compressible_flow.py:1121](compressible_flow.py#L1121)). For genuinely
    isentropic boundaries `compressible_changing_area` (no K) gives the same
    answer without root-finding overhead. The unified call costs root-finder
    time on every slice boundary just past the 1e-6 area tolerance.

18. **[gap, ambient heat transfer]** Heat is distributed uniformly per unit
    length. Real environmental heat transfer is
    q = U * perim * (T_amb - T_fluid) * dL — proportional to local
    T_fluid - T_amb. A buried pipeline approaches soil temperature
    asymptotically, not linearly. Today the user must manually chunk and
    tune q per chunk. Feature gap for serious pipeline modeling.

21. **[bug, step loss] ✅ DONE.** In-profile diameter steps were applied
    as *isentropic* area changes (`compressible_changing_area_K(K=0)`),
    while the incompressible `Line_Segment` applies the sharp
    contraction/expansion K at the same boundary. At low Ma, the
    compressible model under-predicted a 2"→4" step-expansion profile's dP
    by ~36% relative to incompressible (missing Borda–Carnot loss). Now the boundary
    uses `_sharp_area_change_K` (shared with `Contraction_Expansion.dP_dT`),
    K=0 only for `noncircular` profiles, matching incompressible. Covered by
    `test_line_segment_step_loss_vs_incompressible` in
    [examples.py](examples.py) (agreement within 0.2%). Note: a taper as many
    small steps now picks up a non-vanishing `contraction_sharp` loss per
    step (both models) — another reason item 16 matters.

22. **[note, isothermal]** In `isothermal=True` mode the diameter steps are
    still adiabatic fittings, so T shifts slightly at each step and the
    following slices hold the new T. Small at low Ma; documented in the
    `isothermal` kwarg docstring rather than re-pinning T.

23. **[bug, reverse flow] OPEN.** `network._reversed_component` rebuilds a
    reversed profile by reversing the point list, but the slice convention
    is "slice i uses the geometry of point i" (upstream end). Reversing the
    list moves each diameter step by one slice. Example: forward
    `[(0,2"),(5,4"),(10,4")]` reverses to `[(0,4"),(5,4"),(10,2")]`, i.e.
    10 m of 4" then a step, instead of 5 m of 4" then 5 m of 2". Incompressible
    dP for that case: shadow −1138 Pa vs physical reverse −3074 Pa. Affects both
    network solvers. Fix: the reversed slice j should take the geometry of
    original point n−2−j (the original slice's upstream end). A step at the
    original outlet (point n−1 ≠ n−2) becomes a step at the reversed inlet.
    Zero-length slices are rejected, so that step would need the entry
    `_area_match` (compressible) or an equivalent (incompressible) instead.

19. **[polish, UX]** Mach check happens per slice but `Line_Segment.dP_dT`
    does not summarize max Ma along the segment. The user must compute v/a
    over the returned profile_points themselves. Return a `max_Ma_along_segment`
    or include local Ma in the profile tuples.

### Recommendations (ordered by value / effort)

- **R7 [✅ DONE].** Predictive ideal-gas choke diagnostic at
  `Line_Segment.dP_dT` entry. Two branches selected by the
  `isothermal` kwarg:

  - *Adiabatic:* closed-form Fanno `fLmax/D` ("Fluid Mechanics for
    Chemical Engineers, 2nd ed" §8.4.1 eq. 8.30, outlet `M=1`,
    Darcy convention):

        fLmax/D = (1 - M^2)/(k*M^2)
                + (k+1)/(2k) * ln[(k+1)*M^2 / (2 + (k-1)*M^2)]

    compared against the cumulative geometric integral
    `Σ f_i · dL_i / D_h_i` along the profile.

  - *Isothermal:* simplified long-pipeline form (§8.4.2 eqs. 8.31-8.33,
    kinetic-energy term dropped per the textbook's "long pipeline"
    assumption). Integrating `P·dP` at constant `T` with ideal-gas
    `ρ` and allowing for varying `D` and `A`:

        P1^2 - P2^2 = mdot^2 · (R_univ T / M_molar)
                      · Σ f_i · dL_i / (D_h_i · A_i^2)

    so a real `P2` requires `Σ f·dL/(D·A^2) < P1^2 · M / (mdot^2 RT)`.

  **Correction (later review):** the claim originally here — that both
  branches handle stepped/tapered geometries exactly — was wrong for the
  Fanno branch: `fLmax/D` holds only for a constant-area duct, so summing
  `f·L/D` across diameters against the inlet-Ma limit is meaningless. The
  isothermal "no real P2" test was also looser than the true isothermal
  choke (Ma_T = 1). Now: the diagnostic **skips multi-diameter profiles**
  (the reactive Ma gate still catches them), and the isothermal branch uses
  the ideal-gas isothermal choke length
  `fLmax/D = (1 − kM²)/(kM²) + ln(kM²)` (Darcy f; de Nevers §8.4.2 —
  equation number still to be confirmed against the book — with a short
  derivation from the momentum balance in the
  `_line_segment_choke_diagnostic` docstring). Cross-checked against the repo's own isothermal integrator (N₂, 2 bar,
  300 K): the formula-predicted length to reach Ma_T = 0.7 from
  Ma_T,in = 0.4 / 0.2 / 0.1 gives integrated Ma_T,out = 0.6997 / 0.6983 /
  0.6927. The diagnostic compares it against the same `Σ f·dL/D`. Inlet `ρ`/`μ` and constant `mdot` keep the per-slice
  Reynolds computation to a single `4·mdot/(π·D·μ)` evaluation; one
  `fluids.friction.friction_factor` call per profile slice — orders of
  magnitude lighter than a single `compressible_pipe_segment`
  invocation.

  Failure mode is `warnings.warn(UserWarning)`, never an exception:
  real-gas behavior near the critical point or under strong heat
  transfer can shift the actual choke point. Wrapped in a swallowing
  `try/except` so the diagnostic can't block real evaluation. Skip
  outside `0.01 < Ma_in < 0.98` (stagnant — no choke risk worth
  warning; or already in the reactive `compressible_pipe_segment`
  gate's territory). Helper lives at `_line_segment_choke_diagnostic`
  in [compressible_flow.py](compressible_flow.py), called once at the
  top of `Line_Segment.dP_dT` after `_area_match` and before the slice
  loop. Covered by `test_line_segment_choke_diagnostic` in
  [textbook_test_functions.py](textbook_test_functions.py):
  methane-rich mix at 5 bar / 300 K, 1" Sch 40, `Ma_in≈0.2` — the
  diagnostic fires on a 200 m segment (both adiabatic and isothermal)
  and stays silent on a 5 m segment.
- **R8 [✅ DONE].** Ma-change splitter metric added (see item 10).
- **R9 [✅ DONE — as Heun predictor-corrector].** Implemented as Heun
  (explicit trapezoidal) rather than midpoint: the trial-outlet slope the
  splitter already computes doubles as the corrector slope, so second-order
  accuracy costs *zero* extra EOS flashes in the non-isothermal branch
  (see the resolved "Central limitation" section above for measurements
  and the `correction_skip_rel_tol` flash-skip). The existing
  `energy_tol` / `dPdL_rel_tol` defaults were kept — they now size slices
  for a second-order step, so realized accuracy improves at the same
  split rate. Loosening `dPdL_rel_tol` (e.g. 0.05 → 0.15) to convert the
  accuracy gain into fewer splits is a possible follow-on, supported by
  `test_pipe_segment_convergence_order`.
- **R10 [larger, conditional].** Implicit trapezoidal as an option for users
  routinely operating at Ma > 0.5. Bigger change; needs concrete demand.
- **R11 [cheap].** Document the staircase-diameter assumption in
  `Line_Segment.dP_dT` docstring; warn when slices combine friction and
  diameter change.

- **R12 [✅ DONE — corrected-state energy split gate].** `compressible_pipe_segment`
  now judges the energy split criterion on the Heun+Newton **corrected** outlet
  state (what it returns, energy-conserving to O(dL^4)) instead of the Euler
  **predictor** (O(dL^2)). The dP/dL-change and Mach-change metrics still run on
  the trial state — they gauge whether the inlet-property linearization holds
  over the slice — but the energy gate is measured on the delivered state. The
  corrector is hoisted above the split decision and computed only when the cheap
  gates pass (so a slice that splits on dP/dL or Ma costs no extra flash), and
  the depth-exceeded message reports `corrected_energy_error`. This removes the
  spurious "slice failed to converge" raises on strongly-accelerating subsonic
  slices documented in item 20 (a -10 J/kg predictor error whose corrected error
  was ~-0.002 J/kg). Non-splitting slices are byte-identical to before (the
  corrector math is unchanged — only *when* it runs and *what* is compared
  moved); verified against the five forward/inverse compressible-network
  self-tests and exercised end-to-end by `test_Crane_4_22` in
  [textbook_test_functions.py](textbook_test_functions.py).

  **Open follow-on:** near the Fanno choke with a *coarse single-segment*
  profile (e.g. a 10 ft pipe as one 3 m profile slice), the near-exit slices
  can still want depth > 8 on **both** the corrected energy and dP/dL gates —
  i.e. genuinely under-resolved, not a false split. Remedy today is a finer
  initial profile or a higher `max_split_depth`; auto-refining the initial slice
  length from the choke diagnostic (R7) would close this.

- **R13 [✅ DONE — large-expansion area-change bracket].** `compressible_changing_area`
  no longer raises "could not bracket a subsonic root" for very large expansions.
  Its subsonic Mach root is found by brentq on a fixed `Ma_lo = 1e-9` bracket,
  which only reaches `A/A* ≲ C/1e-9 ≈ 5.8e8` (air, `C = (2/(γ+1))^((γ+1)/(2(γ-1)))`).
  A huge expansion — or *any* area change evaluated at a vanishingly small `mdot`
  (the sonic area `A* ∝ mdot`, so an inverse solver's tiny trial flow blows
  `A/A*` past `1e13`) — puts the deeply-subsonic root below `Ma_lo`, so both
  bracket ends shared a sign. Physically the outlet just decelerates to
  stagnation, so a deep-subsonic short-circuit now returns stagnation-based
  static conditions (`P_out ≈ P_total`, `T_out ≈ T_total`) when the asymptotic
  outlet Mach `C/(A/A*) < 1e-6`, skipping the brentq dynamic-range problem at
  `Ma ~ 1e-14`. The legitimate raise for a choking *contraction* (`A/A* < 1`,
  small) is preserved. This is why a pipe → huge-expansion chain (the Crane 4-22
  discharge-to-atmosphere) now solves headlessly exactly as it already did in
  the GUI network walk, where the forward solve evaluates at a realistic `mdot`
  and never sees the pathological `A/A*`.

---

## 4. Self-test runtime ✅ DONE

`python compressible_network.py` took 10+ minutes (the junction test alone
never finished in 20+ min). Per-test benchmark + cProfile showed the time
was almost entirely CoolProp PT flashes at **unphysical trial states**,
where the PR/HEOS mixture phase-stability search takes ~15–20 s before
failing, plus repeated phase-envelope traces (~12 s each). Three fixes:

1. **`_safe_update_PT` rejects P ≤ 0 or T ≤ 0 immediately**, raising the same
   `RuntimeError` a failed flash does. `compressible_changing_area_K`'s
   linearized K-loss initial guess overshoots to P ≈ −5.9 MPa when the
   Valve inverse probes near-choke mdots, once per outer LM residual.
   `_test_inverse_single_relief_valve`: 327 s → 14 s.
2. **Newton T floor in `compressible_changing_area_K` raised from 0.3·T_in
   to 0.7·T_in.** A subsonic adiabatic outlet cannot be colder than
   T* = T0·2/(γ+1) ≥ 0.75·T_in (γ ≤ 5/3), so the floor clips no physical
   root; the hybr fallback still covers any real-gas exception. The old
   floor let Newton probe ~95 K states. This also **fixed the long-standing
   `_test_inverse_relief_from_junction` failure**: it now converges
   (residual 2e-10, mass balance 1e-16) in ~30 s.
3. **`_build_phase_limits` is memoized** on (component names, mole
   fractions). The envelope depends on nothing else. Also speeds up GUI
   re-runs and repeated `solve()` calls on a fixed composition.

Result: full `compressible_network.py` suite 80 s (all 11 tests pass);
the compressible tests in examples.py run in ~9 s together. Remaining
heaviest: `_test_mixing_junction` (~36 s, traces envelopes for multiple
compositions) and `_test_inverse_relief_from_junction` (~29 s).

Possible follow-up: the phase hint is unavailable below the
cricondentherm, so any other solver path that probes cold states will hit
the same ~15 s flashes. Storing the envelope's dew curve and hinting
"gas" when P < P_dew(T) would close that gap generally.
✅ **Done (2026-10-23), see §5 follow-up 2:** `_safe_update_PT` now
classifies every state below the cricondentherm from the traced envelope
(gas hint / liquid hint / immediate refusal).

---

## 5. `Compressible_Network.solve` speed on large looped networks — R5.1–R5.7 ✅ DONE

**Status (2026-10-23).** R5.1–R5.7 are in the library. On the Karnes model
`net.solve(AS)` with **no guesses at all** now converges directly in
**4.7 s** (5 iterations, 885 residual evaluations, 0 warnings; node
pressures within 4.9e-4 psi of the 62-min run), against 62 min before
and 106 s for the best monkeypatched benchmark below. The pre-existing
compressible self-tests went from ~45 s to ~9 s (most of the old time
was phase-envelope traces, now disk-cached). Two departures from the
recommendations, both measured on Karnes:

- **R5.4 uses linear theory, not a spanning-tree march.** The tree
  version (shortest-path tree from the P-spec node, 1 % flow on chords,
  isothermal step per tree edge) seeded pressures **~480 psi** above a
  40–134 psig answer: on parallel-trunk loops a tree routes each loop's
  flow down one trunk, roughly doubling it, and the P² drop compounds
  along long tree paths. The direct solve from that start probed a
  two-phase trial state and crashed (see follow-up 2). The replacement,
  `_linear_theory_guess`, solves the same ideal-gas isothermal edge law
  over the whole network: `u = P²`, `ṁ_e = c_e·(u_from − u_to − h_e)`
  re-linearized ≤ 30 times. Median seed error 0.18 psi (worst 1.0 psi),
  every edge flow within 0.03 MMSCFD, in 0.02 s.
- **R5.3's sparse Jacobian is opt-in (`sparse_jacobian=True`), not the
  default.** Supplying `jac_sparsity` forces scipy's `lsmr`
  trust-region subproblem, which converged linearly from the good
  start: 228 iterations / 91 s (103 s with `regularize=False`) against
  5 iterations / 4.8 s for the dense exact subproblem. With the R5.2
  walk memo a dense FD column re-walks only the edges its unknown
  touches (65,915 cache hits vs 1,345 misses), so dense is cheap. The
  benchmark's preference for sparse came from the 40–130 psi-off start.

Also: `from_csv(verbose=False)`; the downsample message lost a non-ASCII
arrow that crashed cp1252 consoles; `_profile_friction_terms` is shared by
the R7 diagnostic and the seed. Tests: `_test_looped_gathering_defaults`,
`_test_continuation_always`, `_test_phase_limits_disk_cache`,
`_test_phase_hint_below_cricondentherm`.

**Follow-ups found along the way:**
1. **R5.8 / R5.9 are probably unnecessary now**; revisit only if a much
   larger network is slow. With the dense default, per-evaluation
   node-balance flashes grow as nodes², which is where `sparse_jacobian=True`
   or R5.8 would start to pay.
2. ✅ **Cold trial states: slow flashes, then a crash — fixed.** The
   poor-start Karnes run (the exact call `build_and_solve.py` makes,
   with a scalar `P_init` overriding the seed) exercised the stall exit
   (fired after 21 Jacobians at norm 0.86) and the continuation (25 % and
   50 % stages converged in 12 s and 8 s), but the 100 % stage **hung
   10+ minutes**. Stack dumps showed a trial node state below the
   cricondentherm, where `_safe_update_PT` had no phase hint: an
   unhinted PR mixture flash near the bubble branch takes **~9 s** (1 MPa
   / 150 K), and a walk does one per slice. (Elsewhere below the
   cricondentherm the unhinted PR flash is instant but returns a
   single-phase root even inside the dome.) Two fixes:
   - **Dew-curve phase hint** (closes the §4 follow-up). The traced
     envelope polyline is kept, memoized and disk-cached with the four
     limits, and tabulated as per-T crossings (`_dew_table`,
     `_dew_bounds`). Below the cricondentherm: P < P_low·0.95 → gas
     hint; P > P_high·1.05 → liquid hint; otherwise refuse with
     `RuntimeError` at once. HEOS-traced vs PR dew pressures differ by
     ≤ ~5 %, hence the margin. Worst flash on an 80–310 K × 10 kPa–9 MPa
     grid: < 0.1 ms.
   - **Residual-level guard.** With the hint alone the same run then
     *crashed*: a refused node state (0.53 MPa / 228.6 K) was re-flashed
     unguarded by `walk_edge`'s penalty handler. `residuals()` now turns
     any escaping `RuntimeError` / `ValueError` into a constant penalty
     vector that the trust region rejects
     (`solve_stats["infeasible_evals"]`), and `_linear_theory_guess`
     falls back to ideal gas if its reference state is unflashable.
   - **Metastable gas root during iterations.** With hint + guard the run
     no longer crashed but no longer converged either: refusing
     in-envelope states is a wall with no gradient, and the 50 % stage
     stalled at residual 0.016 (26 infeasible evaluations) where it had
     converged to 1e-11 when PR silently returned its gas root there.
     The solver now runs its stages inside
     `_metastable_gas_inside_envelope()`, which hints the gas root for
     in-envelope states (fast, and the same root PR gave before); outside
     it, standalone walks still refuse them. Post-solve, nodes inside the
     envelope and edges the readout walk cannot re-walk are warned about.
     Result: the poor-start run converges in **64 s** (stall exit, then
     25 / 50 / 100 % in 14 / 10 / 12 s, 0 infeasible evaluations, within
     4.9e-4 psi of the 62-min run).
3. **`T_critical = P_critical = None`** for the Karnes gas — and also for
   a plain 95/5 methane/ethane HEOS mixture, so it is the HEOS
   mixture critical-point query failing generally, not a PR issue.
   Harmless while the cricondentherm/cricondenbar are available.
4. **Zero-flow dead-leg junctions report an arbitrary T.** A junction
   reachable only through edges carrying ~0 flow has a degenerate energy
   balance (every term × |ṁ| ≈ 0); `_test_check_valve_junction_sealed`'s
   `J2` came out 3.7 K before this work and 605 K after. The sealed-CV
   indeterminacy warning doesn't cover it because the node is not
   behind a sealed seat.
5. ✅ Stale `testprofile_*.csv` paths (pre-`Pipe_profiles/` move, commit
   bc3724a) fixed in `examples.py` (4), `parallel.py` (2) and three save
   files (`Multiloop_w_valve`, `downsample_test`, `downsample_test2`),
   which now use `../Pipe_profiles/...` relative to the save file.
   Still open: both `downsample_test*.hydnet.json` are incompressible
   networks with `Q_ext` in `mmscf/day`, which the incompressible solver
   rejects at solve time.

**Source:** the BPX Karnes LP gathering study, 2026-10-23
(`Devon_EF/hydraulics/karnes_cdp/karnes_cdp_lp`).

**The network:**
- 65 pipe edges plus 11 zero-dP supply connectors;
- 68 nodes, 176 unknowns;
- 9 independent loops, made by parallel 12" trunks with cross-connects;
- 464 profile stations (500 ft spacing), PR with Lee-Gonzalez-Eakin
  viscosity, 79.9 MMSCFD at 40 psig.

**What happened in the run:** the solve took **62 min**. The direct solve
from a mass-balanced spanning-tree `mdot` guess failed. A 25/50/100 % rate
continuation, written in the calling script, then converged.

**How the fixes were measured:** each candidate was monkeypatched from
outside the library and run on scratch copies; the harness is
`Devon_EF/hydraulics/scripts/solver_benchmark.py`. Every variant gives
the same node pressures as the 62-min run (to < 0.001 psi), and the saved
per-pipe profiles match to < 1 Pa.

| Variant | Full model | North branch (11-edge tree) |
|---|---|---|
| as is | 62 min (direct solve fails, then continuation) | 14.0 s (+ 9.9 s envelope build in a fresh process) |
| float LGE (R5.1) | not run | 3.4 s |
| float LGE + memoized `Line_Segment.dP_dT` (R5.1, R5.2) | **288 s** (failed direct solve 225 s, continuation 62 s); 7,985 residual evals; 95 % cache hits | 0.6 s |
| … + `jac_sparsity` (R5.3) | **106 s, direct solve converges, no continuation needed**; 3,953 residual evals | not run |

**Station spacing is not the main cost:**
- The north branch at 100 ft and at 500 ft gives the same pressures
  (< 0.001 psi); the walks take 2.6 min against 49 s.
- At 2,500 ft, the looped south/west branch was still running after 26 min.
- The cost is (number of residual evaluations) × (cost of one evaluation).
  Both are far larger than they need to be.

### Diagnosis

- **(a) Dense finite-difference Jacobian.** `least_squares` runs with the
  default `'2-point'` Jacobian, so each Jacobian costs n + 1 = 177
  residual evaluations. Each evaluation walks **every** edge, which takes
  0.26 s at the converged state on this model, so one Jacobian takes
  about 46 s. Yet perturbing one unknown changes only the 1–3 edges that
  touch it. At least 95 % of the edge walks repeat an inlet state already
  walked: 492,965 cache hits against 26,385 misses.
- **(b) The viscosity fallback dominates the walk cost under PR.** cProfile
  of a memoized north solve:
  - `compressible_pipe_segment` takes 4.1 s, and `viscosity_LGE` 3.5 s of
    that;
  - `viscosity_LGE` converts T, ρ and μ through pint on every call
    (28k `parse_units`, 14k `Quantity.to`);
  - `_viscosity_or_LGE` first calls `AS.viscosity()`, which raises under
    PR, and catches the exception, again on every call.
- **(c) The envelope is rebuilt in every new process.** `_build_phase_limits`
  is memoized in-process (§4.3), but the first call costs 9.85 s, and
  every script run, GUI launch or batch job starts a fresh process. In
  the north-branch profile it was 10.7 s of a 15.2 s run. For this lean
  gas PR also returns `T_critical = P_critical = None`.
- **(d) A poor initial state makes the direct solve fail.**
  - `P_init` is one scalar for every free node: the mean of the P-spec
    nodes, 40 psig here, while the converged pressures run from 41 to
    134 psig.
  - `T_init` is likewise one scalar.
  - The direct TRF attempt ran 225 s (78 % of the memoized run) before
    giving up. A rate continuation from the same guesses converged in
    62 s.
  - With `jac_sparsity`, TRF switches to the `lsmr` trust-region solver
    and converged directly, which suggests the dense `'exact'` subproblem
    is part of the trouble on this ill-scaled start. Even so, 3,953
    residual evaluations is a lot of iterations for 176 unknowns.
- **(e) Warning noise.** `Line_Segment.dP_dT`'s predictive Fanno/isothermal
  choke diagnostic (R7) fires at LM trial states: 55 `UserWarning`s in one
  run, none of them at the solution. `Line_Segment.from_csv` also prints
  one "Profile loaded" line per edge on every build and every load. Both
  bury real messages.

### Recommendations (ordered by value / effort)

- ✅ **R5.1 [polish, trivial; ~4× per walk under PR]. Plain floats in the
  viscosity path.**
  - Rewrite `viscosity_LGE`'s three conversions as constants: T [K] × 1.8
    → °R, ρ [kg/m³] × 1e-3 → g/cm³, μ [cP] × 1e-3 → Pa·s. It is a
    documented hot path, so the CLAUDE.md "pint at boundaries" rule
    applies.
  - In `_viscosity_or_LGE`, decide once per AbstractState whether
    `viscosity()` is supported, for example a flag cached by `id(AS)` or
    set on the FlowState, instead of raising and catching on every slice.
  - Measured on the north branch: 14.0 → 3.4 s, identical pressures.

- ✅ **R5.2 [gap, small; R5.1 + R5.2 took the full model from 62 min to 288 s, 13×].
  Memoize edge walks within a `solve()`.**
  - Inside `residuals()`, key each edge's walk on its exact inputs:
    (edge, flow direction, P_in, T_in, |mdot|), plus the
    `walk_edge_inverse` target P for inverse edges.
  - Return the cached `(walked_P, walked_T, walked_h, outlet_i, sealed[,
    m_solved])`. This caches at the edge level; the benchmark cached at
    `Line_Segment.dP_dT` level and got 95 % hits, so the edge level will
    do at least as well.
  - Scope the cache to one `solve()` call and bound it (LRU of a few
    × 10⁴ entries), because LM trial states are never revisited exactly
    once the iteration moves on.
  - Exact-float keys are safe: FD columns perturb one unknown, so
    untouched edges see bit-identical inputs.
  - Don't cache `ChokedFlowError` or `RuntimeError` outcomes until the
    penalty paths have been checked to be deterministic. They are, by
    construction, but verify.
  - The post-convergence readout walk and the result bundle already
    re-walk outside `residuals()`, and the benchmark confirmed the saved
    profiles are unchanged.

- ✅ **R5.3 [gap, small; a further ~2.7× here, and it removed the
  continuation]. Pass `jac_sparsity` to `least_squares`.** The pattern is
  known from the graph:
  - **Mass-balance row** for node i: the `mdot` of edges incident to i.
  - **Energy-balance row** for node i: P_i and T_i, the incident `mdot`s,
    and the free P and T at the far end of every incident edge (through
    `walked_h_out`).
  - **Pipe-equation row** for edge e: `mdot_e` and the free P and T at
    both ends (either end can be the flow inlet).
  - Build it once per `solve()` as a `scipy.sparse.lil_matrix`; the
    benchmark's `sparse_ls` wrapper does exactly this in about 30 lines.
  - scipy then groups structurally independent columns, so a Jacobian
    costs about one evaluation per column group instead of n + 1.
  - Supplying the pattern forces the `lsmr` trust-region solver. On this
    model that was a net win: the direct solve converged without
    continuation. Re-run the `__main__` self-tests and `examples.py` to
    check that small networks don't regress.
  - Keep the dense path for networks under ~20 unknowns if they do.
  - Combined with R5.2 the two overlap: with sparsity, fewer columns are
    evaluated, and with the cache, each evaluation is cheap. Both are
    worth having.

- ✅ **R5.4 [gap, small]. A better default initial state.**
  - Let `P_init` and `T_init` accept `{node: value}` dicts, as
    `mdot_init_kgs` already does.
  - When `mdot_init_kgs` is omitted, build the mass-balanced
    spanning-tree guess inside `solve()`: a shortest-path tree from the
    P-spec node(s), supplies accumulated toward the root, and a small
    flow on loop-closing edges. `build_and_solve.mscfd_guess` in the BPX
    scripts is a 40-line reference.
  - Then seed `P_init` by marching that tree outward from the P-spec
    node(s) with a cheap estimate: an ideal-gas isothermal Weymouth or
    Darcy step per edge at the guessed flow, or one real
    `Line_Segment.dP_dT` walk per edge in tree order (~0.3 s total here).
    That puts the start within a few psi of the answer instead of
    40–130 psi away.
  - Expect fewer iterations and no failed direct attempt. This is the
    largest remaining lever on the 3,953 evaluations.

- ✅ **R5.5 [gap, small]. Built-in continuation fallback.**
  - If the direct solve doesn't converge, `solve()` should itself ramp the
    Q-spec supplies (for example 25 → 50 → 100 %) and warm-start each
    stage from the last converged `(P, T, mdot)`.
  - Today every caller re-implements this: the BPX `build_and_solve.py`
    mutates `net._nodes[...].Q_ext_spec_qty` from outside.
  - Also add a stall exit to the direct attempt. After N Jacobian
    evaluations with < x % residual reduction, hand over to continuation
    instead of running to `max_nfev`: 225 s of the 288 s run was a
    direct attempt that was going nowhere.

- ✅ **R5.6 [polish, small]. Persist `_build_phase_limits` across processes.**
  - Cache the four limits on disk, keyed by (EOS backend, sorted
    component names, mole fractions rounded to ~1e-9). For example
    `~/.cache/hydraulics/phase_limits.json`, or a sidecar next to the
    composition CSV.
  - Saves ~10 s on every script run and GUI start for a known gas.
  - Separately, the `None` critical point under PR for this lean gas is
    worth a look. `_safe_update_PT`'s phase hinting falls back to the
    cricondentherm/cricondenbar tests, so it is harmless here, but the
    skill notes that CoolProp's envelope tracer misbehaves past the
    critical point for these mixtures.

- ✅ **R5.7 [polish, trivial]. Quiet trial-state noise.**
  - Suppress the R7 predictive choke diagnostic inside `residuals()`, for
    example with a `diagnose=False` argument on `Line_Segment.dP_dT`, and
    run it once on the converged readout walk, where a warning means
    something.
  - Give `Line_Segment.from_csv` a `verbose=False` default, matching
    `dP_dT` and `_build_phase_limits`.
  - Add `nfev`, Jacobian count and wall time per phase (direct /
    continuation stage) to `verbose` and to `result`. That is the
    telemetry these diagnoses needed and had to reconstruct.

- **R5.8 [gap, larger; the structural fix]. A loop-flow (mesh) formulation
  for gathering networks.**
  - Iterate only on the loop-closing edge flows: 9 here, against 176
    unknowns now.
  - Given those, every tree-edge flow follows from mass balance.
    Pressures follow by walking outward from the P-spec node(s), and
    temperatures by mixing junctions in topological order of the flow
    tree.
  - The residuals are the loop pressure closures (one per chord: walked
    P around the loop = 0).
  - A Jacobian then costs ~10 network marches. With R5.1/R5.2 a march
    costs ≪ 0.3 s, so a large gathering network would solve in seconds.
  - This is Hardy Cross generalised to a Newton loop method, the standard
    approach in gas-distribution codes.
  - Caveats:
    - it needs a reverse-flow-aware march, because tree edges can carry
      negative flow in a loop;
    - it needs care with several P-spec nodes, since each extra one adds a
      "pseudo-loop" closure;
    - check valves and inverse-mode edges need special handling.
  - Worth doing only if R5.1–R5.5 still leave real networks slow. The
    measured 62 min → 106 s from R5.1–R5.3 alone may be enough.

- **R5.9 [polish, optional]. Parallel edge walks.** Within one residual
  evaluation the edge walks are independent. A process pool with one
  AbstractState per worker (AS objects don't pickle) could cut evaluation
  time by roughly the core count. It is lower priority than R5.2/R5.3,
  which remove most of the walks altogether, and it adds complexity
  against the CLAUDE.md preference for comprehensibility.

**Suggested order:**
1. R5.1 and R5.7 (an hour, no behaviour change);
2. R5.2 and R5.3 (verify against the self-tests and the `examples.py`
   suite, as for §4);
3. R5.4 and R5.5;
4. R5.6;
5. R5.8 only if needed.

**Regression check:** re-run the karnes_cdp_lp model and compare
`results_summary.csv` with the 62-min run's (node pressures agree to
< 0.001 psi across all benchmark variants so far).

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

**Open: 8.0.0 two-phase flash regression in the water-dropout example**
(`composition.test_define_combination`).  The combined stream is 42 mol%
water at 288.7 K; 8.0.0's default flash reports it as single-phase gas
at 350–385 psig while the neighbouring pressures are two-phase.  With
`CP.set_config_int(CP.MIXTURE_STABILITY_ALGORITHM, 0)` (legacy flash)
all rows are two-phase and reproduce the 7.2.0 values.  Where both
converge, the new flash gives ~10 % lower gas water content (e.g.
21.2 vs 23.7 lb/MMscf at 960 psig).  Not yet checked against a
reference chart, and not reported upstream.  The hydraulics solvers
are unaffected (they never use an unhinted two-phase flash).

## 7. Physics review of `compressible_flow.py` (2026-11-15)

A read-through of the whole compressible layer against first principles.
The pipe ODEs (adiabatic and isothermal), the Heun corrector, the
`compressible_K` linearization, the `compressible_changing_area_K`
residuals and Jacobian, `choked_mass_flux`'s stagnation reference, both
closed forms in the choke diagnostic and the LGE constants were
re-derived and match the code. The following did not.

### Fixed

24. **[bug, both solvers] ✅ Sharp-contraction K rescaled the wrong way.**
    `fluids.fittings.contraction_sharp` returns K on the *downstream*
    (small-pipe) velocity head (0.57 for a reservoir entrance). Both
    models apply the loss on the upstream head, which needs
    `K_us = K_ds·(A_us/A_ds)²`; the code multiplied by `(A_ds/A_us)²`,
    so every contraction loss was too small by β⁸ (256× for a 2:1
    diameter step). Affected `Contraction_Expansion` and in-profile
    diameter reductions in `incompressible.py` and `compressible_flow.py`.
    Check: 0.1 m → 0.05 m, water at 1 m/s upstream, hand value
    −11,465 Pa (−7,500 Bernoulli, −3,965 loss); the code gave −7,516 Pa
    and now gives −11,465 Pa. Both models now use one helper each
    (`_sharp_area_change_K`). Item 21's "agreement within 0.2%" was a
    model-vs-model comparison, so it held before and after; its
    contraction row moved from −3,340 Pa to −3,912 Pa in both models.
    `test_Crane_4_21` models Crane's K = 0.5 entrance as a contraction
    from 1 m², so its entrance loss was effectively absent: the choked
    rate went from 1.156e6 scfh (+12.4% vs Crane's 1.028e6) to
    1.089e6 scfh (+5.9%). Covered by `test_sharp_contraction_loss` in
    [examples.py](examples.py).

25. **[bug] ✅ `choked_mass_flux` could not run at or below the
    cricondentherm.** `_T_at_P_along_isentrope` floored its entropy
    root-search at 1.001·T_cricondentherm. An inlet colder than that put
    the floor above the upper bracket, and an inlet only slightly warmer
    put the sonic temperature (≈ 0.87·T0) below it, so both raised
    `TwoPhaseIsentropeError` even for dry gas far below its dew
    pressure. That broke every `Orifice` / trimmed-`Valve` inverse solve,
    and any contraction with throat Mach above ~0.3, for a rich gas at
    ambient temperature. The floor is now the top of the refused band of
    the dew table *at the pressure in question* (`_single_phase_T_floor`);
    the cricondentherm floor remains only when no envelope was traced.
    Check (78/10/7/3/2 % C1/C2/C3/nC4/nC5, T_cric 307.5 K, inlet 3 bar /
    292.5 K): sonic point 1.66 bar / 260.1 K, where the dew pressure is
    4.9 bar; mass flux within 0.4% of the ideal-gas estimate. Covered by
    `test_choke_below_cricondentherm` in [examples.py](examples.py) and
    `_test_inverse_orifice_below_cricondentherm` in
    [compressible_network.py](compressible_network.py). `test_K`'s
    "Scenario 3 (choked)" had been passing on this false two-phase error
    (T_cric 260.8 K); it now fails for the intended reason.

26. **[bug] ✅ The choke pre-screen could not fire for constant-area
    fittings or expansions, and their `ChokedFlowError` payload was the
    frictionless nozzle flux.** `_choke_pre_screen` compares `fs.mdot`
    with the sonic flux on the isentrope through the inlet state, whose
    stagnation enthalpy is built from that same mdot. The inlet state is
    a point on that curve, so for a throat no smaller than the inlet the
    test is never true; the ~90-flash march was pure cost for every
    plain valve, bend and expansion above inlet Mach ~0.3. It now
    returns at once when `A_throat >= fs.A`. Separately, the
    bracket-failure branches of `Valve` / `Bend` /
    `Contraction_Expansion.dmdot_dT` reported `choked_mass_flux` at the
    pipe area, which ignores the K loss: air at 10 bar / 300 K in a
    50 mm bore gave 4.98 kg/s for K = 5 against a real limit of
    2.95 kg/s (inlet Mach 0.37), and 4.73 against 1.92 kg/s for K = 20.
    They now use `_fanno_choke_mdot` (the feasibility bisection
    `Line_Segment.dmdot_dT` already used). Network effect:
    `_test_inverse_relief_from_junction`'s choked K = 20 relief valve
    went from 0.996 to 0.504 kg/s. `test_dmdot_dT_choke_raises` now
    checks that the forward solve passes at 0.98× the reported choke and
    fails at 1.05×. Three related fixes were needed to make the
    bisection honest:
    - *Supersonic-root capture.* For a large loss (K ≈ 20 dropping more
      than about half the inlet pressure) the linearized initial guess
      over-shot far enough that Newton landed on the supersonic root
      while the subsonic one still existed, so the K = 20 fitting above
      stopped solving at outlet Mach 0.52. `compressible_changing_area_K`
      now restarts from the ideal-gas subsonic twin of a supersonic
      result (`_subsonic_twin_PT`); the same fitting solves to outlet
      Mach ~0.79. It also keeps a negative-pressure initial guess
      physical so a far-past-choke call fails with a "no subsonic outlet
      state" message instead of a refused flash.
    - *Upper bracket.* `_ideal_gas_G_max(static state)·A` is not an
      upper bound for a constant-area component: it corresponds to inlet
      Mach ~0.58, and a low-loss bend or short pipe passes more. The
      inverse solves now bracket with `_subsonic_mdot_bound` (sonic
      inlet; 2× the ideal throat flux for contractions), also in the
      network's multi-component inverse walker, and `_fanno_choke_mdot`
      refuses to report a "choke" if its upper bound turns out feasible.
    - *Bend K.* `Bend.dmdot_dT` located the choke with the K frozen at
      its first mdot seed; it now re-evaluates K(Re) at every trial.

27. **[bug] ✅ `adiabatic_expansion_solver` could return unconverged
    with a stale state.** The Newton step divided by Cp alone, leaving
    out the kinetic term `−(v²/ρ)(∂ρ/∂T)_P`, so near Mach 1 each step
    over-shot by ~30%; when the 8 iterations ran out it returned
    silently with `fs.AS` one step behind. It now uses the full
    derivative and raises on non-convergence. This is the choked-branch
    outlet state of `compressible_dA`.

28. **[polish] ✅** The R7 choke diagnostic skipped inlet Mach ≤ 0.01,
    the regime in which a long line runs out of pressure (fLmax/D ≈
    7,700 there); the cutoff is now 1e-4. Module and class docstrings
    brought up to date; isothermal dP/dL comment sign corrected.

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

33. **[polish] Line references in §1 and §3 of this file are stale**
    (they predate the `FlowState` refactor); the function names are
    still right.

---

## 8. Generic K-correlation `Fitting` (2026-11-22)

What changed:
- Added `Base_Fitting` / `incompressible.Fitting` / `compressible_flow.Fitting`, backed by the [fitting_correlations.py](fitting_correlations.py) registry.
- The registry covers Crane valves, bends, sharp and conical area changes, Crane tee legs, Hooper 2-K and Darby 3-K.
- Tees are modelled as two leg fittings beside a lossless junction. Each leg carries an assumed `branch_fraction`.
- The existing Bend, Valve, CheckValve, Contraction_Expansion and Orifice classes and their save-file kinds are unchanged.
- This first pass is headless only.

Follow-ups:

34. **[polish] GUI support.**
    - The canvas cannot place a `Fitting` yet.
    - The hand-built Crane valve and check-valve editor pages in [gui/widgets/fitting_editors.py](gui/widgets/fitting_editors.py) store only the resulting scalar K, so the correlation and its inputs are lost on save.
    - Generating the editor form from the registry would fix both: `correlation_arguments()` gives the accepted and required params, and `KCorrelation.lengths` says which ones need a unit dropdown.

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

## Cross-cutting themes

- **Linearizations at inlet conditions are pervasive** (compressible_K,
  compressible_pipe_segment). Both are first-order in some quantity that can
  vary 50-100% across a single element. The remedies (higher-order
  integrator for pipes, fallback-to-rigorous-solver for valves) are
  well-scoped.

- **Choke / cavitation detection is reactive everywhere.** Compressible flow
  errors after the fact; incompressible flow does not detect cavitation at
  all. In both cases the cheap predictive check (closed-form Fanno choke
  length; sigma = (P_1 - P_v)/dP) is far more actionable than waiting for
  the numerics to fail.  *Status: real-gas choked-flow detection for
  fittings is implemented via `choked_mass_flux` (R1.5); internal-throat
  (vena contracta) choke check on valves is now wired through the new
  `minimum_diameter` parameter (R2); predictive ideal-gas
  Fanno / isothermal choke diagnostic for line segments now warns at
  `Line_Segment.dP_dT` entry (R7); incompressible Valve / CheckValve
  cavitation now flagged by the ISA-75.01 three-regime gate when `F_L`
  and `vapor_pressure_si` are supplied (R5); Orifice cavitation check
  on the forward `dP` path resurrected from a long-standing dead-code
  bug (R5.5).  The `choked_mass_flux` isentrope march now floors its
  internal temperature search just above the mixture cricondentherm so
  it cannot enter the two-phase dome — a single-phase root below that
  floor raises the new `TwoPhaseIsentropeError` instead of CoolProp's
  cryptic "stationary point" failure (single-phase scope is explicit).
  `Line_Segment.dmdot_dT` reports the true friction-limited Fanno choke
  on the choked branch via the new `_fanno_choke_mdot` feasibility-
  boundary bisection rather than the looser isentropic-nozzle bound.*

- **The network walk is the natural enforcement point for both
  cavitation checks and the negative-pressure sanity floor.** Absolute
  pressures are known there. Cleanest place to surface warnings to the GUI.

- **Author already knew about most of the analytical limitations**
  (`compressible_K` docstring acknowledges the entropy / temperature
  approximation; `compressible_changing_area_K` exists as the rigorous
  alternative). The fixes are mostly about *invoking* the rigorous path when
  the linearized one is out of validity, not about new derivations.

- **[cross-cutting, architecture] AbstractState does not carry velocity. ✅ DONE.**
  Introduced [`FlowState`](compressible_flow.py) — a container bundling
  `(AS at static, mdot, A_local, z, cached phase-envelope limits)` — and
  refactored the compressible layer to take it as the calling unit
  throughout. `v`, `Ma`, stagnation enthalpy, and gravitational PE are
  derived properties on the container, so the static/stagnation
  distinction is now operative rather than implicit in docstrings.
  Bare functions (`compressible_K`, `compressible_changing_area_K`,
  `compressible_changing_area`, `compressible_pipe_segment`,
  `choked_mass_flux`) and component `dP_dT` methods now all take
  FlowState; the network walk in
  [compressible_network.py](compressible_network.py) constructs one
  FlowState at each edge inlet and passes it through the component
  chain.  Side benefits: area-change discontinuities between
  consecutive components are absorbed automatically (via `_area_match`
  → `compressible_changing_area_K(K=0)`), and the phase-envelope kwargs
  no longer thread through every call signature.

  *Bug fixed as a consequence:* `choked_mass_flux` now builds its
  stagnation reference from `fs.h_stagnation = h_static + v_in**2/2`
  instead of taking `AS.hmass()` literally — the old code claimed AS
  was at stagnation in the docstring while every caller passed static,
  silently undercounting `h0` by `v_in**2/2`.  Validation: at P=20 bar,
  T=300 K methane-rich mixture, the choked mass flow rises ~15% when
  v_in is raised from ~0 to ~a/2 — under the old code these would have
  returned the same value.  See
  `test_compressible_K_choke_roundtrip` in
  [textbook_test_functions.py](textbook_test_functions.py).

- **[cross-cutting, model] Check valves: sealing-K model replaced by a
  perfect seal. ✅ DONE (2026-07-14).**  The old reverse-flow model (a
  `K = _SEALING_K ≈ 1e9` shadow via `_reversed_component`) leaked more
  as reverse ΔP grew — backwards from real check valves, which seat
  harder at higher reverse differential.  Both solvers now treat a
  check-valved edge as a complementarity condition passing exactly zero
  reverse flow: the incompressible solver replaces the edge's pipe
  equation with a smoothed Fischer-Burmeister row
  (`_CHECKVALVE_FB_EPS`), the compressible solver detects
  "CV edge + reverse trial mdot" at walk time and swaps the pipe
  equation for `mdot / mdot_ref`.  Sealed-edge flows are snapped to
  exactly 0 in results; post-solve reporting shows the CV holding the
  full held ΔP; dead-leg nodes isolated behind sealed seats are warned
  as indeterminate.  Deleted: `_SEALING_K`, the tanh K-blend
  (`_check_valve_signed_dP`), the two-shot `mdot_init=0` retry,
  `_SEALED_K_THRESHOLD` / `_sealed_outlet_PT` /
  `_is_sealed_check_valve` and the clamped sealed-outlet machinery.
  The previously "over-determined sealed CV" warning case now
  converges cleanly (see `_test_check_valve_sealed` in
  [compressible_network.py](compressible_network.py)).  Historical
  DONE entries above that mention the sealing-K short-circuit describe
  the pre-2026-07 behavior.  `parallel.py` is out of scope (no CV
  special-casing; a CV in a parallel branch acts as a plain K fitting).
