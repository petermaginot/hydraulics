# Transient vessel blowdown / filling — `transient.py`

This document covers the single-phase transient model: lumped vessels joined to each other and to constant-state boundaries by quasi-steady chains of the existing compressible components. It is the first step toward multiphase and transient flow; see [improvements.md](improvements.md) T1–T10 for what comes next.

Files:
- [transient.py](transient.py): `Vessel`, `Boundary`, `Connection`, `Transient_Model`, `TransientResult`, and the validation self-tests.
- [vessel_heat.py](vessel_heat.py): the inside-wall natural-convection coefficient.
- [compressible_flow.py](compressible_flow.py): `chain_mdot_for_outlet_P`, the chain flow solve, which is shared with the network's inverse-mode edges.

Run the self-tests with `python transient.py` (about 40 s).

## Approach and sources

The model is a lumped (0-D) vessel with a quasi-steady flow path. This is the standard engineering approach:
- the BLOWDOWN code of Haque et al., as summarised by [Richardson & Saville, IChemE Symposium Series 130](https://www.icheme.org/media/25273/major-hazards-onshore-and-offshore-icheme-symposium-series-130-1992-16-richardson.pdf);
- [HydDown](https://github.com/andr1976/HydDown) ([manual](https://andr1976.github.io/HydDown/manual.html), [JOSS paper](https://doi.org/10.21105/joss.03695));
- the [BYU tank blowdown notes](https://www.et.byu.edu/~wheeler/Tank_Blowdown_Math.pdf).

The vessel is uniform in space but changes in time. The chain carries so little gas that its flow adjusts at once to the current end states.

This model generalizes the CompressedGasTankModel script ([repo](https://github.com/petermaginot/CompressedGasTankModel)). That script stepped on moles removed and had no flow equation. This model adds a time axis, real flow paths and finite-rate heat transfer.

## Equations

The integrator carries three variables per vessel: gas mass `m`, gas internal energy `U`, and wall temperature `T_w`. It also carries the cumulative mass passed per connection.

```
dm/dt              = Σ ṁ_in − Σ ṁ_out
dU/dt              = Σ ṁ_in·Ĥ_up − Σ ṁ_out·Ĥ_gas + h_in·A_in·(T_w − T_gas)
m_w·c_w·dT_w/dt    = h_out·A_out·(T_amb − T_w) − h_in·A_in·(T_w − T_gas)
```

where (SI units throughout; the `Vessel` argument that sets each input is in brackets):

| Symbol | Meaning | Units |
|---|---|---|
| `t` | time | s |
| `m` | gas mass in the vessel (integrated) | kg |
| `U` | gas internal energy in the vessel, `m·Û` (integrated) | J |
| `T_w` | lumped wall temperature (integrated) [initial value `T_wall0`] | K |
| `ṁ_in`, `ṁ_out` | mass flow magnitude of one connection into / out of the vessel. Each sum runs over the open connections flowing that way at this instant, with the flow from `chain_mdot_for_outlet_P` | kg/s |
| `Ĥ_up` | specific stagnation enthalpy of the upstream node of an inflowing connection: another vessel's gas, or a boundary at its (P, T) | J/kg |
| `Ĥ_gas` | specific stagnation enthalpy of this vessel's gas at its current (ρ, T); the enthalpy that leaves with outflow | J/kg |
| `T_gas` | gas temperature, recovered from (m, U) each step | K |
| `h_in` | inside heat-transfer coefficient, gas ↔ wall [`h_inner`: `"calc"` or a number] | W/m²/K |
| `A_in` | inside wall area in contact with the gas [`inner_area`] | m² |
| `h_out` | outside heat-transfer coefficient, wall ↔ ambient [`h_outer`; default 0, insulated] | W/m²/K |
| `A_out` | outside wall area [`outer_area`; default `inner_area`] | m² |
| `T_amb` | ambient temperature [`T_ambient`; default `T0`] | K |
| `m_w` | wall mass [`wall_mass`] | kg |
| `c_w` | wall specific heat [`wall_cp`; default 490, carbon steel] | J/kg/K |

The hat marks a specific (per-unit-mass) property, as in Felder & Rousseau: `Ĥ` is specific enthalpy and `Û` specific internal energy. This keeps `Ĥ` distinct from the heat-transfer coefficients `h_in` and `h_out`. `Vessel.cylinder()` derives `inner_area`, `outer_area`, `wall_mass` and the natural-convection length `L_char` from the diameter, length, wall thickness and head type. Near equalization, `Ĥ_up` is blended toward the mean of the two nodes' enthalpies (see [Near equalization](#near-equalization)).

- **Inflow enthalpy.** Vessels and boundaries are stagnant, so their static enthalpy is their stagnation enthalpy. Chains are adiabatic and conserve stagnation enthalpy. The energy entering a vessel is therefore ṁ times the *upstream node's* enthalpy, whatever the chain's outlet temperature.
- **Neglected term.** The `g·Δz` of a chain with an elevation change is left out of the vessel balance. It is kept in the chain's pressure walk.
- **T and P recovery.** From `(ρ = m/V, Û = U/m)`, `_solve_T` runs Newton on T using CoolProp `DmassT_INPUTS` flashes.
  - A (ρ, T) flash is a direct evaluation of the equation of state.
  - Each vessel's private AbstractState carries a gas phase hint. This skips the mixture phase-stability search: about 27 ms → 0.02 ms per flash for a five-component HEOS gas.
  - A two-phase check after every recovery keeps the hint honest:
    - pure fluid below T_c: is the density between the saturated vapour and liquid densities;
    - mixture: is the state inside the traced envelope (`_inside_envelope`).
  - A two-phase vessel stops the run with a clear message. The results up to the last sample are kept.

### Thermal modes (`run(thermal=...)`)

| Mode | Behaviour |
|---|---|
| `energy_balance` (default) | The equations above. Needs `wall_mass > 0`. |
| `adiabatic` | No heat transfer between the gas and the vessel wall |
| `isothermal` | Gas held at T0. |
| `equilibrium` | Gas and wall share one temperature (infinite `h_in`). The integrated variable is `E = U + m_w·c_w·T`, and T comes from Newton on `Û + (m_w c_w/m)·T = E/m`. This is the blog model with a time axis; its (P, T) path does not depend on the flow rate. |

### Inside heat-transfer coefficient

`h_inner="calc"` uses natural convection in Churchill–Chu form, from the [`ht` library](https://ht.readthedocs.io/en/latest/ht.conv_free_immersed.html):
- vertical vessel: the vertical-plate form over the vessel height;
- horizontal vessel: the horizontal-cylinder form over the diameter.

**Head area and orientation.** `inner_area` from `Vessel.cylinder` is the full inside area from `fluids.TANK`, heads included. Two hemispherical heads with no shell give A = πD² exactly. One coefficient applies to all of that area, although the flatter parts of the heads face up or down rather than sideways.

A check on a 1 m sphere of methane, with the wall 20 K warmer than the gas (blowdown), split the area at a 45° slope:
- the steep band uses the vertical-plate form over its own height;
- the flat parts use the VDI horizontal-plate form ([`ht` `Nu_free_horizontal_plate`](https://ht.readthedocs.io/en/latest/ht.conv_free_immersed.html)), with L = area / perimeter of the projected disc.

| h [W/m²K] | 50 bar (Ra ≈ 1e13) | 5 bar (Ra ≈ 6e10) |
|---|---|---|
| Current model: vertical plate over the full height | 85.4 | 14.2 |
| Steep band, 71 % of the area | 86.0 | 14.4 |
| Bottom flat part, warm face up (unstable), 14.6 % | 152 | 24.9 |
| Top flat part, warm face down (stable), 14.6 % | 14.0 | 4.4 |
| **Split, area-weighted average** | **85.1** | **14.5** |

The single correlation holds up for two reasons:
- **Length barely matters.** At these Rayleigh numbers the vertical-plate h barely depends on length, so a squat vessel's short height costs little.
- **The heads cancel.** The bottom head's h rises about 1.8× and the top head's falls about 6×, and the two cancel when both face the gas. They also cancel while filling, with the roles swapped.

By this 45° measure, 64 % of a 2:1 semi-elliptical head is flat, against 29 % of a hemispherical one.

The split would matter in two cases: when only one head faces the gas (a liquid covering the bottom head), or with a separate wall temperature per zone (improvements.md T10). These are external flat-plate correlations applied to a concave inside surface, and data for stable, downward-facing heated surfaces scatter widely.

Properties are taken at the bulk gas state. [Woodfield et al. 2007](https://www.jstage.jst.go.jp/article/jtst/2/2/2_2_180/_article) found discharge data consistent with natural convection. Filling is mixed convection; that correlation is not implemented yet (T8), so the run warns when a vessel fills in `energy_balance` mode. A numeric `h_inner` overrides the correlation. `h_outer` and `T_ambient` are user inputs (default: insulated outside).

## Chain flow and choking

`chain_mdot_for_outlet_P(components, fs, P_in, T_in, A_in, z_in, P_out)` returns `(ṁ, choked)`. It has two fast paths:
- **One component:** the component's own `dmdot_dT`.
- **Several components:** brentq over a forward walk of the chain.

When either path fails because the chain chokes, the helper locates the choke directly. `_fanno_choke_mdot` bisects on whether the forward walk succeeds. If `P_out` is at or below the walked exit pressure at that flow, the chain is choked. Otherwise `[~0, ṁ_choke]` brackets the subsonic root.

This closed a gap in the steady network solver as well (improvements.md item 38). A choked multi-component inverse edge, such as pipe + valve to atmosphere, used to return the zero-flow penalty instead of the choked flow. `_test_inverse_multi_component_choke` covers it.

Two smaller changes went with it:
- **New choke case raises `ChokedFlowError`.** `compressible_dA` Mode 2 used to raise a plain `RuntimeError` when the outlet would be supersonic, for example an orifice venting from 150 bar to atmosphere into its own pipe area. It now raises `ChokedFlowError` carrying the choke, so callers can clamp. That is still a `RuntimeError` subclass, so existing handlers are unaffected.
- **`FlowState.choked` flag.** Mode 2 sets it so a caller can tell a choked return from a subsonic one; Mode 2 returns normally in both cases.

**Nodes are reservoirs.** Vessels and boundaries are stagnant, so their (P, T) is a stagnation state. The chain flow solve, however, takes its inlet (P, T) as static at the inlet area, and the two ends are handled differently:
- **Upstream end.** The node is given a flow area 100× the chain's largest component area (`_RESERVOIR_AREA_FACTOR`). The node velocity is then below Ma 0.01 even with a sonic throat, so static ≈ stagnation (improvements item 29). The chain starts with an isentropic acceleration into its first component; add an entrance `Fitting` for an entrance loss.
- **Downstream end.** The node's pressure is matched to the static pressure at the last component's outlet area. The jet discharges at that pressure and its kinetic energy is dissipated in the receiver, which is a full exit loss. The energy balance is unaffected, because the receiving vessel is credited with the upstream stagnation enthalpy.

**Reservoir consistency (`reservoir_inlet=True`).** A component's own `dmdot_dT` absorbs the reservoir-to-component acceleration once, at the *seed* flow, and then treats that static state as a fixed inlet. From a reservoir its answer therefore depends on the seed. A plain valve from 20 bar to 15 bar returned 1.44–1.56 kg/s depending on the seed, against 1.29 kg/s from the forward walk; a vessel blowdown through one valve started 19 % high.

The transient model therefore asks the helper to confirm a single-component answer with a forward walk:
- **subsonic:** the walked outlet must be within 1e-5 of the driving drop of P_out;
- **choked:** the walk must fail just above the answer and pass 1 % below it.

If the check fails, the helper uses the forward-walk solve, seeded with the fast answer. The 1 % margin exists because the isentropic area-change kernel cannot integrate within about 0.1 % of a sonic throat. As a result, a choked valve answer can be accepted up to 1 % high.

A choked orifice always passes the check, because its choke comes from the stagnation state, which the area match preserves. So the common blowdown case stays on the cheap path: about 5 ms per evaluation choked and about 30 ms subsonic.

The network keeps the unchecked path (`reservoir_inlet=False`). There, node areas default to the first component's area, and at a converged solution the seed equals the answer.

Test: `_test_single_component_consistency`, which fails without the check.

**Direction and check valves.** Flow follows the sign of ΔP. Reverse flow walks the reversed chain (`network._reversed_component`), and a chain containing a `CheckValve` passes no reverse flow.

### Near equalization

As ΔP → 0 the quasi-steady flow goes as √ΔP, so d(ṁ)/d(ΔP) is unbounded. An explicit integrator then sits at its stability limit around equalization, and the flow flips sign from step to step. RK23's amplification factor is negative for steps between about 1/λ and 2.5/λ. Each flip carries one node's gas out and the other node's gas back, so the two mix spuriously.

Two regularizations act inside `|ΔP| < _LINEAR_DP_REL·P`:
- **Linear band.** The flow is linear in ΔP, scaled from a real solve at the band edge, so its slope is bounded.
- **Energy blend.** The energy carried is blended from the upstream enthalpy (at the band edge) to the mean of the two node enthalpies (at ΔP = 0). A zero-mean oscillation of mass then carries almost no net energy.

The band has to be wider than the oscillation. The first version used 1e-4, but the swings reached |ΔP|/P ≈ 7e-3 (found by the independent review). With that band:
- a fill left running drifted 494 → 410 K over 200 s;
- two equalized vessels at 213 / 328 K drifted to 287 / 288 K over 2000 s.

With the band at **1e-2** the same runs drift 0.2 K over 200 s and about 1.5 K over 2000 s. `_test_no_drift_after_equalization` checks this.

The price:
- the last 1 % of a pressure difference equalizes on a linear rather than a square-root law, which is a little slower;
- the gas moved in that last 1 % carries a blended enthalpy. In the two-vessel test the draining vessel's entropy changes by −0.8 J/kg/K, about 0.2 K, instead of exactly zero.

`stop_at_equilibrium` (default on) ends the run at |ΔP|/P < 1e-4 across every open chain; sealed check valves are excepted. With wall heat transfer the gas keeps changing after that point. Pass `stop_at_equilibrium=False` to follow it. Expect slow runs in that case: the 2000 s two-vessel case takes about 100 s, because the step size is held at the equalization time scale.

### Integration

- **Integrator.** `solve_ivp(method="RK23")` with error control. Each right-hand-side evaluation costs one chain solve per open connection.
  - Typical cost: about 5 ms for a choked orifice, about 30 ms subsonic, and about 0.1 s for a choked pipe + valve. Cost rises near equalization, where the step size is held at the equalization time scale.
  - The implicit methods (BDF, Radau, LSODA) were tried and rejected. Their trial states (Newton iterates, finite-difference Jacobian columns) went far outside the physical range: negative vessel mass, a 37 K gas.
- **Chunked integration.** The time axis is cut into chunks at every sample time and at every open/close time. Each chunk is a fresh `solve_ivp` call seeded with the previous step size. Chain states are recorded at the chunk ends: exit P/T, minimum component-outlet T, and the choked flag.
- **Events.** `P_stop` (any crossing) and equalization are terminal events.
- **Failures.** A solver failure ends the run, and the samples so far are kept, with the reason in `stop_reason`. Failures include a two-phase vessel, a chain that cannot be solved, and a temperature recovery that does not converge.
- **Two-phase check gaps.** For a mixture, the check needs the traced envelope. If the trace failed, or the vessel cools below the coldest traced temperature, the run warns once that two-phase states cannot be detected there.

### Quasi-steady validity

`run()` warns when either condition looks doubtful. Both thresholds are heuristic ("an order of magnitude"), not taken from a source.
- **Hold-up:** a chain's pipe volume is over 10 % of a connected vessel's volume.
- **Transit time:** a chain's acoustic transit time L/c is over 10 % of the vessel's time constant m/ṁ.

Beyond those limits pipe hold-up (T2) or pressure waves (T6) matter. Fast pipeline ruptures need a 1-D model, such as the method of characteristics ([City Univ. thesis](https://openaccess.city.ac.uk/id/eprint/7934/1/Modelling_of_linebreak_in_high-pressure_gas_pipes.pdf), [Hazards 30](https://www.icheme.org/media/25696/hazards-30-paper-30-yi.pdf)).

## Validation (`python transient.py`)

| Test | Reference | Result |
|---|---|---|
| `_test_ideal_gas_closed_form` | Wheeler Eqs. 23, 26, 27. N₂ at 5 bar through a choked orifice, τ = m0/ṁ0. | Isothermal P within 0.14 %. Adiabatic P within 0.22 % and T within 0.20 %. 80 % pressure loss at 1.29τ (adiabatic) and 1.61τ (isothermal); Wheeler gives 1.3–1.6τ. |
| `_test_equilibrium_vs_tank_model` | `Vessel_blowdown.py` (blog post 3): CH₄ at 1400 psig / 260 K in 1 m of 36″ × 0.5″ pipe, run locally to 106967 Pa. | 211.96 K vs 212.06 K. |
| `_test_haque_i1` | Haque et al. N₂ test I1, digitized in HydDown's [N2_Exp_I1.yml](https://github.com/andr1976/HydDown/blob/main/validation/N2_Exp_I1.yml) (MIT). HydDown's inputs, Cd = 0.8. | See the notes below the table. |
| `_test_two_vessel_equalization` | Conservation, adiabatic. The draining vessel should follow an isentrope. | Mass and U conserved to 1e-16 (by construction). Draining-vessel Δs = −0.8 J/kg/K, from the near-equalization enthalpy blend. |
| `_test_single_component_consistency` | One valve vs the same valve behind a 1 mm pipe stub. | Initial ṁ within 1.7e-4, P history within 3e-5 of P0. Without the reservoir check: 19 % high. |
| `_test_adiabatic_filling` | Ideal-gas `T → γ·T_supply` (derived in the docstring). Ar into a near-empty vessel. | 498.27 K vs 498.34 K expected. |
| `_test_no_drift_after_equalization` | The same fill run on to 100 s. | −0.08 K drift from 20 s to 100 s. |
| `_test_check_valve_blocks_reverse`, `_test_close_event`, `_test_vessel_to_dict_round_trip` | Behaviour. | Pass. |

**Haque I1 results.**

| Cd | Max \|P − P_meas\| | Max relative P error | Min gas T | Inner wall vs measured |
|---|---|---|---|---|
| 0.8 (HydDown's value) | 3.3 % of P0 | 38 % (late in the run) | 194 K at 36 s | within 5.7 K |
| 0.70 (best fit for this model) | 2.6 % of P0 | 7.4 % | 199 K | within 5.8 K |

The measured gas minimum is 188 K at the bottom and 207 K at the top.

**Why the two Cd values differ.** HydDown's Cd = 0.8 was tuned ("set to 0.8 in order to match the vessel pressure profile") inside its ideal-gas orifice equation. That equation uses k = cp0/cv0 with the real density. This model's orifice is a real-gas isentropic nozzle to the vena contracta, which passes 6 % more at 150 bar / 288 K and about the same below 10 bar.

These checks were made while choosing the tolerances:
- Substituting HydDown's own orifice equation into this model gave the same late-time relative error, so the vessel model and HydDown agree.
- Doubling h_inner or switching to HydDown's Nu(Ra) correlation barely moves the pressure history.

**Reading the error metric.** Late-blowdown pressure is an exponential tail. A −20 % relative error at 40 s is only about 4 % of the mass vented by then. The test therefore checks the absolute error as a fraction of P0.

**Limits of the lumped model.** The measured gas is stratified by up to 20 K, which a single gas temperature cannot capture. The lumped wall cools less than the measured inner surface, as HydDown also reports.

## Usage

```python
import CoolProp.CoolProp as CP
from compressible_flow import Line_Segment, Valve
from transient import Transient_Model, Vessel
from component_classes import ureg

AS = CP.AbstractState("HEOS", "Nitrogen")
model = Transient_Model()
model.add_vessel(Vessel.cylinder(
    "V1", D_i=ureg.Quantity(60, "inch"), length=ureg.Quantity(20, "ft"),
    wall_thickness=ureg.Quantity(1, "inch"), P0=ureg.Quantity(1450, "psi"),
    T0=300.0, orientation="horizontal", h_outer=10.0, T_ambient=300.0))
model.add_boundary("flare", P=ureg.Quantity(16, "psi"), T=300.0)
model.add_connection("bdv", "V1", "flare", [
    Line_Segment(roughness=4.5e-5, id_val=ureg.Quantity(1.939, "inch"),
                 length=30.0, elevation_change=0.0),
    Valve(Di=ureg.Quantity(1.939, "inch"), K=3.0),
], open_at=0.0, close_at=None)
result = model.run(AS, t_end=900.0, P_stop=ureg.Quantity(100, "psi"))
print(result.summary())
result.plot()
```

`TransientResult` holds SI arrays:
- `t`;
- `vessels[name]`: `P_Pa`, `T_K`, `T_wall_K`, `m_kg`;
- `connections[name]`: signed `mdot_kgs`, `choked`, `P_exit_Pa`, `T_exit_K`, `T_min_K`, `T_downstream_K`, `mass_kg`;

plus `stop_reason` and `warnings`. `T_min_K`, the coldest component outlet along the chain, is the number to compare with a minimum design metal temperature.

`T_downstream_K` is the gas temperature at the downstream node's pressure, at the chain's outlet area. It comes from energy conservation through the adiabatic chain: `Ĥ(P_down, T) + ½(ṁ/ρA_out)² = Ĥ_up`.
- **Not choked:** it equals `T_exit_K`.
- **Choked:** the chain exit sits above the downstream pressure, and this adds the jet expansion the chain does not model.

It is the temperature at the start of the pipeline or header a vent discharges into. As the flow dies away it approaches the vessel gas temperature, because the chain is adiabatic: real pipe walls would warm the gas.

**Vessel geometry.** `Vessel.cylinder` takes flat, 2:1 `"ellipsoidal"` or `"hemispherical"` heads (`heads=`). It is sized by tangent-to-tangent `length` or by total `volume`. Geometry comes from `fluids.TANK`: the inside tank gives volume and inner area, and `add_thickness(t)` gives the outer area and the wall mass `ρ_w·(V_out − V_in)`.

**Worked example.** `example_vessel_blowdown_kimray()` in [examples.py](examples.py):
- 5 bbl, 36″ OD × 1.5″ WT vessel with 2:1 heads, starting at 1000 psig / 80 °F (C1/C2 gas);
- 2″ Sch 80 vent with six threaded ells and a wide-open Kimray 2200 (Cv 4.0, 3/8″ seat);
- discharging into an 8″ pipeline at 40 psig.

Results:
- the valve is choked for about 108 s;
- the gas reaches about 100 psig at 102 s;
- the vessel gas bottoms out near −65 °F, while the 1841 kg wall drops only 5 °F;
- the gas entering the 8″ line reaches about −74 °F.

The run takes about 2 minutes.

For a natural gas through a choked vent, the chain exit is often inside the two-phase envelope even when the vessel is not. The run warns about that (condensation likely; the chain itself is solved on the metastable gas root, as in the network solver). It stops if the vessel itself crosses into the envelope.

## Limitations

- **Single phase.** Multiphase is roadmap item T7.
- **Quasi-steady chains.** Chain hold-up and pressure waves are ignored (T2, T6).
- **Lumped walls.** One wall node per vessel; Biot effects and composite walls are T4.
- **Instantaneous valves.** Open/close only; ramps are T5.
- **Constant boundaries.** Boundary P and T are fixed for the whole run.
- **No GUI yet (T1).**
