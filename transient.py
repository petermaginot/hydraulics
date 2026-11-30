"""Transient vessel depressurization / pressurization, single-phase gas.

One or more lumped vessels and constant-state boundaries, joined by
series chains of the existing compressible components (Line_Segment,
Valve, CheckValve, Orifice, Fitting, Bend, Contraction_Expansion).
Typical uses: a vessel blown down to atmosphere through a vent line, a
vessel filled from a supply header, two vessels equalizing.

Model (see transient.md for the full write-up and sources)
---------------------------------------------------------
* Each vessel is one well-mixed control volume (0-D).  The state carried
  by the integrator is its gas mass m, gas internal energy U, and one
  lumped wall temperature T_w.  T and P are recovered from
  (rho = m/V, u = U/m) with a 1-D Newton iteration on T using CoolProp
  (rho, T) flashes.

      dm/dt = sum(mdot_in) - sum(mdot_out)
      dU/dt = sum(mdot_in * H_upstream) - sum(mdot_out * H_gas)
              + h_in * A_in * (T_w - T_gas)
      m_w c_w dT_w/dt = h_out * A_out * (T_amb - T_w)
                        - h_in * A_in * (T_w - T_gas)

  where (SI units; the Vessel argument that sets an input in brackets)
      t           time [s]
      m           gas mass in the vessel [kg] (integrated)
      U           gas internal energy in the vessel, m*u [J] (integrated)
      T_w         lumped wall temperature [K] (integrated) [T_wall0]
      mdot_in,    mass flow magnitude of one connection into / out of the
      mdot_out    vessel [kg/s]; each sum runs over the open connections
                  flowing that way
      H_upstream  specific stagnation enthalpy of an inflowing
                  connection's upstream node (another vessel's gas, or a
                  boundary at its (P, T)) [J/kg]
      H_gas       specific stagnation enthalpy of this vessel's gas at its
                  current (rho, T), carried out by outflow [J/kg]
      T_gas       gas temperature, recovered from (m, U) [K]
      h_in        inside heat-transfer coefficient, gas <-> wall
                  [W/m^2/K] [h_inner: "calc" or a number]
      A_in        inside wall area in contact with the gas [m^2]
                  [inner_area]
      h_out       outside heat-transfer coefficient, wall <-> ambient
                  [W/m^2/K] [h_outer; default 0, insulated]
      A_out       outside wall area [m^2] [outer_area; default inner_area]
      T_amb       ambient temperature [K] [T_ambient; default T0]
      m_w         wall mass [kg] [wall_mass]
      c_w         wall specific heat [J/kg/K] [wall_cp; default 490]

  Capital H is specific enthalpy (J/kg, not total J) so that lowercase h
  is left for the heat-transfer coefficients.  Near equalization
  H_upstream is blended toward the mean of the two nodes' enthalpies
  (_LINEAR_DP_REL).

  The vessel is stagnant, so its static enthalpy is its stagnation
  enthalpy.  Every chain is adiabatic, so stagnation enthalpy is conserved
  along it and the energy entering the downstream vessel is mdot times the
  *upstream* node's enthalpy, whatever the chain's outlet temperature.
  The g*dz term of a chain with an elevation change is neglected in the
  vessel energy balance (it is kept in the chain's pressure walk).

* Each chain is quasi-steady: its mass flow at any instant is the steady
  compressible flow between the current end states
  (compressible_flow.chain_mdot_for_outlet_P, which handles choking).
  This holds when the gas held up in the chain is small next to the
  vessel inventory and the chain's acoustic transit time is short next to
  the blowdown time; run() warns when either looks doubtful.  Both nodes
  of a chain are reservoirs (stagnant).  The upstream one is given a large
  flow area (_RESERVOIR_AREA_FACTOR), so a chain starts with an isentropic
  acceleration into its first component (no entrance loss unless a Fitting
  for one is included).  At the downstream end the chain's outlet static
  pressure is matched to the node pressure, so the exit jet's kinetic
  energy is lost to the receiver (a full exit loss).

* Flow direction follows the pressure difference.  Reverse flow walks the
  reversed chain (each component's reversed shadow, network.
  _reversed_component); a chain containing a CheckValve passes no reverse
  flow.

* Thermal modes (run(thermal=...)):
    "energy_balance"  the equations above (default).
    "adiabatic"       no heat transfer; the wall is ignored.
    "isothermal"      gas held at its initial temperature.
    "equilibrium"     gas and wall share one temperature at every instant
                      (infinite inside coefficient; the integrated energy
                      is U + m_w c_w T).  This is the "medium speed"
                      blowdown of the CompressedGasTankModel script
                      (https://github.com/petermaginot/CompressedGasTankModel)
                      with a time axis; its (P, T) path does not depend on
                      the flow rate.

* Single phase only.  If a vessel's state enters the two-phase region the
  run stops and says so.  A chain outlet state inside the envelope gets a
  warning (the chain itself is solved on the metastable gas root, as in
  the network solver).

Usage
-----
    import CoolProp.CoolProp as CP
    from compressible_flow import Orifice
    from transient import Transient_Model, Vessel

    AS = CP.AbstractState("HEOS", "Nitrogen")
    model = Transient_Model()
    model.add_vessel(Vessel.cylinder("V1", D_i=0.273, length=1.524,
                                     wall_thickness=0.025, P0=150e5, T0=288.0,
                                     h_outer=5.0, T_ambient=288.0))
    model.add_boundary("atm", P=101325.0, T=288.0)
    model.add_connection("vent", "V1", "atm",
                         [Orifice(Di=0.0254, Do=0.00635, Cd_override=0.8)])
    result = model.run(AS, t_end=100.0)
    print(result.summary())
    result.plot()

Validation: `python transient.py` runs the self-tests at the bottom of
this file (closed-form ideal-gas blowdown, the CompressedGasTankModel
equilibrium case, the Haque et al. nitrogen blowdown I1, two-vessel
equalization, adiabatic filling, check valve, close event).
"""

import math
import warnings

import numpy as np
import CoolProp.CoolProp as CP
from scipy.integrate import solve_ivp

from component_classes import Base_CheckValve, _to_si
from compressible_flow import (
    FlowState, NoForwardFlowError, chain_mdot_for_outlet_P,
    _build_phase_limits, _dew_bounds, _inside_envelope,
    _metastable_gas_inside_envelope, _safe_update_PT,
)
from network import _reversed_component
import vessel_heat


_THERMAL_MODES = ("energy_balance", "adiabatic", "isothermal", "equilibrium")

# Flow area given to a chain's *upstream* node in the chain flow solve, as
# a multiple of the chain's largest component area.  A vessel or boundary
# is a reservoir: its (P, T) is a stagnation state, but the solve takes its
# inlet (P, T) as static at the inlet area. This reservoir area factor 
# approximates the assumed-stagnant conditions in the vessel by using an area
# 100 times larger than all of the connected components' largest area. At 100x the area the node
# velocity is below Ma 0.01 even when the chain has a sonic throat, so
# static ~ stagnation (improvements.md item 29).
#
# The downstream end does not use it.  The downstream node's pressure is
# matched to the static pressure at the last component's outlet area: the
# jet discharges at that pressure and its kinetic energy is dissipated in
# the receiver (a full exit loss).  The energy balance is unaffected, since
# the receiving vessel is credited with the upstream stagnation enthalpy.
_RESERVOIR_AREA_FACTOR = 100.0

# Near-equalization regularization.  As a depressurization/pressurization simulation
# approaches equilibrium, the quasi-steady mass flow changes proportional to
# sqrt(dP) as dP -> 0. d(mdot)/d(dP) is unbounded there.  An explicit
# integrator then sits at its stability limit around equalization and the
# flow flips sign from step to step (RK23's amplification factor is
# negative for steps between ~1/lambda and ~2.5/lambda).  Each reverse
# pulse carries one node's gas out and the next pulse the other node's gas
# back, so the two mix spuriously: a vessel filled from a supply and left
# running drifted from 494 K to 410 K over 200 s, and two equalized
# vessels at 213 K / 328 K drifted to 287 K / 288 K over 2000 s.
#
# The fix applies only inside a narrow band around equalization,
# |dP| < _LINEAR_DP_REL * P, with P the higher of the two node pressures.
# Inside it, two changes damp the oscillation:
#   * Linear flow law.  The flow is a straight line in dP through zero,
#     scaled from a real chain solve at the band edge.  d(mdot)/d(dP) is
#     then finite, so the integrator is stable and the sign flips die out.
#   * Blended enthalpy.  The enthalpy carried by the flow is blended from
#     the upstream node's value (at the band edge) to the mean of the two
#     nodes' values (at dP = 0).  Any back-and-forth flow that remains then
#     carries almost no net energy, so it cannot mix the two vessels.
#
# Band width.  The band has to be wider than the oscillation.  With
# _LINEAR_DP_REL = 1e-4 the swings reached |dP|/P ~ 7e-3, outside the
# band, and the drifts quoted above are from that setting.  With 1e-2 the
# same runs drift 0.2 K (fill, 200 s) and ~1.5 K (two vessels, 2000 s).
#
# Cost.  The last 1 % of a pressure difference equalizes on a linear
# rather than a square-root law, which is a little slower, and the gas
# moved in that last 1 % carries a blended rather than an upstream
# enthalpy.
_LINEAR_DP_REL = 1.0e-2

# Pressure difference (relative) at which stop_at_equilibrium ends a run.
_EQUALIZED_DP_REL = 1.0e-4

# Quasi-steady validity heuristics (not from a source; chosen as "an
# order of magnitude").  Warn when the gas volume of the chain's pipes is
# above this fraction of the connected vessel volume, or when the chain's
# acoustic transit time is above this fraction of the vessel's initial
# depressurization time constant m0/mdot0.
_QS_VOLUME_FRACTION = 0.1
_QS_TIME_FRACTION = 0.1


class VesselTwoPhaseError(RuntimeError):
    """A vessel's state entered the two-phase region (single-phase model)."""


# ---------------------------------------------------------------------------
# Model objects
# ---------------------------------------------------------------------------

class Vessel:
    """A lumped (0-D) gas vessel with a lumped wall.

    Args (pint Quantities or SI floats):
        name          : str.
        volume        : internal volume [m^3].
        P0, T0        : initial gas pressure [Pa] and temperature [K].
        inner_area    : wetted inside wall area [m^2] (gas <-> wall).
        outer_area    : outside wall area [m^2] (wall <-> ambient).
                        Default: inner_area.
        wall_mass     : wall mass [kg].  Required (> 0) for the
                        "energy_balance" thermal mode.  Default 0.
        wall_cp       : wall specific heat [J/kg/K].  Default 490 (carbon
                        steel).
        L_char        : natural-convection length [m]: gas height for a
                        vertical vessel, inside diameter for a horizontal
                        one.  Required when h_inner == "calc" and the run
                        uses thermal="energy_balance".
        orientation   : "vertical" (default) or "horizontal".
        h_inner       : "calc" (natural convection, vessel_heat.py) or a
                        fixed coefficient [W/m^2/K].
        h_outer       : outside coefficient [W/m^2/K].  Default 0
                        (insulated outside).
        T_ambient     : ambient temperature [K].  Default T0.
        T_wall0       : initial wall temperature [K].  Default T0.

    Use Vessel.cylinder() to derive the areas, wall mass and L_char from a
    diameter, length and wall thickness.
    """

    def __init__(self, name, volume, P0, T0, *, inner_area=0.0,
                 outer_area=None, wall_mass=0.0, wall_cp=490.0,
                 L_char=None, orientation="vertical", h_inner="calc",
                 h_outer=0.0, T_ambient=None, T_wall0=None):
        self.name = name
        self.volume_si = _to_si(volume, "m^3")
        self.P0_si = _to_si(P0, "Pa")
        self.T0_si = _to_si(T0, "K")
        self.inner_area_si = _to_si(inner_area, "m^2")
        self.outer_area_si = (self.inner_area_si if outer_area is None
                              else _to_si(outer_area, "m^2"))
        self.wall_mass_si = _to_si(wall_mass, "kg")
        self.wall_cp_si = _to_si(wall_cp, "J/(kg*K)")
        self.L_char_si = _to_si(L_char, "m")
        self.orientation = orientation
        self.h_inner = (h_inner if h_inner == "calc"
                        else _to_si(h_inner, "W/(m^2*K)"))
        self.h_outer_si = _to_si(h_outer, "W/(m^2*K)")
        self.T_ambient_si = (self.T0_si if T_ambient is None
                             else _to_si(T_ambient, "K"))
        self.T_wall0_si = (self.T0_si if T_wall0 is None
                           else _to_si(T_wall0, "K"))

        if not (self.volume_si and self.volume_si > 0.0):
            raise ValueError(f"Vessel {name!r}: volume must be positive.")
        if not (self.P0_si > 0.0 and self.T0_si > 0.0):
            raise ValueError(f"Vessel {name!r}: P0 and T0 must be positive.")
        if orientation not in ("vertical", "horizontal"):
            raise ValueError(
                f"Vessel {name!r}: orientation must be 'vertical' or "
                f"'horizontal', got {orientation!r}."
            )

    # Head shapes for Vessel.cylinder -> (fluids.TANK side name, head depth
    # as a fraction of D).  "ellipsoidal" is the common 2:1 semi-elliptical
    # head (depth D/4).
    _HEADS = {
        "flat": (None, 0.0),
        "ellipsoidal": ("ellipsoidal", 0.25),
        "hemispherical": ("spherical", 0.5),
    }

    @classmethod
    def cylinder(cls, name, D_i, length=None, wall_thickness=None, P0=None,
                 T0=None, *, volume=None, heads="flat",
                 orientation="vertical", wall_density=7850.0, wall_cp=490.0,
                 h_inner="calc", h_outer=0.0, T_ambient=None, T_wall0=None):
        """Cylindrical vessel with flat, 2:1 ellipsoidal or hemispherical
        heads.

        D_i is the inside diameter.  Give exactly one of `length` (the
        inside tangent-to-tangent shell length) or `volume` (the total
        inside volume; the shell length is then solved for).  The heads have
        the shell's wall thickness.

        Geometry comes from fluids.TANK, as in HydDown: the inside tank
        gives the volume and inner_area; tank.add_thickness(t) gives the
        outside tank, its outer_area, and the wall mass
        rho_w * (V_outside - V_inside).  For flat heads that is
        rho_w [pi/4 (D_o^2 - D_i^2) L + 2 (pi/4 D_o^2) t].

        L_char (natural convection) is the full inside height, shell plus
        both head depths, for a vertical vessel, and D_i for a horizontal
        one.

        Args (pint Quantities or SI floats where dimensional):
            heads : "flat" (default), "ellipsoidal" (2:1, depth D/4) or
                    "hemispherical".
            the rest: as Vessel.
        """
        import fluids

        if heads not in cls._HEADS:
            raise ValueError(
                f"Vessel.cylinder: heads must be one of {sorted(cls._HEADS)}, "
                f"got {heads!r}"
            )
        if (length is None) == (volume is None):
            raise ValueError("Vessel.cylinder: give exactly one of length or volume")
        if wall_thickness is None or P0 is None or T0 is None:
            raise ValueError("Vessel.cylinder: wall_thickness, P0 and T0 are required")
        side, a_ratio = cls._HEADS[heads]
        D = _to_si(D_i, "m")
        t = _to_si(wall_thickness, "m")
        rho_w = _to_si(wall_density, "kg/m^3")
        tank_kwargs = dict(D=D, horizontal=(orientation == "horizontal"),
                           sideA=side, sideB=side)
        if side is not None:
            tank_kwargs.update(sideA_a_ratio=a_ratio, sideB_a_ratio=a_ratio)
        if length is not None:
            tank_kwargs["L"] = _to_si(length, "m")
        else:
            tank_kwargs["V"] = _to_si(volume, "m^3")
        inside = fluids.TANK(**tank_kwargs)
        outside = inside.add_thickness(t)
        height = inside.L + 2.0 * a_ratio * D
        return cls(
            name,
            volume=inside.V_total,
            P0=P0, T0=T0,
            inner_area=inside.A,
            outer_area=outside.A,
            wall_mass=rho_w * (outside.V_total - inside.V_total),
            wall_cp=wall_cp,
            L_char=height if orientation == "vertical" else D,
            orientation=orientation,
            h_inner=h_inner, h_outer=h_outer,
            T_ambient=T_ambient, T_wall0=T_wall0,
        )

    def to_dict(self):
        return {
            "type": "Vessel", "name": self.name,
            "volume_m3": self.volume_si, "P0_Pa": self.P0_si,
            "T0_K": self.T0_si, "inner_area_m2": self.inner_area_si,
            "outer_area_m2": self.outer_area_si,
            "wall_mass_kg": self.wall_mass_si, "wall_cp_J_kgK": self.wall_cp_si,
            "L_char_m": self.L_char_si, "orientation": self.orientation,
            "h_inner": self.h_inner, "h_outer_W_m2K": self.h_outer_si,
            "T_ambient_K": self.T_ambient_si, "T_wall0_K": self.T_wall0_si,
        }

    @classmethod
    def from_dict(cls, payload):
        return cls(
            payload["name"], payload["volume_m3"], payload["P0_Pa"],
            payload["T0_K"], inner_area=payload["inner_area_m2"],
            outer_area=payload["outer_area_m2"],
            wall_mass=payload["wall_mass_kg"],
            wall_cp=payload["wall_cp_J_kgK"], L_char=payload["L_char_m"],
            orientation=payload["orientation"], h_inner=payload["h_inner"],
            h_outer=payload["h_outer_W_m2K"],
            T_ambient=payload["T_ambient_K"], T_wall0=payload["T_wall0_K"],
        )


class Boundary:
    """A reservoir held at constant (P, T): atmosphere, a flare header, a
    supply header.  Both are stagnation values."""

    def __init__(self, name, P, T):
        self.name = name
        self.P_si = _to_si(P, "Pa")
        self.T_si = _to_si(T, "K")
        if not (self.P_si > 0.0 and self.T_si > 0.0):
            raise ValueError(f"Boundary {name!r}: P and T must be positive.")


class Connection:
    """A series chain of compressible components between two nodes.

    Positive mass flow runs from_node -> to_node.  The chain is open for
    open_at <= t < close_at (close_at None = never closes); opening and
    closing are instantaneous.
    """

    def __init__(self, name, from_node, to_node, components, *,
                 open_at=0.0, close_at=None):
        if not isinstance(components, (list, tuple)):
            components = [components]
        if not components:
            raise ValueError(
                f"Connection {name!r}: needs at least one component (a bare "
                f"connector has no resistance, so its flow is undetermined)."
            )
        self.name = name
        self.from_node = from_node
        self.to_node = to_node
        self.components = list(components)
        self.reversed_components = [_reversed_component(c)
                                    for c in reversed(self.components)]
        self.has_check_valve = any(isinstance(c, Base_CheckValve)
                                   for c in self.components)
        self.open_at = float(_to_si(open_at, "s"))
        self.close_at = None if close_at is None else float(_to_si(close_at, "s"))
        max_area = max(max(c.inlet_area_si, c.outlet_area_si)
                       for c in self.components)
        self.node_area_si = _RESERVOIR_AREA_FACTOR * max_area

    def is_open(self, t_start, t_stop):
        """True if open throughout [t_start, t_stop] (the run splits the
        time axis at every open / close time, so a chunk never straddles
        one)."""
        if t_start < self.open_at - 1e-12:
            return False
        return self.close_at is None or t_stop <= self.close_at + 1e-12

    def pipe_volume_and_length(self):
        """(gas volume [m^3], length [m]) of the chain's Line_Segments."""
        volume = length = 0.0
        for c in self.components:
            profile = getattr(c, "profile", None)
            if not profile:
                continue
            for (x0, _, _, a0), (x1, _, _, a1) in zip(profile[:-1], profile[1:]):
                volume += 0.5 * (a0 + a1) * (x1 - x0)
            length += profile[-1][0] - profile[0][0]
        return volume, length


# ---------------------------------------------------------------------------
# Thermodynamic helpers
# ---------------------------------------------------------------------------

def _clone_state(AS):
    """A new AbstractState with AS's backend and composition."""
    names = AS.fluid_names()
    clone = CP.AbstractState(AS.backend_name(), "&".join(names))
    if len(names) > 1:
        clone.set_mole_fractions(list(AS.get_mole_fractions()))
    return clone


def _flash_rho_T(AS, rho, T):
    """AS.update at (rho, T).  A (rho, T) flash is a direct evaluation of
    the equation of state (no iteration).  The vessel states carry a gas
    phase hint (set once in _VesselState), which skips the mixture phase-
    stability search (~27 ms -> ~0.02 ms for a five-component HEOS gas);
    the two-phase check afterwards (_VesselState.check_single_phase) is
    what keeps the hint honest."""
    AS.update(CP.DmassT_INPUTS, rho, T)


def _solve_T(AS, rho, e_target, c_per_mass, T_guess):
    """Temperature T at density rho with u(rho, T) + c_per_mass * T = e_target.

    c_per_mass = 0 recovers T from the specific internal energy.  The
    equilibrium mode passes c_per_mass = m_w c_w / m (wall heat capacity per
    unit gas mass) and e_target = E / m.  Newton on T with slope
    cv + c_per_mass > 0, so f is monotonic and one root exists; steps are
    capped at 20 % of T.  Leaves AS at the solution.
    """
    T = T_guess
    for _ in range(50):
        _flash_rho_T(AS, rho, T)
        f = AS.umass() + c_per_mass * T - e_target
        dT = -f / (AS.cvmass() + c_per_mass)
        dT = max(-0.2 * T, min(0.2 * T, dT))
        T += dT
        if abs(dT) < 1.0e-10 * T:
            _flash_rho_T(AS, rho, T)
            return T
    raise RuntimeError(
        f"transient: temperature recovery did not converge at rho={rho:.5g} "
        f"kg/m^3 (last T={T:.5g} K)."
    )


class _VesselState:
    """Per-vessel thermodynamic workspace: a private AbstractState with a
    gas phase hint, the last temperature (Newton seed), and a scratch state
    for saturation checks on pure fluids."""

    def __init__(self, vessel, AS, limits, warn):
        self.vessel = vessel
        self.AS = _clone_state(AS)
        self.AS.specify_phase(CP.iphase_gas)
        self.limits = limits
        self.pure = len(AS.fluid_names()) == 1
        self._sat = _clone_state(AS) if self.pure else None
        self.T_last = vessel.T0_si
        self._warn = warn

    def recover(self, m, E, thermal):
        """Set self.AS to the gas state for mass m and energy variable E;
        return T.  E is U for energy_balance / adiabatic, U + m_w c_w T for
        equilibrium, and unused for isothermal."""
        v = self.vessel
        rho = m / v.volume_si
        if thermal == "isothermal":
            T = v.T0_si
            _flash_rho_T(self.AS, rho, T)
        elif thermal == "equilibrium":
            c = v.wall_mass_si * v.wall_cp_si / m
            T = _solve_T(self.AS, rho, E / m, c, self.T_last)
        else:
            T = _solve_T(self.AS, rho, E / m, 0.0, self.T_last)
        self.T_last = T
        return T

    def check_single_phase(self):
        """Raise VesselTwoPhaseError if the current state is two-phase.

        Pure fluid below its critical temperature: two-phase when the
        density lies between the saturated vapour and liquid densities.
        Mixture: two-phase when (P, T) lies inside the traced envelope
        (compressible_flow._inside_envelope).  That needs the envelope
        table; if the trace failed, or T is colder than the table reaches,
        nothing can be checked, and the run warns (once) instead of
        silently continuing on the gas root.
        """
        AS = self.AS
        P, T, rho = AS.p(), AS.T(), AS.rhomass()
        T_cric, _, T_c, _ = self.limits
        if self.pure:
            if T_c is None or T >= T_c:
                return
            self._sat.update(CP.QT_INPUTS, 0.0, T)
            rho_l = self._sat.rhomass()
            self._sat.update(CP.QT_INPUTS, 1.0, T)
            rho_v = self._sat.rhomass()
            inside = rho_v < rho < rho_l
        else:
            if T_cric is not None and T > T_cric:
                return
            if _dew_bounds(AS, T) is None:
                self._warn(
                    f"vessel {self.vessel.name!r}: no traced phase envelope "
                    f"covers T={T:.4g} K, so two-phase states cannot be "
                    f"detected there; results below this temperature assume "
                    f"the gas stays single-phase."
                )
                return
            inside = _inside_envelope(AS, P, T)
        if inside:
            raise VesselTwoPhaseError(
                f"vessel {self.vessel.name!r} reached a two-phase state "
                f"(P={P/1e5:.4g} bar, T={T:.4g} K).  The transient model is "
                f"single-phase only (improvements.md T7)."
            )


def _chain_condensing(AS_scratch, pure, T_c, P, T):
    """True if a chain state (P, T) is inside the two-phase region."""
    if pure:
        if T_c is None or T >= T_c:
            return False
        AS_scratch.update(CP.QT_INPUTS, 0.0, T)
        return P > AS_scratch.p()
    return _inside_envelope(AS_scratch, P, T)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

class TransientResult:
    """Time histories from Transient_Model.run (SI units).

    Attributes:
        t            : array of sample times [s].
        vessels      : {name: {"P_Pa", "T_K", "T_wall_K", "m_kg"}} arrays.
        connections  : {name: {"mdot_kgs", "choked", "P_exit_Pa",
                       "T_exit_K", "T_min_K", "T_downstream_K", "mass_kg"}}
                       arrays.  mdot is signed (+ = from_node -> to_node);
                       "mass_kg" is the cumulative signed mass passed.
                       P_exit / T_exit are the state at the end of the chain
                       in the flow direction (the choke-exit state when
                       choked: the jet expands the rest of the way outside
                       the chain).  T_min is the lowest temperature at any
                       component outlet along the chain.  T_downstream is
                       the gas temperature at the downstream node's
                       pressure and the chain's outlet area, from energy
                       conservation through the adiabatic chain -- equal to
                       T_exit when not choked, and including the jet
                       expansion when choked (e.g. the start of the
                       pipeline a vent discharges into).  NaN when no flow.
        thermal      : the thermal mode used.
        stop_reason  : why the run ended.
        warnings     : list of warning strings raised during the run.
    """

    def __init__(self, thermal):
        self.thermal = thermal
        self.t = []
        self.vessels = {}
        self.connections = {}
        self.stop_reason = ""
        self.warnings = []

    def _finalize(self):
        self.t = np.asarray(self.t)
        for group in (self.vessels, self.connections):
            for series in group.values():
                for key in series:
                    series[key] = np.asarray(series[key])

    def summary(self):
        lines = [f"Transient run ({self.thermal}), "
                 f"t = 0 .. {self.t[-1]:.4g} s; stopped: {self.stop_reason}"]
        for name, s in self.vessels.items():
            i_min = int(np.argmin(s["T_K"]))
            lines.append(
                f"  vessel {name}: P {s['P_Pa'][0]/1e5:.4g} -> "
                f"{s['P_Pa'][-1]/1e5:.4g} bar, T {s['T_K'][0]:.4g} -> "
                f"{s['T_K'][-1]:.4g} K (min {s['T_K'][i_min]:.4g} K at "
                f"t={self.t[i_min]:.4g} s), wall min "
                f"{np.nanmin(s['T_wall_K']):.4g} K, mass {s['m_kg'][0]:.4g} -> "
                f"{s['m_kg'][-1]:.4g} kg"
            )
        for name, c in self.connections.items():
            lines.append(
                f"  connection {name}: peak |mdot| "
                f"{np.nanmax(np.abs(c['mdot_kgs'])):.4g} kg/s, mass passed "
                f"{c['mass_kg'][-1]:.4g} kg, min chain T "
                f"{np.nanmin(c['T_min_K']) if np.any(np.isfinite(c['T_min_K'])) else float('nan'):.4g} K, "
                f"choked for {np.sum(c['choked'])} of {len(self.t)} samples"
            )
        for w in self.warnings:
            lines.append(f"  warning: {w}")
        return "\n".join(lines)

    def plot(self, show=True):
        """Pressure, temperatures and mass flow vs time (matplotlib)."""
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 9))
        for name, s in self.vessels.items():
            axes[0].plot(self.t, s["P_Pa"] / 1e5, label=name)
            axes[1].plot(self.t, s["T_K"], label=f"{name} gas")
            if self.thermal == "energy_balance":
                axes[1].plot(self.t, s["T_wall_K"], "--", label=f"{name} wall")
        for name, c in self.connections.items():
            axes[2].plot(self.t, c["mdot_kgs"], label=name)
            if np.any(np.isfinite(c["T_min_K"])):
                axes[1].plot(self.t, c["T_min_K"], ":", label=f"{name} min chain T")
        axes[0].set_ylabel("P [bar a]")
        axes[1].set_ylabel("T [K]")
        axes[2].set_ylabel("mass flow [kg/s]")
        axes[2].set_xlabel("time [s]")
        for ax in axes:
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        if show:
            plt.show()
        return fig


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class Transient_Model:
    """Vessels and boundaries joined by quasi-steady component chains.

    Build with add_vessel / add_boundary / add_connection, then run().
    """

    def __init__(self):
        self.vessels = {}
        self.boundaries = {}
        self.connections = {}

    def add_vessel(self, vessel):
        self._check_new_name(vessel.name)
        self.vessels[vessel.name] = vessel
        return vessel

    def add_boundary(self, name, P, T):
        self._check_new_name(name)
        self.boundaries[name] = Boundary(name, P, T)
        return self.boundaries[name]

    def add_connection(self, name, from_node, to_node, components, *,
                       open_at=0.0, close_at=None):
        if name in self.connections:
            raise ValueError(f"duplicate connection name {name!r}")
        for node in (from_node, to_node):
            if node not in self.vessels and node not in self.boundaries:
                raise ValueError(
                    f"connection {name!r}: unknown node {node!r} (add the "
                    f"vessel / boundary first)"
                )
        if from_node == to_node:
            raise ValueError(f"connection {name!r} joins {from_node!r} to itself")
        conn = Connection(name, from_node, to_node, components,
                          open_at=open_at, close_at=close_at)
        self.connections[name] = conn
        return conn

    def _check_new_name(self, name):
        if name in self.vessels or name in self.boundaries:
            raise ValueError(f"duplicate node name {name!r}")

    # ---- run -------------------------------------------------------------

    def run(self, abstract_state, t_end, *, thermal="energy_balance",
            P_stop=None, stop_at_equilibrium=True, t_eval=None,
            n_samples=200, rtol=1.0e-4, method="RK23", verbose=False):
        """Integrate from t = 0 to t_end.

        Args:
            abstract_state : CoolProp AbstractState with the gas
                             composition (any backend).  Not mutated
                             beyond the phase-envelope build.
            t_end          : end time [s] (Quantity or float).
            thermal        : "energy_balance" (default), "adiabatic",
                             "isothermal" or "equilibrium" (module doc).
            P_stop         : stop when a vessel pressure crosses this value
                             [Pa].  A scalar applies to every vessel; a
                             {vessel_name: P} dict to the named ones.
            stop_at_equilibrium : stop once |dP| / P < 1e-4 across every
                             open chain (sealed check valves excepted).
                             With wall heat transfer the gas keeps
                             changing after that; pass False to follow
                             it (the near-equalization flow is then
                             regularized, see _LINEAR_DP_REL).
            t_eval         : sample times [s]; default n_samples + 1 evenly
                             spaced points.  Open / close times are added.
            rtol           : solve_ivp relative tolerance.
            method         : solve_ivp method.  RK23 needs few right-hand-
                             side evaluations per step, and each one is a
                             chain flow solve per connection.  Use "BDF"
                             or "LSODA" if a thin wall makes the problem
                             stiff.
            verbose        : print one line per sample.

        Returns:
            TransientResult.
        """
        if thermal not in _THERMAL_MODES:
            raise ValueError(f"thermal must be one of {_THERMAL_MODES}")
        if not self.vessels:
            raise ValueError("Transient_Model.run: add at least one vessel")
        t_end = float(_to_si(t_end, "s"))

        if thermal == "energy_balance":
            for v in self.vessels.values():
                if not v.wall_mass_si > 0.0:
                    raise ValueError(
                        f"vessel {v.name!r}: thermal='energy_balance' needs "
                        f"wall_mass > 0.  Use thermal='adiabatic' for no "
                        f"heat transfer."
                    )
                if v.h_inner == "calc" and not v.L_char_si:
                    raise ValueError(
                        f"vessel {v.name!r}: h_inner='calc' needs L_char "
                        f"(gas height for a vertical vessel, diameter for a "
                        f"horizontal one), or give a numeric h_inner."
                    )
        if thermal == "equilibrium":
            for v in self.vessels.values():
                if v.h_outer_si > 0.0 and v.wall_mass_si <= 0.0:
                    raise ValueError(
                        f"vessel {v.name!r}: thermal='equilibrium' with "
                        f"h_outer > 0 needs wall_mass > 0."
                    )

        P_stop_by_vessel = {}
        if P_stop is not None:
            if isinstance(P_stop, dict):
                P_stop_by_vessel = {k: float(_to_si(p, "Pa"))
                                    for k, p in P_stop.items()}
            else:
                P_stop_by_vessel = {k: float(_to_si(P_stop, "Pa"))
                                    for k in self.vessels}

        self._setup(abstract_state, thermal)
        self._stop_at_equilibrium = stop_at_equilibrium
        result = TransientResult(thermal)
        self._result = result

        # Time grid: samples plus every open / close time.
        if t_eval is None:
            t_eval = np.linspace(0.0, t_end, n_samples + 1)
        grid = set(float(t) for t in t_eval if 0.0 <= t <= t_end)
        grid.update((0.0, t_end))
        for c in self.connections.values():
            for t_switch in (c.open_at, c.close_at):
                if t_switch is not None and 0.0 < t_switch < t_end:
                    grid.add(t_switch)
        grid = sorted(grid)

        y = self._initial_state()
        self._check_quasi_steady(y)
        self._record(0.0, y, grid[0], grid[min(1, len(grid) - 1)])

        last_step = None
        with _metastable_gas_inside_envelope(), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for t0, t1 in zip(grid[:-1], grid[1:]):
                active = [c for c in self.connections.values()
                          if c.is_open(t0, t1)]
                events = self._events(active, P_stop_by_vessel, y)
                try:
                    sol = solve_ivp(
                        lambda t, yy: self._rhs(yy, active),
                        (t0, t1), y, method=method, rtol=rtol,
                        atol=self._atol, events=events or None,
                        first_step=(min(last_step, t1 - t0)
                                    if last_step else None),
                    )
                except (RuntimeError, ValueError) as exc:
                    # Two-phase vessel (VesselTwoPhaseError), a chain that
                    # cannot be solved, a failed temperature recovery, ...
                    # The samples up to t0 are kept.
                    kind = ("" if isinstance(exc, VesselTwoPhaseError)
                            else f"{type(exc).__name__}: ")
                    result.stop_reason = (f"{kind}{exc} (between t={t0:.4g} "
                                          f"and {t1:.4g} s)")
                    break
                if sol.status == -1:
                    result.stop_reason = f"integration failed at t={t0:.4g} s: {sol.message}"
                    break
                if len(sol.t) > 1:
                    last_step = sol.t[-1] - sol.t[-2]
                y = sol.y[:, -1]
                fired = [k for k, te in enumerate(sol.t_events or []) if len(te)]
                if fired:
                    t_hit = sol.t_events[fired[0]][0]
                    y = sol.y_events[fired[0]][0]
                    self._record(t_hit, y, t0, t1)
                    result.stop_reason = self._event_labels[fired[0]] + f" at t={t_hit:.4g} s"
                    break
                self._record(t1, y, t0, t1)
                if verbose:
                    parts = ", ".join(
                        f"{n}: {s['P_Pa'][-1]/1e5:.4g} bar {s['T_K'][-1]:.4g} K"
                        for n, s in result.vessels.items())
                    print(f"t = {t1:9.4g} s  {parts}")
            else:
                result.stop_reason = f"t_end = {t_end:.4g} s reached"

        result._finalize()
        return result

    # ---- internals ---------------------------------------------------------

    def _setup(self, AS, thermal):
        self._thermal = thermal
        self._limits = _build_phase_limits(AS)
        self._pure = len(AS.fluid_names()) == 1
        self._vstate = {name: _VesselState(v, AS, self._limits, self._warn)
                        for name, v in self.vessels.items()}
        self._vessel_index = {name: i for i, name in enumerate(self.vessels)}
        self._conn_index = {name: i for i, name in enumerate(self.connections)}
        self._n_v = len(self.vessels)

        # Chain work state (phase limits as in the network solver; the
        # scratch is also used for condensation checks on chain states).
        self._AS_chain = _clone_state(AS)
        self._AS_scratch = _clone_state(AS)
        T_cric, P_bar, T_c, P_c = self._limits
        self._fs = FlowState(self._AS_chain, 1.0, A=1.0,
                             T_cricondentherm=T_cric, P_cricondenbar=P_bar,
                             T_critical=T_c, P_critical=P_c)
        # Last solved |mdot| per (connection, direction): the seed for the
        # next chain solve in the same direction.
        self._mdot_guess = {}

        # Boundary enthalpies are constant.
        self._h_boundary = {}
        for name, b in self.boundaries.items():
            _safe_update_PT(self._AS_scratch, b.P_si, b.T_si, *self._limits)
            self._h_boundary[name] = self._AS_scratch.hmass()

        self._fill_warned = set()
        self._warned_keys = set()

    def _initial_state(self):
        """y = [m, E, T_w] per vessel, then cumulative mass per connection."""
        y = np.zeros(3 * self._n_v + len(self.connections))
        atol = np.zeros_like(y)
        for name, v in self.vessels.items():
            i = 3 * self._vessel_index[name]
            vs = self._vstate[name]
            AS = vs.AS
            AS.unspecify_phase()
            _safe_update_PT(AS, v.P0_si, v.T0_si, *self._limits)
            AS.specify_phase(CP.iphase_gas)
            m = AS.rhomass() * v.volume_si
            E = m * AS.umass()
            if self._thermal == "equilibrium":
                E += v.wall_mass_si * v.wall_cp_si * v.T0_si
            y[i:i + 3] = (m, E, v.T_wall0_si)
            # Absolute tolerances on the scale of each variable.  E's own
            # magnitude depends on CoolProp's energy reference, so its
            # tolerance is set from m cv T instead.
            atol[i] = 1.0e-8 * m
            atol[i + 1] = 1.0e-8 * m * AS.cvmass() * v.T0_si
            atol[i + 2] = 1.0e-6
        atol[3 * self._n_v:] = 1.0e-8 * max(y[0:3 * self._n_v:3])
        self._atol = atol
        return y

    def _node_states(self, y):
        """{node: (P, T, h)} at state y; also leaves each vessel's
        workspace AS at its gas state."""
        states = {}
        for name, vs in self._vstate.items():
            i = 3 * self._vessel_index[name]
            if not y[i] > 0.0:
                raise RuntimeError(
                    f"transient: vessel {name!r} mass went non-positive "
                    f"({y[i]:.3g} kg) at an integrator trial state; try a "
                    f"smaller rtol."
                )
            T = vs.recover(y[i], y[i + 1], self._thermal)
            vs.check_single_phase()
            states[name] = (vs.AS.p(), T, vs.AS.hmass())
        for name, b in self.boundaries.items():
            states[name] = (b.P_si, b.T_si, self._h_boundary[name])
        return states

    def _chain_flow(self, conn, states):
        """Signed mass flow through conn [kg/s] and the choked flag.
        Leaves self._fs at the chain exit state when there is flow."""
        P_a, T_a, _ = states[conn.from_node]
        P_b, T_b, _ = states[conn.to_node]
        if P_a == P_b:
            return 0.0, False
        forward = P_a > P_b
        if not forward and conn.has_check_valve:
            return 0.0, False
        chain = conn.components if forward else conn.reversed_components
        P_in, T_in, P_out = (P_a, T_a, P_b) if forward else (P_b, T_b, P_a)
        dP_lin = _LINEAR_DP_REL * P_in
        scale = 1.0
        if P_in - P_out < dP_lin:
            scale = (P_in - P_out) / dP_lin
            P_out = P_in - dP_lin
        key = (conn.name, forward)
        try:
            mdot, choked = chain_mdot_for_outlet_P(
                chain, self._fs, P_in, T_in, conn.node_area_si, 0.0, P_out,
                mdot_guess=self._mdot_guess.get(key),
                caller_name=f"transient connection {conn.name!r}",
                reservoir_inlet=True,
            )
        except NoForwardFlowError:
            # Elevation head across the chain balances the pressure drive.
            return 0.0, False
        signed = (mdot if forward else -mdot) * scale
        self._mdot_guess[key] = mdot
        return signed, choked and scale == 1.0

    def _rhs(self, y, active):
        states = self._node_states(y)
        dy = np.zeros_like(y)
        thermal = self._thermal

        for conn in active:
            mdot, _ = self._chain_flow(conn, states)
            if mdot == 0.0:
                continue
            upstream = conn.from_node if mdot > 0.0 else conn.to_node
            h_up = states[upstream][2]
            P_a, _, h_a = states[conn.from_node]
            P_b, _, h_b = states[conn.to_node]
            w = abs(P_a - P_b) / (_LINEAR_DP_REL * max(P_a, P_b))
            if w < 1.0:   # inside the linear band; see _LINEAR_DP_REL
                h_up = w * h_up + (1.0 - w) * 0.5 * (h_a + h_b)
            dy[3 * self._n_v + self._conn_index[conn.name]] = mdot
            for node, sign in ((conn.from_node, -1.0), (conn.to_node, 1.0)):
                if node in self._vessel_index:
                    i = 3 * self._vessel_index[node]
                    dy[i] += sign * mdot
                    dy[i + 1] += sign * mdot * h_up
                    if (sign * mdot > 0.0 and thermal == "energy_balance"
                            and self.vessels[node].h_inner == "calc"
                            and node not in self._fill_warned):
                        self._fill_warned.add(node)
                        self._warn(
                            f"vessel {node!r} is filling; its inside "
                            f"coefficient uses natural convection, but "
                            f"filling is mixed convection (inlet jet).  "
                            f"Expect the wall heat transfer to be "
                            f"under-predicted (improvements.md T8)."
                        )

        for name, v in self.vessels.items():
            i = 3 * self._vessel_index[name]
            T_gas = states[name][1]
            if thermal == "energy_balance":
                vs = self._vstate[name]
                T_w = y[i + 2]
                h_in = (vessel_heat.h_inner_natural(vs.AS, T_w, v.L_char_si,
                                                    v.orientation)
                        if v.h_inner == "calc" else v.h_inner)
                Q_in = h_in * v.inner_area_si * (T_w - T_gas)
                Q_out = v.h_outer_si * v.outer_area_si * (v.T_ambient_si - T_w)
                dy[i + 1] += Q_in
                dy[i + 2] = (Q_out - Q_in) / (v.wall_mass_si * v.wall_cp_si)
            elif thermal == "equilibrium":
                dy[i + 1] += v.h_outer_si * v.outer_area_si * (v.T_ambient_si - T_gas)
            elif thermal == "isothermal":
                dy[i + 1] = 0.0
        return dy

    def _events(self, active, P_stop_by_vessel, y):
        """Terminal events for this chunk; labels go to self._event_labels."""
        events, labels = [], []
        for name, P_stop in P_stop_by_vessel.items():
            i = 3 * self._vessel_index[name]
            vs = self._vstate[name]

            def ev(t, yy, i=i, vs=vs, P_stop=P_stop):
                vs.recover(yy[i], yy[i + 1], self._thermal)
                return vs.AS.p() - P_stop
            ev.terminal = True
            events.append(ev)
            labels.append(f"vessel {name!r} reached P_stop = {P_stop/1e5:.4g} bar")

        if active and self._stop_at_equilibrium:
            def ev_eq(t, yy):
                # A check valve holding a reverse pressure difference passes
                # nothing and never equalizes, so it does not count.
                states = self._node_states(yy)
                worst = 0.0
                for c in active:
                    P_a, P_b = states[c.from_node][0], states[c.to_node][0]
                    if c.has_check_valve and P_b >= P_a:
                        continue
                    worst = max(worst, abs(P_a - P_b) / max(P_a, P_b))
                return worst - _EQUALIZED_DP_REL
            ev_eq.terminal = True
            ev_eq.direction = -1
            events.append(ev_eq)
            labels.append("pressures equalized")
        self._event_labels = labels
        return events

    def _record(self, t, y, t0, t1):
        """Append one sample: vessel states, then one fresh chain solve and
        forward walk per connection for its exit / minimum temperature."""
        res = self._result
        with _metastable_gas_inside_envelope(), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            states = self._node_states(y)
        res.t.append(t)
        for name, v in self.vessels.items():
            i = 3 * self._vessel_index[name]
            s = res.vessels.setdefault(
                name, {"P_Pa": [], "T_K": [], "T_wall_K": [], "m_kg": []})
            s["P_Pa"].append(states[name][0])
            s["T_K"].append(states[name][1])
            s["T_wall_K"].append(
                y[i + 2] if self._thermal == "energy_balance"
                else states[name][1] if self._thermal == "equilibrium"
                else np.nan)
            s["m_kg"].append(y[i])

        T_c = self._limits[2]
        for name, conn in self.connections.items():
            c = res.connections.setdefault(
                name, {"mdot_kgs": [], "choked": [], "P_exit_Pa": [],
                       "T_exit_K": [], "T_min_K": [], "T_downstream_K": [],
                       "mass_kg": []})
            c["mass_kg"].append(y[3 * self._n_v + self._conn_index[name]])
            # The sample closes the chunk [t0, t1] (or opens the run, with
            # [t0, t1] the first chunk), so the chain's state over that
            # chunk is the one to report.
            if not conn.is_open(t0, t1):
                mdot, choked = 0.0, False
            else:
                with _metastable_gas_inside_envelope(), warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    mdot, choked = self._chain_flow(conn, states)
            c["mdot_kgs"].append(mdot)
            c["choked"].append(choked)
            if mdot == 0.0:
                c["P_exit_Pa"].append(np.nan)
                c["T_exit_K"].append(np.nan)
                c["T_min_K"].append(np.nan)
                c["T_downstream_K"].append(np.nan)
                continue
            P_exit, T_exit = self._fs.P, self._fs.T
            T_min = min(T_exit, self._walk_min_T(conn, states, mdot))
            c["P_exit_Pa"].append(P_exit)
            c["T_exit_K"].append(T_exit)
            c["T_min_K"].append(T_min)
            P_down, T_down = self._downstream_state(conn, states, mdot, T_exit)
            c["T_downstream_K"].append(T_down)
            for where, P_chk, T_chk in (("chain exit", P_exit, T_exit),
                                        ("downstream", P_down, T_down)):
                if np.isfinite(T_chk) and _chain_condensing(
                        self._AS_scratch, self._pure, T_c, P_chk, T_chk):
                    self._warn(
                        f"connection {name!r}: {where} state "
                        f"({P_chk/1e5:.4g} bar, {T_chk:.4g} K) first inside "
                        f"the two-phase region at t={t:.4g} s; condensation "
                        f"is likely and the single-phase result is "
                        f"approximate there.",
                        key=(name, where, "two-phase"),
                    )

    def _walk_min_T(self, conn, states, mdot):
        """Lowest component-outlet temperature along the chain at |mdot|
        (walked just below a choke so the walk itself does not fail)."""
        forward = mdot > 0.0
        chain = conn.components if forward else conn.reversed_components
        P_in, T_in, _ = states[conn.from_node if forward else conn.to_node]
        fs = FlowState(self._AS_scratch, abs(mdot) * (1.0 - 1.0e-6),
                       A=conn.node_area_si,
                       T_cricondentherm=self._limits[0],
                       P_cricondenbar=self._limits[1],
                       T_critical=self._limits[2], P_critical=self._limits[3])
        T_min = math.inf
        try:
            with _metastable_gas_inside_envelope(), warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                _safe_update_PT(self._AS_scratch, P_in, T_in, *self._limits)
                for comp in chain:
                    comp.dP_dT(fs)
                    T_min = min(T_min, fs.T)
        except (RuntimeError, ValueError):
            pass
        return T_min

    def _downstream_state(self, conn, states, mdot, T_guess):
        """(P, T) of the gas at the downstream node's pressure, at the
        chain's outlet area, reached through the adiabatic chain.

        Energy: H(P_down, T) + (mdot / (rho A_out))^2 / 2 = H_up, the
        upstream node's (stagnation) enthalpy.  When the chain is not
        choked this is the chain exit state already recorded.  When it is
        choked the chain exit sits above P_down, and this adds the jet
        expansion down to P_down that the chain does not model -- e.g. the
        gas temperature at the start of the pipeline a vent discharges
        into.  NaN if the Newton iteration fails.
        """
        forward = mdot > 0.0
        chain = conn.components if forward else conn.reversed_components
        up, down = ((conn.from_node, conn.to_node) if forward
                    else (conn.to_node, conn.from_node))
        h_up, P_down = states[up][2], states[down][0]
        A_out = chain[-1].outlet_area_si
        AS = self._AS_scratch
        T = T_guess
        try:
            with _metastable_gas_inside_envelope():
                for _ in range(50):
                    _safe_update_PT(AS, P_down, T, *self._limits)
                    v = abs(mdot) / (AS.rhomass() * A_out)
                    f = AS.hmass() + 0.5 * v * v - h_up
                    dT = -f / AS.cpmass()
                    dT = max(-0.2 * T, min(0.2 * T, dT))
                    T += dT
                    if abs(dT) < 1.0e-6:
                        return P_down, T
        except (RuntimeError, ValueError):
            pass
        return P_down, np.nan

    def _warn(self, message, key=None):
        """Record and emit a warning once per key (default: the message
        text)."""
        key = message if key is None else key
        if key not in self._warned_keys:
            self._warned_keys.add(key)
            self._result.warnings.append(message)
            warnings.warn(message, UserWarning, stacklevel=3)

    def _check_quasi_steady(self, y):
        """Warn when a chain's hold-up or transit time is not small next
        to the vessel it drains (see the module docstring)."""
        states = self._node_states(y)
        for conn in self.connections.values():
            V_pipe, L_pipe = conn.pipe_volume_and_length()
            if V_pipe <= 0.0:
                continue
            for node in (conn.from_node, conn.to_node):
                if node not in self.vessels:
                    continue
                v = self.vessels[node]
                if V_pipe > _QS_VOLUME_FRACTION * v.volume_si:
                    self._warn(
                        f"connection {conn.name!r}: pipe volume "
                        f"{V_pipe:.3g} m^3 is {V_pipe / v.volume_si:.0%} of "
                        f"vessel {node!r}; the quasi-steady chain ignores "
                        f"that hold-up (improvements.md T2)."
                    )
            if not conn.is_open(0.0, 0.0):
                continue
            with _metastable_gas_inside_envelope(), warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                try:
                    mdot, _ = self._chain_flow(conn, states)
                except (RuntimeError, ValueError):
                    continue
            if mdot == 0.0:
                continue
            for node in (conn.from_node, conn.to_node):
                if node not in self.vessels:
                    continue
                vs = self._vstate[node]
                i = 3 * self._vessel_index[node]
                vs.recover(y[i], y[i + 1], self._thermal)
                a = vs.AS.speed_sound()
                tau = y[i] / abs(mdot)
                if L_pipe / a > _QS_TIME_FRACTION * tau:
                    self._warn(
                        f"connection {conn.name!r}: acoustic transit time "
                        f"{L_pipe / a:.3g} s is not small next to vessel "
                        f"{node!r}'s time constant m/mdot = {tau:.3g} s; "
                        f"pressure waves in the line matter and the quasi-"
                        f"steady result is approximate (improvements.md T6)."
                    )


# ---------------------------------------------------------------------------
# Self-tests (run: python transient.py)
# ---------------------------------------------------------------------------

def _test_ideal_gas_closed_form():
    """Choked blowdown of a near-ideal gas vs the closed-form solutions in
    Wheeler, "Tank Blowdown Math", BYU (2019),
    https://www.et.byu.edu/~wheeler/Tank_Blowdown_Math.pdf :

        isothermal tank (Eq. 23):  P = P0 exp(-t/tau)
        adiabatic tank  (Eq. 26):  P = P0 [1 + (gamma-1)/2 t/tau]^(2 gamma/(1-gamma))
                        (Eq. 27):  T = T0 [1 + (gamma-1)/2 t/tau]^(-2)

    with tau = V / (Cd A* c0) [(gamma+1)/2]^((gamma+1)/(2(gamma-1))) (Eq. 18).
    At t = 0 the choked flow is mdot0 = rho0 V / tau (Eq. 20 with T = T0),
    so tau = m0 / mdot0.  tau is taken from the model's own initial mass
    flow: the test then checks the integration and the vessel balances
    rather than the orifice's discharge-coefficient conventions.

    Nitrogen at 5 bar / 300 K (Z = 0.9996) through a 10 mm orifice into
    near-vacuum (1 kPa, so the orifice stays choked), to 1 bar.
    """

    AS = CP.AbstractState("HEOS", "Nitrogen")
    P0, T0, V = 5.0e5, 300.0, 1.0
    AS.update(CP.PT_INPUTS, P0, T0)
    cp0 = AS.cp0mass()
    gamma = cp0 / (cp0 - AS.gas_constant() / AS.molar_mass())

    errors = {}
    for thermal in ("isothermal", "adiabatic"):
        model = Transient_Model()
        model.add_vessel(Vessel("V", V, P0, T0, h_inner=10.0))
        model.add_boundary("vac", P=1.0e3, T=300.0)
        model.add_connection("vent", "V", "vac",
                             [_quiet_orifice(0.0254, 0.010, 0.8)])
        res = model.run(AS, t_end=400.0, thermal=thermal, P_stop=1.0e5,
                        n_samples=40)
        s = res.vessels["V"]
        c = res.connections["vent"]
        tau = s["m_kg"][0] / c["mdot_kgs"][0]
        x = res.t / tau
        if thermal == "isothermal":
            P_ref = P0 * np.exp(-x)
            T_ref = np.full_like(x, T0)
        else:
            base = 1.0 + 0.5 * (gamma - 1.0) * x
            P_ref = P0 * base ** (2.0 * gamma / (1.0 - gamma))
            T_ref = T0 * base ** -2.0
        err_P = np.max(np.abs(s["P_Pa"] / P_ref - 1.0))
        err_T = np.max(np.abs(s["T_K"] / T_ref - 1.0))
        errors[thermal] = (err_P, err_T)
        print(f"[closed-form] {thermal:10s}: tau = {tau:.4g} s, "
              f"t_end = {res.t[-1]:.4g} s ({res.t[-1]/tau:.3g} tau), "
              f"choked throughout: {bool(np.all(c['choked']))}, "
              f"max |P/P_ref - 1| = {err_P:.2e}, max |T/T_ref - 1| = {err_T:.2e}")
        assert np.all(c["choked"])
        assert err_P < 0.02 and err_T < 0.02, (thermal, err_P, err_T)


def _test_equilibrium_vs_tank_model():
    """Instant gas-wall equilibrium vs the CompressedGasTankModel script
    (Vessel_blowdown.py, https://github.com/petermaginot/CompressedGasTankModel,
    blog post 3): methane at 1400 psig / 260 K in 1 m of 36" OD x 0.5" wall
    steel pipe (7850 kg/m^3, 490 J/kg/K), blown down to atmosphere.

    In that limit the (P, T) path does not depend on the flow rate, so the
    vent choice does not matter.  The script (1000 mole steps, isentropic
    expansion then wall equilibration each step) ends at 106967 Pa and
    212.06 K (run locally on CoolProp 8.0.0); this model is stopped at the
    same pressure.  The script's step-wise scheme and its cv-based
    equilibrium temperature differ slightly from the continuous energy
    balance, so agreement within 1 K is expected, not exact.
    """

    AS = CP.AbstractState("HEOS", "Methane")
    OD, t_w = 36 * 0.0254, 0.5 * 0.0254
    D = OD - 2 * t_w
    V = math.pi / 4 * D ** 2
    m_w = 7850.0 * math.pi / 4 * (OD ** 2 - D ** 2)
    P0 = (1400.0 + 14.696) / 14.696 * 101325.0

    model = Transient_Model()
    model.add_vessel(Vessel("pipe", V, P0, 260.0, wall_mass=m_w,
                            wall_cp=490.0, h_inner=0.0))
    model.add_boundary("atm", P=0.5e5, T=288.0)
    model.add_connection("bdv", "pipe", "atm",
                         [_quiet_orifice(0.0508, 0.02, 0.8)])
    res = model.run(AS, t_end=3600.0, thermal="equilibrium",
                    P_stop=106967.43901574636, n_samples=40)
    T_end = res.vessels["pipe"]["T_K"][-1]
    print(f"[tank-model]  {res.stop_reason}; T = {T_end:.3f} K "
          f"(CompressedGasTankModel: 212.064 K)")
    assert "P_stop" in res.stop_reason
    assert abs(T_end - 212.064) < 1.0


# Haque et al. nitrogen blowdown, experiment I1, as digitized in HydDown's
# validation file (MIT licence, (c) Anders Andreasen):
# https://github.com/andr1976/HydDown/blob/main/validation/N2_Exp_I1.yml
# Vessel 1.524 m x 0.273 m ID, 25 mm wall, vertical, flat ends; 150 bar,
# 15 C; 6.35 mm orifice, Cd 0.8, to atmosphere; h_outer 5 W/m^2/K.
_HAQUE_I1 = {
    "P_time": [0.28869, 5.2776, 10.214, 15.131, 19.77, 24.674, 29.847, 34.747,
               39.644, 44.541, 49.436, 54.331, 59.225, 64.119, 69.012, 73.905,
               78.798, 83.69, 88.583, 93.475, 98.367],
    "P_bar": [150.02, 92.559, 65.72, 50.581, 39.226, 31.656, 25.806, 20.989,
              17.548, 14.108, 12.043, 9.9785, 8.2581, 6.5376, 5.5054, 4.4731,
              3.7849, 3.0968, 2.4086, 2.0645, 1.7204],
    "gas_high_time": [0.050285, 5.0799, 10.09, 15.068, 20.011, 24.94, 30.124,
                      35.029, 39.933, 45.109, 50.004, 54.896, 60.059, 64.947,
                      70.106, 74.997, 79.885, 85.048, 89.94, 95.102, 99.994],
    "gas_high_K": [288.93, 261.4, 238.25, 222.05, 213.58, 208.2, 206.68,
                   206.7, 206.73, 207.01, 209.1, 211.96, 215.07, 218.7,
                   222.59, 225.71, 229.34, 232.46, 235.31, 238.43, 241.29],
    "gas_low_time": [0.32393, 5.3957, 10.408, 15.37, 20.328, 25.264, 30.191,
                     35.381, 40.292, 45.194, 50.096, 55.264, 60.16, 65.054,
                     70.22, 75.115, 80.279, 85.171, 90.06, 95.223, 100.11],
    "gas_low_K": [288.67, 251.87, 228.21, 215.62, 203.8, 196.87, 192, 189.2,
                  187.68, 188.22, 188.76, 190.84, 192.67, 195.01, 197.61,
                  199.7, 202.56, 205.42, 208.79, 211.91, 215.28],
    "wall_inner_time": [0.32276, 5.2378, 10.422, 15.335, 20.245, 25.153,
                        30.333, 35.24, 40.145, 45.322, 50.226, 55.131, 60.305,
                        65.21, 70.116, 75.02, 80.196, 85.099, 90.003, 95.179,
                        100.08],
    "wall_inner_K": [288.93, 286.64, 285.12, 283.34, 282.08, 281.33, 280.59,
                     280.1, 280.12, 280.15, 280.17, 280.2, 280.74, 280.77,
                     280.53, 280.56, 280.84, 281.12, 281.41, 281.69, 281.72],
}


def _quiet_orifice(Di, Do, Cd):
    """Orifice with a fixed Cd, built without the RHG-range warning (the
    correlation is bypassed when Cd is given)."""
    from compressible_flow import Orifice
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return Orifice(Di=Di, Do=Do, Cd_override=Cd)


def _haque_i1_model():
    model = Transient_Model()
    model.add_vessel(Vessel.cylinder(
        "V", D_i=0.273, length=1.524, wall_thickness=0.025,
        P0=150.0e5, T0=288.0, orientation="vertical",
        wall_density=7800.0, wall_cp=500.0,
        h_inner="calc", h_outer=5.0, T_ambient=288.0,
    ))
    model.add_boundary("atm", P=101300.0, T=288.0)
    # The vent bore is 6.35 mm; the 1" Di only sets the outlet area the
    # orifice expands into (it does not affect the choked flow).
    model.add_connection("vent", "V", "atm",
                         [_quiet_orifice(0.0254, 0.00635, 0.8)])
    return model


def _test_haque_i1(plot=False, Cd=0.8):
    """Haque et al. nitrogen blowdown I1 (data above), with HydDown's
    inputs unchanged, including its Cd = 0.8.

    HydDown's manual says that Cd was "set to 0.8 in order to match the
    vessel pressure profile" -- tuned inside HydDown's ideal-gas orifice
    equation (k = cp0/cv0 with the real density).  This model's orifice is
    a real-gas isentropic nozzle to the vena contracta, which passes 0-6 %
    more at the same state (6 % at 150 bar / 288 K, ~0 below 10 bar), and
    the difference accumulates: the pressure history runs ~10 % fast in
    time.  Cd = 0.70 fits this model to within 2.6 % of P0 at every
    point (7.4 % worst relative error; transient.md).  Pressure late in a blowdown
    is an exponential tail, so a small difference in the mass vented
    shows up as a large *relative* pressure error (e.g. -20 % at 40 s is
    ~4 % of the mass vented by then); the pressure check is therefore on
    the absolute error, as a fraction of the initial pressure.

    The measured gas is stratified -- top and bottom thermocouples differ
    by up to ~20 K -- so the lumped gas temperature is checked against
    that band.

    Tolerances: |P - P_meas| <= 5 % of P0 throughout; minimum gas
    temperature within the measured bottom / top minima widened by 5 K;
    inner wall within 7 K of the measurement (the lumped wall cools less
    than the measured inner surface, as HydDown also reports).
    """

    AS = CP.AbstractState("HEOS", "Nitrogen")
    model = _haque_i1_model()
    if Cd != 0.8:
        conn = model.connections["vent"]
        conn.components = [_quiet_orifice(0.0254, 0.00635, Cd)]
        conn.reversed_components = list(conn.components)
    res = model.run(AS, t_end=100.0, n_samples=100)
    s = res.vessels["V"]
    d = _HAQUE_I1
    P_model = np.interp(d["P_time"], res.t, s["P_Pa"] / 1e5)
    P_abs_err = np.max(np.abs(P_model - np.array(d["P_bar"]))) / d["P_bar"][0]
    P_err = np.max(np.abs(P_model / np.array(d["P_bar"]) - 1.0))
    T_min = float(np.min(s["T_K"]))
    t_min = float(res.t[np.argmin(s["T_K"])])
    lo, hi = min(d["gas_low_K"]), min(d["gas_high_K"])
    T_w_model = np.interp(d["wall_inner_time"], res.t, s["T_wall_K"])
    T_w_err = np.max(np.abs(T_w_model - np.array(d["wall_inner_K"])))
    T_end = np.interp(100.0, res.t, s["T_K"])
    print(f"[haque-I1]  Cd = {Cd}: max |P - P_meas| = {P_abs_err:.3f} P0 "
          f"(max relative {P_err:.3f}); "
          f"min gas T = {T_min:.1f} K at {t_min:.0f} s "
          f"(measured minima {lo:.1f} bottom / {hi:.1f} top); "
          f"T(100 s) = {T_end:.1f} K (measured {d['gas_low_K'][-1]:.1f} / "
          f"{d['gas_high_K'][-1]:.1f}); max |T_wall - meas| = {T_w_err:.1f} K")
    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(res.t, s["P_Pa"] / 1e5, label="model")
        ax[0].plot(d["P_time"], d["P_bar"], "o", label="Haque I1")
        ax[0].set_ylabel("P [bar a]")
        ax[1].plot(res.t, s["T_K"], label="model gas")
        ax[1].plot(res.t, s["T_wall_K"], label="model wall")
        ax[1].plot(d["gas_high_time"], d["gas_high_K"], "^", label="gas top")
        ax[1].plot(d["gas_low_time"], d["gas_low_K"], "v", label="gas bottom")
        ax[1].plot(d["wall_inner_time"], d["wall_inner_K"], "s", label="inner wall")
        ax[1].set_ylabel("T [K]")
        for a in ax:
            a.set_xlabel("time [s]")
            a.legend()
            a.grid(True, alpha=0.3)
        fig.tight_layout()
        plt.show()
    assert P_abs_err < 0.05
    assert lo - 5.0 < T_min < hi + 5.0
    assert T_w_err < 7.0


def _test_two_vessel_equalization():
    """Two adiabatic vessels joined by a pipe and valve equalize.

    Total mass and total internal energy are conserved by construction
    (the right-hand side moves the same mdot and mdot*h out of one vessel
    and into the other), so those checks only catch bookkeeping slips.
    The physics check is the draining vessel A: its gas only expands --
    nothing flows in, no heat -- so it must follow an isentrope whatever
    enthalpy the flux carries out of it, as long as that enthalpy is A's
    own.  (Within the last 1 % of the pressure difference the flux
    enthalpy is blended toward the mean of A and B -- see _LINEAR_DP_REL --
    which shows up here as a small entropy change.)"""
    from compressible_flow import Line_Segment, Valve

    AS = CP.AbstractState("HEOS", "Nitrogen")
    model = Transient_Model()
    model.add_vessel(Vessel("A", 0.5, 60.0e5, 300.0))
    model.add_vessel(Vessel("B", 1.5, 5.0e5, 280.0))
    model.add_connection("line", "A", "B", [
        Line_Segment(roughness=4.5e-5, id_val=0.0254, length=5.0,
                     elevation_change=0.0),
        Valve(Di=0.0254, K=3.0),
    ])
    res = model.run(AS, t_end=600.0, thermal="adiabatic", n_samples=60)
    a, b = res.vessels["A"], res.vessels["B"]

    def total_U(i):
        U = 0.0
        for name, s in res.vessels.items():
            st = _clone_state(AS)
            st.update(CP.DmassT_INPUTS, s["m_kg"][i] / model.vessels[name].volume_si,
                      s["T_K"][i])
            U += s["m_kg"][i] * st.umass()
        return U

    def s_A(i):
        st = _clone_state(AS)
        st.update(CP.DmassT_INPUTS, a["m_kg"][i] / model.vessels["A"].volume_si,
                  a["T_K"][i])
        return st.smass()

    ds_A = s_A(-1) - s_A(0)
    m0, m1 = a["m_kg"][0] + b["m_kg"][0], a["m_kg"][-1] + b["m_kg"][-1]
    U0, U1 = total_U(0), total_U(-1)
    dP = abs(a["P_Pa"][-1] - b["P_Pa"][-1]) / a["P_Pa"][-1]
    m_line = res.connections["line"]["mass_kg"][-1]
    print(f"[equalize]  {res.stop_reason}; P_A = {a['P_Pa'][-1]/1e5:.4f}, "
          f"P_B = {b['P_Pa'][-1]/1e5:.4f} bar; T_A = {a['T_K'][-1]:.1f}, "
          f"T_B = {b['T_K'][-1]:.1f} K; mass err {abs(m1/m0-1):.1e}, "
          f"U err {abs(U1-U0)/abs(m0 * 743 * 300):.1e} (of m cv T); "
          f"line passed {m_line:.4f} kg = A's loss {a['m_kg'][0]-a['m_kg'][-1]:.4f} kg; "
          f"draining vessel entropy change {ds_A:.3f} J/kg/K")
    assert abs(m1 / m0 - 1.0) < 1e-9
    assert abs(U1 - U0) < 1e-5 * abs(m0 * 743.0 * 300.0)
    assert "equalized" in res.stop_reason
    assert dP < 2.0 * _EQUALIZED_DP_REL
    assert abs(m_line - (a["m_kg"][0] - a["m_kg"][-1])) < 1e-6 * m0
    assert abs(ds_A) < 1.0      # of s ~ 4000 J/kg/K; see docstring


def _test_single_component_consistency():
    """A single valve between a vessel and a boundary must give the same
    blowdown as the same valve behind a 1 mm pipe stub (which forces the
    forward-walk solve).  Before reservoir_inlet in chain_mdot_for_outlet_P
    the single valve's own dmdot_dT absorbed the reservoir-to-valve
    acceleration at the *seed* flow, and the first sample came out 19 %
    high."""
    from compressible_flow import Line_Segment, Valve

    AS = CP.AbstractState("HEOS", "Nitrogen")
    histories = []
    for with_stub in (False, True):
        model = Transient_Model()
        model.add_vessel(Vessel("V", 0.5, 20.0e5, 300.0))
        model.add_boundary("out", P=12.0e5, T=300.0)
        chain = [Valve(Di=0.0254, K=2.0)]
        if with_stub:
            chain.insert(0, Line_Segment(roughness=4.5e-5, id_val=0.0254,
                                         length=1.0e-3, elevation_change=0.0))
        model.add_connection("v", "V", "out", chain)
        res = model.run(AS, t_end=4.0, thermal="adiabatic", n_samples=8,
                        stop_at_equilibrium=False)
        histories.append((res.connections["v"]["mdot_kgs"][0],
                          res.vessels["V"]["P_Pa"]))
        c = res.connections["v"]
    (m_alone, P_alone), (m_stub, P_stub) = histories
    err_m = abs(m_alone / m_stub - 1.0)
    err_P = np.max(np.abs(P_alone - P_stub)) / P_alone[0]
    # Unchoked, so the downstream-node state is the chain exit state.
    dT_down = np.nanmax(np.abs(c["T_downstream_K"] - c["T_exit_K"]))
    print(f"[single-valve]  mdot(0) = {m_alone:.4f} kg/s alone vs "
          f"{m_stub:.4f} behind a 1 mm stub (diff {err_m:.1e}); vessel "
          f"pressure histories differ by at most {err_P:.1e} of P0; "
          f"|T_downstream - T_exit| <= {dT_down:.1e} K (unchoked)")
    assert err_m < 1.0e-3 and err_P < 1.0e-3
    assert not np.any(c["choked"]) and dT_down < 0.05


def _test_no_drift_after_equalization():
    """Adiabatic fill run on past equalization (stop_at_equilibrium=False):
    with nothing left to drive it the vessel must hold its temperature.
    Before the near-equalization band was widened the flow chattered and
    the vessel drifted from 494 K to 410 K over 200 s."""
    from compressible_flow import Valve

    AS = CP.AbstractState("HEOS", "Argon")
    model = Transient_Model()
    model.add_vessel(Vessel("V", 0.1, 1.0e3, 300.0))
    model.add_boundary("supply", P=2.0e5, T=300.0)
    model.add_connection("fill", "supply", "V", [Valve(Di=0.0127, K=2.0)])
    res = model.run(AS, t_end=100.0, thermal="adiabatic", n_samples=10,
                    stop_at_equilibrium=False)
    T = res.vessels["V"]["T_K"]
    i20 = int(np.argmin(np.abs(res.t - 20.0)))
    drift = T[-1] - T[i20]
    print(f"[no-drift]  T(20 s) = {T[i20]:.2f} K, T(100 s) = {T[-1]:.2f} K, "
          f"drift {drift:+.2f} K")
    assert abs(drift) < 0.5


def _test_adiabatic_filling():
    """Adiabatic filling of a nearly empty vessel from a constant supply.

    Derivation of the expected final temperature: with no heat transfer
    and no work, dU = h_s dm, so U_final = U_init + h_s (m_final - m_init).
    As m_init -> 0 this gives u_final -> h_s.  For an ideal gas with
    constant heat capacities (enthalpy reference h = cp T, u = cv T)
    cv T_final = cp T_supply, i.e. T_final = gamma T_supply.

    Argon (monatomic, gamma = 5/3 with cp constant) from a 2 bar / 300 K
    supply into a vessel starting at 1 kPa / 300 K: the initial mass is
    0.5 % of the final, which pulls the final temperature down slightly
    (U_init is m_init cv T_init, not h_s m_init).  Expected:
        T_final = (m_i cv T_i + (m_f - m_i) cp T_s) / (m_f cv),
    evaluated with the model's own m_f.
    """
    from compressible_flow import Valve

    AS = CP.AbstractState("HEOS", "Argon")
    T_s, P_s = 300.0, 2.0e5
    model = Transient_Model()
    model.add_vessel(Vessel("V", 0.1, 1.0e3, 300.0))
    model.add_boundary("supply", P=P_s, T=T_s)
    model.add_connection("fill", "supply", "V", [Valve(Di=0.0127, K=2.0)])
    res = model.run(AS, t_end=300.0, thermal="adiabatic", n_samples=60)
    s = res.vessels["V"]
    AS.update(CP.PT_INPUTS, P_s, T_s)
    cp, cv = AS.cp0mass(), AS.cp0mass() / (5.0 / 3.0)
    m_i, m_f = s["m_kg"][0], s["m_kg"][-1]
    T_expect = (m_i * cv * 300.0 + (m_f - m_i) * cp * T_s) / (m_f * cv)
    print(f"[fill]  {res.stop_reason}; P = {s['P_Pa'][-1]/1e5:.4f} bar, "
          f"T = {s['T_K'][-1]:.2f} K (ideal-gas expectation {T_expect:.2f} K, "
          f"gamma*T_s = {5/3*T_s:.1f} K)")
    assert abs(s["T_K"][-1] / T_expect - 1.0) < 0.002


def _test_check_valve_blocks_reverse():
    """A check valve pointing from the low-pressure vessel to the high-
    pressure one passes nothing: both vessels keep their mass."""
    from compressible_flow import CheckValve

    AS = CP.AbstractState("HEOS", "Nitrogen")
    model = Transient_Model()
    model.add_vessel(Vessel("low", 1.0, 5.0e5, 300.0))
    model.add_vessel(Vessel("high", 1.0, 50.0e5, 300.0))
    model.add_connection("cv", "low", "high", [CheckValve(Di=0.0254, K=2.0)])
    res = model.run(AS, t_end=10.0, thermal="adiabatic", n_samples=5)
    m = res.vessels["high"]["m_kg"]
    mdot = res.connections["cv"]["mdot_kgs"]
    print(f"[check-valve]  max |mdot| = {np.max(np.abs(mdot)):.1e} kg/s, "
          f"high-side mass change {m[-1] - m[0]:.1e} kg")
    assert np.all(mdot == 0.0)
    assert m[-1] == m[0]


def _test_close_event():
    """A vent that closes at t = 5 s: mass falls until then and is constant
    afterwards; the run splits the time axis at the closing time."""

    AS = CP.AbstractState("HEOS", "Nitrogen")
    model = Transient_Model()
    model.add_vessel(Vessel("V", 0.2, 20.0e5, 300.0))
    model.add_boundary("atm", P=101325.0, T=300.0)
    model.add_connection("vent", "V", "atm",
                         [_quiet_orifice(0.0254, 0.006, 0.8)],
                         close_at=5.0)
    res = model.run(AS, t_end=12.0, thermal="adiabatic", n_samples=12)
    m = res.vessels["V"]["m_kg"]
    i5 = int(np.argmin(np.abs(res.t - 5.0)))
    print(f"[close]  m(0) = {m[0]:.4f}, m(5 s) = {m[i5]:.4f}, "
          f"m(12 s) = {m[-1]:.4f} kg; mdot after close = "
          f"{res.connections['vent']['mdot_kgs'][-1]}")
    assert m[i5] < m[0]
    assert abs(m[-1] - m[i5]) < 1e-12 * m[0]
    assert res.connections["vent"]["mdot_kgs"][-1] == 0.0


def _test_vessel_to_dict_round_trip():
    v = Vessel.cylinder("V", D_i=0.273, length=1.524, wall_thickness=0.025,
                        P0=150e5, T0=288.0, h_outer=5.0)
    w = Vessel.from_dict(v.to_dict())
    assert w.to_dict() == v.to_dict()
    print(f"[to_dict]  round trip ok; wall mass {v.wall_mass_si:.1f} kg, "
          f"inner area {v.inner_area_si:.3f} m^2")


if __name__ == "__main__":
    import time
    for test in (_test_vessel_to_dict_round_trip,
                 _test_ideal_gas_closed_form,
                 _test_equilibrium_vs_tank_model,
                 _test_haque_i1,
                 _test_two_vessel_equalization,
                 _test_single_component_consistency,
                 _test_adiabatic_filling,
                 _test_no_drift_after_equalization,
                 _test_check_valve_blocks_reverse,
                 _test_close_event):
        t_start = time.perf_counter()
        test()
        print(f"    ({time.perf_counter() - t_start:.1f} s)\n")
