"""network.py

General pipe-network evaluator for incompressible flow.

Handles an arbitrary directed graph of pipe components: multiple inlets,
multiple outlets, series, parallel, and edges whose flow direction is not
known in advance (the sign of the edge flow is part of the solution).

Three classes:
    Node     -- a junction, inlet, or outlet.  Holds elevation and at most
                one boundary condition (specified pressure or external flow).
    Edge     -- a directed path from one node to another.  Carries a list of
                pipe components evaluated in series in the from->to direction.
    Network  -- a collection of nodes and edges with a solve() method.

Sign conventions
----------------
For each Edge, a positive Q_e means flow in the nominal from->to direction;
a negative Q_e means flow runs to->from.  External flows (Q_ext) at a Node
are positive when supplied INTO the node from outside the network (an inlet)
and negative for a withdrawal (an outlet).

Solver formulation
------------------
Unknowns:
    -- pressure P_n at every node whose pressure is not specified;
    -- signed flow Q_e on every edge.

Equations:
    -- Pipe equation per edge:
           P_from - P_to = -dP_inlet_to_outlet(Q_e)
       where dP_inlet_to_outlet is the signed pressure change across the
       edge's components (negative for a friction loss in the forward
       direction).  See _component_signed_dP() for the sign treatment.

    -- Mass balance at each non-P-spec node:
           sum of (signed) edge flows entering the node + Q_ext_spec = 0.
       Q_ext_spec defaults to 0 for interior junctions.

    -- Complementarity row per check-valve edge: an edge carrying a
       component with check_valve = True replaces its pipe equation with a
       smoothed Fischer-Burmeister function of (mdot, reverse driving
       pressure), whose root is either "open, pressure balance holds" or
       "sealed, mdot = 0".  A check valve therefore passes exactly zero
       reverse flow.  See the comment at _CHECKVALVE_FB_EPS for the math.

The system is solved with scipy.optimize.least_squares using the Trust
Region Reflective method, with x_scale='jac' for automatic unknown-scale
normalization.  After convergence, the external flow at each P-spec node
is recovered from its mass balance.

Reverse-flow handling
---------------------
When an edge's solved flow is negative, each of its components is evaluated
against a reversed shadow copy of itself at flow magnitude |Q|, and the
returned dP is then negated to express it in the forward inlet-to-outlet
convention.  Reversing means:
    -- Line_Segment: the profile point list is rebuilt with distances
       flipped (new_dist = total_L - old_dist) and the elevation,
       hydraulic-diameter, and area entries reversed in order.  All
       segment properties (total_length_m, net_elevation_change_m,
       volume_m3) follow automatically from the new profile.
    -- Contraction_Expansion: Di_US and Di_DS are swapped, turning a
       contraction into an expansion and vice versa.
    -- CheckValve: treated as symmetric for dP evaluation (forward K at
       |Q|).  Sealing is not modeled as a resistance at all: the edge's
       complementarity residual forbids any negative-mdot solution, so a
       check valve passes exactly zero reverse flow.
    -- Bend and Valve: symmetric, returned unchanged.
This reverses the actual geometry rather than applying a sign(Q) flip on
the friction term, so K-factor asymmetries (sharp contraction vs sharp
expansion) and along-pipe profile asymmetries are captured correctly.

Limitations
-----------
-- Incompressible flow only.  Constant density is assumed network-wide.
-- The Jacobian is computed by finite differences inside least_squares.
   This is fine for networks up to a few dozen edges; larger networks
   would benefit from a sparse analytic Jacobian.
-- User-defined component types not derived from Base_Line_Segment or
   Base_Contraction_Expansion are assumed symmetric under flow reversal.
"""

import copy
import csv
import json
import math
import os
import warnings
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from scipy.optimize import least_squares

from component_classes import ureg


# ---------------------------------------------------------------------------
# Save-file format constant.  Bump if a breaking change is made.
# ---------------------------------------------------------------------------
SAVE_FORMAT_VERSION = 1


def _safe_csv_name(name, used_lower):
    """Sanitize `name` into a filesystem-safe filename stem and dedupe
    against an already-used set (lowercase) for case-insensitive
    filesystems."""
    safe = "".join(
        c if (c.isalnum() or c in "-_") else "_" for c in name
    ).strip("_") or "result"
    base = safe
    i = 2
    while safe.lower() in used_lower:
        safe = f"{base}_{i}"
        i += 1
    return safe


# Standard gravity, used for hydrostatic elevation contributions.
_G = 9.80665   # m/s^2, standard gravity

# Below this absolute flow rate (m^3/s), friction is linearized through zero
# to avoid the friction_factor(Re=0) singularity and to keep the residual
# function smooth for Newton's method.
_Q_LIN_EPS  = 1e-9

# Smoothing constant for the check-valve complementarity residual.  A
# check-valve edge replaces its pipe equation with the smoothed
# Fischer-Burmeister function
#
#     phi(a, b) = a + b - sqrt(a^2 + b^2 + eps^2)
#
# where a = mdot/mdot_ref (dimensionless flow) and b = -r_P/P_ref
# (dimensionless reverse driving pressure, r_P being the ordinary
# pipe-equation residual).  Its zero set is the hyperbola a*b = eps^2/2
# with a, b > 0: either "open" (a > 0, pressure balance holds to
# ~eps^2/(2a) * P_ref) or "sealed" (b > 0, residual leak ~eps^2/(2b)
# * mdot_ref -- which SHRINKS as reverse dP grows, matching real valve
# behavior).  phi < 0 strictly for any a < 0, so no backflow root exists.
# eps must sit well above least_squares' relative FD step (~1.5e-8) so
# the finite-difference Jacobian resolves the corner; 1e-6 leaves the
# worst-case leak at ~7e-7 * mdot_ref, which is snapped to exactly 0 in
# the results.
_CHECKVALVE_FB_EPS = 1e-6


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _to_si_or_none(val, unit):
    """Convert a pint Quantity or plain float to SI float magnitude.

    None passes through unchanged.  A plain float is taken as already SI.
    """
    if val is None:
        return None
    if hasattr(val, "to"):
        return val.to(unit).magnitude
    return float(val)


def _to_pint_qty(val, default_unit):
    """Wrap a plain number as a pint Quantity with `default_unit`; pass
    through if already a Quantity; return None for None.

    Used by add_node() / _set_node_boundary() to defer flow-rate unit
    conversion until solve() time, when the fluid (and hence density) is
    available.
    """
    if val is None:
        return None
    if hasattr(val, "dimensionality"):
        return val
    return ureg.Quantity(float(val), default_unit)


def _qty_to_mdot_kgs_incompressible(qty, density_kg_per_m3):
    """Convert a flow-rate pint Quantity to mass flow [kg/s] for an
    incompressible fluid of constant density.

    Accepts mass ([mass]/[time]) or volumetric ([length]^3/[time]) Quantities.
    Compressible networks use a different helper that handles molar /
    standard-volume flow via molar mass.
    """
    if qty is None:
        return None
    dim = qty.dimensionality
    if dim == {"[mass]": 1, "[time]": -1}:
        return qty.to("kg/s").magnitude
    if dim == {"[length]": 3, "[time]": -1}:
        return qty.to("m^3/s").magnitude * float(density_kg_per_m3)
    raise ValueError(
        f"Incompressible Q_ext has unsupported dimensions {dict(dim)}.  "
        f"Expected [mass]/[time] or [length]^3/[time]."
    )


def _reversed_component(component):
    """Return a shadow copy of `component` representing the reverse flow
    direction.

    Dispatch is by duck typing so this module does not depend on importing
    every component class:
        -- a `.reversed_shadow()` method => the component builds its own
           reversed counterpart (generic Fitting: a contraction correlation
           becomes the matching diffuser, a diverging tee leg a converging
           one).  New asymmetric components can opt in the same way.
        -- a `.profile` attribute => Line_Segment-like.  The profile list is
           rebuilt with distance flipped and other per-point entries (elev,
           hydraulic diameter, flow area) reversed in order.
        -- `.Di_US_si` and `.Di_DS_si` attributes => Contraction_Expansion-like.
           The two diameters are swapped, so a contraction becomes an
           expansion and vice versa.
        -- otherwise the component is taken to be symmetric (Bend, Valve,
           CheckValve) and returned unchanged.  A check valve never sees
           sustained reverse flow -- the edge's complementarity residual
           pins mdot to zero -- so its forward K is fine for the trial
           evaluations the solver makes at negative mdot.

    Uses copy.copy (shallow) so the reversed shadow shares everything other
    than the rebuilt geometry with the original.
    """
    if hasattr(component, "reversed_shadow"):
        return component.reversed_shadow()

    if hasattr(component, "profile") and component.profile:
        rev = copy.copy(component)
        total_L = component.profile[-1][0]
        rev.profile = [
            (total_L - dist, elev, dh, area)
            for (dist, elev, dh, area) in reversed(component.profile)
        ]
        return rev

    if hasattr(component, "Di_US_si") and hasattr(component, "Di_DS_si"):
        rev = copy.copy(component)
        rev.Di_US_si, rev.Di_DS_si = component.Di_DS_si, component.Di_US_si
        return rev

    return component   # symmetric -- Bend, Valve, CheckValve, anything else


def _fischer_burmeister(a, b, eps=_CHECKVALVE_FB_EPS):
    """Smoothed Fischer-Burmeister complementarity function.

    Zero iff (approximately) a >= 0, b >= 0 and a*b = eps^2/2.  Used as
    the residual row for check-valve edges; see the _CHECKVALVE_FB_EPS
    comment for the derivation and leak analysis.
    """
    return a + b - math.sqrt(a * a + b * b + eps * eps)


def _component_signed_dP(component, fluid, Q_si, reversed_cache):
    """Signed inlet-to-outlet pressure change of a single component [Pa].

    For Q >= 0 the component is evaluated in its forward orientation.
    For Q <  0 the reversed shadow is evaluated at |Q|; the returned dP is
    the reversed component's inlet-to-outlet change, which is exactly the
    negative of the original component's inlet-to-outlet change at the same
    physical state.  Negating restores the answer to the forward
    inlet-to-outlet convention.

    Check valves are evaluated like any other symmetric component (forward
    K at |Q|); their sealing is enforced by the edge-level complementarity
    residual in solve(), not by a resistance here.

    For |Q| <= _Q_LIN_EPS, friction is linearized through zero to avoid the
    friction_factor(Re=0) singularity and to keep the residual smooth.  The
    linearization uses a forward-direction probe; this is exact in the
    sub-eps region because elevation is direction-independent and the tiny
    friction term swaps sign continuously through zero.

    Args:
        component       : a component instance (.dP method).
        fluid           : Incompressible_Fluid instance.
        Q_si            : signed volumetric flow [m^3/s].
        reversed_cache  : dict; the entry for this component is consulted
                          (and lazily filled) to avoid rebuilding the
                          reversed shadow every Newton step.

    Returns:
        float, signed inlet-to-outlet dP [Pa].
    """
    aQ = abs(Q_si)

    if aQ <= _Q_LIN_EPS:
        # Elevation is direction-independent in the forward convention.
        if hasattr(component, "net_elevation_change_m"):
            elev_part = -fluid.density_si * _G * component.net_elevation_change_m
        else:
            elev_part = 0.0
        if aQ == 0.0:
            return elev_part
        Q_probe = _Q_LIN_EPS
        if Q_si > 0.0:
            # Forward probe -- component evaluated directly.
            c_dP_probe = component.dP(fluid, flow_rate=ureg.Quantity(Q_probe, "m^3/s"))
            friction_probe = c_dP_probe - elev_part
            return friction_probe * (aQ / Q_probe) + elev_part
        else:
            # Reverse probe -- use the reversed shadow so that asymmetric
            # components (contractions, sloped segments) carry their reverse
            # geometry even inside the linearization region.  This removes
            # the derivative discontinuity at Q = -_Q_LIN_EPS.
            #
            # For a reversed Line_Segment, net_elevation_change_m flips sign,
            # so rev_elev_part = -elev_part.  Therefore:
            #   friction_probe_rev = rev.dP(Q_probe) - rev_elev_part
            #                      = rev.dP(Q_probe) + elev_part
            key = id(component)
            rev = reversed_cache.get(key)
            if rev is None:
                rev = _reversed_component(component)
                reversed_cache[key] = rev
            c_dP_probe = rev.dP(fluid, flow_rate=ureg.Quantity(Q_probe, "m^3/s"))
            friction_probe = c_dP_probe + elev_part  # = rev.dP - rev_elev_part
            return -friction_probe * (aQ / Q_probe) + elev_part

    if Q_si > 0.0:
        return component.dP(fluid, flow_rate=ureg.Quantity(aQ, "m^3/s"))

    # Reverse flow: evaluate the reversed shadow at |Q| and negate.
    key = id(component)
    rev = reversed_cache.get(key)
    if rev is None:
        rev = _reversed_component(component)
        reversed_cache[key] = rev
    return -rev.dP(fluid, flow_rate=ureg.Quantity(aQ, "m^3/s"))


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Node:
    """A network junction or boundary.

    Attributes:
        name            : str, unique label.
        elevation_m     : float, elevation above datum [m].
        P_spec_Pa       : float or None, specified absolute pressure [Pa].
        Q_ext_spec_qty  : pint Quantity or None, specified external supply.
                          Stored as the raw Quantity so unit conversion can
                          be deferred until solve() time, when the fluid (and
                          hence density / molar mass) is available.  Positive
                          = flow into the node from outside.  Both solvers
                          convert to mass flow [kg/s] internally.  Bare
                          floats passed to add_node() are wrapped as kg/s.
        T_spec_K        : float or None, specified temperature [K].  Used
                          by compressible networks only; ignored by the
                          incompressible solver.  Inlets typically have it;
                          outlets typically don't (T emerges from the solve).
        area_m2         : float or None, the cross-section flow area
                          associated with the node [m^2].  Used by the
                          compressible solver to interpret the node's
                          (P, T) as the static state at this area, so
                          velocity head is computed against the right
                          reference when fluid enters or leaves the node.
                          None means "resolve at solve time from the
                          first connected component's near-end area"
                          (see Compressible_Network.solve).  Ignored by
                          the incompressible solver.
    """
    name: str
    elevation_m: float = 0.0
    P_spec_Pa: Optional[float] = None
    Q_ext_spec_qty: Optional[Any] = None
    T_spec_K: Optional[float] = None
    area_m2: Optional[float] = None


@dataclass
class Edge:
    """A directed connection between two nodes carrying components in series.

    Attributes:
        name       : str, unique label.
        from_node  : str, name of the upstream node in the nominal direction.
        to_node    : str, name of the downstream node in the nominal direction.
        components : list of hydraulics components (Line_Segment, Bend,
                     Valve, Contraction_Expansion) traversed in order from
                     from_node to to_node.  May be empty (a zero-dP
                     connector that pins P_from == P_to).
    """
    name: str
    from_node: str
    to_node: str
    components: list


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class Network:
    """A directed pipe network for incompressible-flow analysis.

    Usage:
        net = Network()
        net.add_node("inlet",  P=ureg.Quantity(200, "psi"))
        net.add_node("outlet", P=ureg.Quantity(50,  "psi"))
        net.add_edge("PIPE-1", "inlet", "outlet", [some_line_segment])
        result = net.solve(fluid)

    See module docstring for sign conventions, boundary-condition rules,
    and solver formulation.
    """

    def __init__(self):
        self._node_order = []   # insertion-order list of node names
        self._nodes = {}        # name -> Node
        self._edges = []        # list of Edge in insertion order

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def add_node(self, name, *, elevation=0.0, P=None, Q_ext=None,
                 diameter=None, area=None, fluid_for_units=None):
        """Add a node.

        Args:
            name             : str, unique label.
            elevation        : pint Quantity or float (m if float).
                               Default 0.
            P                : pint Quantity or float (Pa if float).
                               Specified absolute pressure.  Optional.
            Q_ext            : pint Quantity (volumetric or mass) or float
                               (m^3/s if float).  Specified external supply
                               into the node (positive in, negative out).
                               Optional.  Bare floats are interpreted as
                               kg/s; pint Quantities can be mass or
                               volumetric (volumetric is converted to mass
                               at solve() time using the fluid density).
            diameter         : pint Quantity or float (m if float).  The
                               diameter of the cross-section associated
                               with this node.  Used by the compressible
                               solver to interpret the node's (P, T) as
                               static at this area.  Mutually exclusive
                               with `area`.  Optional; default None means
                               "resolve from connected components at
                               solve time".
            area             : pint Quantity or float (m^2 if float).
                               Direct area form of `diameter`.  Optional.
            fluid_for_units  : Kept for API stability; no longer needed
                               because conversion is deferred to solve().

        Specifying both P and Q_ext is an error.  Specifying neither makes
        the node interior with Q_ext = 0.  Specifying both `diameter` and
        `area` is also an error.
        """
        if name in self._nodes:
            raise ValueError(f"Network.add_node: node {name!r} already exists.")

        elev_si = _to_si_or_none(elevation, "m")
        if elev_si is None:
            elev_si = 0.0

        P_si  = _to_si_or_none(P, "Pa")
        Q_qty = _to_pint_qty(Q_ext, "kg/s")

        if P_si is not None and Q_qty is not None:
            raise ValueError(
                f"Network.add_node: node {name!r} cannot specify both P and "
                f"Q_ext."
            )

        if diameter is not None and area is not None:
            raise ValueError(
                f"Network.add_node: node {name!r} cannot specify both "
                f"diameter and area."
            )
        if area is not None:
            area_si = _to_si_or_none(area, "m**2")
        elif diameter is not None:
            D_si = _to_si_or_none(diameter, "m")
            area_si = math.pi / 4.0 * D_si * D_si if D_si is not None else None
        else:
            area_si = None
        if area_si is not None and area_si <= 0.0:
            raise ValueError(
                f"Network.add_node: node {name!r} area must be positive."
            )

        self._nodes[name] = Node(name, elev_si, P_si, Q_qty,
                                 area_m2=area_si)
        self._node_order.append(name)

    def add_edge(self, name, from_node, to_node, components):
        """Add a directed edge between two existing nodes.

        Args:
            name       : str, unique label.
            from_node  : str, must already exist as a node.
            to_node    : str, must already exist; cannot equal from_node.
            components : a single component or a list of components run in
                         series in the from->to direction.  An empty list
                         is allowed and represents a zero-dP connector
                         (pins P_from == P_to).
        """
        if from_node not in self._nodes:
            raise ValueError(
                f"Network.add_edge: unknown from_node {from_node!r} on edge "
                f"{name!r}."
            )
        if to_node not in self._nodes:
            raise ValueError(
                f"Network.add_edge: unknown to_node {to_node!r} on edge "
                f"{name!r}."
            )
        if from_node == to_node:
            raise ValueError(
                f"Network.add_edge: edge {name!r} would form a self-loop."
            )
        if not isinstance(components, list):
            components = [components]
        self._edges.append(Edge(name, from_node, to_node, list(components)))

    # ------------------------------------------------------------------
    # Boundary-condition helpers
    # ------------------------------------------------------------------

    def _set_node_boundary(self, name, *, P=None, Q_ext=None,
                           fluid_for_units=None):
        """Update a node's boundary spec in place.

        Setting one of P / Q_ext clears the other.  Pass both as None to
        make the node interior (Q_ext = 0).

        Used by the calculation-mode wrappers (solve_for_outlet_pressure,
        solve_for_inlet_pressure, solve_for_flow_rate) to repurpose existing
        nodes without forcing the user to rebuild the network.
        """
        if name not in self._nodes:
            raise KeyError(f"Network: no node named {name!r}.")
        if P is not None and Q_ext is not None:
            raise ValueError(
                f"Network._set_node_boundary: node {name!r} cannot have both "
                f"P and Q_ext specified."
            )
        node = self._nodes[name]
        if P is not None:
            node.P_spec_Pa      = _to_si_or_none(P, "Pa")
            node.Q_ext_spec_qty = None
        elif Q_ext is not None:
            node.Q_ext_spec_qty = _to_pint_qty(Q_ext, "kg/s")
            node.P_spec_Pa      = None
        else:
            node.P_spec_Pa      = None
            node.Q_ext_spec_qty = None

    # ------------------------------------------------------------------
    # Calculation-mode wrappers
    # ------------------------------------------------------------------
    #
    # All three operate on a pair of boundary nodes (inlet / outlet) and
    # delegate to solve().  They mutate the spec on the two named nodes and
    # leave any other boundary conditions in the network untouched, so the
    # same Network object can be reused across modes.

    def solve_for_outlet_pressure(self, fluid, *, inlet, outlet, P_inlet, Q,
                                  **solve_kwargs):
        """Mode 1: given inlet pressure and total flow, solve for outlet pressure.

        Sets inlet node to P_inlet, outlet node to Q_ext = -Q (a withdrawal
        of magnitude |Q| from the network), then runs solve().

        Args:
            fluid    : Incompressible_Fluid instance.
            inlet    : str, name of the node where pressure and flow enter.
            outlet   : str, name of the node where flow leaves.
            P_inlet  : pint Quantity or float (Pa if float).  Inlet pressure.
            Q        : pint Quantity (volumetric or mass) or float
                       (m^3/s if float).  Total flow rate.  Must be positive.
            solve_kwargs : forwarded to Network.solve() (P_init, verbose, etc.).

        Returns:
            NetworkResult.  The answer of interest is result["P_Pa"][outlet].
        """
        self._set_node_boundary(inlet,  P=P_inlet)
        self._set_node_boundary(outlet, Q_ext=-Q, fluid_for_units=fluid)
        return self.solve(fluid, **solve_kwargs)

    def solve_for_inlet_pressure(self, fluid, *, inlet, outlet, P_outlet, Q,
                                 **solve_kwargs):
        """Mode 2: given outlet pressure and total flow, solve for inlet pressure.

        Sets inlet node to Q_ext = +Q (supply into network), outlet node to
        P_outlet, then runs solve().

        Args:
            fluid    : Incompressible_Fluid instance.
            inlet    : str, name of the node where flow enters.
            outlet   : str, name of the node where pressure and flow leave.
            P_outlet : pint Quantity or float (Pa if float).  Outlet pressure.
            Q        : pint Quantity (volumetric or mass) or float
                       (m^3/s if float).  Total flow rate.  Must be positive.
            solve_kwargs : forwarded to Network.solve().

        Returns:
            NetworkResult.  The answer of interest is result["P_Pa"][inlet].
        """
        self._set_node_boundary(inlet,  Q_ext=Q, fluid_for_units=fluid)
        self._set_node_boundary(outlet, P=P_outlet)
        return self.solve(fluid, **solve_kwargs)

    def solve_for_flow_rate(self, fluid, *, inlet, outlet, P_inlet, P_outlet,
                            **solve_kwargs):
        """Mode 3: given inlet and outlet pressures, solve for total flow rate.

        Sets both endpoints to specified pressures; solve() recovers Q_ext at
        each from mass balance.

        Args:
            fluid     : Incompressible_Fluid instance.
            inlet     : str, name of the node where flow enters.
            outlet    : str, name of the node where flow leaves.
            P_inlet   : pint Quantity or float (Pa if float).  Inlet pressure.
            P_outlet  : pint Quantity or float (Pa if float).  Outlet pressure.
            solve_kwargs : forwarded to Network.solve().

        Returns:
            NetworkResult.  The answer of interest is
            result["Q_ext_m3s"][inlet] (positive = flow into network at inlet).
        """
        self._set_node_boundary(inlet,  P=P_inlet)
        self._set_node_boundary(outlet, P=P_outlet)
        return self.solve(fluid, **solve_kwargs)

    # ------------------------------------------------------------------
    # Solve helpers
    # ------------------------------------------------------------------

    def _mdot_ext_spec_kgs(self, rho):
        """External mass flow [kg/s] per node, with unspecified nodes
        defaulting to 0.0 so downstream lookups can be unconditional."""
        out = {}
        for name, node in self._nodes.items():
            mdot = _qty_to_mdot_kgs_incompressible(node.Q_ext_spec_qty, rho)
            out[name] = 0.0 if mdot is None else mdot
        return out

    def _partition_node_indices(self, node_names):
        """Split node indices into (free-pressure, P-spec) lists.

        Raises ValueError if no P-spec node exists -- without an anchor the
        pressure field is undetermined.
        """
        free_indices = [
            i for i, name in enumerate(node_names)
            if self._nodes[name].P_spec_Pa is None
        ]
        p_spec_indices = [
            i for i, name in enumerate(node_names)
            if self._nodes[name].P_spec_Pa is not None
        ]
        if not p_spec_indices:
            raise ValueError(
                "Network.solve: at least one node must have a specified "
                "pressure (P=...) to anchor the solution."
            )
        return free_indices, p_spec_indices

    def _build_adjacency(self, idx_of):
        """Per-node incidence list of (edge_index, sign) pairs.

        sign=+1 means a positive mdot enters this node; sign=-1 means it
        leaves.  Used by both the mass-balance residuals and the post-solve
        Q_ext recovery.
        """
        adj = [[] for _ in range(len(idx_of))]
        for e_idx, edge in enumerate(self._edges):
            adj[idx_of[edge.from_node]].append((e_idx, -1))
            adj[idx_of[edge.to_node]  ].append((e_idx, +1))
        return adj

    def _resolve_initial_guesses(self, P_init, mdot_init_kgs, rho):
        """Fill in missing initial guesses with reasonable defaults.

        P_init defaults to the mean of all spec'd pressures.  mdot_init_kgs
        defaults to the largest |Q_ext| actually spec'd at any node (in kg/s),
        falling back to 10 kg/s if nothing is spec'd.  Scaling the flow
        guess to the network's actual carrying capacity matters because a
        small initial mdot makes fsolve's FD Jacobian noisy on friction.
        """
        if P_init is None:
            P_specs = [n.P_spec_Pa for n in self._nodes.values()
                       if n.P_spec_Pa is not None]
            P_init = sum(P_specs) / len(P_specs)
        if mdot_init_kgs is None:
            spec_magnitudes = [
                abs(_qty_to_mdot_kgs_incompressible(n.Q_ext_spec_qty, rho))
                for n in self._nodes.values()
                if n.Q_ext_spec_qty is not None
            ]
            mdot_init_kgs = max(spec_magnitudes) if spec_magnitudes else 10.0
        return P_init, mdot_init_kgs

    def _report_convergence(self, result_obj, verbose):
        """Decide whether the trust-region solver converged.

        Trust the residual norm, not least_squares' status code: a status
        of 2 ("ftol below threshold") or 3 ("xtol below threshold") can
        fire when the trust region collapsed without driving the residual
        toward zero (an infeasible boundary-condition set, for example).
        Conversely, status -1 / 0 with a tiny residual still counts as
        success.
        """
        residual_norm = float(np.linalg.norm(result_obj.fun))
        converged = residual_norm < 1e-4
        if not converged:
            warnings.warn(
                f"Network.solve: did not converge (status={result_obj.status}, "
                f"residual norm = {residual_norm:.3e}): {result_obj.message}",
                stacklevel=2,
            )
        if verbose:
            print(
                f"Network.solve: status={result_obj.status}, "
                f"nfev={result_obj.nfev}, "
                f"residual norm = {residual_norm:.3e}"
            )
        return converged

    def _recover_pspec_mdot_ext(self, mdot_arr, adj, mdot_ext_spec, node_names):
        """Back out external mass flow at every node after the solve.

        P-spec nodes: derived from local mass balance (sum of edge inflows
        equals -Q_ext).  All other nodes: copy the spec value, which has
        already been zero-defaulted for interior junctions.
        """
        out = {}
        for i, name in enumerate(node_names):
            if self._nodes[name].P_spec_Pa is not None:
                net_in = sum(sign * mdot_arr[e_idx] for e_idx, sign in adj[i])
                out[name] = float(-net_in)
            else:
                out[name] = float(mdot_ext_spec[name])
        return out

    # ------------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------------

    def _validate_edge_elevations(self, tol_m=0.1):
        """Warn if any edge's accumulated component elevation change does
        not match the difference between its endpoint node elevations.

        Each Line_Segment carries its own net_elevation_change_m derived
        from the segment's profile dz; non-line components (bends,
        valves, check valves, contraction/expansions) contribute zero.
        The sum across all components on an edge should equal
        `to_node.elevation_m - from_node.elevation_m`.  A mismatch means
        the node elevations and the per-segment dz inputs disagree --
        the solver uses only the per-segment dz for gz bookkeeping, so
        the node elevation acts as a label rather than a constraint and
        a silent mismatch would otherwise hide a physically inconsistent
        layout from the user.
        """
        for edge in self._edges:
            from_z = self._nodes[edge.from_node].elevation_m
            to_z   = self._nodes[edge.to_node].elevation_m
            expected_dz = to_z - from_z
            actual_dz = 0.0
            for c in edge.components:
                if hasattr(c, "net_elevation_change_m"):
                    actual_dz += c.net_elevation_change_m
            if abs(actual_dz - expected_dz) > tol_m:
                warnings.warn(
                    f"Network: edge {edge.name!r} elevation mismatch -- "
                    f"endpoint nodes go from z={from_z:.3f} m at "
                    f"{edge.from_node!r} to z={to_z:.3f} m at "
                    f"{edge.to_node!r} (Δz={expected_dz:.3f} m), but "
                    f"the edge's line segments accumulate "
                    f"Δz={actual_dz:.3f} m.  The solver uses only the "
                    f"per-segment dz; node elevations are labels.  Either "
                    f"correct the segment dz inputs or update the node "
                    f"elevations so the two agree.",
                    stacklevel=3,
                )

    def solve(self, fluid, P_init=None, mdot_init_kgs=None, verbose=False,
              xtol=1e-8, maxfev=5000):
        """Solve the network for all nodal pressures and edge mass flows.

        The solver works internally on signed mass flow rates [kg/s] so the
        physics and bookkeeping match the compressible solver.  User inputs
        at add_node() may be either volumetric or mass pint Quantities;
        conversion to kg/s happens here using fluid.density_si.

        Args:
            fluid          : Incompressible_Fluid instance.
            P_init         : float (Pa) or None.  Initial guess for free-node
                             pressures.  If None, the mean of all P-spec
                             pressures is used.
            mdot_init_kgs  : float (kg/s) or None.  Initial guess for every
                             edge's signed mass flow.  If None, defaults to
                             the largest |Q_ext| spec'd at any node (in kg/s),
                             or 10 kg/s if no Q_ext is spec'd.  Nonzero to
                             avoid the sign(mdot) kink at zero.
            verbose        : bool, print solver progress.
            xtol           : float, tolerance on unknowns/residual/gradient
                             passed to least_squares (scaled by 1e-4 for
                             ftol/gtol/xtol so the solver iterates until
                             the actual residual is small, not just until
                             trust-region steps stop moving).
            maxfev         : int, max function evaluations.

        Returns:
            NetworkResult with both mass-flow ("mdot_kgs", "Q_ext_mdot_kgs")
            and volumetric ("Q_m3s", "Q_ext_m3s") dicts; the latter are
            derived from the former using fluid.density_si and are kept
            for backwards compatibility.
        """
        node_names = list(self._node_order)
        n_nodes    = len(node_names)
        n_edges    = len(self._edges)
        if n_nodes == 0 or n_edges == 0:
            raise ValueError("Network.solve: network has no nodes or edges.")

        self._validate_edge_elevations()

        idx_of = {name: i for i, name in enumerate(node_names)}
        rho    = fluid.density_si

        mdot_ext_spec = self._mdot_ext_spec_kgs(rho)
        free_indices, p_spec_indices = self._partition_node_indices(node_names)
        adj = self._build_adjacency(idx_of)
        P_init, mdot_init_kgs = self._resolve_initial_guesses(
            P_init, mdot_init_kgs, rho,
        )

        n_free = len(free_indices)

        # P-spec values are loop-invariant; bake them into a template that
        # unpack() copies once per Newton step and then overwrites at the
        # free-node slots.
        P_template = np.empty(n_nodes)
        for i in p_spec_indices:
            P_template[i] = self._nodes[node_names[i]].P_spec_Pa

        # Lazy cache of reversed shadow components keyed by id(original).
        reversed_cache = {}

        # Check-valve edges swap their pipe equation for a complementarity
        # row; see the _CHECKVALVE_FB_EPS comment.  Scales make both FB
        # arguments O(1) around the solution.
        edge_has_cv = [
            any(getattr(c, "check_valve", False) for c in e.components)
            for e in self._edges
        ]
        # Floored so an explicit mdot_init_kgs=0 (a legitimate starting
        # guess) cannot degenerate the FB row scaling.
        mdot_ref = max(abs(float(mdot_init_kgs)), 1e-3)
        P_ref    = max(abs(float(P_init)), 1.0)

        def unpack(x):
            P = P_template.copy()
            P[free_indices] = x[:n_free]
            return P, x[n_free:]

        def residuals(x):
            P, mdot_e = unpack(x)
            res = np.empty(n_free + n_edges)

            # Mass balance at each non-P-spec node.
            for j, i in enumerate(free_indices):
                net_in = sum(sign * mdot_e[e_idx] for e_idx, sign in adj[i])
                res[j] = net_in + mdot_ext_spec[node_names[i]]

            # Pipe equation per edge.  _component_signed_dP accepts the SI
            # flow magnitude (currently typed as volumetric m^3/s by the
            # incompressible helper); convert mdot -> Q for the call.
            for e_idx, edge in enumerate(self._edges):
                i_from = idx_of[edge.from_node]
                i_to   = idx_of[edge.to_node]
                Q_si = mdot_e[e_idx] / rho     # signed volumetric for dP call
                dP_io = sum(
                    _component_signed_dP(c, fluid, Q_si, reversed_cache)
                    for c in edge.components
                )
                r_P = (P[i_from] - P[i_to]) + dP_io
                if edge_has_cv[e_idx]:
                    # Complementarity: open (r_P = 0) or sealed (mdot = 0).
                    res[n_free + e_idx] = _fischer_burmeister(
                        mdot_e[e_idx] / mdot_ref, -r_P / P_ref,
                    )
                else:
                    res[n_free + e_idx] = r_P

            return res

        x0 = np.concatenate([
            np.full(n_free, float(P_init)),
            np.full(n_edges, float(mdot_init_kgs)),
        ])
        # least_squares(method='trf') auto-scales unknowns via x_scale='jac'.
        # fsolve's Powell hybrid handled simple tests fine but stalls on
        # mixed-scale systems (Pa pressure rows next to kg/s mass rows and
        # O(1) check-valve complementarity rows).
        result_obj = least_squares(
            residuals, x0, method="trf", x_scale="jac",
            xtol=xtol * 1e-4, ftol=xtol * 1e-4, gtol=xtol * 1e-4,
            max_nfev=maxfev,
        )
        sol = result_obj.x

        converged = self._report_convergence(result_obj, verbose)

        P_arr, mdot_arr = unpack(sol)

        # A sealed check-valve edge converges to the FB residual leak
        # (~eps^2/2 * mdot_ref) rather than exactly zero; snap it so users
        # see zero reverse flow, period.  Done before Q_ext recovery so the
        # recovered externals stay consistent with the reported edge flows.
        for e_idx in range(n_edges):
            if edge_has_cv[e_idx] and mdot_arr[e_idx] < 1e-6 * mdot_ref:
                mdot_arr[e_idx] = 0.0

        # A sealed CV edge's FB row is satisfied for any pressure on its
        # blocked side, so a free node connected to the P-spec'd part of
        # the network only through sealed seats has no equation pinning
        # its pressure -- the solver leaves whatever the iteration landed
        # on.  Flag those nodes rather than reporting the number as real.
        sealed_edges = {
            e_idx for e_idx in range(n_edges)
            if edge_has_cv[e_idx] and mdot_arr[e_idx] == 0.0
        }
        if sealed_edges:
            reachable = set(p_spec_indices)
            frontier = list(reachable)
            while frontier:
                i = frontier.pop()
                for e_idx, _sign in adj[i]:
                    if e_idx in sealed_edges:
                        continue
                    edge = self._edges[e_idx]
                    for j in (idx_of[edge.from_node], idx_of[edge.to_node]):
                        if j not in reachable:
                            reachable.add(j)
                            frontier.append(j)
            for i in free_indices:
                if i not in reachable:
                    warnings.warn(
                        f"Network.solve: node {node_names[i]!r} is isolated "
                        f"behind sealed check valve(s); its reported "
                        f"pressure is indeterminate.",
                        stacklevel=2,
                    )

        mdot_ext_out = self._recover_pspec_mdot_ext(
            mdot_arr, adj, mdot_ext_spec, node_names,
        )
        mdot_kgs = {self._edges[e].name: float(mdot_arr[e]) for e in range(n_edges)}
        return NetworkResult(
            network=self,
            fluid=fluid,
            P_Pa={name: float(P_arr[i]) for i, name in enumerate(node_names)},
            mdot_kgs=mdot_kgs,
            mdot_ext_kgs=mdot_ext_out,
            converged=bool(converged),
        )

    # ------------------------------------------------------------------
    # JSON (de)serialization.
    #
    # File format (.hydnet.json), version SAVE_FORMAT_VERSION:
    #   {
    #     "format_version": 1,
    #     "regime": "incompressible" | "compressible",
    #     "nodes": [
    #       {"name", "elevation_m", "P_Pa"|null, "Q_ext"|null, "T_K"|null}
    #     ],
    #     "edges": [
    #       {"name", "from_node", "to_node",
    #        "components": [<component.to_dict()>, ...]}
    #     ],
    #     "gui_extras": {...}    # opaque to this layer; preserved verbatim
    #   }
    #
    # Q_ext is stored as {"magnitude": float, "unit": str} (or null) so the
    # original pint unit survives a round trip -- conversion to kg/s still
    # happens at solve() time when the fluid is known.
    #
    # Component dispatch on load uses cls._default_component_classes(),
    # which subclasses override (Compressible_Network plugs in the
    # compressible_flow.* equivalents).
    # ------------------------------------------------------------------

    REGIME = "incompressible"

    @classmethod
    def _default_component_classes(cls):
        """Return {"line_segment": cls, "bend": cls, ...} for from_dict.

        Lazy import to avoid a circular: incompressible.py imports
        network.py, so we can't pull the concrete subclasses in at
        module-top time.  Subclasses (Compressible_Network) override.
        """
        from incompressible import (
            Line_Segment, Bend, Valve, CheckValve, Contraction_Expansion,
            Orifice, Fitting,
        )
        return {
            "line_segment":          Line_Segment,
            "bend":                  Bend,
            "valve":                 Valve,
            "check_valve":           CheckValve,
            "contraction_expansion": Contraction_Expansion,
            "orifice":               Orifice,
            "fitting":               Fitting,
        }

    def _node_to_dict(self, node):
        """Serialize one Node to a JSON-safe dict.  Subclasses can override
        to add regime-specific fields; the compressible subclass overrides
        to include T_K explicitly."""
        Q_qty = node.Q_ext_spec_qty
        if Q_qty is None:
            Q_dict = None
        else:
            Q_dict = {"magnitude": float(Q_qty.magnitude), "unit": str(Q_qty.units)}
        d = {
            "name":        node.name,
            "elevation_m": float(node.elevation_m),
            "P_Pa":        None if node.P_spec_Pa is None else float(node.P_spec_Pa),
            "Q_ext":       Q_dict,
        }
        if node.T_spec_K is not None:
            d["T_K"] = float(node.T_spec_K)
        if node.area_m2 is not None:
            d["area_m2"] = float(node.area_m2)
        return d

    def to_dict(self, *, gui_extras=None):
        """Serialize the network to a JSON-safe dict.

        gui_extras: optional opaque payload (e.g. the GUI's canvas
        positions and original-unit display preferences) preserved
        verbatim under the "gui_extras" key.
        """
        nodes_out = [
            self._node_to_dict(self._nodes[name])
            for name in self._node_order
        ]
        edges_out = []
        for edge in self._edges:
            edges_out.append({
                "name":       edge.name,
                "from_node":  edge.from_node,
                "to_node":    edge.to_node,
                "components": [c.to_dict() for c in edge.components],
            })
        payload = {
            "format_version": SAVE_FORMAT_VERSION,
            "regime":         self.REGIME,
            "nodes":          nodes_out,
            "edges":          edges_out,
        }
        if gui_extras is not None:
            payload["gui_extras"] = gui_extras
        return payload

    def _add_node_from_dict(self, node_payload):
        """Replay one serialized node into this network.

        Default implementation handles elevation / P / Q_ext.  The
        compressible subclass overrides to also forward T.
        """
        kwargs = {"elevation": ureg.Quantity(node_payload["elevation_m"], "m")}
        if node_payload.get("P_Pa") is not None:
            kwargs["P"] = ureg.Quantity(node_payload["P_Pa"], "Pa")
        Q_dict = node_payload.get("Q_ext")
        if Q_dict is not None:
            kwargs["Q_ext"] = ureg.Quantity(
                float(Q_dict["magnitude"]), Q_dict["unit"],
            )
        if node_payload.get("area_m2") is not None:
            kwargs["area"] = ureg.Quantity(
                float(node_payload["area_m2"]), "m**2",
            )
        self.add_node(node_payload["name"], **kwargs)

    @classmethod
    def from_dict(cls, payload, *, component_classes=None):
        """Reconstruct a Network from a payload produced by to_dict().

        component_classes: optional {"line_segment": cls, ...} override.
        Defaults to cls._default_component_classes() (incompressible for
        the base class, compressible_flow.* for Compressible_Network).

        Raises ValueError if the payload's regime tag does not match
        cls.REGIME -- this catches "Network.load on a compressible file"
        with a clear error rather than letting a wrong-class load proceed.
        """
        fv = payload.get("format_version")
        if fv != SAVE_FORMAT_VERSION:
            raise ValueError(
                f"{cls.__name__}.from_dict: unsupported format_version {fv!r}; "
                f"this build writes {SAVE_FORMAT_VERSION}."
            )
        file_regime = payload.get("regime")
        if file_regime != cls.REGIME:
            raise ValueError(
                f"{cls.__name__}.from_dict: file regime is {file_regime!r} "
                f"but this class expects {cls.REGIME!r}.  Use the matching "
                f"Network class to load this file."
            )
        if component_classes is None:
            component_classes = cls._default_component_classes()

        net = cls()
        for node_payload in payload.get("nodes", []):
            net._add_node_from_dict(node_payload)
        for edge_payload in payload.get("edges", []):
            comps = []
            for cp in edge_payload.get("components", []):
                kind = cp.get("kind")
                component_cls = component_classes.get(kind)
                if component_cls is None:
                    raise ValueError(
                        f"{cls.__name__}.from_dict: edge "
                        f"{edge_payload.get('name')!r} has component of "
                        f"unknown kind {kind!r}."
                    )
                comps.append(component_cls.from_dict(cp))
            net.add_edge(
                edge_payload["name"],
                edge_payload["from_node"],
                edge_payload["to_node"],
                comps,
            )
        return net

    def save(self, path, *, gui_extras=None):
        """Write the network to `path` as JSON.  Pass through gui_extras."""
        payload = self.to_dict(gui_extras=gui_extras)
        _relativize_csv_paths(payload, os.path.dirname(os.path.abspath(path)))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path, *, component_classes=None):
        """Read a saved network from `path`.

        For headless callers; the GUI uses a thin wrapper around this that
        also restores canvas positions from the "gui_extras" payload.

        Pipe segments saved with a `csv_path` are re-read from the CSV
        (per the network-save spec), so edits to the CSV propagate
        without re-saving the network.
        """
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        _resolve_csv_paths(payload, os.path.dirname(os.path.abspath(path)))
        return cls.from_dict(payload, component_classes=component_classes)


# ---------------------------------------------------------------------------
# CSV-path helpers used by Network.save() / Network.load() and persistence.py
# ---------------------------------------------------------------------------

def _relativize_csv_paths(payload, base_dir):
    """Rewrite absolute csv_path entries in edges/components to be relative to base_dir."""
    for edge in payload.get("edges", []):
        for comp in edge.get("components", []):
            p = comp.get("csv_path")
            if p:
                try:
                    comp["csv_path"] = os.path.relpath(p, base_dir).replace("\\", "/")
                except ValueError:
                    pass  # different drive on Windows — leave absolute


def _resolve_csv_paths(payload, base_dir):
    """Resolve relative csv_path entries in edges/components to absolute paths."""
    for edge in payload.get("edges", []):
        for comp in edge.get("components", []):
            p = comp.get("csv_path")
            if p and not os.path.isabs(p):
                comp["csv_path"] = os.path.normpath(os.path.join(base_dir, p))


# ---------------------------------------------------------------------------
# Result views
# ---------------------------------------------------------------------------

class NetworkResult:
    """Output of Network.solve().

    Supports two access styles:

    1. Dict-style (preserves the original return shape):
           result["P_Pa"]["MIX-1"]
           result["Q_m3s"]["PIPE-3"]
           result["Q_ext_m3s"]["inlet"]
           result["converged"]

    2. Per-object views (built on demand):
           result.edge("PIPE-3")          -> EdgeResult
           result.component(line_seg_obj) -> ComponentResult

    Components are looked up by object identity, not by name, since a name
    may be duplicated and identity is unambiguous.
    """

    def __init__(self, network, fluid, P_Pa, mdot_kgs, mdot_ext_kgs, converged):
        self._network = network
        self._fluid = fluid
        # The mass-flow dicts are primary; volumetric dicts are derived
        # from them via fluid.density_si and stored alongside so existing
        # callers that look up result["Q_m3s"] / result["Q_ext_m3s"]
        # keep working unchanged.
        rho = float(fluid.density_si)
        Q_m3s     = {k: v / rho for k, v in mdot_kgs.items()}
        Q_ext_m3s = {k: v / rho for k, v in mdot_ext_kgs.items()}
        self._data = {
            "P_Pa":             P_Pa,
            "mdot_kgs":         mdot_kgs,
            "mdot_ext_kgs":     mdot_ext_kgs,
            "Q_m3s":            Q_m3s,
            "Q_ext_m3s":        Q_ext_m3s,
            "converged":        converged,
        }

    # -- dict-style accessors --

    def __getitem__(self, key):
        return self._data[key]

    def __contains__(self, key):
        return key in self._data

    def keys(self):
        return self._data.keys()

    def items(self):
        return self._data.items()

    def values(self):
        return self._data.values()

    # -- object-style accessors --

    @property
    def fluid(self):
        return self._fluid

    @property
    def converged(self):
        return self._data["converged"]

    def edge(self, name_or_edge):
        """Return an EdgeResult for the edge identified by name or by Edge
        instance."""
        if isinstance(name_or_edge, str):
            for e in self._network._edges:
                if e.name == name_or_edge:
                    return EdgeResult(self, e)
            raise KeyError(f"NetworkResult.edge: no edge named {name_or_edge!r}")
        return EdgeResult(self, name_or_edge)

    def to_summary_dict(self):
        """Compact JSON-serializable summary of the converged state.

        Used by save_bundle(); separated so callers can grab the summary
        directly (e.g. to merge with an own results report).
        """
        return {
            "regime":    self._network.REGIME,
            "converged": bool(self["converged"]),
            "nodes": {
                name: {
                    "P_Pa":      float(self["P_Pa"][name]),
                    "Q_ext_kgs": float(self["mdot_ext_kgs"].get(name, 0.0)),
                    "Q_ext_m3s": float(self["Q_ext_m3s"].get(name, 0.0)),
                }
                for name in self["P_Pa"]
            },
            "edges": {
                edge_name: {
                    "mdot_kgs": float(mdot),
                    "Q_m3s":    float(self["Q_m3s"].get(edge_name, 0.0)),
                }
                for edge_name, mdot in self["mdot_kgs"].items()
            },
        }

    def save_bundle(self, dir_path):
        """Write a directory bundle of solved results.

        Layout:
            <dir_path>/
                summary.json                  # to_summary_dict()
                <edge>_<idx>_<comp_name>.csv  # per-Line_Segment profile

        One profile CSV per Line_Segment-like component on every edge,
        named "<edge_name>__<position>__<component_name_or_unnamed>.csv".
        Columns are the keys of pressure_profile() returned dicts:
        distance_m, elevation_m, P_Pa, v_ms.
        """
        os.makedirs(dir_path, exist_ok=True)
        summary = self.to_summary_dict()
        profile_errors = {}
        used = set()

        for edge in self._network._edges:
            for pos, comp in enumerate(edge.components):
                if not hasattr(comp, "pressure_profile"):
                    continue
                try:
                    profile = self.component(comp).pressure_profile()
                except Exception as exc:
                    profile_errors[f"{edge.name}#{pos}"] = (
                        f"{type(exc).__name__}: {exc}"
                    )
                    continue
                if not profile:
                    continue
                comp_name = getattr(comp, "name", None) or f"comp{pos}"
                fname = _safe_csv_name(
                    f"{edge.name}__{pos}__{comp_name}", used,
                ) + ".csv"
                used.add(fname.lower())
                cols = list(profile[0].keys())
                with open(os.path.join(dir_path, fname), "w",
                          newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(cols)
                    for row in profile:
                        w.writerow([row.get(c, "") for c in cols])

        if profile_errors:
            summary["profile_errors"] = profile_errors
        with open(os.path.join(dir_path, "summary.json"), "w",
                  encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    def component(self, comp):
        """Return a ComponentResult for the given component object.

        Dispatches by object identity.  Raises KeyError if the component
        does not appear on any edge, or ValueError if it appears on more
        than one (which would make P_in / P_out ambiguous).
        """
        hits = []
        for e in self._network._edges:
            for c in e.components:
                if c is comp:
                    hits.append(e)
                    break
        if not hits:
            raise KeyError(
                f"NetworkResult.component: component {comp!r} is not on any "
                f"edge in this network."
            )
        if len(hits) > 1:
            raise ValueError(
                f"NetworkResult.component: component {comp!r} appears on "
                f"multiple edges ({[e.name for e in hits]}); P_in/P_out would "
                f"be ambiguous."
            )
        return ComponentResult(self, hits[0], comp)


class EdgeResult:
    """View of one edge's solved state."""

    def __init__(self, network_result, edge):
        self._result = network_result
        self._edge = edge

    @property
    def name(self):
        return self._edge.name

    @property
    def edge(self):
        return self._edge

    @property
    def mdot_kgs(self):
        """Signed mass flow in the edge's nominal from->to direction."""
        return self._result["mdot_kgs"][self._edge.name]

    @property
    def mdot_abs_kgs(self):
        return abs(self.mdot_kgs)

    @property
    def Q_m3s(self):
        """Signed volumetric flow (derived from mass flow via fluid density)."""
        return self._result["Q_m3s"][self._edge.name]

    @property
    def Q_abs_m3s(self):
        return abs(self.Q_m3s)

    @property
    def flow_direction(self):
        """'forward' (mdot >= 0) or 'reverse' (mdot < 0)."""
        return "forward" if self.mdot_kgs >= 0.0 else "reverse"

    @property
    def P_from_Pa(self):
        """Pressure at the edge's nominal upstream end."""
        return self._result["P_Pa"][self._edge.from_node]

    @property
    def P_to_Pa(self):
        """Pressure at the edge's nominal downstream end."""
        return self._result["P_Pa"][self._edge.to_node]

    @property
    def P_inlet_Pa(self):
        """Pressure at the physical flow inlet (upstream in flow direction)."""
        return self.P_from_Pa if self.mdot_kgs >= 0.0 else self.P_to_Pa

    @property
    def P_outlet_Pa(self):
        """Pressure at the physical flow outlet (downstream in flow direction)."""
        return self.P_to_Pa if self.mdot_kgs >= 0.0 else self.P_from_Pa

    def __repr__(self):
        return (
            f"EdgeResult({self.name!r}, "
            f"{self.flow_direction}, "
            f"mdot={self.mdot_kgs:.6g} kg/s, "
            f"P_inlet={self.P_inlet_Pa:.6g} Pa, "
            f"P_outlet={self.P_outlet_Pa:.6g} Pa)"
        )


class ComponentResult:
    """View of one component's solved state on its edge.

    Conventions follow the flow direction, not the component's nominal
    orientation:

        P_in_Pa    pressure where the fluid enters this component.
        P_out_Pa   pressure where the fluid leaves this component.
        Q_m3s      signed volumetric flow in the edge's nominal direction
                   (so this matches the edge's Q_m3s; for the flow magnitude
                   use Q_abs_m3s).
        flow_direction  'forward' or 'reverse' relative to the edge's nominal
                        direction.

    For Line_Segment-like components, pressure_profile() returns a per-point
    pressure profile walked in flow direction.
    """

    def __init__(self, network_result, edge, component):
        self._result = network_result
        self._edge = edge
        self._component = component
        self._compute_endpoint_pressures()

    def _compute_endpoint_pressures(self):
        """Walk the edge's components in nominal order, accumulating P, and
        record flow-direction-aligned P_in / P_out for this component.

        Uses _component_signed_dP (the residual's own evaluator), which
        handles reversal and linearizes friction through Q=0, so a sealed
        check-valve edge at mdot = 0 walks safely (elevation-only dP).

        On an edge carrying a check valve, the chain of component dPs does
        not land exactly on the solved to_node pressure: sealed, the valve
        holds the whole imbalance; open, an eps-sized complementarity slack
        remains.  The first check valve absorbs that imbalance, so a sealed
        CV visibly carries the full held dP while every other component
        shows its ordinary (at mdot = 0, elevation-only) dP.  With several
        CVs in series the whole balance lands on the first one -- which one
        holds it is indeterminate physics anyway.
        """
        mdot = self._result["mdot_kgs"][self._edge.name]
        fluid = self._result.fluid
        Q_si = mdot / fluid.density_si
        P_from = self._result["P_Pa"][self._edge.from_node]
        P_to   = self._result["P_Pa"][self._edge.to_node]

        cache = {}
        dPs = [
            _component_signed_dP(c, fluid, Q_si, cache)
            for c in self._edge.components
        ]

        cv_pos = next(
            (i for i, c in enumerate(self._edge.components)
             if getattr(c, "check_valve", False)),
            None,
        )
        if cv_pos is not None:
            r_P = (P_from - P_to) + sum(dPs)
            dPs[cv_pos] -= r_P

        P_running = P_from
        for c, dP in zip(self._edge.components, dPs):
            P_nom_in  = P_running
            P_nom_out = P_running + dP
            if c is self._component:
                # At mdot = 0 the direction is noise; treat as forward.
                if mdot >= 0.0:
                    self.P_in_Pa, self.P_out_Pa = P_nom_in, P_nom_out
                else:
                    self.P_in_Pa, self.P_out_Pa = P_nom_out, P_nom_in
                return
            P_running = P_nom_out

        raise RuntimeError(
            "ComponentResult: walked past every component without finding the "
            "target -- internal inconsistency."
        )

    @property
    def component(self):
        return self._component

    @property
    def edge_name(self):
        return self._edge.name

    @property
    def mdot_kgs(self):
        """Signed mass flow in the edge's nominal direction."""
        return self._result["mdot_kgs"][self._edge.name]

    @property
    def mdot_abs_kgs(self):
        return abs(self.mdot_kgs)

    @property
    def Q_m3s(self):
        """Signed volumetric flow (derived from mass flow via fluid density)."""
        return self._result["Q_m3s"][self._edge.name]

    @property
    def Q_abs_m3s(self):
        return abs(self.Q_m3s)

    @property
    def flow_direction(self):
        return "forward" if self.mdot_kgs >= 0.0 else "reverse"

    @property
    def dP_Pa(self):
        """P_out - P_in (in flow direction).  Negative for a friction loss."""
        return self.P_out_Pa - self.P_in_Pa

    def pressure_profile(self):
        """Per-point pressure/velocity profile in flow direction.

        Only meaningful for components that expose a pressure_profile()
        method (Line_Segment-like).  Returns the same list-of-dicts shape
        as Line_Segment.pressure_profile():
            [{"distance_m":..., "elevation_m":..., "P_Pa":..., "v_ms":...}, ...]

        For reverse flow, the profile is computed on a reversed shadow, so
        distance_m runs from 0 at the flow inlet (= component's nominal
        outlet) to total_length_m at the flow outlet (= component's nominal
        inlet).

        At (near-)zero flow -- a segment behind a sealed check valve --
        the rows are synthesized as hydrostatic-only (v = 0), since the
        friction-factor machinery is singular at Re = 0.
        """
        if not hasattr(self._component, "pressure_profile"):
            raise AttributeError(
                f"{type(self._component).__name__} has no pressure_profile() "
                f"method -- only Line_Segment-like components support "
                f"distance-resolved profiles."
            )
        mdot = self.mdot_kgs
        rho = self._result.fluid.density_si
        if abs(mdot) / rho < _Q_LIN_EPS:
            z0 = self._component.profile[0][1]
            return [
                {
                    "distance_m": dist,
                    "elevation_m": elev,
                    "P_Pa": self.P_in_Pa - rho * _G * (elev - z0),
                    "v_ms": 0.0,
                }
                for (dist, elev, _dh, _area) in self._component.profile
            ]
        abs_mdot_qty = ureg.Quantity(abs(mdot), "kg/s")
        target = self._component if mdot >= 0.0 else _reversed_component(self._component)
        return target.pressure_profile(
            self._result.fluid,
            P0=self.P_in_Pa,
            flow_rate=abs_mdot_qty,
        )

    def __repr__(self):
        cname = type(self._component).__name__
        seg_name = getattr(self._component, "name", None)
        seg_str = f"{cname}({seg_name!r})" if seg_name else cname
        return (
            f"ComponentResult({seg_str} on {self._edge.name!r}, "
            f"{self.flow_direction}, "
            f"Q={self.Q_m3s:.6g} m^3/s, "
            f"P_in={self.P_in_Pa:.6g} Pa, "
            f"P_out={self.P_out_Pa:.6g} Pa)"
        )


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------

def _test_numerous_viscosities():
    from incompressible import Line_Segment, Incompressible_Fluid
    for i in range(1, 2):
        fluid = Incompressible_Fluid.from_api_gravity(
            api_gravity=10.0,
            viscosity=ureg.Quantity(30.0, "cP"),
        )
        seg = Line_Segment(
            roughness=ureg.Quantity(0.00015, "ft"),
            id_val=ureg.Quantity(3.068, "inch"),
            length=ureg.Quantity(10000.0, "ft"),
            elevation_change=ureg.Quantity(0.0, "ft"),
            name="single",
        )

        P_in_spec = ureg.Quantity(100.0, "psi").to("Pa").magnitude
        P_out_spec = ureg.Quantity(40.0, "psi").to("Pa").magnitude

        net = Network()
        net.add_node("in",  P=P_in_spec)
        net.add_node("out", P=P_out_spec)
        net.add_edge("seg", "in", "out", seg)

        result = net.solve(fluid, verbose=True)

        print( result["mdot_kgs"])
        # mdot_in = result["mdot_kgs"]
        # Q_in = ureg.Quantity((mdot_in/fluid.density_si), "m^3/s").to("oil_bbl/day")
        # print(
        #     f"{Q_in}"
        # )



def _test_single_segment():
    """One inlet, one outlet, one Line_Segment in between.

    Verifies that the network solver recovers the same dP as a direct call
    to Line_Segment.dP() when the flow rate is fixed by the Q_ext spec at
    the inlet.
    """
    from incompressible import Line_Segment, Incompressible_Fluid

    fluid = Incompressible_Fluid.from_api_gravity(
        api_gravity=10.0,
        viscosity=ureg.Quantity(30.0, "cP"),
    )
    seg = Line_Segment(
        roughness=ureg.Quantity(0.00015, "ft"),
        id_val=ureg.Quantity(3.068, "inch"),
        length=ureg.Quantity(1000.0, "ft"),
        elevation_change=ureg.Quantity(25.0, "ft"),
        name="single",
    )

    Q = ureg.Quantity(2000.0, "oil_bbl/day")
    P_out_spec = ureg.Quantity(50.0, "psi").to("Pa").magnitude

    direct_dP = seg.dP(fluid, Q)                          # negative for loss
    expected_P_in = P_out_spec - direct_dP                # P_in = P_out - dP

    net = Network()
    net.add_node("in",  Q_ext=Q)
    net.add_node("out", P=P_out_spec)
    net.add_edge("seg", "in", "out", seg)

    result = net.solve(fluid, verbose=True)

    P_in = result["P_Pa"]["in"]
    err_psi = abs(P_in - expected_P_in) / 6894.757
    print(
        f"[single-segment]  direct dP = {direct_dP/6894.757:.3f} psi,  "
        f"network P_in = {P_in/6894.757:.3f} psi,  "
        f"expected P_in = {expected_P_in/6894.757:.3f} psi,  "
        f"err = {err_psi:.2e} psi"
    )
    assert err_psi < 1e-3, "single-segment mismatch"


def _test_parallel_two_branches():
    """Two pipes in parallel from inlet to outlet.

    Compares against parallel.parallel_incompressible() on the same network.
    """
    from incompressible import Line_Segment, Incompressible_Fluid
    from parallel import parallel_incompressible

    fluid = Incompressible_Fluid.from_api_gravity(
        api_gravity=50.0,
        viscosity=ureg.Quantity(1.0, "cP"),
    )
    rgh = ureg.Quantity(0.00015, "ft")
    seg1 = Line_Segment(roughness=rgh, id_val=ureg.Quantity(3.068, "inch"),
                        length=ureg.Quantity(2000.0, "ft"),
                        elevation_change=ureg.Quantity(0.0, "ft"), name="A")
    seg2 = Line_Segment(roughness=rgh, id_val=ureg.Quantity(4.026, "inch"),
                        length=ureg.Quantity(2000.0, "ft"),
                        elevation_change=ureg.Quantity(0.0, "ft"), name="B")

    Q_total = ureg.Quantity(10000.0, "oil_bbl/day")
    Q_total_si = Q_total.to("m^3/s").magnitude

    dP_ref, frac_ref = parallel_incompressible([seg1, seg2], fluid, Q_total)

    net = Network()
    net.add_node("in",  Q_ext=Q_total)
    net.add_node("out", P=0.0)
    net.add_edge("A", "in", "out", seg1)
    net.add_edge("B", "in", "out", seg2)
    result = net.solve(fluid)

    dP_net = result["P_Pa"]["out"] - result["P_Pa"]["in"]   # P_out - P_in
    frac_net = [result["Q_m3s"]["A"] / Q_total_si,
                result["Q_m3s"]["B"] / Q_total_si]

    print(
        f"[parallel-2]      reference dP = {dP_ref/6894.757:.4f} psi  "
        f"fractions {frac_ref}\n"
        f"                  network   dP = {dP_net/6894.757:.4f} psi  "
        f"fractions {frac_net}"
    )
    assert abs(dP_net - dP_ref) / abs(dP_ref) < 1e-3, "parallel dP mismatch"
    assert all(abs(a - b) < 1e-3 for a, b in zip(frac_net, frac_ref)), \
        "parallel fraction mismatch"


def _build_screenshot_network(*, inlet_1_spec, inlet_5_spec,
                              p_outlet_15_psi, p_outlet_16_psi):
    """Build the DWSIM-screenshot topology with configurable boundaries.

    Topology (mixers/splitters are interior nodes):

        Inlets : 1, 5      Outlets : 15, 16

        PIPE-1 :  1     -> MIX-1
        conn-5 :  5     -> MIX-1   (zero-length connector)
        PIPE-2 :  MIX-1 -> SPL-1
        PIPE-3 :  SPL-1 -> MIX-2
        PIPE-4 :  SPL-1 -> SPL-2
        PIPE-5 :  SPL-2 -> MIX-2   (flow direction emerges from the solve)
        conn-16:  SPL-2 -> 16
        conn-15:  MIX-2 -> 15

    Inlet boundary conditions are passed as add_node kwargs dicts so the
    same topology can be driven from either pressure-spec or flow-spec
    inlets without duplicating the builder, e.g.:
        inlet_1_spec = {"P":     ureg.Quantity(200.0, "psi")}
        inlet_1_spec = {"Q_ext": ureg.Quantity(10000.0, "oil_bbl/day")}
    """
    from incompressible import Line_Segment

    rgh = ureg.Quantity(0.00015, "ft")

    def pipe(name, id_in, L_ft, dz_ft=0.0):
        return Line_Segment(
            roughness=rgh,
            id_val=ureg.Quantity(id_in, "inch"),
            length=ureg.Quantity(L_ft, "ft"),
            elevation_change=ureg.Quantity(dz_ft, "ft"),
            name=name,
        )

    PIPE_1 = pipe("PIPE-1", 4.026,  500.0)
    PIPE_2 = pipe("PIPE-2", 4.026, 1000.0)
    PIPE_3 = pipe("PIPE-3", 3.068,  800.0)
    PIPE_4 = pipe("PIPE-4", 3.068,  800.0)
    PIPE_5 = pipe("PIPE-5", 2.067,  400.0)

    net = Network()
    net.add_node("1",  **inlet_1_spec)
    net.add_node("5",  **inlet_5_spec)
    net.add_node("15", P=ureg.Quantity(p_outlet_15_psi, "psi"))
    net.add_node("16", P=ureg.Quantity(p_outlet_16_psi, "psi"))
    net.add_node("MIX-1")
    net.add_node("SPL-1")
    net.add_node("MIX-2")
    net.add_node("SPL-2")

    net.add_edge("PIPE-1",  "1",     "MIX-1", PIPE_1)
    net.add_edge("conn-5",  "5",     "MIX-1", [])
    net.add_edge("PIPE-2",  "MIX-1", "SPL-1", PIPE_2)
    net.add_edge("PIPE-3",  "SPL-1", "MIX-2", PIPE_3)
    net.add_edge("PIPE-4",  "SPL-1", "SPL-2", PIPE_4)
    net.add_edge("PIPE-5",  "SPL-2", "MIX-2", PIPE_5)
    net.add_edge("conn-16", "SPL-2", "16",    [])
    net.add_edge("conn-15", "MIX-2", "15",    [])
    return net


def _print_screenshot_result(label, result):
    Q_to_bpd = ureg.Quantity(1.0, "m^3/s").to("oil_bbl/day").magnitude
    print(f"[{label}] node pressures (psi):")
    for name, P in result["P_Pa"].items():
        print(f"             {name:>6s}  P = {P/6894.757:8.3f} psi")
    print(f"[{label}] edge flows (BPD, signed in nominal direction):")
    for name, Q in result["Q_m3s"].items():
        arrow = " (REVERSED)" if Q < 0 else ""
        print(f"             {name:>7s}  Q = {Q * Q_to_bpd:10.1f} BPD{arrow}")
    print(f"[{label}] external flows at boundary nodes (BPD):")
    for name in ("1", "5", "15", "16"):
        Q = result["Q_ext_m3s"][name]
        print(f"             {name:>3s}     Q_ext = {Q * Q_to_bpd:10.1f} BPD")
    total = sum(result["Q_ext_m3s"].values())
    print(f"[{label}] total external flow sum = {total * Q_to_bpd:.3e} BPD")
    assert abs(total) < 1e-9, f"{label}: global mass balance failure"


def _test_screenshot_forward_PIPE5():
    """Both outlets open; outlet 16 at higher back-pressure than outlet 15.

    Lower back-pressure on 15 pulls flow toward MIX-2.  Some of the
    SPL-1 -> PIPE-4 -> SPL-2 lower branch then traverses PIPE-5 forward
    (SPL-2 -> MIX-2) to reach outlet 15 too.
    """
    from incompressible import Incompressible_Fluid

    fluid = Incompressible_Fluid.from_api_gravity(
        api_gravity=10.0, viscosity=ureg.Quantity(1.0, "cP"),
    )
    net = _build_screenshot_network(
        inlet_1_spec={"P": ureg.Quantity(200.0, "psi")},
        inlet_5_spec={"P": ureg.Quantity(180.0, "psi")},
        p_outlet_15_psi=40.0, p_outlet_16_psi=80.0,
    )
    result = net.solve(fluid, verbose=True)
    _print_screenshot_result("screenshot-FWD", result)
    assert result["Q_m3s"]["PIPE-5"] > 0.0, "expected PIPE-5 forward"


def _test_screenshot_reverse_PIPE5():
    """Outlet 15 throttled high, outlet 16 open.

    With outlet 15 nearly choked off, almost all flow must exit at 16.
    Whatever enters MIX-2 via PIPE-3 has only one way out -- backwards
    through PIPE-5 to SPL-2 and then to outlet 16.
    """
    from incompressible import Incompressible_Fluid

    fluid = Incompressible_Fluid.from_api_gravity(
        api_gravity=50.0, viscosity=ureg.Quantity(1.0, "cP"),
    )
    net = _build_screenshot_network(
        inlet_1_spec={"P": ureg.Quantity(200.0, "psi")},
        inlet_5_spec={"P": ureg.Quantity(180.0, "psi")},
        p_outlet_15_psi=175.0, p_outlet_16_psi=40.0,
    )
    result = net.solve(fluid, verbose=True)
    _print_screenshot_result("screenshot-REV", result)
    assert result["Q_m3s"]["PIPE-5"] < 0.0, "expected PIPE-5 reversed"


def _test_specflow():
    """Spec'd-flow inlets driving spec'd-pressure outlets on the screenshot topology.

    Both inlets supply a fixed volumetric flow (10000 and 5000 BPD); both
    outlets are held at fixed back-pressures.  The solver finds all interior
    pressures and the routing across PIPE-3 / PIPE-4 / PIPE-5.  Exercises the
    Q_ext inlet path that the pressure-spec screenshot tests don't cover.
    """
    from incompressible import Incompressible_Fluid

    fluid = Incompressible_Fluid.from_api_gravity(
        api_gravity=10.0, viscosity=ureg.Quantity(1.0, "cP"),
    )
    net = _build_screenshot_network(
        inlet_1_spec={"Q_ext": ureg.Quantity(10000.0, "oil_bbl/day")},
        inlet_5_spec={"Q_ext": ureg.Quantity( 5000.0, "oil_bbl/day")},
        p_outlet_15_psi=170.0, p_outlet_16_psi=110.0,
    )
    result = net.solve(fluid, verbose=True)
    _print_screenshot_result("screenshot-SPECFLOW", result)


def _test_query_api():
    """Demo of the per-component / per-edge result accessors.

    Builds a small two-branch network with one branch in reverse flow,
    then walks each Line_Segment via result.component() and prints
    its flow-direction pressure profile.  Also queries a Bend.
    """
    from incompressible import Line_Segment, Bend, Incompressible_Fluid

    fluid = Incompressible_Fluid.from_api_gravity(
        api_gravity=50.0, viscosity=ureg.Quantity(1.0, "cP"),
    )
    rgh = ureg.Quantity(0.00015, "ft")

    # Three pipes: upper branch (PIPE-A), lower branch (PIPE-B with a bend
    # in series), and a cross-link PIPE-X between the two branches'
    # midpoints.  Throttling the upper outlet pushes flow through PIPE-X
    # in reverse.
    PIPE_A = Line_Segment(
        roughness=rgh, id_val=ureg.Quantity(3.068, "inch"),
        length=ureg.Quantity(1500.0, "ft"),
        elevation_change=ureg.Quantity(20.0, "ft"),
        name="A",
    )
    PIPE_B = Line_Segment(
        roughness=rgh, id_val=ureg.Quantity(3.068, "inch"),
        length=ureg.Quantity(1500.0, "ft"),
        elevation_change=ureg.Quantity(0.0, "ft"),
        name="B",
    )
    BEND_B = Bend(ureg.Quantity(3.068, "inch"), 90.0, 1.5)
    PIPE_X = Line_Segment(
        roughness=rgh, id_val=ureg.Quantity(2.067, "inch"),
        length=ureg.Quantity(300.0, "ft"),
        elevation_change=ureg.Quantity(0.0, "ft"),
        name="X",
    )

    net = Network()
    net.add_node("in", Q_ext=ureg.Quantity(8000.0, "oil_bbl/day"))
    net.add_node("split")
    net.add_node("mid_upper")
    net.add_node("mid_lower")
    net.add_node("merge")
    net.add_node("mid_lower2")
    net.add_node("out_upper", P=ureg.Quantity(180.0, "psi"))   # throttled
    net.add_node("out_lower", P=ureg.Quantity( 80.0, "psi"))

    net.add_edge("feed",        "in",         "split",      [])
    net.add_edge("upper_head",  "split",      "mid_upper",  [])
    net.add_edge("PIPE-A",      "mid_upper",  "merge",      PIPE_A)
    net.add_edge("upper_tail",  "merge",      "out_upper",  [])
    net.add_edge("lower_head",  "split",      "mid_lower",  [])
    # bend + pipe in series on one edge -- demonstrates multi-component dP walk
    net.add_edge("PIPE-B",      "mid_lower",  "mid_lower2", [BEND_B, PIPE_B])
    net.add_edge("lower_tail",  "mid_lower2", "out_lower",  [])
    net.add_edge("PIPE-X",      "mid_upper",  "mid_lower",  PIPE_X)

    result = net.solve(fluid, verbose=True)
    assert result.converged

    print("\n[query-api] EdgeResult for PIPE-X (the cross-link):")
    er = result.edge("PIPE-X")
    print(f"   {er!r}")
    print(f"   flow direction = {er.flow_direction}")
    print(f"   P at flow inlet  = {er.P_inlet_Pa/6894.757:.3f} psi")
    print(f"   P at flow outlet = {er.P_outlet_Pa/6894.757:.3f} psi")

    print("\n[query-api] ComponentResult for PIPE_A (Line_Segment):")
    cr = result.component(PIPE_A)
    print(f"   {cr!r}")
    print(f"   dP across component = {cr.dP_Pa/6894.757:+.3f} psi  (in flow direction)")
    prof = cr.pressure_profile()
    print(f"   profile: {len(prof)} points, first / last:")
    print(f"     d={prof[ 0]['distance_m']:7.2f} m  "
          f"P={prof[ 0]['P_Pa']/6894.757:7.3f} psi  "
          f"v={prof[ 0]['v_ms']:5.3f} m/s  "
          f"z={prof[ 0]['elevation_m']:5.2f} m")
    print(f"     d={prof[-1]['distance_m']:7.2f} m  "
          f"P={prof[-1]['P_Pa']/6894.757:7.3f} psi  "
          f"v={prof[-1]['v_ms']:5.3f} m/s  "
          f"z={prof[-1]['elevation_m']:5.2f} m")

    print("\n[query-api] ComponentResult for PIPE_X (cross-link, direction emerges from solve):")
    cr = result.component(PIPE_X)
    print(f"   {cr!r}")
    print(f"   dP across component = {cr.dP_Pa/6894.757:+.3f} psi  (in flow direction)")
    prof = cr.pressure_profile()
    print(f"   profile first / last in flow direction:")
    print(f"     d={prof[ 0]['distance_m']:7.2f} m  "
          f"P={prof[ 0]['P_Pa']/6894.757:7.3f} psi  "
          f"z={prof[ 0]['elevation_m']:5.2f} m")
    print(f"     d={prof[-1]['distance_m']:7.2f} m  "
          f"P={prof[-1]['P_Pa']/6894.757:7.3f} psi  "
          f"z={prof[-1]['elevation_m']:5.2f} m")

    print("\n[query-api] ComponentResult for BEND_B (fitting; no profile expected):")
    cr = result.component(BEND_B)
    print(f"   {cr!r}")
    print(f"   dP across component = {cr.dP_Pa/6894.757:+.3f} psi")
    try:
        cr.pressure_profile()
        print("   (expected AttributeError, did not raise -- BUG)")
    except AttributeError as e:
        print(f"   pressure_profile() raises AttributeError as expected: {e}")


def _test_check_valve_forward_and_sealed():
    """Check valve: forward flow uses K_fwd; back-pressure seals exactly.

    The sealed case is the scenario from the GUI screenshot -- both ends
    are P-spec'd with P_to > P_from on the check-valve edge, so the natural
    pressure drive is reverse, but the valve must block.  With the
    perfect-seal complementarity residual the sealed edge reports exactly
    zero flow (post-snap) and the solve converges with zero residual.
    """
    import fluids.fittings
    from incompressible import CheckValve, Incompressible_Fluid, Line_Segment

    fluid = Incompressible_Fluid(
        density=ureg.Quantity(62.4, "lb/ft^3"),
        viscosity=ureg.Quantity(1.0, "cP"),
    )
    D_q = ureg.Quantity(4.026, "inch")
    K_fwd = fluids.fittings.K_swing_check_valve_Crane(
        D=D_q.to("m").magnitude, angled=True,
    )
    cv = CheckValve(Di=D_q, K=K_fwd, name="CV")

    # --- forward flow: 1000 BPD Q-spec'd into a P-spec'd outlet.
    net_f = Network()
    Q_in = ureg.Quantity(1000.0, "oil_bbl/day")
    net_f.add_node("A", Q_ext=Q_in)
    net_f.add_node("B", P=ureg.Quantity(100.0, "psi"))
    net_f.add_edge("CV", "A", "B", cv)
    res_f = net_f.solve(fluid)
    Q_f = res_f["Q_m3s"]["CV"]
    bpd = ureg.Quantity(1.0, "m^3/s").to("oil_bbl/day").magnitude
    dP_psi = (res_f["P_Pa"]["B"] - res_f["P_Pa"]["A"]) / 6894.757
    rho = fluid.density_si
    A_si = np.pi * cv.Di_si**2 / 4.0
    dP_direct = -K_fwd * 0.5 * rho * (Q_in.to("m^3/s").magnitude / A_si)**2 / 6894.757
    print(
        f"[check-valve-fwd]  Q = {Q_f * bpd:+.2f} BPD,  "
        f"dP = {dP_psi:+.4f} psi  (direct {dP_direct:+.4f})"
    )
    assert res_f.converged
    assert Q_f > 0.0
    assert abs(dP_psi - dP_direct) < 1e-4

    # --- open CV solved from mdot_init_kgs=0: the worst starting point for
    #     the FB row (exactly on the open<->sealed corner).  The smoothing
    #     eps must let TRF step onto the open branch.
    res_f0 = net_f.solve(fluid, mdot_init_kgs=0.0)
    Q_f0 = res_f0["Q_m3s"]["CV"]
    print(f"[check-valve-fwd0] Q = {Q_f0 * bpd:+.2f} BPD (from mdot_init=0)")
    assert res_f0.converged
    assert abs(Q_f0 - Q_f) < 1e-9

    # --- sealed: back-pressure with both ends P-spec'd (GUI screenshot
    #     scenario).  Perfect seal: exactly zero flow.
    net_s = Network()
    net_s.add_node("A", P=ureg.Quantity(100.0, "psi"))
    net_s.add_node("B", P=ureg.Quantity(100.1, "psi"))
    net_s.add_edge("CV", "A", "B", cv)
    res_s = net_s.solve(fluid)
    Q_s = res_s["Q_m3s"]["CV"]
    print(f"[check-valve-seal] Q = {Q_s * bpd:+.4e} BPD  (sealed; exact zero)")
    assert res_s.converged
    assert Q_s == 0.0, f"sealed CV leaked: Q={Q_s:.2e} m^3/s"

    # --- sealed ComponentResult semantics: on a [pipe, cv] edge held shut
    #     by back-pressure, the pipe shows a zero (elevation-only) dP and
    #     the check valve holds the entire imbalance; the pipe's pressure
    #     profile is flat at zero flow.
    pipe_s = Line_Segment(
        roughness=ureg.Quantity(0.00015, "ft"),
        id_val=D_q,
        length=ureg.Quantity(500.0, "ft"),
        elevation_change=ureg.Quantity(0.0, "ft"),
        name="pipe_s",
    )
    cv_s = CheckValve(Di=D_q, K=K_fwd, name="CV_s")
    net_pc = Network()
    net_pc.add_node("A", P=ureg.Quantity(100.0, "psi"))
    net_pc.add_node("B", P=ureg.Quantity(110.0, "psi"))
    net_pc.add_edge("E", "A", "B", [pipe_s, cv_s])
    res_pc = net_pc.solve(fluid)
    assert res_pc.converged
    assert res_pc["mdot_kgs"]["E"] == 0.0
    cr_pipe = res_pc.component(pipe_s)
    cr_cv   = res_pc.component(cv_s)
    dP_held = res_pc["P_Pa"]["B"] - res_pc["P_Pa"]["A"]
    print(
        f"[check-valve-cres] pipe dP = {cr_pipe.dP_Pa:+.3e} Pa, "
        f"CV dP = {cr_cv.dP_Pa:+.6g} Pa (held {dP_held:+.6g})"
    )
    assert abs(cr_pipe.dP_Pa) < 1e-6
    assert abs(cr_cv.dP_Pa - dP_held) < 1e-6
    prof = cr_pipe.pressure_profile()
    assert all(abs(row["P_Pa"] - prof[0]["P_Pa"]) < 1e-9 for row in prof)
    assert all(row["v_ms"] == 0.0 for row in prof)

    # --- junction topology: supply node feeds a junction, junction feeds a
    #     sealed check valve on one branch and a low-pressure outlet on the
    #     other.  With a perfect seal, mass balance forces the full supply
    #     through the pipe branch.
    pipe = Line_Segment(
        roughness=ureg.Quantity(0.00015, "ft"),
        id_val=D_q,
        length=ureg.Quantity(2000.0, "ft"),
        elevation_change=ureg.Quantity(0.0, "ft"),
        name="pipe",
    )
    cv_j = CheckValve(Di=D_q, K=K_fwd, name="CV_junction")
    net_j = Network()
    net_j.add_node("S",  Q_ext=ureg.Quantity(10000.0, "oil_bbl/day"))
    net_j.add_node("J")
    net_j.add_node("S1", P=ureg.Quantity(100.0, "psi"))
    net_j.add_node("S3", P=ureg.Quantity( 50.0, "psi"))
    net_j.add_edge("S->J",  "S", "J",  [])
    net_j.add_edge("J->S1", "J", "S1", cv_j)
    net_j.add_edge("J->S3", "J", "S3", pipe)
    res_j = net_j.solve(fluid)
    Q_cv = res_j["Q_m3s"]["J->S1"] * bpd
    Q_pipe = res_j["Q_m3s"]["J->S3"] * bpd
    print(
        f"[check-valve-junction] Q_cv = {Q_cv:+.4e} BBL/D, "
        f"Q_pipe = {Q_pipe:.2f} BBL/D, P_J = {res_j['P_Pa']['J']/6894.757:.3f} psi"
    )
    assert res_j.converged
    assert Q_cv == 0.0                       # sealed exactly
    assert abs(Q_pipe - 10000.0) < 1.0       # full supply takes the pipe path

    # --- dead leg: a free node whose only connections are sealed check
    #     valves has an indeterminate pressure; solve() must warn.
    cv_d1 = CheckValve(Di=D_q, K=K_fwd, name="CV_d1")
    cv_d2 = CheckValve(Di=D_q, K=K_fwd, name="CV_d2")
    net_d = Network()
    net_d.add_node("A", P=ureg.Quantity(100.0, "psi"))
    net_d.add_node("D")
    net_d.add_node("B", P=ureg.Quantity(110.0, "psi"))
    net_d.add_edge("A->D", "A", "D", cv_d1)
    net_d.add_edge("D->B", "D", "B", cv_d2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_d = net_d.solve(fluid)
    dead_leg_warned = any("indeterminate" in str(w.message) for w in caught)
    print(
        f"[check-valve-deadleg] mdot A->D = {res_d['mdot_kgs']['A->D']:+.3e}, "
        f"D->B = {res_d['mdot_kgs']['D->B']:+.3e}, warned = {dead_leg_warned}"
    )
    assert res_d.converged
    assert res_d["mdot_kgs"]["A->D"] == 0.0
    assert res_d["mdot_kgs"]["D->B"] == 0.0
    assert dead_leg_warned, "expected dead-leg indeterminate-pressure warning"


def _test_three_modes():
    """Round-trip consistency check for the three calculation-mode wrappers.

    Builds a simple two-pipe series network (with a 90 deg bend between the
    pipes) and runs the same physical scenario through all three modes:

        Mode 1 (find P_out)  given P_in, Q.
        Mode 2 (find P_in)   given P_out, Q.   (Should recover the original P_in.)
        Mode 3 (find Q)      given P_in, P_out.  (Should recover the original Q.)

    Same Network object is reused across all three calls -- the wrappers
    update boundary specs in place.
    """
    from incompressible import Line_Segment, Bend, Incompressible_Fluid

    fluid = Incompressible_Fluid.from_api_gravity(
        api_gravity=50.0, viscosity=ureg.Quantity(1.0, "cP"),
    )
    rgh = ureg.Quantity(0.00015, "ft")
    seg1 = Line_Segment(
        roughness=rgh, id_val=ureg.Quantity(3.068, "inch"),
        length=ureg.Quantity(1500.0, "ft"),
        elevation_change=ureg.Quantity(15.0, "ft"),
        name="seg1",
    )
    seg2 = Line_Segment(
        roughness=rgh, id_val=ureg.Quantity(4.026, "inch"),
        length=ureg.Quantity(2000.0, "ft"),
        elevation_change=ureg.Quantity(-5.0, "ft"),
        name="seg2",
    )
    bend = Bend(ureg.Quantity(3.068, "inch"), 90.0, 1.5)

    net = Network()
    net.add_node("in")
    net.add_node("mid")
    net.add_node("out")
    net.add_edge("E1", "in",  "mid", [seg1, bend])
    net.add_edge("E2", "mid", "out", seg2)

    P_in_known = ureg.Quantity(200.0, "psi")
    Q_known    = ureg.Quantity(10000.0, "oil_bbl/day")

    # ---- Mode 1: find P_out from (P_in, Q).
    r1 = net.solve_for_outlet_pressure(
        fluid, inlet="in", outlet="out", P_inlet=P_in_known, Q=Q_known,
    )
    P_out_solved = r1["P_Pa"]["out"]
    print(f"[three-modes] Mode 1: P_in = {P_in_known.to('psi'):.3f~P}, "
          f"Q = {Q_known.to('oil_bbl/day'):.0f~P}  ->  "
          f"P_out = {P_out_solved/6894.757:.4f} psi")

    # ---- Mode 2: find P_in from (P_out, Q).  Should recover P_in_known.
    P_out_quantity = ureg.Quantity(P_out_solved, "Pa")
    r2 = net.solve_for_inlet_pressure(
        fluid, inlet="in", outlet="out", P_outlet=P_out_quantity, Q=Q_known,
    )
    P_in_solved = r2["P_Pa"]["in"]
    err_psi = abs(P_in_solved - P_in_known.to("Pa").magnitude) / 6894.757
    print(f"[three-modes] Mode 2: P_out = {P_out_solved/6894.757:.4f} psi, "
          f"Q = {Q_known.to('oil_bbl/day'):.0f~P}  ->  "
          f"P_in = {P_in_solved/6894.757:.4f} psi  "
          f"(round-trip err = {err_psi:.2e} psi)")
    assert err_psi < 1e-4, "mode 2 round-trip failed"

    # ---- Mode 3: find Q from (P_in, P_out).  Should recover Q_known.
    r3 = net.solve_for_flow_rate(
        fluid, inlet="in", outlet="out",
        P_inlet=P_in_known, P_outlet=P_out_quantity,
    )
    Q_solved_si = r3["Q_ext_m3s"]["in"]
    Q_known_si  = Q_known.to("m^3/s").magnitude
    rel_err = abs(Q_solved_si - Q_known_si) / Q_known_si
    Q_to_bpd = ureg.Quantity(1.0, "m^3/s").to("oil_bbl/day").magnitude
    print(f"[three-modes] Mode 3: P_in = {P_in_known.to('psi'):.3f~P}, "
          f"P_out = {P_out_solved/6894.757:.4f} psi  ->  "
          f"Q = {Q_solved_si * Q_to_bpd:.2f} BPD  "
          f"(round-trip rel err = {rel_err:.2e})")
    assert rel_err < 1e-4, "mode 3 round-trip failed"

    print("[three-modes] All three modes self-consistent.")


def _test_generic_fitting():
    """Generic Fitting (fitting_correlations registry).

    1. Equivalence: Fitting reproduces Valve / Bend / Contraction_Expansion
       dP exactly, forward and through _reversed_component.  The
       contraction/diffuser pair guards the reference-diameter conversion
       (contraction K is quoted on the downstream pipe, diffuser K on the
       upstream pipe).
    2. Inverse: dmdot(dP(Q)) recovers Q, Re-dependent and Re-independent.
    3. Diverging tee as two leg fittings beside a lossless junction:
       converges, and each leg's ComponentResult dP equals the Crane K
       applied to the *combined-stream* velocity head,
       K_raw * rho * v_comb^2 / 2 with v_comb = Q_leg / (share * A_run).
    4. save()/load() round trip reproduces the solve.
    """
    import os
    import tempfile
    import fluids.fittings as ff
    from incompressible import (
        Bend, Contraction_Expansion, Fitting, Incompressible_Fluid,
        Line_Segment, Valve,
    )

    fluid = Incompressible_Fluid(
        density=ureg.Quantity(998.0, "kg/m^3"),
        viscosity=ureg.Quantity(1.0, "cP"),
    )
    rho = fluid.density_si
    Q = ureg.Quantity(0.02, "m^3/s")
    D1, D2 = 0.0779, 0.1023          # 3-in and 4-in sch 40 IDs [m]

    # --- 1. equivalence with the dedicated classes ---------------------------
    pairs = [
        (Fitting("K_gate_valve_Crane", {"D1": D1, "D2": D2, "angle": 20}),
         Valve(Di=D2, K=ff.K_gate_valve_Crane(D1=D1, D2=D2, angle=20))),
        (Fitting("bend_rounded", {"Di": D2, "angle": 90, "bend_diameters": 1.5,
                                  "roughness": 4.5e-5}),
         Bend(Di=D2, ang_deg=90, bend_dias=1.5, roughness=4.5e-5)),
        (Fitting("contraction_sharp", {"Di1": D2, "Di2": D1}),
         Contraction_Expansion(Di_US=D2, Di_DS=D1)),
        (Fitting("diffuser_sharp", {"Di1": D1, "Di2": D2}),
         Contraction_Expansion(Di_US=D1, Di_DS=D2)),
    ]
    for fit, ref in pairs:
        for label, a, b in (
            ("fwd", fit, ref),
            ("rev", _reversed_component(fit), _reversed_component(ref)),
        ):
            dP_a, dP_b = a.dP(fluid, Q), b.dP(fluid, Q)
            rel = abs(dP_a - dP_b) / abs(dP_b)
            print(f"[fitting-equiv]  {fit.correlation:20s} {label}: "
                  f"{dP_a:+10.3f} Pa vs {dP_b:+10.3f} Pa (rel {rel:.1e})")
            assert rel < 1e-10, f"{fit.correlation} {label} mismatch"

    # --- 2. inverse round trip -------------------------------------------------
    for fit in (pairs[0][0], pairs[1][0], pairs[2][0]):
        P1 = 5.0e5
        mdot = fit.dmdot(fluid, P1, P1 + fit.dP(fluid, Q))
        rel = abs(mdot / rho - Q.magnitude) / Q.magnitude
        print(f"[fitting-dmdot]  {fit.correlation:20s} rel err {rel:.1e}")
        assert rel < 1e-8

    # --- 2b. 2-K / 3-K units, fail-fast inputs, clamp warning -----------------
    # Hooper2K takes Di in inches, Darby3K in meters: compare against direct
    # fluids calls in each function's own units.
    D_m = 0.1023
    v = Q.magnitude / (math.pi * D_m ** 2 / 4.0)
    Re = rho * v * D_m / fluid.viscosity_si
    ell = "Elbow, 90°, Standard (R/D = 1), Screwed"
    for fit, K_direct in (
        (Fitting("Hooper2K", {"Di": D_m, "name": ell}),
         ff.Hooper2K(Di=D_m / 0.0254, Re=Re, name=ell)),
        (Fitting("Darby3K", {"Di": D_m, "name": "Valve, Globe valve, standard, β = 1"}),
         ff.Darby3K(Di=D_m, Re=Re, name="Valve, Globe valve, standard, β = 1")),
    ):
        dP_direct = -K_direct * 0.5 * rho * v ** 2
        rel = abs(fit.dP(fluid, Q) - dP_direct) / abs(dP_direct)
        print(f"[fitting-2K3K]  {fit.correlation:9s} K={K_direct:.4f}  rel {rel:.1e}")
        assert rel < 1e-12

    # Low-Re inversion: the 2-K K1/Re term makes the K(Re) fixed point
    # contract slowly; it must still converge without warning.
    oil = Incompressible_Fluid(density=900.0, viscosity=0.5)
    hk = Fitting("Hooper2K", {"Di": 0.05, "name": "Valve, Globe, Standard"})
    Q_oil = ureg.Quantity(2e-4, "m^3/s")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m_oil = hk.dmdot(oil, 5e5, 5e5 + hk.dP(oil, Q_oil))
    rel = abs(m_oil / 900.0 - 2e-4) / 2e-4
    print(f"[fitting-2K3K]  low-Re Hooper2K dmdot round trip rel {rel:.1e}")
    assert rel < 1e-7

    # Inputs fluids rejects must fail at construction, not mid-solve.
    for corr, params in (("Hooper2K", {"Di": D_m, "name": "nope"}),
                         ("contraction_conical", {"Di1": D2, "Di2": D1})):
        try:
            Fitting(corr, params)
        except ValueError as exc:
            print(f"[fitting-badinput]  {corr}: {exc}")
        else:
            raise AssertionError(f"{corr} accepted invalid params")

    # Converging-branch leg carrying 10 % of the flow: K < 0 is clamped,
    # and the warning states the ignored gain in Pa.
    cb = Fitting("K_branch_converging_Crane", {"D_run": D2, "D_branch": D2},
                 branch_fraction=0.1, name="merge-branch")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dP_cb = cb.dP(fluid, ureg.Quantity(0.002, "m^3/s"))
    msgs = [str(w.message) for w in caught]
    print(f"[fitting-clamp]  K_raw={cb.K_raw_last:+.3f}, dP={dP_cb}  "
          f"warning: {msgs[0] if msgs else None}")
    assert dP_cb == 0.0 and len(msgs) == 1 and " Pa." in msgs[0]

    # --- 3. diverging tee ------------------------------------------------------
    D_run, D_br = ureg.Quantity(4.026, "inch"), ureg.Quantity(3.068, "inch")
    f_assumed = 0.4
    tee_run = Fitting("K_run_diverging_Crane",
                      {"D_run": D_run, "D_branch": D_br},
                      branch_fraction=f_assumed, name="tee-run")
    tee_br  = Fitting("K_branch_diverging_Crane",
                      {"D_run": D_run, "D_branch": D_br},
                      branch_fraction=f_assumed, name="tee-branch")
    assert tee_run.reversed_shadow().correlation == "K_run_converging_Crane"

    def pipe(D, L_ft, name):
        return Line_Segment(roughness=ureg.Quantity(0.00015, "ft"), id_val=D,
                            length=ureg.Quantity(L_ft, "ft"),
                            elevation_change=ureg.Quantity(0.0, "ft"),
                            name=name)

    net = Network()
    net.add_node("IN",    Q_ext=Q)
    net.add_node("J")
    net.add_node("OUT_R", P=ureg.Quantity(50.0, "psi"))
    net.add_node("OUT_B", P=ureg.Quantity(50.0, "psi"))
    net.add_edge("header", "IN", "J",    [pipe(D_run, 100.0, "hdr")])
    net.add_edge("run",    "J", "OUT_R", [tee_run, pipe(D_run, 300.0, "p-run")])
    net.add_edge("branch", "J", "OUT_B", [tee_br,  pipe(D_br,  200.0, "p-br")])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = net.solve(fluid)
    assert res.converged

    # With the branch taking < 50 % of the flow, Crane's diverging-run K is
    # slightly negative (a small pressure gain); the Fitting clamps it to 0
    # and warns exactly once for that instance.
    clamp_msgs = [w for w in caught if "Clamped to K = 0" in str(w.message)]
    assert len(clamp_msgs) == 1 and "tee-run" in str(clamp_msgs[0].message)

    A_run = math.pi * D_run.to("m").magnitude ** 2 / 4.0
    Q_run, Q_br = res["Q_m3s"]["run"], res["Q_m3s"]["branch"]
    print(f"[fitting-tee]  solved branch share {Q_br / (Q_run + Q_br):.3f} "
          f"(assumed {f_assumed})")
    for comp, Q_leg, share in ((tee_run, Q_run, 1.0 - f_assumed),
                               (tee_br,  Q_br,  f_assumed)):
        comp.K_inlet()                            # refresh K_raw_last
        v_comb  = Q_leg / (share * A_run)
        K_used  = max(comp.K_raw_last, 0.0)
        dP_hand = -K_used * 0.5 * rho * v_comb ** 2
        dP_net  = res.component(comp).dP_Pa
        err = abs(dP_net - dP_hand)
        print(f"[fitting-tee]  {comp.name:10s} K_raw={comp.K_raw_last:+.4f}  "
              f"dP {dP_net:+9.2f} Pa  hand {dP_hand:+9.2f} Pa (err {err:.1e} Pa)")
        assert err <= 1e-9 * max(abs(dP_hand), 1.0)

    # --- 4. persistence ----------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tee.hydnet.json")
        net.save(path)
        res2 = Network.load(path).solve(fluid)
    for node in ("IN", "J"):
        assert abs(res2["P_Pa"][node] - res["P_Pa"][node]) < 1e-6
    print("[fitting-tee]  save/load round trip reproduces node pressures")


if __name__ == "__main__":
    # _test_single_segment()
    # print()
    # _test_parallel_two_branches()
    # print()
    # _test_screenshot_forward_PIPE5()
    # print()
    # _test_screenshot_reverse_PIPE5()
    # print()
    # _test_specflow()
    # print()
    # _test_query_api()
    # print()
    # _test_check_valve_forward_and_sealed()
    # print()
    # _test_three_modes()
    _test_numerous_viscosities()
    print()
    _test_generic_fitting()
