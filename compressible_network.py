"""compressible_network.py

Compressible-flow pipe-network solver.  Subclass of Network from network.py.

Reuses the Node / Edge data classes, the _reversed_component geometry
helper, and the general "node pressure + edge flow" formulation.  Replaces
the residual function with a joint Newton on (P_n, T_n, mdot_e) and the
incompressible per-edge dP() call with the compressible dP_dT() walk
through a CoolProp AbstractState.

Boundary conventions
--------------------
Each inlet (node with positive external supply) must specify BOTH P and T.
Outlets typically specify only P; their T emerges from the energy balance.
Q_ext is a mass flow rate [kg/s], or equivalently any pint Quantity with
mass or substance (molar / standard-volume) flow dimensions; actual
volumetric flow is rejected because the conversion depends on local
density.

Assumptions
-----------
-- Uniform composition.  All streams share the same composition, supplied
   as a single CoolProp AbstractState argument to solve().
-- No heat transfer.  q_wall is not exposed by the network solver; every
   edge runs adiabatic.
-- Mass flow is the per-edge solver variable (signed in nominal
   from->to direction).  Volumetric flow is not conserved along compressible
   pipes.

Solver formulation
------------------
Unknowns:
    -- P_n at each non-P-spec node;
    -- T_n at each non-T-spec node;
    -- signed mdot_e on each edge.

Equations:
    -- Per edge: walked outlet pressure (computed by reseeding AS at the
       flow-inlet node and stepping dP_dT through the components in flow
       order) equals the P at the flow-outlet node.  ONE residual per edge.
    -- Per non-P-spec node: mass balance.  Sum of signed edge flows + Q_ext
       = 0.
    -- Per non-T-spec node: energy balance.  Sum of (|mdot| * h) over
       inflows = sum over outflows, where inflow enthalpy is the walked
       outlet enthalpy of the contributing edge and outflow enthalpy is
       h(P_n, T_n) at the node's mixed state.
"""

import csv
import json
import math
import os
import time
import warnings
import numpy as np
from scipy.optimize import root, least_squares

from component_classes import ureg
from network import (
    Node, Edge, Network,
    _reversed_component, _to_si_or_none, _to_pint_qty,
)
from compressible_flow import (
    _build_phase_limits, _safe_update_PT,
    chain_mdot_for_outlet_P,
    _metastable_gas_inside_envelope, _inside_envelope,
    lge_is_valid, viscosity_model,
    FlowState, ChokedFlowError,
)


# Penalty walked-outlet pressure returned by walk_edge when a component
# dP_dT raises during an LM trial step.  Chosen well below any physical
# node pressure so the pipe-equation residual is strongly negative (~ -1
# after normalization by P_ref), signalling "infeasible trial" to the
# trust-region solver without crashing the whole solve.
_WALK_FAIL_P_PA = 1.0

# Inverse-mode penalty mdot returned by walk_edge_inverse when the trial
# state is infeasible (reverse flow on an inverse edge, P_target >= P_in,
# or the per-edge brentq kernel fails outright).  With mdot_solved = 0
# the pipe-equation residual reduces to mdot[e_idx] / mdot_ref, identical
# in form to the sealed-CV residual: zero only at mdot = 0, with positive
# slope so LM sees a clean gradient pulling the trial mdot back toward
# zero.  Once mdot crosses back into the feasible (positive) region the
# next trial re-enters the brentq branch and converges normally.
_INVERSE_PENALTY_MDOT_SOLVED = 0.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _qty_to_mdot_kgs_compressible(qty, abstract_state):
    """Convert a flow-rate pint Quantity to mass flow [kg/s] for a compressible
    network (uniform composition).

    Accepts mass ([mass]/[time]) or molar / standard-volume ([substance]/[time],
    e.g. mol/s or mmscf/day) flow.  Rejects actual volumetric flow because the
    density varies along the network -- there's no single rho to convert with.
    """
    if qty is None:
        return None
    dim = qty.dimensionality
    if dim == {"[mass]": 1, "[time]": -1}:
        return qty.to("kg/s").magnitude
    if dim == {"[substance]": 1, "[time]": -1}:
        mm_kg_per_mol = abstract_state.molar_mass()
        return qty.to("mol/s").magnitude * mm_kg_per_mol
    if dim == {"[length]": 3, "[time]": -1}:
        raise ValueError(
            "Compressible_Network: actual volumetric flow ([length]^3/[time]) "
            "is ambiguous because density varies along the network.  Use mass "
            "flow ([mass]/[time]) or molar / standard-volume flow "
            "([substance]/[time], e.g. kg/s, mmscf/day, mol/s)."
        )
    raise ValueError(f"Q_ext has unrecognized dimensions {dict(dim)}.")


# ---------------------------------------------------------------------------
# Solver tuning constants (see network.md "Compressible solver: speed on
# large networks")
# ---------------------------------------------------------------------------

# Edge-walk memo bound per solve().  The dict is cleared (not LRU-evicted)
# when it reaches this size; trial states are never revisited once the
# iteration moves on, so the simple bound loses nothing.  0 disables the
# memo (used by the self-tests for an A/B check).
_WALK_CACHE_MAX = 50_000

# Linear-theory initial state: number of re-linearizations, and the
# relative flow change at which they stop early.
_LT_MAX_ITERS = 30
_LT_REL_TOL   = 1e-3

# Rate-continuation stages (fractions of every Q_ext spec) used when the
# direct solve fails, or always with continuation="always".
_CONTINUATION_STAGES = (0.25, 0.5, 1.0)

# Stall exit for the direct attempt: give up (and hand over to
# continuation) when the best least-squares cost has not dropped by at
# least _STALL_REL_DROP over the last _STALL_ITERS iterations.  Never
# fires once the residual norm is below the convergence threshold.
_STALL_ITERS    = 15
_STALL_REL_DROP = 0.10

# Residual-norm threshold for declaring a solve converged.
_CONVERGED_NORM = 1e-3

# Every residual entry when a trial node state cannot be flashed (inside
# the two-phase envelope; see residuals() in Compressible_Network.solve).
# Far above any O(1) normalized residual, so the trust region always
# rejects the step.
_INFEASIBLE_RESIDUAL = 1.0e3


def _parse_node_init(value, unit, idx_of, label):
    """Normalize a P_init / T_init argument.

    Returns (scalar, overrides): `scalar` is an SI float to broadcast to
    every free node (or None for "use the automatic value"), `overrides`
    maps node index -> SI float for a {node_name: value} dict.  Values may
    be pint Quantities or SI floats.
    """
    if value is None:
        return None, {}
    if isinstance(value, dict):
        overrides = {}
        for name, v in value.items():
            if name not in idx_of:
                raise KeyError(
                    f"Compressible_Network.solve: {label} names unknown "
                    f"node {name!r}."
                )
            overrides[idx_of[name]] = float(_to_si_or_none(v, unit))
        return None, overrides
    return float(_to_si_or_none(value, unit)), {}


def _edge_resistance(edge, mdot_abs, mu):
    """Ideal-gas isothermal flow resistance of one edge [1/m^4]:
    sum f*dL/(D*A^2) over its Line_Segment profile slices plus sum K/A^2
    over fittings with a fixed K: Valve, CheckValve, and Re-independent
    generic Fittings (Crane valves, tee legs at their fixed
    branch_fraction).  Bends, Re-dependent Fittings, orifices and area
    changes have no fixed K and contribute 0.  See _linear_theory_guess
    for how it is used."""
    from compressible_flow import _profile_friction_terms

    resist = 0.0
    for c in edge.components:
        if hasattr(c, "profile"):
            for fL_over_D, area in _profile_friction_terms(
                    c.profile, c.roughness_si, mdot_abs, mu):
                resist += fL_over_D / (area * area)
        elif getattr(c, "K", None):
            A_in = c.inlet_area_si
            resist += c.K / (A_in * A_in)
        elif hasattr(c, "K_inlet") and not c.uses_Re:
            A_in = c.inlet_area_si
            # warn=False: keep the once-per-instance negative-K warning for
            # the real walk, where it can report the ignored gain in Pa.
            resist += c.K_inlet(warn=False) / (A_in * A_in)
    return resist


def _linear_theory_guess(edges, idx_of, n_nodes, P_fixed, supply_kgs,
                         T_ref, elevation, abstract_state, limits):
    """Initial node pressures and edge flows from an ideal-gas isothermal
    network solve (the "linear theory" method for gas networks).

    Each edge obeys the isothermal ideal-gas pipe law plus a hydrostatic
    term.  Derivation (constant T, neglecting the acceleration term, Darcy
    f): dP = -(f/D) * G^2/(2*rho) * dx with P/rho = Z*R*T/M constant
    integrates to P_up^2 - P_down^2 = (P/rho) * G^2 * f*L/D; a fitting of
    loss coefficient K contributes K in place of f*L/D.  Summed over an
    edge (see _edge_resistance), with u = P^2:

        u_from - u_to = (P/rho) * R_e * mdot*|mdot|  +  h_e,
        h_e = 2 * P_ref * rho_ref * g * (z_to - z_from)

    Writing mdot_e = c_e * (u_from - u_to - h_e) with
    c_e = 1 / ((P/rho) * R_e * |mdot_e|) evaluated at the previous flows
    makes node mass balance a linear system in u.  It is re-solved with
    updated |mdot| until the flows settle, averaging successive flow
    iterates to damp the classic linear-theory oscillation.  Every
    iterate satisfies mass balance exactly at every free node, and flows
    split around loops by resistance.

    This replaced a spanning-tree march: on a 9-loop gathering network a
    tree routes each loop's flow down one path, roughly doubling it, and
    the seeded pressures came out ~480 psi high against a 40-134 psig
    answer.

    Only a seed: P/rho, viscosity and T are taken at one reference state
    (mean P-spec pressure, T_ref), and resistance-free edges (connectors,
    bends, orifices) get a small floor resistance.  Flows are clipped to
    the total external supply, which only bites between two P-spec nodes
    joined by a near-zero resistance.

    Args:
        P_fixed    : dict node index -> P [Pa] for the P-spec nodes.
        supply_kgs : per-node external flow [kg/s], positive into the
                     network (0 at P-spec nodes and junctions).
        T_ref      : reference temperature [K].
        elevation  : per-node elevation [m].
        limits     : (T_cric, P_bar, T_c, P_c) phase-envelope limits.
    Returns:
        (P, mdot): per-node pressure array [Pa] and per-edge signed
        from->to flow array [kg/s].  Nodes no P-spec node can reach get
        the mean P-spec pressure, and their edges a small nominal flow.
    """
    from compressible_flow import _viscosity_or_LGE, _GRAVITY_MS2

    ends = [(idx_of[e.from_node], idx_of[e.to_node]) for e in edges]
    total = sum(abs(q) for q in supply_kgs)
    m_scale = total if total > 0.0 else 1.0
    P_ref = sum(P_fixed.values()) / len(P_fixed)

    # Free nodes reachable from a P-spec node; the rest would make the
    # linear system singular.
    nbrs = [[] for _ in range(n_nodes)]
    for f, t in ends:
        nbrs[f].append(t)
        nbrs[t].append(f)
    reached, frontier = set(P_fixed), list(P_fixed)
    while frontier:
        for j in nbrs[frontier.pop()]:
            if j not in reached:
                reached.add(j)
                frontier.append(j)
    free = [i for i in range(n_nodes) if i in reached and i not in P_fixed]
    col = {i: k for k, i in enumerate(free)}

    try:
        _safe_update_PT(abstract_state, P_ref, T_ref, *limits)
        rho_ref = abstract_state.rhomass()
        mu = _viscosity_or_LGE(abstract_state, T_ref, rho_ref)
    except RuntimeError:
        # Reference state unflashable (inside the two-phase envelope):
        # ideal gas and a typical gas viscosity are good enough for a seed.
        rho_ref = P_ref * abstract_state.molar_mass() / (8.314462618 * T_ref)
        mu = 1.0e-5
    P_over_rho = P_ref / rho_ref   # Z*R*T/M at the reference state
    head = [2.0 * P_ref * rho_ref * _GRAVITY_MS2 * (elevation[t] - elevation[f])
            for f, t in ends]

    u = np.full(n_nodes, P_ref * P_ref)
    for i, P_i in P_fixed.items():
        u[i] = P_i * P_i
    mdot = np.full(len(edges), 0.01 * m_scale)
    m_lin = np.full(len(edges), m_scale)   # |mdot| used to linearize
    for it in range(_LT_MAX_ITERS):
        R = np.array([P_over_rho * _edge_resistance(e, abs(m), mu)
                      for e, m in zip(edges, m_lin)])
        R = np.maximum(R, max(1e-6 * R.max(), 1e-30))
        c = 1.0 / (R * np.maximum(np.abs(m_lin), 1e-6 * m_scale))

        # Node mass balance  sum_in mdot - sum_out mdot + supply = 0  with
        # mdot_e = c_e * (u_from - u_to - h_e); P-spec u moved to the RHS.
        A = np.zeros((len(free), len(free)))
        b = np.array([-supply_kgs[i] for i in free])
        for e_idx, (f, t) in enumerate(ends):
            ce = c[e_idx]
            for node, sign in ((t, +1.0), (f, -1.0)):   # into t, out of f
                if node not in col:
                    continue
                r = col[node]
                # sign * c * (u_f - u_t - h) contributes to node's inflow
                for other, coeff in ((f, sign * ce), (t, -sign * ce)):
                    if other in col:
                        A[r, col[other]] += coeff
                    else:
                        b[r] -= coeff * u[other]
                b[r] += sign * ce * head[e_idx]
        if free:
            u_free = np.linalg.solve(A, b)
            for i, k in col.items():
                u[i] = u_free[k]

        mdot_new = np.array([
            c[e_idx] * (u[f] - u[t] - head[e_idx])
            if f in reached and t in reached else 0.01 * m_scale
            for e_idx, (f, t) in enumerate(ends)
        ])
        change = np.max(np.abs(mdot_new - mdot)) / m_scale
        mdot = mdot_new
        m_lin = 0.5 * (m_lin + np.abs(mdot_new)) if it > 0 else np.abs(mdot_new)
        if change < _LT_REL_TOL:
            break

    if total > 0.0:
        mdot = np.clip(mdot, -total, total)
    P_floor = 0.1 * min(P_fixed.values())
    P = np.array([math.sqrt(u[i]) if i in reached and u[i] > P_floor ** 2
                  else (P_floor if i in reached else P_ref)
                  for i in range(n_nodes)])
    return P, mdot


def _jacobian_sparsity(edges, idx_of, p_free_idx, t_free_idx, adj):
    """Structural nonzero pattern of the residual Jacobian.

    Unknown order is [free P | free T | edge mdot]; residual order is
    [mass balance per free-P node | energy balance per free-T node | pipe
    equation per edge] (see Compressible_Network.solve).

      - mass balance, node i   : mdot of every edge incident to i;
      - energy balance, node i : free P/T of i; incident mdots; free P/T
                                 at both ends of every incident edge
                                 (the walked inflow enthalpy depends on
                                 the far-end state);
      - pipe equation, edge e  : mdot_e and free P/T at both ends (either
                                 end can be the flow inlet).

    Passed to least_squares as jac_sparsity, so a finite-difference
    Jacobian costs one residual evaluation per group of structurally
    independent columns instead of one per unknown.
    """
    from scipy.sparse import lil_matrix

    n_p, n_t = len(p_free_idx), len(t_free_idx)
    p_col = {i: j for j, i in enumerate(p_free_idx)}
    t_col = {i: n_p + j for j, i in enumerate(t_free_idx)}
    m0 = n_p + n_t   # first mdot column

    def pt_cols(i):
        return [c for c in (p_col.get(i), t_col.get(i)) if c is not None]

    def end_cols(e_idx):
        edge = edges[e_idx]
        return pt_cols(idx_of[edge.from_node]) + pt_cols(idx_of[edge.to_node])

    n = m0 + len(edges)
    J = lil_matrix((n, n), dtype=int)
    for row, i in enumerate(p_free_idx):
        for e_idx, _sign in adj[i]:
            J[row, m0 + e_idx] = 1
    for j, i in enumerate(t_free_idx):
        row = n_p + j
        for c in pt_cols(i):
            J[row, c] = 1
        for e_idx, _sign in adj[i]:
            J[row, m0 + e_idx] = 1
            for c in end_cols(e_idx):
                J[row, c] = 1
    for e_idx in range(len(edges)):
        row = m0 + e_idx
        J[row, m0 + e_idx] = 1
        for c in end_cols(e_idx):
            J[row, c] = 1
    return J


class _StallMonitor:
    """least_squares callback that stops a direct attempt going nowhere.

    Called once per optimizer iteration with the intermediate result
    (scipy >= 1.16).  Raises StopIteration -- least_squares then returns
    status -2 -- when the best cost over the last _STALL_ITERS iterations
    is not at least _STALL_REL_DROP below the best cost before them.
    Inactive once the residual norm is below _CONVERGED_NORM, so a solve
    sitting on its noise floor near the root is never cut short.
    """

    def __init__(self):
        self.costs = []
        self.stalled = False

    def __call__(self, intermediate_result):
        cost = float(intermediate_result.cost)
        self.costs.append(cost)
        if math.sqrt(2.0 * cost) < _CONVERGED_NORM:
            return
        if len(self.costs) <= _STALL_ITERS:
            return
        best_before = min(self.costs[:-_STALL_ITERS])
        best_recent = min(self.costs[-_STALL_ITERS:])
        if best_recent > (1.0 - _STALL_REL_DROP) * best_before:
            self.stalled = True
            raise StopIteration


# ---------------------------------------------------------------------------
# Compressible_Network
# ---------------------------------------------------------------------------

class Compressible_Network(Network):
    """Compressible-flow pipe-network solver.  See module docstring for
    formulation, boundary conventions, and assumptions.
    """

    REGIME = "compressible"

    @classmethod
    def _default_component_classes(cls):
        """Override Network._default_component_classes to plug in the
        compressible_flow.* component subclasses on load."""
        from compressible_flow import (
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

    def _add_node_from_dict(self, node_payload):
        """Replay one serialized compressible node: forwards T_K to
        add_node() in addition to elevation / P / Q_ext."""
        from component_classes import ureg as _ureg
        kwargs = {"elevation": _ureg.Quantity(node_payload["elevation_m"], "m")}
        if node_payload.get("P_Pa") is not None:
            kwargs["P"] = _ureg.Quantity(node_payload["P_Pa"], "Pa")
        if node_payload.get("T_K") is not None:
            kwargs["T"] = _ureg.Quantity(node_payload["T_K"], "K")
        Q_dict = node_payload.get("Q_ext")
        if Q_dict is not None:
            kwargs["Q_ext"] = _ureg.Quantity(
                float(Q_dict["magnitude"]), Q_dict["unit"],
            )
        if node_payload.get("area_m2") is not None:
            kwargs["area"] = _ureg.Quantity(
                float(node_payload["area_m2"]), "m**2",
            )
        self.add_node(node_payload["name"], **kwargs)

    def add_node(self, name, *, elevation=0.0, P=None, T=None, Q_ext=None,
                 diameter=None, area=None, abstract_state=None):
        """Add a node.

        Args:
            name           : str, unique label.
            elevation      : pint Quantity or float (m if float).  Default 0.
            P              : pint Quantity or float (Pa if float).  Optional.
            T              : pint Quantity or float (K if float).  Optional.
            Q_ext          : pint Quantity (mass or molar/std-volume flow) or
                             float (kg/s if float).  Optional.  The Quantity is
                             stored as-is; conversion to kg/s is deferred to
                             solve() time, where it uses the abstract state's
                             molar mass for molar/std-volume inputs.
            diameter       : pint Quantity or float (m if float).  Diameter of
                             the cross-section associated with the node.
                             The node's (P, T) is interpreted as the static
                             state at this area.  Mutually exclusive with
                             `area`.  Optional; default None means "resolve
                             at solve() time from the first connected
                             component's near-end area".
            area           : pint Quantity or float (m^2 if float).  Direct
                             area form of `diameter`.  Optional.
            abstract_state : Kept for API stability; no longer needed at
                             add_node time because conversion is deferred.

        Specifying both P and Q_ext is rejected (over-constrains the node).
        Specifying both `diameter` and `area` is also rejected.
        """
        if name in self._nodes:
            raise ValueError(
                f"Compressible_Network.add_node: node {name!r} already exists."
            )

        elev_si = _to_si_or_none(elevation, "m")
        if elev_si is None:
            elev_si = 0.0

        P_si  = _to_si_or_none(P, "Pa")
        T_si  = _to_si_or_none(T, "K")
        Q_qty = _to_pint_qty(Q_ext, "kg/s")

        if P_si is not None and Q_qty is not None:
            raise ValueError(
                f"Compressible_Network.add_node: node {name!r} cannot specify "
                f"both P and Q_ext."
            )

        if diameter is not None and area is not None:
            raise ValueError(
                f"Compressible_Network.add_node: node {name!r} cannot specify "
                f"both diameter and area."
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
                f"Compressible_Network.add_node: node {name!r} area must be "
                f"positive."
            )

        self._nodes[name] = Node(
            name=name, elevation_m=elev_si,
            P_spec_Pa=P_si, Q_ext_spec_qty=Q_qty, T_spec_K=T_si,
            area_m2=area_si,
        )
        self._node_order.append(name)

    def solve(self, abstract_state, *, P_init=None, T_init=None,
              mdot_init_kgs=None, verbose=False, xtol=1e-8, maxfev=5000,
              progress_callback=None, sparse_jacobian=False,
              continuation="auto", viscosity="auto"):
        """Solve the compressible network.

        Args:
            abstract_state : CoolProp AbstractState for the (uniform) gas
                             composition.  Phase-envelope limits are
                             precomputed once and forwarded to every dP_dT
                             call.  AS is mutated repeatedly during the solve.
            P_init         : Initial guess for free pressures.  None
                             (default): pressures from an ideal-gas
                             isothermal network solve (see
                             _linear_theory_guess).  A float (Pa) or
                             Quantity is broadcast to every free node.  A
                             dict {node_name: value} overrides the
                             automatic seed at the named nodes only.
            T_init         : Initial guess for free temperatures.  None
                             (default): the mean of the T-spec values, or
                             300 K if no T is spec'd.  Float (K) /
                             Quantity broadcast, or a {node_name: value}
                             dict of per-node overrides.
            mdot_init_kgs  : None (default), float, or dict
                             {edge_name: kg/s}.  None uses the
                             mass-balanced flows of the same ideal-gas
                             network solve, split around loops by
                             resistance (see _linear_theory_guess).  A
                             purely pressure-driven network (no Q_ext
                             specs) falls back to 1.0 kg/s on every
                             edge.  A
                             scalar is broadcast; it is mass-imbalanced at
                             any junction, which can leave the solver at
                             the trivial "all zero" minimum.
            verbose        : bool.  Prints one line per solver stage.
            xtol           : float, LM tolerance on unknowns / residual.
            maxfev         : int, max function evaluations per stage.
            progress_callback : callable(nfev, residual_norm) or None.
                             Called from inside the residual function after
                             each evaluation (nfev counts across all
                             stages).  Lets a GUI surface progress during a
                             long solve.  Exceptions raised by the
                             callback are swallowed so a buggy reporter
                             can't abort the solve.
            sparse_jacobian : bool.  Default False.  True passes the
                             residual Jacobian's structural sparsity to
                             least_squares (see _jacobian_sparsity), so a
                             finite-difference Jacobian costs one residual
                             evaluation per column group rather than one
                             per unknown -- but scipy then solves the
                             trust-region subproblem with lsmr instead of
                             exactly, which took 228 iterations (91 s)
                             where the dense default took 5 (4.8 s) on a
                             68-node gathering network.  With the
                             edge-walk memo a dense FD Jacobian re-walks
                             only the edges each column touches, so it is
                             cheap; consider True only for networks of
                             several hundred nodes, where the per-
                             evaluation node-balance overhead grows.
            continuation   : "auto" (default), "always", or "never".
                             "auto" tries a direct solve with a stall
                             exit; if that fails it ramps every Q_ext spec
                             through _CONTINUATION_STAGES (25 / 50 / 100 %),
                             warm-starting each stage from the last.
                             "always" skips the direct attempt; "never"
                             runs the direct solve alone, without the
                             stall exit.  A network without Q_ext specs has
                             nothing to ramp and always solves directly.
            viscosity      : "auto" (default), "coolprop", or "LGE".
                             "auto" uses the fast LGE formula when the gas
                             is a hydrocarbon mixture it suits
                             (compressible_flow.lge_is_valid), and
                             CoolProp's viscosity otherwise.  Only matters
                             for HEOS: the other equations of state have no
                             viscosity and always use LGE.

        Returns:
            dict with keys "P_Pa", "T_K", "mdot_kgs", "Q_ext_mdot_kgs",
            "component_outlet_PT", "converged", and "solve_stats".  The
            first four match the incompressible NetworkResult conventions
            (with mass flow and temperature added).  "component_outlet_PT"
            maps each edge name to a list of (P_Pa, T_K) tuples giving the
            flow-direction outlet conditions of each component, indexed by
            the original edge.components order (regardless of whether
            the converged flow ran forward or reverse on that edge).
            "solve_stats" is solver telemetry: {"stages": [{"label",
            "scale", "nfev", "njev", "wall_s", "residual_norm", "status",
            "converged"}, ...], "walk_cache": {"hits", "misses"},
            "wall_s", "viscosity"}, where "viscosity" is the model used
            ("coolprop" or "LGE").
        """
        if viscosity not in ("auto", "coolprop", "LGE"):
            raise ValueError(
                f"Compressible_Network.solve: viscosity must be 'auto', "
                f"'coolprop', or 'LGE' (got {viscosity!r})."
            )
        if viscosity == "auto":
            viscosity = "LGE" if lge_is_valid(abstract_state) else "coolprop"
        if verbose:
            print(f"Compressible_Network.solve: viscosity model = {viscosity}")
        with viscosity_model(viscosity):
            result = self._solve_with_set_viscosity(
                abstract_state, P_init=P_init, T_init=T_init,
                mdot_init_kgs=mdot_init_kgs, verbose=verbose, xtol=xtol,
                maxfev=maxfev, progress_callback=progress_callback,
                sparse_jacobian=sparse_jacobian, continuation=continuation,
            )
        result["solve_stats"]["viscosity"] = viscosity
        return result

    def _solve_with_set_viscosity(
            self, abstract_state, *, P_init, T_init, mdot_init_kgs, verbose,
            xtol, maxfev, progress_callback, sparse_jacobian, continuation):
        """The body of solve(), run with the viscosity model already chosen.
        Arguments as for solve()."""
        if continuation not in ("auto", "always", "never"):
            raise ValueError(
                f"Compressible_Network.solve: continuation must be 'auto', "
                f"'always', or 'never' (got {continuation!r})."
            )
        t_solve_start = time.perf_counter()
        node_names = list(self._node_order)
        n_nodes    = len(node_names)
        n_edges    = len(self._edges)

        if n_nodes == 0 or n_edges == 0:
            raise ValueError(
                "Compressible_Network.solve: network has no nodes or edges."
            )

        self._validate_edge_elevations()

        # Convert each node's Q_ext_spec_qty to mass flow [kg/s] now that
        # the AbstractState (and hence molar mass) is available.  Validate
        # that any positive supply also has T spec'd, so we can evaluate
        # the inflow enthalpy.
        mdot_ext_spec = {}   # node name -> kg/s or None
        for n in node_names:
            node = self._nodes[n]
            mdot_ext_spec[n] = _qty_to_mdot_kgs_compressible(
                node.Q_ext_spec_qty, abstract_state
            )
            if mdot_ext_spec[n] is not None and mdot_ext_spec[n] > 0.0 \
                    and node.T_spec_K is None:
                raise ValueError(
                    f"Compressible_Network.solve: node {n!r} has a positive "
                    f"Q_ext (supply into the network) but no T spec.  Supply "
                    f"streams must specify their temperature."
                )

        # Index nodes and classify by spec.
        idx_of = {n: i for i, n in enumerate(node_names)}
        p_free_idx = [i for i, n in enumerate(node_names)
                      if self._nodes[n].P_spec_Pa is None]
        p_spec_idx = [i for i, n in enumerate(node_names)
                      if self._nodes[n].P_spec_Pa is not None]
        t_free_idx = [i for i, n in enumerate(node_names)
                      if self._nodes[n].T_spec_K is None]
        t_spec_idx = [i for i, n in enumerate(node_names)
                      if self._nodes[n].T_spec_K is not None]

        if not p_spec_idx:
            raise ValueError(
                "Compressible_Network.solve: at least one node must have a "
                "specified pressure to anchor the solution."
            )

        # Auto-detect inverse-mode edges: any edge with components whose
        # downstream node (to_node) is P-spec.  Inverse-mode edges replace
        # the standard forward pipe-equation residual (walked_P_out - P_node)
        # with a locally solved (mdot - mdot_solved) residual driven by
        # _solve_mdot_for_outlet_P.  Advantages: analytic Jacobian column
        # for the edge's mdot (+1 / mdot_ref), brentq-bracketed local
        # solve robust near choke, and choke-aware via ChokedFlowError
        # clamp.  Edges feeding a junction keep the forward path
        # unchanged.  A zero-component connector edge into a P-spec node is
        # also kept forward: its pressure-form residual (walked_P_out - P_node
        # == P_in - P_target) is exactly the P_from == P_to pin a connector
        # exists to enforce, whereas the inverse (mdot - mdot_solved) residual
        # is trivially satisfied and leaves the upstream pressure unanchored.
        #
        # An edge whose line segments drop in elevation anywhere is also kept
        # forward.  There the gas column adds pressure, so the outlet can sit
        # above the inlet (e.g. an injection well), and the inverse residual
        # becomes mdot_solved ~ sqrt(P_in - P_threshold) with P_threshold
        # well below the outlet spec: a near-vertical slope next to an
        # infeasible cliff that LM cannot cross.  The forward residual
        # (walked_P_out - P_node) is smooth and nearly linear in P_in there.
        # See network.md "Compressible solver" section.
        def _has_downhill_leg(edge):
            return any(
                p1[1] < p0[1]
                for c in edge.components if hasattr(c, "profile")
                for p0, p1 in zip(c.profile, c.profile[1:])
            )

        inverse_of = [
            self._nodes[edge.to_node].P_spec_Pa is not None
            and len(edge.components) > 0
            and not _has_downhill_leg(edge)
            for edge in self._edges
        ]

        # Build adjacency for mass / energy balance.
        # adj[i] = list of (edge_idx, sign) where sign=+1 means positive Q_e
        # carries fluid INTO this node, sign=-1 means it carries fluid OUT.
        adj = [[] for _ in range(n_nodes)]
        for e_idx, edge in enumerate(self._edges):
            adj[idx_of[edge.from_node]].append((e_idx, -1))
            adj[idx_of[edge.to_node]  ].append((e_idx, +1))

        n_p_free = len(p_free_idx)
        n_t_free = len(t_free_idx)

        # Precompute phase-envelope limits once -- _build_phase_limits is
        # expensive for HEOS mixtures and the composition is constant.
        T_cric, P_bar, T_c, P_c = _build_phase_limits(abstract_state)
        limits = (T_cric, P_bar, T_c, P_c)

        # ---- Initial state (improvements.md R5.4) --------------------------
        # P_spec_mean is also the pressure scale P_ref for the pipe
        # residuals, independent of whatever guess is used.
        P_spec_mean = sum(self._nodes[node_names[i]].P_spec_Pa
                          for i in p_spec_idx) / len(p_spec_idx)
        P_init_scalar, P_init_dict = _parse_node_init(
            P_init, "Pa", idx_of, "P_init")
        T_init_scalar, T_init_dict = _parse_node_init(
            T_init, "K", idx_of, "T_init")

        if T_init_scalar is None:
            if t_spec_idx:
                T_init_scalar = sum(self._nodes[node_names[i]].T_spec_K
                                    for i in t_spec_idx) / len(t_spec_idx)
            else:
                T_init_scalar = 300.0
        T_guess = np.full(n_nodes, float(T_init_scalar))
        for i, T_val in T_init_dict.items():
            T_guess[i] = T_val
        for i in t_spec_idx:
            T_guess[i] = self._nodes[node_names[i]].T_spec_K

        P_root = {i: self._nodes[node_names[i]].P_spec_Pa for i in p_spec_idx}
        elevation = [self._nodes[n].elevation_m for n in node_names]
        supply_kgs = [mdot_ext_spec[n] or 0.0 for n in node_names]
        has_q_spec = any(supply_kgs)

        def auto_state(scale):
            """Linear-theory (P, mdot) at `scale` x every Q_ext spec."""
            return _linear_theory_guess(
                self._edges, idx_of, n_nodes, P_root,
                [scale * q for q in supply_kgs],
                float(np.mean(T_guess)), elevation, abstract_state, limits)

        P_auto_full, mdot_auto_full = auto_state(1.0)

        # Full-rate per-edge initial mdot.  None: the linear-theory flows
        # (mass-balanced, split around loops by resistance); a network
        # with no Q_ext specs is purely pressure-driven and starts from
        # 1.0 kg/s on every edge instead, since near-zero-resistance edges
        # between P-spec nodes make potential-flow guesses meaningless
        # there.  A scalar or {edge: kg/s} dict overrides.
        if mdot_init_kgs is None:
            mdot_full = (mdot_auto_full if has_q_spec
                         else np.full(n_edges, 1.0))
            mdot_ref_scalar = float(np.max(np.abs(mdot_full))) or 1.0
        elif isinstance(mdot_init_kgs, dict):
            mdot_full = np.empty(n_edges)
            for e_idx, edge in enumerate(self._edges):
                if edge.name not in mdot_init_kgs:
                    raise KeyError(
                        f"Compressible_Network.solve: mdot_init_kgs dict "
                        f"missing entry for edge {edge.name!r}."
                    )
                mdot_full[e_idx] = float(mdot_init_kgs[edge.name])
            mdot_ref_scalar = max(
                abs(v) for v in mdot_init_kgs.values()
            ) or 1.0
        else:
            mdot_full = np.full(n_edges, float(mdot_init_kgs))
            mdot_ref_scalar = max(abs(float(mdot_init_kgs)), 1e-6)

        def initial_x(scale):
            """x0 for a stage running at `scale` x every Q_ext spec."""
            if scale == 1.0:
                P_auto, mdot_auto = P_auto_full, mdot_auto_full
            else:
                P_auto, mdot_auto = auto_state(scale)
            if mdot_init_kgs is None and has_q_spec:
                mdot0 = mdot_auto
            else:
                mdot0 = scale * mdot_full
            if P_init_scalar is not None:
                P0 = np.full(n_nodes, P_init_scalar)
            else:
                P0 = P_auto.copy()
            for i, P_val in P_init_dict.items():
                P0[i] = P_val
            return np.concatenate([
                P0[p_free_idx], T_guess[t_free_idx], mdot0,
            ])

        x0 = initial_x(1.0)

        # Resolve the cross-section flow area at every node.  Used to seed
        # the FlowState at every edge walk so the node's (P, T) is
        # interpreted as the static state at the node's own area, not at
        # the first downstream component's inlet.  The first component's
        # _area_match then absorbs any area discontinuity between node and
        # component automatically.  Default order: explicit node area_m2,
        # else the first connected edge's near-end component area, else
        # BFS through zero-component edges to a node with a resolved area.
        node_area = [None] * n_nodes
        for i, name in enumerate(node_names):
            spec = self._nodes[name].area_m2
            if spec is not None:
                node_area[i] = float(spec)
        for i, name in enumerate(node_names):
            if node_area[i] is not None:
                continue
            for edge in self._edges:
                if not edge.components:
                    continue
                if edge.from_node == name:
                    node_area[i] = float(edge.components[0].inlet_area_si)
                    break
                if edge.to_node == name:
                    node_area[i] = float(edge.components[-1].outlet_area_si)
                    break
        changed = True
        while changed:
            changed = False
            for edge in self._edges:
                if edge.components:
                    continue
                fi = idx_of[edge.from_node]
                ti = idx_of[edge.to_node]
                if node_area[fi] is None and node_area[ti] is not None:
                    node_area[fi] = node_area[ti]
                    changed = True
                elif node_area[ti] is None and node_area[fi] is not None:
                    node_area[ti] = node_area[fi]
                    changed = True
        if any(a is None for a in node_area):
            unresolved = [node_names[i] for i, a in enumerate(node_area)
                          if a is None]
            raise ValueError(
                f"Compressible_Network.solve: cannot infer flow area for "
                f"node(s) {unresolved!r}; specify a diameter on at least "
                f"one of them."
            )

        # Cache reversed-shadow components, keyed by id(original).
        reversed_cache = {}

        # Edges carrying a check valve: reverse trial flow through them is
        # a perfect seal (exactly zero flow), handled by the sealed-edge
        # residual swap below.
        cv_edge_names = {
            e.name for e in self._edges
            if any(getattr(c, "check_valve", False) for c in e.components)
        }

        def unpack(x):
            P = np.empty(n_nodes)
            T = np.empty(n_nodes)
            for i in p_spec_idx:
                P[i] = self._nodes[node_names[i]].P_spec_Pa
            for j, i in enumerate(p_free_idx):
                P[i] = x[j]
            for i in t_spec_idx:
                T[i] = self._nodes[node_names[i]].T_spec_K
            for j, i in enumerate(t_free_idx):
                T[i] = x[n_p_free + j]
            mdot = x[n_p_free + n_t_free:]
            return P, T, mdot

        def walk_edge(edge, mdot_e, P, T):
            """Walk the components on one edge in flow direction.

            Returns (P_outlet, T_outlet, h_outlet, inlet_i, outlet_i,
            sealed).  `sealed` is True iff the edge contains a check valve
            and the trial flow is reverse (mdot_e < 0): the valve seals
            perfectly, so the caller swaps the pipe residual from the
            standard walked - P_outlet form to mdot / mdot_ref, which is
            zero iff mdot = 0 -- an exact complementarity condition
            (either the edge is open with the pressure balance holding, or
            it is sealed at exactly zero flow).
            """
            # Perfect-seal check valve: no reverse walk is attempted at
            # all.  Return the inlet-node state as a pass-through -- the
            # walked P is unused for sealed edges and the walked h (which
            # the energy balance weights by |mdot| ~ 0) just needs to be
            # finite and physical.
            if mdot_e < 0.0 and edge.name in cv_edge_names:
                inlet_i  = idx_of[edge.to_node]
                outlet_i = idx_of[edge.from_node]
                _safe_update_PT(abstract_state, P[inlet_i], T[inlet_i],
                                T_cric, P_bar, T_c, P_c)
                return (abstract_state.p(),
                        abstract_state.T(),
                        abstract_state.hmass(),
                        inlet_i, outlet_i, True)

            if mdot_e >= 0.0:
                inlet_i  = idx_of[edge.from_node]
                outlet_i = idx_of[edge.to_node]
                comps    = edge.components
            else:
                inlet_i  = idx_of[edge.to_node]
                outlet_i = idx_of[edge.from_node]
                rev_list = []
                for c in edge.components:
                    key = id(c)
                    if key not in reversed_cache:
                        reversed_cache[key] = _reversed_component(c)
                    rev_list.append(reversed_cache[key])
                comps = list(reversed(rev_list))

            P_in_e = P[inlet_i]
            T_in_e = T[inlet_i]
            z_in_e = self._nodes[node_names[inlet_i]].elevation_m
            abs_mdot = abs(mdot_e)

            # Wrap the walk in a try/except so that an LM trial step into a
            # numerically infeasible region (e.g. compressible_pipe_segment
            # failing to converge its slice within the configured energy/dPdL
            # tolerances, or a CoolProp PT update failing at an extreme state)
            # does not abort the whole solve.  On failure, reset AS to inlet
            # conditions and return a penalty walked outlet at _WALK_FAIL_P_PA
            # (~ 1 Pa).  The pipe-equation residual then becomes ~ -1 after
            # normalization by P_ref, which the trust-region LM solver
            # interprets as "step rejected", shrinks its trust radius, and
            # retries from a safer point.
            try:
                _safe_update_PT(abstract_state, P_in_e, T_in_e,
                                T_cric, P_bar, T_c, P_c)
                # Seed the FlowState's local area from the inlet node's
                # resolved area so the node's (P, T) is interpreted as
                # the static state at the node, not at the first
                # downstream component.  Any area discontinuity between
                # the node and the first component (or anywhere down the
                # chain) is absorbed automatically by _area_match inside
                # each component's dP_dT.  A zero-component edge falls
                # through the loop and returns the inlet state as the
                # outlet, matching the incompressible solver's implicit
                # zero-dP connector behavior.
                fs = FlowState(
                    abstract_state, abs_mdot,
                    A=node_area[inlet_i], z=z_in_e,
                    T_cricondentherm=T_cric, P_cricondenbar=P_bar,
                    T_critical=T_c, P_critical=P_c,
                )
                # Component diagnostics (Line_Segment's predictive choke
                # check, Orifice correlation-range, ...) at LM trial
                # states are noise -- dozens per solve, none meaningful.
                # Silence them here, as walk_edge_inverse does; the
                # post-convergence readout walk below runs unsilenced, so
                # each warning that holds at the solution still fires
                # once.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    for c in comps:
                        c.dP_dT(fs)
            except ChokedFlowError as e:
                # mdot-dependent penalty so the LM solver has a gradient
                # to follow back below choke.  A flat _WALK_FAIL_P_PA wall
                # zeros the Jacobian column for mdot and the solver
                # terminates on gtol before it ever steps toward the
                # subsonic root.  Scaling the throat outlet pressure by
                # (mdot_choked / abs_mdot)**2 makes walked_P_out increase
                # monotonically as mdot shrinks back toward choke, so the
                # pipe-equation residual gives a clean step direction.
                _safe_update_PT(abstract_state, P_in_e, T_in_e,
                                T_cric, P_bar, T_c, P_c)
                if e.mdot_choked > 0.0 and abs_mdot > e.mdot_choked:
                    ratio = e.mdot_choked / abs_mdot
                    penalty_P = max(_WALK_FAIL_P_PA, e.P_outlet * ratio * ratio)
                else:
                    penalty_P = max(_WALK_FAIL_P_PA, e.P_outlet)
                return (penalty_P,
                        T_in_e,
                        abstract_state.hmass(),
                        inlet_i, outlet_i, False)
            except (RuntimeError, ValueError):
                _safe_update_PT(abstract_state, P_in_e, T_in_e,
                                T_cric, P_bar, T_c, P_c)
                return (_WALK_FAIL_P_PA,
                        T_in_e,
                        abstract_state.hmass(),
                        inlet_i, outlet_i, False)

            return (abstract_state.p(),
                    abstract_state.T(),
                    abstract_state.hmass(),
                    inlet_i, outlet_i, False)

        # Set of warning keys already emitted by walk_edge_inverse on
        # this solve.  A noisy LM trial can re-enter walk_edge_inverse
        # with the same infeasibility (reverse flow, P_target >= P_in)
        # dozens of times per residual call -- _warn_once dedupes so the
        # log shows one informational warning per condition per solve.
        warn_keys_seen = set()

        def _warn_once(key, message):
            if key in warn_keys_seen:
                return
            warn_keys_seen.add(key)
            warnings.warn(message, UserWarning)

        def walk_edge_inverse(edge, mdot_trial, P, T):
            """Inverse of walk_edge: solve for mdot such that a forward
            walk through edge.components from the upstream node lands at
            the downstream (P-spec) node's pressure.

            Returns the same 6-tuple as walk_edge, plus mdot_solved:
            (P_outlet, T_outlet, h_outlet, inlet_i, outlet_i, sealed,
            mdot_solved).  The caller stores mdot_solved separately and
            uses it as the (mdot - mdot_solved) pipe-equation residual.

            mdot_trial is consulted only as a sign hint and as a brentq
            seed -- the bracketed local solve is what determines
            magnitude.  Reverse flow (mdot_trial < 0) is not supported
            on inverse-mode edges; returns a penalty mdot_solved so the
            LM solver retreats to positive mdot.

            Zero-component (connector) edges are never inverse-mode -- they
            keep the forward pressure residual (see inverse_of above) -- so
            every edge reaching this function has at least one component.
            """
            inlet_i  = idx_of[edge.from_node]
            outlet_i = idx_of[edge.to_node]
            P_in_e   = P[inlet_i]
            T_in_e   = T[inlet_i]
            z_in_e   = self._nodes[node_names[inlet_i]].elevation_m
            P_target = P[outlet_i]

            mdot_penalty = _INVERSE_PENALTY_MDOT_SOLVED

            # Perfect-seal check valve: a reverse trial (mdot < 0) or a
            # reverse pressure drive (P_target >= P_in) across a CV edge
            # means the valve seals.  That is the correct physical answer,
            # not an infeasibility, so no warning is emitted; sealed=True
            # swaps the pipe residual to mdot / mdot_ref, driving the edge
            # to exactly zero flow.  Takes priority over the generic
            # guards below, which would otherwise treat the same trial as
            # an infeasible region and warn.
            if edge.name in cv_edge_names:
                if mdot_trial < 0.0 or P_target >= P_in_e:
                    _safe_update_PT(abstract_state, P_in_e, T_in_e,
                                    T_cric, P_bar, T_c, P_c)
                    return (abstract_state.p(),
                            abstract_state.T(),
                            abstract_state.hmass(),
                            inlet_i, outlet_i, True, 0.0)

            # Reverse-flow guard.  Inverse mode is forward-only by
            # design (relief valves, regulators); a trial mdot < 0 from
            # the LM solver is treated as an infeasible region.
            if mdot_trial < 0.0:
                _warn_once(
                    f"inverse_reverse_{edge.name}",
                    f"Compressible_Network.solve: inverse-mode edge "
                    f"{edge.name!r} produced a negative trial mdot; "
                    f"inverse mode does not support reverse flow.  "
                    f"Using penalty residual to drive mdot back positive.",
                )
                _safe_update_PT(abstract_state, P_in_e, T_in_e,
                                T_cric, P_bar, T_c, P_c)
                return (_WALK_FAIL_P_PA, T_in_e, abstract_state.hmass(),
                        inlet_i, outlet_i, False, mdot_penalty)

            # P_target >= P_in: subsonically impossible (would require
            # negative friction).  Penalty mdot so LM retreats; same
            # once-per-solve warning as reverse flow.
            if P_target >= P_in_e:
                _warn_once(
                    f"inverse_P_invert_{edge.name}",
                    f"Compressible_Network.solve: inverse-mode edge "
                    f"{edge.name!r} has trial inlet P ({P_in_e:.4g} Pa) "
                    f"at or below outlet spec P ({P_target:.4g} Pa); "
                    f"subsonic flow is impossible.  Using penalty residual.",
                )
                _safe_update_PT(abstract_state, P_in_e, T_in_e,
                                T_cric, P_bar, T_c, P_c)
                return (_WALK_FAIL_P_PA, T_in_e, abstract_state.hmass(),
                        inlet_i, outlet_i, False, mdot_penalty)

            # Both shapes go through the shared chain solve.  A single
            # component uses its own dmdot_dT, which knows its internal
            # throat (Orifice Cd*A_bore, a throated Valve's minimum
            # diameter) and so brackets exactly; a longer chain drives a
            # brentq over a forward walk of the whole edge.  When the edge
            # chokes, both fall back to locating the choke directly, so a
            # choked pipe + valve vent returns its choked flow rather than
            # the zero-flow penalty (improvements.md, item 38).
            _safe_update_PT(abstract_state, P_in_e, T_in_e,
                            T_cric, P_bar, T_c, P_c)
            fs = FlowState(
                abstract_state, max(mdot_trial, 1.0e-9),
                A=node_area[inlet_i], z=z_in_e,
                T_cricondentherm=T_cric, P_cricondenbar=P_bar,
                T_critical=T_c, P_critical=P_c,
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    mdot_solved, _choked = chain_mdot_for_outlet_P(
                        edge.components, fs,
                        P_in_e, T_in_e, node_area[inlet_i], z_in_e,
                        P_target,
                        mdot_guess=mdot_trial if mdot_trial > 0.0 else None,
                        caller_name=f"walk_edge_inverse[{edge.name}]",
                    )
            except (RuntimeError, ValueError):
                _safe_update_PT(abstract_state, P_in_e, T_in_e,
                                T_cric, P_bar, T_c, P_c)
                return (_WALK_FAIL_P_PA, T_in_e, abstract_state.hmass(),
                        inlet_i, outlet_i, False, mdot_penalty)

            return (fs.P, fs.T, fs.AS.hmass(),
                    inlet_i, outlet_i, False, mdot_solved)

        # Reference scales used to non-dimensionalize each residual class.
        # All three are then O(1) at the initial guess and any further
        # imbalance is relative, so the Jacobian is not dominated by one
        # equation type.
        P_ref      = max(abs(P_spec_mean), 1.0)
        mdot_ref   = mdot_ref_scalar
        energy_ref = mdot_ref * 1.0e6   # J/s, rough enthalpy scale

        nfev_counter = [0]

        # Fraction of every Q_ext spec applied in the current stage; < 1
        # only during rate continuation (see run_stage below).
        ext_scale = [1.0]

        # Edge-walk memo (improvements.md R5.2).  A finite-difference
        # Jacobian column perturbs one unknown (or, with jac_sparsity, a
        # group of structurally independent ones), so most edges see
        # bit-identical inputs to the base evaluation; re-walking them is
        # pure waste.  The key holds exactly the inputs the walk reads:
        #   forward edge : (e_idx, mdot, P_in, T_in) at the flow-inlet node
        #                  picked by the sign of mdot (this also covers the
        #                  sealed check-valve pass-through, which reads the
        #                  same node);
        #   inverse edge : (e_idx, mdot, P_in, T_in, P_target) -- mdot is
        #                  the brentq seed, so it stays in the key.
        # The cached value is the full walk return tuple, including the
        # deterministic penalty tuples built after a caught ChokedFlowError
        # / RuntimeError.  Nothing downstream relies on the AbstractState
        # a walk leaves behind: the energy balance and the readout re-seed
        # it with _safe_update_PT before every read.
        walk_cache = {}
        walk_cache_stats = {"hits": 0, "misses": 0}

        def cached_walk(e_idx, mdot_e, P, T):
            """walk_edge / walk_edge_inverse through the memo.  Always
            returns the 7-tuple (P_out, T_out, h_out, inlet_i, outlet_i,
            sealed, mdot_solved); mdot_solved is 0.0 on forward edges."""
            edge = self._edges[e_idx]
            mdot_e = float(mdot_e)
            if inverse_of[e_idx]:
                fi, ti = idx_of[edge.from_node], idx_of[edge.to_node]
                key = (e_idx, mdot_e, float(P[fi]), float(T[fi]),
                       float(P[ti]))
            else:
                i_in = idx_of[edge.from_node if mdot_e >= 0.0
                              else edge.to_node]
                key = (e_idx, mdot_e, float(P[i_in]), float(T[i_in]))
            hit = walk_cache.get(key)
            if hit is not None:
                walk_cache_stats["hits"] += 1
                return hit
            walk_cache_stats["misses"] += 1
            if inverse_of[e_idx]:
                out = walk_edge_inverse(edge, mdot_e, P, T)
            else:
                out = walk_edge(edge, mdot_e, P, T) + (0.0,)
            if _WALK_CACHE_MAX > 0:
                if len(walk_cache) >= _WALK_CACHE_MAX:
                    walk_cache.clear()
                walk_cache[key] = out
            return out

        infeasible_evals = [0]

        def residuals(x):
            """Residual vector at x, or a constant penalty vector when a
            trial node state cannot be flashed.

            The stages run inside _metastable_gas_inside_envelope(), so a
            trial state inside the two-phase envelope gets the smooth gas
            root rather than a refusal.  A flash can still fail outright
            (no gas root deep in the dome, an extreme trial state), and a
            trial step can park a *node* (P, T) there; that state is re-
            flashed by walk_edge's own penalty handlers, by
            walk_edge_inverse's guards, and by the energy balance, none of
            which can return a meaningful value.  Rather than guard every
            call site, the whole evaluation is abandoned and a large
            constant residual returned: the trust region rejects the step
            and shrinks, exactly as for a penalty walk.
            """
            try:
                res = residuals_at(x)
            except (RuntimeError, ValueError):
                infeasible_evals[0] += 1
                res = np.full(n_p_free + n_t_free + n_edges,
                              _INFEASIBLE_RESIDUAL)
            nfev_counter[0] += 1
            if progress_callback is not None:
                # Swallow callback exceptions so a buggy reporter (GUI
                # progress hook etc.) cannot abort the solve.
                try:
                    progress_callback(
                        nfev_counter[0], float(np.linalg.norm(res)),
                    )
                except Exception:
                    pass
            return res

        def residuals_at(x):
            P, T, mdot = unpack(x)
            res = np.empty(n_p_free + n_t_free + n_edges)

            walked_h_out   = np.empty(n_edges)
            walked_P_out   = np.empty(n_edges)
            mdot_solved_of = np.zeros(n_edges)
            outlet_i_of    = [None] * n_edges
            sealed_of      = [False] * n_edges

            for e_idx in range(n_edges):
                wP, wT, wh, _, outlet_i, sealed, m_solved = cached_walk(
                    e_idx, mdot[e_idx], P, T
                )
                mdot_solved_of[e_idx] = m_solved
                walked_P_out[e_idx] = wP
                walked_h_out[e_idx] = wh
                outlet_i_of[e_idx]  = outlet_i
                sealed_of[e_idx]    = sealed

            # Mass balance at each non-P-spec node (normalized by mdot_ref).
            for j, i in enumerate(p_free_idx):
                name = node_names[i]
                ext = (mdot_ext_spec[name] * ext_scale[0]
                       if mdot_ext_spec[name] is not None else 0.0)
                net_in = 0.0
                for e_idx, sign in adj[i]:
                    net_in += sign * mdot[e_idx]
                res[j] = (net_in + ext) / mdot_ref

            # Energy balance at each non-T-spec node.
            # Convention: inflows contribute |mdot| * h_walked_outlet (the
            # enthalpy of fluid arriving at this node); outflows contribute
            # |mdot| * h(P_node, T_node) (the enthalpy of the mixed fluid
            # leaving this node).
            #
            # External supply / withdrawal is part of the balance too:
            #   -- a Q-spec'd supply (Q_ext > 0) brings fluid at the node's
            #      spec'd T (validated above), contributing |Q_ext| * h_supply
            #      to inflows;
            #   -- a Q-spec'd withdrawal contributes |Q_ext| * h_node to
            #      outflows;
            #   -- a P-spec'd node has no Q_ext spec, but the mass balance
            #      derives one (Q_ext_implicit = -net_signed_in).  Including
            #      this implicit term is what makes a P-spec outlet behave
            #      like a real withdrawal.  Without it, the balance reduces
            #      to "inflow enthalpy = 0", which only the trivial mdot=0
            #      solution satisfies -- producing a spurious zero-flow
            #      attractor.
            for j, i in enumerate(t_free_idx):
                P_n = P[i]
                T_n = T[i]
                node = self._nodes[node_names[i]]

                _safe_update_PT(abstract_state, P_n, T_n,
                                T_cric, P_bar, T_c, P_c)
                h_node = abstract_state.hmass()

                sum_in  = 0.0
                sum_out = 0.0
                net_in_edges = 0.0
                for e_idx, sign in adj[i]:
                    m_e = mdot[e_idx]
                    net_in_edges += sign * m_e
                    if (sign * m_e) > 0.0:
                        sum_in  += abs(m_e) * walked_h_out[e_idx]
                    else:
                        sum_out += abs(m_e) * h_node

                # Effective external Q_ext: either an explicit spec or, for
                # P-spec'd nodes, the mass-balance-implied value.
                name = node_names[i]
                if mdot_ext_spec[name] is not None:
                    Q_ext_eff = mdot_ext_spec[name] * ext_scale[0]
                elif node.P_spec_Pa is not None:
                    Q_ext_eff = -net_in_edges
                else:
                    Q_ext_eff = 0.0   # interior junction

                if Q_ext_eff > 0.0:
                    if node.T_spec_K is None:
                        # P-spec node with no T-spec acting as a transient
                        # implicit supply during an LM trial step (only
                        # reachable when a connected edge's trial mdot
                        # flipped sign).  No T to evaluate h_supply
                        # against; skip the supply contribution so the
                        # solver can step away rather than crash.  At the
                        # converged solution this branch never fires
                        # because a P-spec node without T-spec is a
                        # withdrawal, so Q_ext_eff is negative.
                        pass
                    else:
                        # External supply at T_spec.
                        _safe_update_PT(abstract_state, P_n, node.T_spec_K,
                                        T_cric, P_bar, T_c, P_c)
                        h_supply = abstract_state.hmass()
                        sum_in += Q_ext_eff * h_supply
                elif Q_ext_eff < 0.0:
                    sum_out += abs(Q_ext_eff) * h_node

                res[n_p_free + j] = (sum_in - sum_out) / energy_ref

            # Pipe equation per edge: normally walked outlet P == node P at
            # the flow-outlet end (normalized by P_ref).  A check-valve
            # edge under reverse trial flow (sealed=True) is different: a
            # perfect seal passes no flow regardless of the pressure
            # mismatch across it, so the pressure form doesn't apply.  We
            # swap to residual = mdot / mdot_ref, which is zero iff
            # mdot = 0 -- an exact complementarity condition, always
            # satisfiable, so a sealed edge converges cleanly instead of
            # leaving a leftover pressure residual.
            for e_idx in range(n_edges):
                if sealed_of[e_idx]:
                    res[n_p_free + n_t_free + e_idx] = mdot[e_idx] / mdot_ref
                elif inverse_of[e_idx]:
                    # Inverse mode: drive mdot toward the locally-solved
                    # value (brentq inside walk_edge_inverse).  Jacobian
                    # column for this edge's mdot is +1 / mdot_ref
                    # (analytic); only the upstream-node coupling needs
                    # finite differences.
                    res[n_p_free + n_t_free + e_idx] = (
                        mdot[e_idx] - mdot_solved_of[e_idx]
                    ) / mdot_ref
                else:
                    res[n_p_free + n_t_free + e_idx] = (
                        walked_P_out[e_idx] - P[outlet_i_of[e_idx]]
                    ) / P_ref

            return res

        # scipy.optimize.least_squares with the Trust Region Reflective
        # algorithm handles mixed-scale residuals robustly and (crucially)
        # accepts variable bounds, which keep trial pressures positive and
        # temperatures above absolute zero -- otherwise Newton steps in the
        # ill-conditioned early iterations send T deeply negative and the
        # CoolProp PT update fails.  x_scale='jac' lets it normalize
        # unknown magnitudes automatically from the Jacobian.
        n_total = n_p_free + n_t_free + n_edges
        lb = np.empty(n_total)
        ub = np.empty(n_total)
        # P bounds: positive only, capped at 10x the largest spec'd or
        # seeded pressure.
        lb[:n_p_free] = 1.0
        ub[:n_p_free] = 10.0 * max(
            [abs(v) for v in P_root.values()] + [abs(v) for v in x0[:n_p_free]]
        )
        # T bounds: above absolute zero, capped at 5x the largest T guess.
        lb[n_p_free:n_p_free + n_t_free] = 1.0
        ub[n_p_free:n_p_free + n_t_free] = 5.0 * float(np.max(np.abs(T_guess)))
        # mdot bounds: signed, bounded by 100x typical magnitude.
        lb[n_p_free + n_t_free:] = -100.0 * mdot_ref_scalar
        ub[n_p_free + n_t_free:] = +100.0 * mdot_ref_scalar

        # LM's default FD step is sqrt(machine_eps) ~ 1.5e-8 relative.
        # On networks with inverse-mode edges the per-edge brentq inside
        # walk_edge_inverse has a noise floor (set by xtol_factor below)
        # that swamps the FD signal at that step size, stalling LM on a
        # non-zero residual.  Bump the FD step to 1e-5 (relative) when
        # any edge is inverse-mode: ~700x larger, well above brentq's
        # 1e-8 noise floor, with negligible truncation-error penalty
        # since the residual is still O(1) at LM tolerances.  Forward
        # edges' walked_P_out has CoolProp precision (~1e-12 relative),
        # so the larger step is also fine for them.
        ls_kwargs = dict(
            bounds=(lb, ub),
            method="trf", x_scale="jac",
            xtol=xtol, ftol=xtol, gtol=xtol, max_nfev=maxfev,
        )
        if any(inverse_of):
            ls_kwargs["diff_step"] = 1.0e-5
        # Optional structural Jacobian sparsity (improvements.md R5.3).
        # scipy then groups structurally independent columns, so one FD
        # Jacobian costs ~(number of column groups) evaluations instead of
        # n + 1, but it also switches the trust-region subproblem to lsmr,
        # which converges far more slowly from a good start -- hence
        # opt-in.  See the sparse_jacobian docstring.
        if sparse_jacobian:
            ls_kwargs["jac_sparsity"] = _jacobian_sparsity(
                self._edges, idx_of, p_free_idx, t_free_idx, adj)

        solve_stats = {"stages": [], "walk_cache": walk_cache_stats}
        # infeasible_evals is filled in at the end (see residuals()).

        def run_stage(x_start, scale, label, stall_exit):
            """One least_squares run with every Q_ext spec scaled by
            `scale`.  Returns (OptimizeResult, converged, residual_norm)
            and appends the stage's telemetry to solve_stats."""
            ext_scale[0] = scale
            walk_cache.clear()   # keys don't include the scale
            kwargs = dict(ls_kwargs)
            if stall_exit:
                kwargs["callback"] = _StallMonitor()
            t0 = time.perf_counter()
            sol_obj = least_squares(
                residuals, np.clip(x_start, lb, ub), **kwargs)
            norm = float(np.linalg.norm(sol_obj.fun))
            ok = bool(sol_obj.success) and norm < _CONVERGED_NORM
            stage = {
                "label": label, "scale": scale,
                "nfev": int(sol_obj.nfev),
                "njev": None if sol_obj.njev is None else int(sol_obj.njev),
                "wall_s": time.perf_counter() - t0,
                "residual_norm": norm,
                "status": int(sol_obj.status),
                "converged": ok,
            }
            solve_stats["stages"].append(stage)
            if verbose:
                stalled = " (stall exit)" if sol_obj.status == -2 else ""
                print(
                    f"Compressible_Network.solve [{label}]: "
                    f"status={sol_obj.status}{stalled}, nfev={stage['nfev']}, "
                    f"njev={stage['njev']}, residual norm = {norm:.3e}, "
                    f"{stage['wall_s']:.1f} s"
                )
            return sol_obj, ok, norm

        # Direct attempt, then rate continuation if it fails
        # (improvements.md R5.5).  Every candidate kept for reporting is
        # at full rate (scale 1.0) -- the continuation always finishes its
        # last stage even if an earlier one failed -- and when nothing
        # converges, the candidate with the smallest residual is reported.
        if not has_q_spec:
            continuation = "never"   # nothing to ramp

        candidates = []   # (OptimizeResult, converged, norm) at scale 1.0
        # Trial states inside the two-phase envelope get the metastable
        # gas root during the iterations (see
        # _metastable_gas_inside_envelope); the converged state is checked
        # against the envelope below, outside this block.
        with _metastable_gas_inside_envelope():
            if continuation in ("auto", "never"):
                candidates.append(run_stage(
                    x0, 1.0, "direct", stall_exit=(continuation == "auto"),
                ))
            if continuation == "always" or (
                    continuation == "auto" and not candidates[0][1]):
                x_stage = initial_x(_CONTINUATION_STAGES[0])
                for scale in _CONTINUATION_STAGES:
                    stage_result = run_stage(
                        x_stage, scale, f"continuation {scale:.0%}",
                        stall_exit=False,
                    )
                    x_stage = stage_result[0].x
                candidates.append(stage_result)
        ext_scale[0] = 1.0

        sol_obj, converged, residual_norm = min(
            candidates, key=lambda c: (not c[1], c[2]))
        if not converged:
            warnings.warn(
                f"Compressible_Network.solve: least_squares did not "
                f"converge to a root (status={sol_obj.status}, residual "
                f"norm = {residual_norm:.3e}): {sol_obj.message}",
                stacklevel=3,
            )

        sol = sol_obj.x

        P_arr, T_arr, mdot_arr = unpack(sol)

        # Perfect seal: a check-valve edge cannot carry reverse flow.  A
        # sealed edge converges to an xtol-sized remnant around zero
        # rather than exactly zero; snap it before Q_ext recovery and
        # reporting so users see zero reverse flow, period.
        for e_idx, edge in enumerate(self._edges):
            if (edge.name in cv_edge_names
                    and mdot_arr[e_idx] < 1e-6 * mdot_ref_scalar):
                mdot_arr[e_idx] = 0.0

        # A sealed CV edge's residual row is satisfied for any (P, T) on
        # its blocked side, so a node connected to the spec'd part of the
        # network only through sealed seats has nothing pinning its free
        # P and/or T -- the solver leaves whatever the iteration landed
        # on.  Flag those nodes rather than reporting the numbers as real.
        sealed_edge_idx = {
            e_idx for e_idx, edge in enumerate(self._edges)
            if edge.name in cv_edge_names and mdot_arr[e_idx] == 0.0
        }
        if sealed_edge_idx:
            reachable = set(p_spec_idx)
            frontier = list(reachable)
            while frontier:
                i = frontier.pop()
                for e_idx, _sign in adj[i]:
                    if e_idx in sealed_edge_idx:
                        continue
                    edge = self._edges[e_idx]
                    for j in (idx_of[edge.from_node], idx_of[edge.to_node]):
                        if j not in reachable:
                            reachable.add(j)
                            frontier.append(j)
            for i in range(n_nodes):
                if i in reachable:
                    continue
                node = self._nodes[node_names[i]]
                indet = [
                    label for label, spec in (
                        ("pressure", node.P_spec_Pa),
                        ("temperature", node.T_spec_K),
                    ) if spec is None
                ]
                if indet:
                    warnings.warn(
                        f"Compressible_Network.solve: node "
                        f"{node_names[i]!r} is isolated behind sealed "
                        f"check valve(s); its reported "
                        f"{' and '.join(indet)} is indeterminate.",
                        stacklevel=3,
                    )

        # The iterations allowed metastable gas roots inside the two-phase
        # envelope; a converged node state there is outside this solver's
        # single-phase scope, so say so.
        two_phase_nodes = [
            n for i, n in enumerate(node_names)
            if _inside_envelope(abstract_state, P_arr[i], T_arr[i])
        ]
        if two_phase_nodes:
            warnings.warn(
                f"Compressible_Network.solve: node(s) {two_phase_nodes!r} "
                f"lie inside the two-phase envelope at the solution; the "
                f"single-phase results there are not valid.",
                stacklevel=3,
            )

        # Recover Q_ext at P-spec nodes from mass balance.
        Q_ext_out = {}
        for i, name in enumerate(node_names):
            node = self._nodes[name]
            if node.P_spec_Pa is not None:
                net_in = 0.0
                for e_idx, sign in adj[i]:
                    net_in += sign * mdot_arr[e_idx]
                Q_ext_out[name] = float(-net_in)
            else:
                Q_ext_out[name] = float(mdot_ext_spec[name] or 0.0)

        # Final per-component walk using the converged solution.  Records
        # the flow-direction outlet (P, T) of each component, indexed by
        # ORIGINAL edge.components order so callers can map results back to
        # their own per-component objects (e.g. GUI inline nodes) without
        # caring whether the converged flow ran forward or reverse.
        component_outlet_PT = {}
        readout_failures = {}   # edge name -> error from the readout walk
        for e_idx, edge in enumerate(self._edges):
            mdot_e = float(mdot_arr[e_idx])

            # Sealed check-valve edge (snapped to exactly zero flow above):
            # no state change happens anywhere except across the seat.
            # Components upstream of the CV (nominal order) sit at the
            # from-node state, the CV's outlet and everything after it sit
            # at the to-node state -- the valve visibly holds the full dP.
            if edge.name in cv_edge_names and mdot_e == 0.0:
                i_from = idx_of[edge.from_node]
                i_to   = idx_of[edge.to_node]
                cv_pos = next(
                    k for k, c in enumerate(edge.components)
                    if getattr(c, "check_valve", False)
                )
                component_outlet_PT[edge.name] = [
                    (float(P_arr[i_from]), float(T_arr[i_from])) if k < cv_pos
                    else (float(P_arr[i_to]), float(T_arr[i_to]))
                    for k in range(len(edge.components))
                ]
                continue

            if mdot_e >= 0.0:
                inlet_i  = idx_of[edge.from_node]
                walk_comps = edge.components
                walk_in_orig_order = True
            else:
                inlet_i  = idx_of[edge.to_node]
                rev_list = []
                for c in edge.components:
                    key = id(c)
                    if key not in reversed_cache:
                        reversed_cache[key] = _reversed_component(c)
                    rev_list.append(reversed_cache[key])
                walk_comps = list(reversed(rev_list))
                walk_in_orig_order = False

            _safe_update_PT(abstract_state, P_arr[inlet_i], T_arr[inlet_i],
                            T_cric, P_bar, T_c, P_c)
            z_inlet_recon = self._nodes[node_names[inlet_i]].elevation_m
            fs_recon = FlowState(
                abstract_state, abs(mdot_e),
                A=node_area[inlet_i], z=z_inlet_recon,
                T_cricondentherm=T_cric, P_cricondenbar=P_bar,
                T_critical=T_c, P_critical=P_c,
            )
            # The reconstruction walks each converged component once for
            # per-block reporting.  Wrap each step so a still-choked or
            # numerically-infeasible converged mdot does not crash result
            # assembly (the solver may have terminated on gtol without
            # actually reaching the subsonic root -- see walk_edge above).
            # On failure the remaining downstream components are stamped
            # with the throat / failure state so callers still get a
            # full-length list indexed by component position.
            walked_PT = []
            recon_failed = False
            for c in walk_comps:
                if recon_failed:
                    walked_PT.append((float(abstract_state.p()),
                                      float(abstract_state.T())))
                    continue
                try:
                    c.dP_dT(fs_recon)
                except ChokedFlowError as e:
                    _safe_update_PT(abstract_state,
                                    e.P_outlet, e.T_outlet,
                                    T_cric, P_bar, T_c, P_c)
                    recon_failed = True
                    readout_failures[edge.name] = str(e)
                except (RuntimeError, ValueError) as e:
                    readout_failures[edge.name] = str(e)
                    try:
                        _safe_update_PT(abstract_state,
                                        P_arr[inlet_i], T_arr[inlet_i],
                                        T_cric, P_bar, T_c, P_c)
                    except (RuntimeError, ValueError):
                        pass   # inlet itself unflashable; keep last state
                    recon_failed = True
                walked_PT.append((float(abstract_state.p()),
                                  float(abstract_state.T())))
            # For reverse flow, walked_PT[k] is the flow-direction outlet of
            # original edge.components[N-1-k]; reverse it so the list is
            # indexed by original component position.
            if not walk_in_orig_order:
                walked_PT = list(reversed(walked_PT))
            component_outlet_PT[edge.name] = walked_PT

        if readout_failures:
            # Silent before: a still-choked or two-phase converged state
            # just stamped the failure state onto the remaining components.
            detail = "; ".join(f"{name}: {msg[:120]}"
                               for name, msg in readout_failures.items())
            warnings.warn(
                f"Compressible_Network.solve: {len(readout_failures)} edge(s) "
                f"could not be re-walked at the converged state, so their "
                f"component_outlet_PT entries are partial -- {detail}",
                stacklevel=3,
            )

        solve_stats["wall_s"] = time.perf_counter() - t_solve_start
        solve_stats["infeasible_evals"] = infeasible_evals[0]
        if verbose:
            print(
                f"Compressible_Network.solve: total {solve_stats['wall_s']:.1f} s; "
                f"edge-walk cache hits {walk_cache_stats['hits']}, "
                f"misses {walk_cache_stats['misses']}"
            )

        return {
            "P_Pa":               {n: float(P_arr[i]) for i, n in enumerate(node_names)},
            "T_K":                {n: float(T_arr[i]) for i, n in enumerate(node_names)},
            "mdot_kgs":           {self._edges[e].name: float(mdot_arr[e])
                                   for e in range(n_edges)},
            "Q_ext_mdot_kgs":     Q_ext_out,
            "component_outlet_PT": component_outlet_PT,
            "converged":          bool(converged),
            "solve_stats":        solve_stats,
        }


# ---------------------------------------------------------------------------
# Results bundle for the compressible solver.
#
# Compressible_Network.solve() currently returns a flat dict rather than a
# NetworkResult (see network.md open work), so the analogue of
# NetworkResult.save_bundle lives here as a module-level function rather
# than as a method.  Per-pipe profiles are generated by re-running
# Line_Segment.dP_dT on the converged inlet (P, T) -- the same path the
# GUI's per-block inspector uses for "Plot profile..." plots.
# ---------------------------------------------------------------------------

def save_compressible_result_bundle(dir_path, net, result, abstract_state,
                                    *, isothermal=False):
    """Write summary.json + per-pipe profile CSVs into `dir_path`.

    Args:
        dir_path        : str.  Directory to write into; created if absent.
        net             : Compressible_Network instance the result came from.
        result          : flat dict returned by net.solve().
        abstract_state  : the same AbstractState passed to net.solve() (the
                          AS is mutated and restored around each profile
                          walk so the caller sees no net change).
        isothermal      : bool.  Mirror of the flag passed to solve(); used
                          to re-walk per-pipe profiles consistently.

    Mutates `abstract_state` transiently but restores its (P, T) on exit.
    """
    import CoolProp.CoolProp as CP
    from network import _safe_csv_name

    os.makedirs(dir_path, exist_ok=True)

    summary = {
        "regime":    "compressible",
        "converged": bool(result["converged"]),
        "nodes": {
            name: {
                "P_Pa":      float(result["P_Pa"][name]),
                "T_K":       float(result["T_K"][name]),
                "Q_ext_kgs": float(result["Q_ext_mdot_kgs"].get(name, 0.0)),
            }
            for name in result["P_Pa"]
        },
        "edges": {
            edge_name: {"mdot_kgs": float(mdot)}
            for edge_name, mdot in result["mdot_kgs"].items()
        },
    }

    profile_errors = {}
    used = set()

    P_save = abstract_state.p()
    T_save = abstract_state.T()
    try:
        for edge in net._edges:
            mdot = result["mdot_kgs"][edge.name]
            pt_list = result.get("component_outlet_PT", {}).get(edge.name, [])
            # Components are indexed in the edge's nominal order; the
            # flow-direction inlet of position 0 is from_node (if forward)
            # or to_node (if reverse).  Subsequent inlets are the previous
            # position's outlet.  In reverse flow the components are
            # walked in reverse position order.
            from_P = result["P_Pa"][edge.from_node]
            from_T = result["T_K"][edge.from_node]
            to_P   = result["P_Pa"][edge.to_node]
            to_T   = result["T_K"][edge.to_node]

            for pos, comp in enumerate(edge.components):
                if not hasattr(comp, "dP_dT") or not hasattr(comp, "profile"):
                    continue
                # Flow-direction inlet (P, T) for this position.
                if mdot >= 0.0:
                    if pos == 0:
                        P_in, T_in = from_P, from_T
                    else:
                        P_in, T_in = pt_list[pos - 1]
                else:
                    if pos == len(pt_list) - 1:
                        P_in, T_in = to_P, to_T
                    else:
                        P_in, T_in = pt_list[pos + 1]
                try:
                    abstract_state.update(CP.PT_INPUTS, P_in, T_in)
                    # FlowState carries area+envelope.  inlet_area_si makes
                    # the component's internal _area_match a no-op; z is
                    # set to 0 here since this re-walk is only used to
                    # generate a profile and z doesn't feed back into it.
                    fs_profile = FlowState(
                        abstract_state, abs(mdot),
                        A=comp.inlet_area_si, z=0.0,
                    )
                    raw = comp.dP_dT(fs_profile, isothermal=isothermal)
                except Exception as exc:
                    profile_errors[f"{edge.name}#{pos}"] = (
                        f"{type(exc).__name__}: {exc}"
                    )
                    continue
                if not raw:
                    continue
                comp_name = getattr(comp, "name", None) or f"comp{pos}"
                fname = _safe_csv_name(
                    f"{edge.name}__{pos}__{comp_name}", used,
                ) + ".csv"
                used.add(fname.lower())
                with open(os.path.join(dir_path, fname), "w",
                          newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(["distance_m", "P_Pa", "T_K", "v_ms"])
                    for d, P, T, v in raw:
                        w.writerow([d, P, T, v])
    finally:
        import CoolProp.CoolProp as _CP
        try:
            abstract_state.update(_CP.PT_INPUTS, P_save, T_save)
        except Exception:
            pass

    if profile_errors:
        summary["profile_errors"] = profile_errors
    with open(os.path.join(dir_path, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------

def _test_single_segment_forward():
    """One inlet (P, T spec) -> Line_Segment -> one outlet (Q_ext = -mdot).

    The network should converge to the same outlet state as a direct
    dP_dT walk on the segment at the same mass flow.
    """
    from compressible_flow import Line_Segment, _build_phase_limits, _safe_update_PT
    import composition

    P_in  = ureg.Quantity(1000.0, "psi").to("Pa").magnitude
    T_in  = 300.0   # K
    mdot_kgs = 2.0  # kg/s of gas

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.02,
        y_n_Butane=0.01, y_CarbonDioxide=0.02, eos="PR",
    )

    seg = Line_Segment(
        roughness=ureg.Quantity(0.00015, "ft"),
        id_val=ureg.Quantity(3.068, "inch"),
        length=ureg.Quantity(200.0, "ft"),
        elevation_change=ureg.Quantity(0.0, "ft"),
        name="seg",
    )

    # ---- Direct reference walk.
    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)
    _safe_update_PT(AS, P_in, T_in, T_cric, P_bar, T_c, P_c)
    fs_ref = FlowState(
        AS, mdot_kgs, A=seg.inlet_area_si, z=0.0,
        T_cricondentherm=T_cric, P_cricondenbar=P_bar,
        T_critical=T_c, P_critical=P_c,
    )
    seg.dP_dT(fs_ref)
    P_out_ref = AS.p()
    T_out_ref = AS.T()
    print(f"[single-fwd]  direct walk:    "
          f"P_out = {P_out_ref/6894.757:.4f} psi,  T_out = {T_out_ref:.4f} K")

    # ---- Network solve.
    net = Compressible_Network()
    net.add_node("in",  P=P_in, T=T_in)
    net.add_node("out", Q_ext=-mdot_kgs)
    net.add_edge("seg", "in", "out", seg)

    # Reseed AS to fresh inlet state because the reference walk mutated it.
    _safe_update_PT(AS, P_in, T_in, T_cric, P_bar, T_c, P_c)
    result = net.solve(AS, mdot_init_kgs=mdot_kgs, verbose=True)

    P_out_net = result["P_Pa"]["out"]
    T_out_net = result["T_K"]["out"]
    mdot_net  = result["mdot_kgs"]["seg"]
    print(f"[single-fwd]  network solve:  "
          f"P_out = {P_out_net/6894.757:.4f} psi,  "
          f"T_out = {T_out_net:.4f} K,  "
          f"mdot = {mdot_net:.4f} kg/s")

    errP = abs(P_out_net - P_out_ref) / 6894.757
    errT = abs(T_out_net - T_out_ref)
    errM = abs(mdot_net - mdot_kgs)
    print(f"[single-fwd]  errors: P {errP:.3e} psi, T {errT:.3e} K, "
          f"mdot {errM:.3e} kg/s")
    assert result["converged"]
    assert errP < 1e-2
    assert errT < 1e-2
    assert errM < 1e-6


def _test_parallel_two_branches():
    """Two pipes in parallel between a single inlet and a single outlet.

    Compares total mass flow and per-branch flow fractions against
    parallel.parallel_compressible() on the same network and same total
    mdot.  The reference returns per-branch outlet (P, T) and flow fractions
    after iterating to equalize per-branch outlet pressure; the network
    solver should reproduce these.
    """
    from compressible_flow import Line_Segment
    from parallel import parallel_compressible
    import composition

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.02,
        y_n_Butane=0.01, y_CarbonDioxide=0.02, eos="PR",
    )

    P_in_psi = 1000.0
    T_in_K   = 300.0
    P_in_Pa  = ureg.Quantity(P_in_psi, "psi").to("Pa").magnitude
    mdot_total = 2.0   # kg/s

    rgh = ureg.Quantity(0.00015, "ft")
    # Simple uniform pipes, different diameters so the flow split is
    # nontrivial.  Short lengths keep dP_dT walks cheap.
    seg_A = Line_Segment(
        roughness=rgh, id_val=ureg.Quantity(3.068, "inch"),
        length=ureg.Quantity(200.0, "ft"),
        elevation_change=ureg.Quantity(0.0, "ft"),
        name="A",
    )
    seg_B = Line_Segment(
        roughness=rgh, id_val=ureg.Quantity(4.026, "inch"),
        length=ureg.Quantity(200.0, "ft"),
        elevation_change=ureg.Quantity(0.0, "ft"),
        name="B",
    )

    # ---- Reference solve via parallel_compressible.
    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)
    _safe_update_PT(AS, P_in_Pa, T_in_K, T_cric, P_bar, T_c, P_c)
    P_out_ref, T_out_ref, fractions_ref = parallel_compressible(
        [seg_A, seg_B], AS, ureg.Quantity(mdot_total, "kg/s"),
    )
    # parallel_compressible returns one P_out / T_out per branch (they
    # should agree to TOL).  Take the mean for comparison.
    P_out_ref_mean = sum(P_out_ref) / len(P_out_ref)
    T_out_ref_mean = sum(T_out_ref) / len(T_out_ref)

    # ---- Network solve.
    net = Compressible_Network()
    net.add_node("in",  P=P_in_Pa, T=T_in_K)
    net.add_node("out", Q_ext=-mdot_total)
    net.add_edge("A", "in", "out", seg_A)
    net.add_edge("B", "in", "out", seg_B)

    _safe_update_PT(AS, P_in_Pa, T_in_K, T_cric, P_bar, T_c, P_c)
    result = net.solve(AS, mdot_init_kgs=mdot_total / 2, verbose=True)

    P_out_net = result["P_Pa"]["out"]
    T_out_net = result["T_K"]["out"]
    mdot_A    = result["mdot_kgs"]["A"]
    mdot_B    = result["mdot_kgs"]["B"]
    frac_net  = [mdot_A / mdot_total, mdot_B / mdot_total]

    print(f"[parallel]  reference: P_out = {P_out_ref_mean/6894.757:.4f} psi, "
          f"T_out = {T_out_ref_mean:.4f} K, fractions = {fractions_ref}")
    print(f"[parallel]  network:   P_out = {P_out_net/6894.757:.4f} psi, "
          f"T_out = {T_out_net:.4f} K, fractions = {frac_net}")

    errP = abs(P_out_net - P_out_ref_mean) / 6894.757
    errT = abs(T_out_net - T_out_ref_mean)
    err_frac = max(abs(a - b) for a, b in zip(frac_net, fractions_ref))
    print(f"[parallel]  errors: P {errP:.3e} psi, T {errT:.3e} K, "
          f"max frac {err_frac:.3e}")
    assert result["converged"]
    assert errP < 0.5      # parallel_compressible's tol is 1e-6 relative
    assert errT < 0.5
    # The network solver interprets the inlet node's (P, T) as the static
    # state at the node's single resolved area (here = seg_A's inlet,
    # 3.068" -- the first connected component on the first edge).  Branch
    # B's first dP_dT then runs an isentropic area change from 3.068" to
    # 4.026" at entry, which slightly shifts the split versus
    # parallel_compressible (which treats each branch as starting at its
    # own diameter with no inlet area change).  The discrepancy is small
    # but real; tolerance is set to comfortably accommodate it while
    # still catching gross regressions.
    assert err_frac < 5e-2


def _test_mixing_junction():
    """Two inlets at different temperatures merge at a mixer; check that
    the mixed outgoing temperature satisfies the enthalpy-mixing balance.

    Topology:
        in_hot  (P_spec, T_hot)  --pipe_H-->  MIX  --pipe_out-->  out (P_spec)
        in_cold (P_spec, T_cold) --pipe_C-->  MIX

    With both inlets at the same P_spec and the outlet at a lower P_spec,
    flow rates split such that both pipes hit MIX at the same pressure.
    The energy balance at MIX determines its T.  We check that the
    sum(mdot * h) over inflows equals sum(mdot * h) over the outflow at
    the converged state.
    """
    import os
    from compressible_flow import Line_Segment
    import composition

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.02,
        y_n_Butane=0.01, y_CarbonDioxide=0.02, eos="PR",
    )
    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)

    P_in_Pa = ureg.Quantity(1000.0, "psi").to("Pa").magnitude
    P_out_Pa = ureg.Quantity(900.0, "psi").to("Pa").magnitude
    T_hot  = 350.0   # K
    T_cold = 280.0   # K

    rgh = ureg.Quantity(0.00015, "ft")
    def short_pipe(name, dia_inch=3.068, L_ft=200.0):
        return Line_Segment(
            roughness=rgh, id_val=ureg.Quantity(dia_inch, "inch"),
            length=ureg.Quantity(L_ft, "ft"),
            elevation_change=ureg.Quantity(0.0, "ft"),
            name=name,
        )
    pipe_H   = short_pipe("hot")
    pipe_C   = short_pipe("cold")
    pipe_out = short_pipe("out", dia_inch=4.026)

    net = Compressible_Network()
    net.add_node("in_hot",  P=P_in_Pa, T=T_hot)
    net.add_node("in_cold", P=P_in_Pa, T=T_cold)
    net.add_node("MIX")
    net.add_node("out",     P=P_out_Pa)
    net.add_edge("pipe_H",   "in_hot",  "MIX", pipe_H)
    net.add_edge("pipe_C",   "in_cold", "MIX", pipe_C)
    net.add_edge("pipe_out", "MIX",     "out", pipe_out)

    # Mass-balanced initial guess at MIX: pipe_H + pipe_C feed pipe_out, so
    # init them as 0.5 + 0.5 = 1.0.  A uniform scalar init would imbalance
    # MIX by 1 kg/s and can trap LM at the trivial all-zero minimum.
    result = net.solve(
        AS,
        mdot_init_kgs={"pipe_H": 0.5, "pipe_C": 0.5, "pipe_out": 1.0},
        verbose=True,
    )
    assert result["converged"]

    T_MIX = result["T_K"]["MIX"]
    P_MIX = result["P_Pa"]["MIX"]
    mdot_H   = result["mdot_kgs"]["pipe_H"]
    mdot_C   = result["mdot_kgs"]["pipe_C"]
    mdot_out = result["mdot_kgs"]["pipe_out"]

    print(f"[mixing]  P_MIX = {P_MIX/6894.757:.4f} psi, T_MIX = {T_MIX:.4f} K")
    print(f"[mixing]  mdot_H = {mdot_H:.4f} kg/s, mdot_C = {mdot_C:.4f} kg/s, "
          f"mdot_out = {mdot_out:.4f} kg/s")

    # Mass balance at MIX:
    mass_err = (mdot_H + mdot_C) - mdot_out
    print(f"[mixing]  mass balance at MIX: in - out = {mass_err:.3e} kg/s")
    assert abs(mass_err) < 1e-6

    # Energy balance at MIX (verify the solver actually satisfied it):
    # Need the walked-outlet enthalpies of the hot and cold inflow edges.
    # Walk each from its inlet (P_in, T_in) at the solved mdot and read h.
    def walked_h_at_MIX(seg, T_inlet, mdot):
        _safe_update_PT(AS, P_in_Pa, T_inlet, T_cric, P_bar, T_c, P_c)
        fs_check = FlowState(
            AS, mdot, A=seg.inlet_area_si, z=0.0,
            T_cricondentherm=T_cric, P_cricondenbar=P_bar,
            T_critical=T_c, P_critical=P_c,
        )
        seg.dP_dT(fs_check)
        return AS.hmass()

    h_H_arriving = walked_h_at_MIX(pipe_H, T_hot,  mdot_H)
    h_C_arriving = walked_h_at_MIX(pipe_C, T_cold, mdot_C)
    _safe_update_PT(AS, P_MIX, T_MIX, T_cric, P_bar, T_c, P_c)
    h_MIX = AS.hmass()

    energy_err = mdot_H * h_H_arriving + mdot_C * h_C_arriving - mdot_out * h_MIX
    rel_err = abs(energy_err) / (mdot_out * abs(h_MIX) + 1.0)
    print(f"[mixing]  energy balance at MIX: net = {energy_err:.3e} W  "
          f"(relative {rel_err:.3e})")
    assert rel_err < 1e-4

    # Sanity: T_MIX should sit between T_cold and T_hot.
    assert T_cold < T_MIX < T_hot, f"T_MIX = {T_MIX} outside ({T_cold}, {T_hot})"


def _test_orifice_subsonic():
    """One inlet (P, T spec) -> Orifice -> one outlet (Q_ext = -mdot).

    Compares the network-solved outlet pressure to a direct Orifice.dP_dT
    walk at the same mdot.  Tests that an orifice round-trips through the
    network solver the same way a Valve / Bend does.
    """
    from compressible_flow import (
        Orifice, _build_phase_limits, _safe_update_PT,
    )
    import composition

    P_in     = ureg.Quantity(1000.0, "psi").to("Pa").magnitude
    T_in     = 300.0   # K
    mdot_kgs = 1.0     # kg/s -- comfortably subsonic for the geometry below

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.02,
        y_n_Butane=0.01, y_CarbonDioxide=0.02, eos="PR",
    )

    Di = ureg.Quantity(3.068, "inch").to("m").magnitude
    Do = ureg.Quantity(1.500, "inch").to("m").magnitude
    orf = Orifice(Di=Di, Do=Do, taps="corner", Cd_override=0.62, name="ORF")

    # ---- Direct reference walk.
    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)
    _safe_update_PT(AS, P_in, T_in, T_cric, P_bar, T_c, P_c)
    fs_ref = FlowState(
        AS, mdot_kgs, A=orf.inlet_area_si, z=0.0,
        T_cricondentherm=T_cric, P_cricondenbar=P_bar,
        T_critical=T_c, P_critical=P_c,
    )
    orf.dP_dT(fs_ref)
    P_out_ref = AS.p()
    T_out_ref = AS.T()
    print(f"[orifice-sub] direct walk:    "
          f"P_out = {P_out_ref/6894.757:.4f} psi,  T_out = {T_out_ref:.4f} K")

    # ---- Network solve.
    net = Compressible_Network()
    net.add_node("in",  P=P_in, T=T_in, diameter=Di)
    net.add_node("out", Q_ext=-mdot_kgs)
    net.add_edge("orf", "in", "out", orf)

    _safe_update_PT(AS, P_in, T_in, T_cric, P_bar, T_c, P_c)
    result = net.solve(AS, mdot_init_kgs=mdot_kgs, verbose=True)

    P_out_net = result["P_Pa"]["out"]
    T_out_net = result["T_K"]["out"]
    mdot_net  = result["mdot_kgs"]["orf"]
    print(f"[orifice-sub] network solve:  "
          f"P_out = {P_out_net/6894.757:.4f} psi,  "
          f"T_out = {T_out_net:.4f} K,  "
          f"mdot = {mdot_net:.4f} kg/s")

    errP = abs(P_out_net - P_out_ref) / 6894.757
    errT = abs(T_out_net - T_out_ref)
    errM = abs(mdot_net - mdot_kgs)
    print(f"[orifice-sub] errors: P {errP:.3e} psi, T {errT:.3e} K, "
          f"mdot {errM:.3e} kg/s")
    assert result["converged"]
    assert errP < 1e-2
    assert errT < 1e-2
    assert errM < 1e-6


def _test_orifice_choke():
    """Orifice.dP_dT raises ChokedFlowError when fs.mdot exceeds the
    textbook ISO 5167 choked mass flow.

    The orifice's choke check is the standard critical-pressure-ratio
    test: P2/P1 < (2/(k+1))**(k/(k-1)).  Mass flow at that ratio is
    obtained from the ISO 5167 subsonic equation (with the expansibility
    factor) and is typically a few tens of percent above the pure ideal-
    gas G_max * A_bore estimate -- the expansibility correction Y and
    Cd interact non-trivially at the critical ratio.

    Drives a small orifice with methane at 5 MPa and a deliberately
    oversized mdot; checks that the raised ChokedFlowError carries a
    sensible throat pressure (close to the critical ratio of the gas).
    """
    from compressible_flow import (
        Orifice, ChokedFlowError, _build_phase_limits, _safe_update_PT,
    )
    import composition

    AS = composition.define_composition(y_Methane=1.0, eos="HEOS")
    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)

    P_in, T_in = 5.0e6, 300.0
    _safe_update_PT(AS, P_in, T_in, T_cric, P_bar, T_c, P_c)

    Di, Do = 0.1, 0.05
    A_pipe = math.pi * Di ** 2 / 4.0
    Cd     = 0.62

    orf = Orifice(Di=Di, Do=Do, Cd_override=Cd, name="ORF-choke")
    # Pick mdot deliberately oversized so the trip is unambiguous (well
    # above any sensible subsonic root for this geometry).
    fs = FlowState(
        AS, mdot=50.0, A=A_pipe, z=0.0,
        T_cricondentherm=T_cric, P_cricondenbar=P_bar,
        T_critical=T_c, P_critical=P_c,
    )

    # Reference: ideal-gas critical pressure ratio for methane (k ~ 1.31).
    # The real-gas isentropic expansion finds the sonic point on the real-gas
    # isentrope, which for supercritical methane sits noticeably above
    # the ideal-gas ratio (Z != 1, the gas is denser and slower-speed-
    # of-sound than ideal).  Allow up to 25% departure from the ideal-
    # gas reference.
    k_ig          = AS.cpmass() / AS.cvmass()
    crit_ratio    = (2.0 / (k_ig + 1.0)) ** (k_ig / (k_ig - 1.0))
    P_throat_ref  = crit_ratio * P_in

    try:
        orf.dP_dT(fs)
    except ChokedFlowError as e:
        print(f"[orifice-choke] ChokedFlowError raised: "
              f"mdot_choked = {e.mdot_choked:.4f} kg/s")
        print(f"[orifice-choke] throat: P = {e.P_throat/1e6:.4f} MPa "
              f"(ideal-gas ref = {P_throat_ref/1e6:.4f} MPa), "
              f"T = {e.T_throat:.4f} K")
        # Throat pressure within an order-of-magnitude band centred on
        # the ideal-gas critical ratio.
        assert abs(e.P_throat - P_throat_ref) / P_throat_ref < 0.25
        # mdot_choked must be positive and not absurdly large.
        assert 1.0 < e.mdot_choked < 100.0
    else:
        raise AssertionError(
            "[orifice-choke] Expected ChokedFlowError, got subsonic solution."
        )


def _test_inverse_single_relief_valve():
    """Single-edge network with a Valve between two P-spec nodes
    (vessel -> atmosphere).  Auto-detection marks the edge inverse-mode
    because to_node is P-spec; walk_edge_inverse drives mdot locally.
    Recovers the same mdot as a direct forward Valve.dP_dT call.
    """
    from compressible_flow import Valve
    import composition

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.02,
        y_n_Butane=0.01, y_CarbonDioxide=0.02, eos="PR",
    )
    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)

    P_vessel_Pa = ureg.Quantity(150.0 + 14.7, "psi").to("Pa").magnitude
    P_atm_Pa    = ureg.Quantity(14.7, "psi").to("Pa").magnitude
    T_vessel    = 300.0

    relief = Valve(Di=ureg.Quantity(1.0, "inch"), K=20.0)

    # Forward ground truth: pick any mdot, walk Valve.dP_dT, measure
    # the outlet pressure, then ask the inverse to recover that mdot
    # from the same boundary conditions.
    _safe_update_PT(AS, P_vessel_Pa, T_vessel, T_cric, P_bar, T_c, P_c)
    A_pipe = math.pi * relief.Di_si ** 2 / 4.0
    fs_ref = FlowState(
        AS, mdot=0.3, A=A_pipe, z=0.0,
        T_cricondentherm=T_cric, P_cricondenbar=P_bar,
        T_critical=T_c, P_critical=P_c,
    )
    relief.dP_dT(fs_ref)
    P_target = fs_ref.P
    mdot_ref = 0.3

    net = Compressible_Network()
    net.add_node("vessel", P=P_vessel_Pa, T=T_vessel)
    net.add_node("atm",    P=P_target)
    net.add_edge("relief", "vessel", "atm", relief)

    result = net.solve(AS, mdot_init_kgs=0.1, verbose=True)
    assert result["converged"]

    mdot_solved = result["mdot_kgs"]["relief"]
    rel_err = abs(mdot_solved - mdot_ref) / mdot_ref
    print(f"[inv-single]  ground-truth mdot = {mdot_ref:.6f} kg/s, "
          f"P_atm spec = {P_target/6894.757:.4f} psi")
    print(f"[inv-single]  network solve     = {mdot_solved:.6f} kg/s, "
          f"rel err = {rel_err:.2e}")
    assert rel_err < 1e-5


def _test_inverse_multi_component_choke():
    """Vessel -> (20 m of 2" pipe + 0.6-beta orifice) -> atmosphere.

    A two-component inverse edge that chokes.  Before chain_mdot_for_outlet_P
    the multi-component path raised "failed to bracket" (the back pressure
    is far below the choke-exit pressure) and the edge fell to the zero-flow
    penalty, so the network reported mdot = 0 for a choked blowdown vent
    (improvements.md item 38).

    Checks, independently of the helper's own bisection:
      * the solved mdot is positive and below the frictionless nozzle
        bound Cd*A_bore*G_max at the vessel state;
      * a forward walk at 0.999*mdot passes, and exits well above P_atm
        (so the chain really is choked);
      * a forward walk at 1.001*mdot fails (mdot is the choke).
    """
    from compressible_flow import (
        Line_Segment, Orifice, _ideal_gas_G_max, _safe_flowstate_update_PT,
    )
    import CoolProp.CoolProp as CP

    AS = CP.AbstractState("HEOS", "Nitrogen")
    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)

    P_vessel, T_vessel, D_vessel = 50.0e5, 300.0, 0.5
    P_atm = 101325.0
    D = 2.0 * 0.0254
    pipe = Line_Segment(roughness=4.5e-5, id_val=D, length=20.0,
                        elevation_change=0.0)
    vent = Orifice(Di=D, Do=0.6 * D, Cd_override=0.62)

    net = Compressible_Network()
    net.add_node("vessel", P=P_vessel, T=T_vessel, diameter=D_vessel)
    net.add_node("atm", P=P_atm)
    net.add_edge("vent", "vessel", "atm", [pipe, vent])
    result = net.solve(AS, mdot_init_kgs=1.0, verbose=True)
    assert result["converged"]
    mdot = result["mdot_kgs"]["vent"]

    _safe_update_PT(AS, P_vessel, T_vessel, T_cric, P_bar, T_c, P_c)
    A_bore = math.pi * (0.6 * D) ** 2 / 4.0
    mdot_nozzle = 0.62 * A_bore * _ideal_gas_G_max(AS)
    A_vessel = math.pi * D_vessel ** 2 / 4.0
    fs = FlowState(AS, mdot, A=A_vessel, T_cricondentherm=T_cric,
                   P_cricondenbar=P_bar, T_critical=T_c, P_critical=P_c)

    def walk(m):
        _safe_flowstate_update_PT(fs, P_vessel, T_vessel)
        fs.A, fs.z, fs.mdot = A_vessel, 0.0, m
        pipe.dP_dT(fs)
        vent.dP_dT(fs)
        return fs.P

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        P_exit_below = walk(0.999 * mdot)
        try:
            walk(1.001 * mdot)
            above_fails = False
        except (RuntimeError, ValueError):
            above_fails = True

    print(f"[inv-multi-choke]  mdot = {mdot:.5f} kg/s "
          f"(nozzle bound {mdot_nozzle:.5f}); exit P at 0.999*mdot = "
          f"{P_exit_below/1e5:.2f} bar; walk at 1.001*mdot fails: "
          f"{above_fails}")
    assert 0.0 < mdot < mdot_nozzle
    assert P_exit_below > 2.0 * P_atm
    assert above_fails


def _test_inverse_relief_from_junction():
    """Three-node network: an inlet feeds a junction which splits to a
    main outlet (P-spec) and a relief vent (P-spec, lower).  Both
    outgoing edges are auto-detected as inverse-mode; the inlet edge
    stays forward.  Sanity: mass balance closes at the junction.

    Historically this never converged (LM stalled at residual ~0.69 after
    20+ min).  Root cause was compressible_changing_area_K's Newton step
    guard letting trial T fall to 0.3*T_in (~95 K), where CoolProp
    7.2.0's mixture stability search took ~15 s per flash and derailed the
    walk.
    With the 0.7*T_in floor it converges in ~30 s (see improvements.md
    "Self-test runtime").
    """
    from compressible_flow import Line_Segment, Valve
    import composition

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.02,
        y_n_Butane=0.01, y_CarbonDioxide=0.02, eos="PR",
    )

    P_in_Pa     = ureg.Quantity(200.0 + 14.7, "psi").to("Pa").magnitude
    P_main_Pa   = ureg.Quantity(100.0 + 14.7, "psi").to("Pa").magnitude
    P_relief_Pa = ureg.Quantity(14.7,         "psi").to("Pa").magnitude

    feed = Line_Segment(
        roughness=ureg.Quantity(0.00015, "ft"),
        id_val=ureg.Quantity(3.068, "inch"),
        length=ureg.Quantity(50.0, "ft"),
        elevation_change=ureg.Quantity(0.0, "ft"),
        name="feed",
    )
    main = Line_Segment(
        roughness=ureg.Quantity(0.00015, "ft"),
        id_val=ureg.Quantity(3.068, "inch"),
        length=ureg.Quantity(200.0, "ft"),
        elevation_change=ureg.Quantity(0.0, "ft"),
        name="main",
    )
    relief = Valve(Di=ureg.Quantity(1.0, "inch"), K=20.0)

    net = Compressible_Network()
    net.add_node("inlet",  P=P_in_Pa, T=320.0)
    net.add_node("JCT")
    net.add_node("main_outlet",   P=P_main_Pa)
    net.add_node("relief_outlet", P=P_relief_Pa)
    net.add_edge("feed",   "inlet", "JCT",            feed)
    net.add_edge("main",   "JCT",   "main_outlet",    main)
    net.add_edge("relief", "JCT",   "relief_outlet",  relief)

    result = net.solve(
        AS,
        mdot_init_kgs={"feed": 1.0, "main": 0.7, "relief": 0.3},
        verbose=True,
    )
    assert result["converged"]

    mdot_feed   = result["mdot_kgs"]["feed"]
    mdot_main   = result["mdot_kgs"]["main"]
    mdot_relief = result["mdot_kgs"]["relief"]
    P_JCT       = result["P_Pa"]["JCT"]
    T_JCT       = result["T_K"]["JCT"]

    mass_err = mdot_feed - mdot_main - mdot_relief
    print(f"[inv-junction] P_JCT = {P_JCT/6894.757:.4f} psi, T_JCT = {T_JCT:.4f} K")
    print(f"[inv-junction] mdot_feed   = {mdot_feed:.6f} kg/s")
    print(f"[inv-junction] mdot_main   = {mdot_main:.6f} kg/s")
    print(f"[inv-junction] mdot_relief = {mdot_relief:.6f} kg/s")
    print(f"[inv-junction] mass balance at JCT: {mass_err:.3e} kg/s")
    assert abs(mass_err) < 1e-6
    assert P_main_Pa < P_JCT < P_in_Pa
    # Relief should choke (P_relief = atm well below choke pressure),
    # so mdot_relief takes whatever the local mdot_choked at JCT gives.
    # Just check it is positive and reasonable.
    assert 0.0 < mdot_relief < 5.0


def _test_check_valve_forward():
    """Forward flow through a single CheckValve edge matches a direct
    CheckValve.dP_dT() walk.  Guards the forward path after the removal
    of the sealed-K short-circuit from dP_dT/dmdot_dT.
    """
    from compressible_flow import CheckValve
    import composition

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.02,
        y_n_Butane=0.01, y_CarbonDioxide=0.02, eos="PR",
    )
    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)

    P_in = ureg.Quantity(500.0, "psi").to("Pa").magnitude
    T_in = 300.0
    mdot_kgs = 1.0
    cv = CheckValve(Di=ureg.Quantity(3.068, "inch"), K=2.0, name="cv")

    # ---- Direct reference walk.
    _safe_update_PT(AS, P_in, T_in, T_cric, P_bar, T_c, P_c)
    fs_ref = FlowState(
        AS, mdot_kgs, A=cv.inlet_area_si, z=0.0,
        T_cricondentherm=T_cric, P_cricondenbar=P_bar,
        T_critical=T_c, P_critical=P_c,
    )
    cv.dP_dT(fs_ref)
    P_out_ref = AS.p()
    T_out_ref = AS.T()

    # ---- Network solve.
    net = Compressible_Network()
    net.add_node("in",  P=P_in, T=T_in)
    net.add_node("out", Q_ext=-mdot_kgs)
    net.add_edge("cv", "in", "out", cv)

    _safe_update_PT(AS, P_in, T_in, T_cric, P_bar, T_c, P_c)
    result = net.solve(AS, mdot_init_kgs=mdot_kgs, verbose=True)

    P_out_net = result["P_Pa"]["out"]
    T_out_net = result["T_K"]["out"]
    errP = abs(P_out_net - P_out_ref) / 6894.757
    errT = abs(T_out_net - T_out_ref)
    print(f"[cv-fwd]  direct P_out = {P_out_ref/6894.757:.4f} psi, "
          f"network P_out = {P_out_net/6894.757:.4f} psi "
          f"(err {errP:.2e} psi, T err {errT:.2e} K)")
    assert result["converged"]
    assert errP < 1e-2
    assert errT < 1e-2
    assert result["mdot_kgs"]["cv"] > 0.0


def _test_check_valve_sealed():
    """A CheckValve edge between two P-spec nodes with P_to > P_from: the
    valve seals at exactly zero flow.

    This is the configuration that under the old sealing-K model was
    "over-determined" -- the sealed-edge residual left a leftover pressure
    mismatch and solve() emitted a did-not-converge warning even though
    the flows were right.  With the perfect-seal complementarity residual
    the sealed state is an exact root: converged, warning-free, mdot == 0.
    Also covers the dead-leg case (a free node isolated between two sealed
    check valves must be flagged as indeterminate).
    """
    from compressible_flow import CheckValve
    import composition

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.02,
        y_n_Butane=0.01, y_CarbonDioxide=0.02, eos="PR",
    )

    P_A = ureg.Quantity(300.0, "psi").to("Pa").magnitude
    P_B = ureg.Quantity(310.0, "psi").to("Pa").magnitude
    cv = CheckValve(Di=ureg.Quantity(3.068, "inch"), K=2.0, name="cv")

    net = Compressible_Network()
    net.add_node("A", P=P_A, T=300.0)
    net.add_node("B", P=P_B, T=300.0)
    net.add_edge("cv", "A", "B", cv)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = net.solve(AS, mdot_init_kgs=0.5, verbose=True)
    solve_warnings = [str(w.message) for w in caught]
    print(f"[cv-sealed] mdot = {result['mdot_kgs']['cv']:+.4e} kg/s, "
          f"warnings = {len(solve_warnings)}")
    assert result["converged"]
    assert not any("did not converge" in m for m in solve_warnings), \
        solve_warnings
    assert result["mdot_kgs"]["cv"] == 0.0
    # The CV holds the full dP: its (zero-flow) outlet reports the
    # downstream node state.
    (P_cv_out, T_cv_out), = result["component_outlet_PT"]["cv"]
    assert abs(P_cv_out - P_B) < 1.0
    assert abs(T_cv_out - 300.0) < 1e-6

    # ---- Dead leg: free node D isolated between two sealed CVs; its
    #      pressure and temperature are indeterminate and must be flagged.
    cv1 = CheckValve(Di=ureg.Quantity(3.068, "inch"), K=2.0, name="cv1")
    cv2 = CheckValve(Di=ureg.Quantity(3.068, "inch"), K=2.0, name="cv2")
    net_d = Compressible_Network()
    net_d.add_node("A", P=P_A, T=300.0)
    net_d.add_node("D")
    net_d.add_node("B", P=P_B, T=300.0)
    net_d.add_edge("d1", "A", "D", cv1)
    net_d.add_edge("d2", "D", "B", cv2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_d = net_d.solve(AS, mdot_init_kgs=0.5, verbose=True)
    dead_leg_warned = any(
        "indeterminate" in str(w.message) for w in caught
    )
    print(f"[cv-deadleg] mdot d1 = {res_d['mdot_kgs']['d1']:+.4e}, "
          f"d2 = {res_d['mdot_kgs']['d2']:+.4e}, warned = {dead_leg_warned}")
    assert res_d["converged"]
    assert res_d["mdot_kgs"]["d1"] == 0.0
    assert res_d["mdot_kgs"]["d2"] == 0.0
    assert dead_leg_warned, "expected dead-leg indeterminate warning"


def _test_check_valve_junction_sealed():
    """Supply feeds a junction that splits to a withdrawal and to a
    check valve holding back a high-pressure region.

    The CV edge terminates in an interior junction (J2) that connects
    onward to the high-P spec node, so the CV edge is FORWARD mode (its
    to_node is not P-spec) and the reverse trial flow exercises the
    walk_edge sealed branch, not the inverse-mode one.  With a perfect
    seal, mass balance forces the full supply through the withdrawal.
    """
    from compressible_flow import CheckValve, Line_Segment
    import composition

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.02,
        y_n_Butane=0.01, y_CarbonDioxide=0.02, eos="PR",
    )

    P_S  = ureg.Quantity(500.0, "psi").to("Pa").magnitude
    P_HP = ureg.Quantity(600.0, "psi").to("Pa").magnitude
    mdot_supply = 1.0

    rgh = ureg.Quantity(0.00015, "ft")
    feed = Line_Segment(
        roughness=rgh, id_val=ureg.Quantity(3.068, "inch"),
        length=ureg.Quantity(100.0, "ft"),
        elevation_change=ureg.Quantity(0.0, "ft"), name="feed",
    )
    out_pipe = Line_Segment(
        roughness=rgh, id_val=ureg.Quantity(3.068, "inch"),
        length=ureg.Quantity(200.0, "ft"),
        elevation_change=ureg.Quantity(0.0, "ft"), name="out_pipe",
    )
    link = Line_Segment(
        roughness=rgh, id_val=ureg.Quantity(3.068, "inch"),
        length=ureg.Quantity(100.0, "ft"),
        elevation_change=ureg.Quantity(0.0, "ft"), name="link",
    )
    cv = CheckValve(Di=ureg.Quantity(3.068, "inch"), K=2.0, name="cv")

    net = Compressible_Network()
    net.add_node("S",   P=P_S, T=300.0)
    net.add_node("J")
    net.add_node("OUT", Q_ext=-mdot_supply)
    net.add_node("J2")
    net.add_node("HP",  P=P_HP, T=305.0)
    net.add_edge("feed",   "S",  "J",   feed)
    net.add_edge("out",    "J",  "OUT", out_pipe)
    net.add_edge("cvedge", "J",  "J2",  cv)
    net.add_edge("link",   "HP", "J2",  link)

    result = net.solve(
        AS,
        mdot_init_kgs={"feed": 1.0, "out": 1.0, "cvedge": 0.1, "link": 0.1},
        verbose=True,
    )
    mdot_feed = result["mdot_kgs"]["feed"]
    mdot_out  = result["mdot_kgs"]["out"]
    mdot_cv   = result["mdot_kgs"]["cvedge"]
    print(f"[cv-junction] mdot feed = {mdot_feed:.6f}, out = {mdot_out:.6f}, "
          f"cv = {mdot_cv:+.4e} kg/s, "
          f"P_J = {result['P_Pa']['J']/6894.757:.2f} psi, "
          f"P_J2 = {result['P_Pa']['J2']/6894.757:.2f} psi")
    assert result["converged"]
    assert mdot_cv == 0.0                          # sealed exactly
    assert abs(mdot_feed - mdot_supply) < 1e-6     # full supply routed
    assert abs(mdot_out - mdot_supply) < 1e-6
    assert result["P_Pa"]["J"] < result["P_Pa"]["J2"]   # reverse drive held


def _test_inverse_connector_to_pspec():
    """Zero-component connector edge into a P-spec node.

    Topology: inlet (P-spec, high) -> pipe -> mid (junction) ->
    connector (empty) -> outlet (P-spec, low).  The connector's downstream
    node is P-spec, so the pre-fix auto-detector marked it inverse-mode,
    which (a) emitted a spurious "subsonic flow is impossible" warning once
    P[mid] converged toward P[outlet], and (b) left P[mid] unanchored to the
    spec.  With the fix the connector stays forward: its pressure residual
    pins P[mid] == P[outlet] and no warning is raised.
    """
    from compressible_flow import Line_Segment
    import composition

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.02,
        y_n_Butane=0.01, y_CarbonDioxide=0.02, eos="PR",
    )

    P_in_Pa  = ureg.Quantity(300.0 + 14.7, "psi").to("Pa").magnitude
    P_out_Pa = ureg.Quantity(100.0 + 14.7, "psi").to("Pa").magnitude

    pipe = Line_Segment(
        roughness=ureg.Quantity(0.00015, "ft"),
        id_val=ureg.Quantity(3.068, "inch"),
        length=ureg.Quantity(200.0, "ft"),
        elevation_change=ureg.Quantity(0.0, "ft"),
        name="pipe",
    )

    net = Compressible_Network()
    net.add_node("inlet",  P=P_in_Pa, T=320.0)
    net.add_node("mid")
    net.add_node("outlet", P=P_out_Pa)
    net.add_edge("pipe",      "inlet", "mid",    pipe)
    net.add_edge("connector", "mid",   "outlet", [])  # empty -> zero-dP connector

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = net.solve(
            AS,
            mdot_init_kgs={"pipe": 1.0, "connector": 1.0},
            verbose=True,
        )
    assert result["converged"]

    P_mid    = result["P_Pa"]["mid"]
    P_outlet = result["P_Pa"]["outlet"]
    mdot_pipe      = result["mdot_kgs"]["pipe"]
    mdot_connector = result["mdot_kgs"]["connector"]

    pin_err  = abs(P_mid - P_outlet) / P_outlet
    mass_err = abs(mdot_pipe - mdot_connector)
    subsonic_warns = [
        str(w.message) for w in caught
        if "subsonic flow is impossible" in str(w.message)
    ]
    print(f"[inv-connector] P_mid = {P_mid/6894.757:.4f} psi, "
          f"P_outlet = {P_outlet/6894.757:.4f} psi, pin err = {pin_err:.2e}")
    print(f"[inv-connector] mdot_pipe = {mdot_pipe:.6f} kg/s, "
          f"mdot_connector = {mdot_connector:.6f} kg/s")
    print(f"[inv-connector] subsonic warnings: {len(subsonic_warns)}")
    assert pin_err < 1e-6           # connector pins P[mid] == P[outlet]
    assert mass_err < 1e-6          # mass balance through the connector
    assert not subsonic_warns       # no spurious infeasibility warning


def _test_downhill_injection_well():
    """Gas injection: Q-spec wellhead -> flat flowline -> vertical well
    (1400 ft down) -> P-spec bottomhole.

    The gas column adds ~24 psi while friction at 0.5 kg/s is < 0.1 psi,
    so the solved wellhead P sits *below* the bottomhole spec.  Before the
    fix the edge was dispatched inverse-mode, whose "P_target >= P_in =>
    no flow" guard penalised exactly the solution region and LM stalled.
    Downhill edges now use the forward residual.

    Also exercises Line_Segment.dmdot_dT directly with P2 > P_in on the
    downhill well segment (formerly rejected by a bare P2 >= P_in check).
    """
    from compressible_flow import Line_Segment
    import composition

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.02,
        y_n_Butane=0.01, y_CarbonDioxide=0.02, eos="PR",
    )
    T_c_cric, P_bar, T_c, P_c = _build_phase_limits(AS)

    P_bh_Pa = ureg.Quantity(700.0, "psi").to("Pa").magnitude
    mdot_kgs = 0.5

    flowline = Line_Segment(
        roughness=ureg.Quantity(0.00015, "ft"),
        id_val=ureg.Quantity(7.981, "inch"),
        length=ureg.Quantity(3300.0, "ft"),
        elevation_change=ureg.Quantity(0.0, "ft"),
        name="flowline",
    )
    well = Line_Segment(
        roughness=ureg.Quantity(0.00015, "ft"),
        id_val=ureg.Quantity(6.3, "inch"),
        length=ureg.Quantity(1400.0, "ft"),
        elevation_change=ureg.Quantity(-1400.0, "ft"),
        name="well",
    )

    net = Compressible_Network()
    net.add_node("wellhead", Q_ext=mdot_kgs, T=300.0)
    net.add_node("bottomhole", P=P_bh_Pa, T=289.0,
                 elevation=ureg.Quantity(-1400.0, "ft"))
    net.add_edge("line+well", "wellhead", "bottomhole", [flowline, well])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = net.solve(AS, mdot_init_kgs=mdot_kgs)
    assert result["converged"]

    P_wh = result["P_Pa"]["wellhead"]
    mdot = result["mdot_kgs"]["line+well"]
    print(f"[downhill-well] P_wellhead = {P_wh/6894.757:.3f} psia, "
          f"P_bottomhole = {P_bh_Pa/6894.757:.3f} psia, "
          f"mdot = {mdot:.6f} kg/s")
    assert abs(mdot - mdot_kgs) < 1e-6
    assert P_wh < P_bh_Pa           # gravity head exceeds friction
    assert not caught, [str(w.message) for w in caught]

    # Cross-check: forward walk from the solved wellhead state lands on
    # the bottomhole spec.
    _safe_update_PT(AS, P_wh, 300.0, T_c_cric, P_bar, T_c, P_c)
    fs = FlowState(AS, mdot, A=flowline.inlet_area_si, z=0.0,
                   T_cricondentherm=T_c_cric, P_cricondenbar=P_bar,
                   T_critical=T_c, P_critical=P_c)
    flowline.dP_dT(fs)
    well.dP_dT(fs)
    walk_err = abs(fs.P - P_bh_Pa) / P_bh_Pa
    print(f"[downhill-well] forward-walk outlet err = {walk_err:.2e}")
    assert walk_err < 1e-6

    # Line_Segment.dmdot_dT on the well alone with P2 above P_in: inlet at
    # the forward-walked well-inlet state, target = bottomhole spec.
    _safe_update_PT(AS, P_wh, 300.0, T_c_cric, P_bar, T_c, P_c)
    fs = FlowState(AS, mdot, A=flowline.inlet_area_si, z=0.0,
                   T_cricondentherm=T_c_cric, P_cricondenbar=P_bar,
                   T_critical=T_c, P_critical=P_c)
    flowline.dP_dT(fs)
    P_well_in = fs.P
    assert P_bh_Pa > P_well_in
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        well.dmdot_dT(fs, P2=P_bh_Pa)
    dmdot_err = abs(fs.mdot - mdot) / mdot
    print(f"[downhill-well] Line_Segment.dmdot_dT mdot = {fs.mdot:.6f} kg/s "
          f"(rel err {dmdot_err:.2e})")
    assert dmdot_err < 1e-3


def _build_looped_gathering_net():
    """Small looped gathering system shared by the solver-speed self-tests.

    Topology (two independent loops: A-B-E-D and B-C-E):

        W1 --w1--> A --n1--> B --n2--> C --out--> SALES (P spec)
                   |         ^ \\        ^
                  x1        w3  x2      s2
                   v         |   v      |
        W2 --w2--> D --s1----+-> E -----+
                             W3 feeds B

    Three Q-spec supplies at 300 K (5 / 4 / 3 MMSCFD) gather into an
    8-inch north / south trunk pair with 4-inch cross-connects, delivered
    to a 100 psig sales node.

    Returns (net, AS, supply_kgs) with supply_kgs = {node: kg/s}.
    """
    from compressible_flow import Line_Segment
    import composition

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.02,
        y_n_Butane=0.01, y_CarbonDioxide=0.02, eos="PR",
    )
    rgh = ureg.Quantity(0.00015, "ft")

    def pipe(name, id_in, length_ft):
        return Line_Segment(
            roughness=rgh, id_val=ureg.Quantity(id_in, "inch"),
            length=ureg.Quantity(length_ft, "ft"),
            elevation_change=ureg.Quantity(0.0, "ft"), name=name,
        )

    supplies = {"W1": 5.0, "W2": 4.0, "W3": 3.0}   # MMSCFD
    net = Compressible_Network()
    for name, q in supplies.items():
        net.add_node(name, Q_ext=ureg.Quantity(q, "mmscf/day"), T=300.0)
    for name in ("A", "B", "C", "D", "E"):
        net.add_node(name)
    net.add_node("SALES", P=ureg.Quantity(114.7, "psi"))

    net.add_edge("w1",  "W1", "A",     pipe("w1", 4.026, 5280.0))
    net.add_edge("w2",  "W2", "D",     pipe("w2", 4.026, 5280.0))
    net.add_edge("w3",  "W3", "B",     pipe("w3", 4.026, 2640.0))
    net.add_edge("n1",  "A",  "B",     pipe("n1", 7.981, 10560.0))
    net.add_edge("n2",  "B",  "C",     pipe("n2", 7.981, 10560.0))
    net.add_edge("s1",  "D",  "E",     pipe("s1", 7.981, 10560.0))
    net.add_edge("s2",  "E",  "C",     pipe("s2", 7.981, 10560.0))
    net.add_edge("x1",  "A",  "D",     pipe("x1", 4.026, 2640.0))
    net.add_edge("x2",  "B",  "E",     pipe("x2", 4.026, 2640.0))
    net.add_edge("out", "C",  "SALES", pipe("out", 7.981, 1000.0))

    supply_kgs = {
        name: _qty_to_mdot_kgs_compressible(
            ureg.Quantity(q, "mmscf/day"), AS)
        for name, q in supplies.items()
    }
    return net, AS, supply_kgs


def _test_looped_gathering_defaults():
    """improvements.md §5 (R5.2-R5.4): a looped gathering network solves
    from the defaults alone -- no mdot_init_kgs / P_init / T_init -- and
    the default path (dense Jacobian, edge-walk memo, linear-theory
    initial state) lands on the same answer as the alternate path (sparse
    Jacobian, no memo, a hand-built mass-balanced guess, no
    continuation)."""
    global _WALK_CACHE_MAX

    net, AS, sup = _build_looped_gathering_net()
    res = net.solve(AS, verbose=True)
    stats = res["solve_stats"]
    print(f"[looped-defaults] stages: {stats['stages']}")
    print(f"[looped-defaults] walk cache: {stats['walk_cache']}")
    assert res["converged"]

    # Mass balance at every junction and at the sales node.
    m = res["mdot_kgs"]
    total = sum(sup.values())
    balance = {
        "A": m["w1"] - m["n1"] - m["x1"],
        "B": m["n1"] + m["w3"] - m["n2"] - m["x2"],
        "C": m["n2"] + m["s2"] - m["out"],
        "D": m["w2"] + m["x1"] - m["s1"],
        "E": m["s1"] + m["x2"] - m["s2"],
    }
    assert max(abs(v) for v in balance.values()) < 1e-6 * total, balance
    assert abs(m["out"] - total) < 1e-6 * total

    # Reference: alternate path from a hand-built balanced guess.
    chord = 0.01 * total
    guess = {
        "w1": sup["W1"], "w2": sup["W2"], "w3": sup["W3"],
        "x1": chord, "x2": chord,
        "n1": sup["W1"] - chord,
        "s1": sup["W2"] + chord,
        "n2": sup["W1"] + sup["W3"] - 2.0 * chord,
        "s2": sup["W2"] + 2.0 * chord,
        "out": total,
    }
    saved = _WALK_CACHE_MAX
    _WALK_CACHE_MAX = 0
    try:
        ref = net.solve(AS, mdot_init_kgs=guess, sparse_jacobian=True,
                        continuation="never", verbose=True)
    finally:
        _WALK_CACHE_MAX = saved
    assert ref["converged"]
    assert ref["solve_stats"]["walk_cache"]["hits"] == 0

    dP = max(abs(res["P_Pa"][n] - ref["P_Pa"][n]) for n in res["P_Pa"])
    dm = max(abs(res["mdot_kgs"][e] - ref["mdot_kgs"][e]) for e in m)
    print(f"[looped-defaults] P at A / W1: "
          f"{res['P_Pa']['A']/6894.757:.3f} / "
          f"{res['P_Pa']['W1']/6894.757:.3f} psia; "
          f"max |dP| vs alternate path = {dP:.3e} Pa, max |dmdot| = {dm:.3e} kg/s")
    assert dP < 1.0
    assert dm < 1e-6 * total


def _test_continuation_always():
    """improvements.md R5.5: the built-in rate continuation (forced with
    continuation="always") runs its three stages, finishes at full rate,
    and reaches the same answer as the direct solve."""
    net, AS, sup = _build_looped_gathering_net()
    direct = net.solve(AS, continuation="never")
    cont = net.solve(AS, continuation="always", verbose=True)
    stages = cont["solve_stats"]["stages"]
    print(f"[continuation] stages: "
          f"{[(s['label'], s['nfev'], s['converged']) for s in stages]}")
    assert [s["scale"] for s in stages] == list(_CONTINUATION_STAGES)
    assert all(s["converged"] for s in stages)
    assert cont["converged"]
    dP = max(abs(cont["P_Pa"][n] - direct["P_Pa"][n]) for n in cont["P_Pa"])
    print(f"[continuation] max |dP| vs direct = {dP:.3e} Pa")
    assert dP < 1.0
    # Q_ext reported at full rate, not at a continuation stage's scale.
    assert abs(cont["mdot_kgs"]["out"] - sum(sup.values())) \
        < 1e-6 * sum(sup.values())


def _test_phase_limits_disk_cache():
    """improvements.md R5.6: _build_phase_limits persists its result to
    disk, so a new process (simulated here by clearing the in-memory memo)
    reuses the envelope instead of re-tracing it."""
    import tempfile
    import time as _time
    import compressible_flow as cf
    import composition

    AS = composition.define_composition(
        y_Methane=0.95, y_Ethane=0.05, eos="HEOS")
    saved_env = os.environ.get("HYDRAULICS_CACHE_DIR")
    saved_memo = dict(cf._PHASE_LIMITS_CACHE)
    saved_tables = dict(cf._DEW_TABLES)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["HYDRAULICS_CACHE_DIR"] = tmp
        try:
            cf._PHASE_LIMITS_CACHE.clear()
            t0 = _time.perf_counter()
            first = cf._build_phase_limits(AS)
            t_trace = _time.perf_counter() - t0
            assert os.path.isfile(cf._phase_limits_cache_path())

            T_probe = 0.9 * first[0]
            bounds_first = cf._dew_bounds(AS, T_probe)

            cf._PHASE_LIMITS_CACHE.clear()   # "new process"
            cf._DEW_TABLES.clear()
            t0 = _time.perf_counter()
            second = cf._build_phase_limits(AS)
            t_disk = _time.perf_counter() - t0
            bounds_second = cf._dew_bounds(AS, T_probe)
        finally:
            if saved_env is None:
                os.environ.pop("HYDRAULICS_CACHE_DIR", None)
            else:
                os.environ["HYDRAULICS_CACHE_DIR"] = saved_env
            cf._PHASE_LIMITS_CACHE.clear()
            cf._PHASE_LIMITS_CACHE.update(saved_memo)
            cf._DEW_TABLES.clear()
            cf._DEW_TABLES.update(saved_tables)
    print(f"[phase-limits-cache] trace {t_trace:.2f} s, from disk "
          f"{t_disk*1e3:.1f} ms; limits = {second}; envelope crossings "
          f"at {T_probe:.1f} K = {bounds_second}")
    assert second == first
    assert bounds_first is not None and bounds_second == bounds_first
    assert t_disk < 1.0


def _test_dew_table_branches():
    """improvements.md item 40: _dew_table must tell the dew branch from the
    bubble branch by position along the traced polyline, not by how many
    crossings there are.  The polyline below is a mixture envelope whose
    bubble branch stops early, as Peng-Robinson traces often do: dew branch
    100 K / 100 Pa -> cricondentherm 250 K / 50 bar, then the bubble branch
    back down to 180 K / 1 bar.  At 150 K only the dew branch is crossed;
    the old rule took that lone crossing for the bubble pressure and
    hinted a 1-bar gas there as liquid.  A pure fluid's lone crossing is the
    saturation pressure on both sides."""
    import math as _math
    import compressible_flow as cf

    T = [100.0, 150.0, 200.0, 250.0, 220.0, 180.0]
    P = [100.0, 1e4, 1e5, 5e6, 3e6, 1e5]
    T0, dT, P_low, P_high = cf._dew_table(T, P)
    i150 = round((150.0 - T0) / dT)
    i210 = round((210.0 - T0) / dT)
    print(f"[dew-table] 150 K: ({P_low[i150]:.4g}, {P_high[i150]}) Pa; "
          f"210 K: ({P_low[i210]:.4g}, {P_high[i210]:.4g}) Pa")
    assert abs(P_low[i150] - 1e4) / 1e4 < 0.05 and P_high[i150] == _math.inf
    assert 2e5 < P_low[i210] < 3e5 and 1e6 < P_high[i210] < 2e6

    T0, dT, P_low, P_high = cf._dew_table([100.0, 150.0, 190.0], [1e4, 1e5, 4e6], pure=True)
    i150 = round((150.0 - T0) / dT)
    assert P_low[i150] == P_high[i150] and abs(P_low[i150] - 1e5) / 1e5 < 0.05


def _test_phase_limits_hang_guard():
    """improvements.md item 40: _build_phase_limits must return in bounded
    time even when CoolProp's HEOS envelope tracer never finishes.

    Gas A is a random pipeline gas (CLAUDE.md test ranges) on which the
    CoolProp 8.0.0 and 8.1.0 HEOS tracers run indefinitely.  It must come back within
    a few seconds with a Peng-Robinson envelope (cricondentherm ~223 K) and
    no mixture critical point.  Gas B carries 150 ppm water, for which no
    tracer gives a usable envelope.  It must come back quickly with
    all-None limits and one UserWarning that names water as the cause.
    Gas A built on SRK must be traced on SRK, not HEOS: its own
    cricondentherm (~223.6 K) differs from PR's (~222.9 K), and the disk
    entry records the backend."""
    import tempfile
    import time as _time
    import warnings as _warnings
    from CoolProp.CoolProp import AbstractState
    import compressible_flow as cf

    def gas(names, x, backend="HEOS"):
        AS = AbstractState(backend, "&".join(names))
        AS.set_mole_fractions(x)
        return AS

    names_A = ["Methane", "Ethane", "Propane", "n-Butane", "CarbonDioxide", "Nitrogen"]
    x_A = [0.90566, 0.060697, 0.019059, 0.000306, 0.004507, 0.00977]
    gas_A = gas(names_A, x_A)
    gas_A_srk = gas(names_A, x_A, "SRK")
    gas_B = gas(["Methane", "Ethane", "Nitrogen", "Water"],
                [0.93985, 0.05, 0.01, 0.00015])
    saved_env = os.environ.get("HYDRAULICS_CACHE_DIR")
    saved_memo = dict(cf._PHASE_LIMITS_CACHE)
    saved_tables = dict(cf._DEW_TABLES)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["HYDRAULICS_CACHE_DIR"] = tmp
        try:
            cf._PHASE_LIMITS_CACHE.clear()
            t0 = _time.perf_counter()
            lim_A = cf._build_phase_limits(gas_A)
            t_A = _time.perf_counter() - t0
            with _warnings.catch_warnings(record=True) as caught:
                _warnings.simplefilter("always")
                t0 = _time.perf_counter()
                lim_B = cf._build_phase_limits(gas_B)
                t_B = _time.perf_counter() - t0
                cf._build_phase_limits(gas_B)     # memoized: no 2nd warning
            t0 = _time.perf_counter()
            lim_srk = cf._build_phase_limits(gas_A_srk)
            t_srk = _time.perf_counter() - t0
            disk = cf._read_phase_limits_file()
            backend_A = disk[cf._phase_limits_key(gas_A)]["backend"]
            backend_srk = disk[cf._phase_limits_key(gas_A_srk)]["backend"]
        finally:
            if saved_env is None:
                os.environ.pop("HYDRAULICS_CACHE_DIR", None)
            else:
                os.environ["HYDRAULICS_CACHE_DIR"] = saved_env
            cf._PHASE_LIMITS_CACHE.clear()
            cf._PHASE_LIMITS_CACHE.update(saved_memo)
            cf._DEW_TABLES.clear()
            cf._DEW_TABLES.update(saved_tables)
    water_warnings = [w for w in caught if issubclass(w.category, UserWarning)
                      and "Water in the mixture" in str(w.message)]
    print(f"[phase-limits-hang-guard] gas A {t_A:.1f} s ({backend_A}), "
          f"limits = {lim_A}; gas B (water) {t_B:.1f} s, limits = {lim_B}, "
          f"{len(water_warnings)} warning(s); gas A on SRK {t_srk:.1f} s "
          f"({backend_srk}), T_cric = {lim_srk[0]:.2f} K")
    assert t_A < 20.0 and t_B < 20.0 and t_srk < 20.0
    assert lim_A[0] is not None and abs(lim_A[0] - 223.0) < 3.0
    assert lim_A[2] is None and lim_A[3] is None
    assert backend_A == "PR"          # HEOS timed out, PR fallback
    assert lim_B == (None, None, None, None)
    assert len(water_warnings) == 1
    assert backend_srk == "SRK" and abs(lim_srk[0] - lim_A[0]) > 0.3


def _test_viscosity_after_two_phase_state():
    """One two-phase state must not switch a HEOS gas to the LGE viscosity
    for the rest of the session.  Since CoolProp 8.1.0 viscosity() raises
    on two-phase states, and _viscosity_or_LGE remembers a first failure."""
    import CoolProp.CoolProp as CP
    import composition
    import compressible_flow as cf

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.03, y_n_Butane=0.02,
        eos="HEOS",
    )
    saved = dict(cf._VISCOSITY_SUPPORTED)
    try:
        cf._VISCOSITY_SUPPORTED.clear()
        AS.update(CP.PT_INPUTS, 3.0e6, 220.0)
        assert AS.phase() == CP.iphase_twophase
        mu_2ph = cf._viscosity_or_LGE(AS, AS.T(), AS.rhomass())

        AS.update(CP.PT_INPUTS, 5.0e6, 300.0)
        mu_gas = cf._viscosity_or_LGE(AS, AS.T(), AS.rhomass())
    finally:
        cf._VISCOSITY_SUPPORTED.clear()
        cf._VISCOSITY_SUPPORTED.update(saved)
    mu_lge = cf.viscosity_LGE(300.0, AS.molar_mass() * 1000.0, AS.rhomass())
    print(f"[viscosity-two-phase] two-phase state {mu_2ph:.4g} Pa*s (LGE); "
          f"gas state {mu_gas:.5g} Pa*s (LGE would give {mu_lge:.5g})")
    assert mu_2ph > 0.0
    assert mu_gas == AS.viscosity() and mu_gas != mu_lge


def _test_network_viscosity_choice():
    """Compressible_Network.solve(viscosity=...): "auto" picks LGE for a
    hydrocarbon mixture and CoolProp's viscosity for anything else, both
    can be forced, the two answers are close, and the setting does not leak
    out of the solve."""
    import CoolProp.CoolProp as CP
    import composition
    import compressible_flow as cf
    from compressible_flow import Line_Segment

    def solve(AS, **kwargs):
        net = Compressible_Network()
        net.add_node("in", P=6.0e6, T=300.0)
        net.add_node("out", P=5.5e6)
        net.add_edge("pipe", "in", "out", Line_Segment(
            roughness=ureg.Quantity(0.00015, "ft"),
            id_val=ureg.Quantity(6.065, "inch"),
            length=ureg.Quantity(5000.0, "ft"), elevation_change=0.0))
        result = net.solve(AS, **kwargs)
        assert result["converged"]
        assert cf._VISCOSITY_MODEL == "coolprop"
        return result["mdot_kgs"]["pipe"], result["solve_stats"]["viscosity"]

    gas = dict(y_Methane=0.9, y_Ethane=0.07, y_Propane=0.03)
    AS = composition.define_composition(**gas)
    m_auto, used_auto = solve(AS)
    m_lge, used_lge = solve(AS, viscosity="LGE")
    m_cp, used_cp = solve(AS, viscosity="coolprop")
    assert (used_auto, used_lge, used_cp) == ("LGE", "LGE", "coolprop")
    assert m_auto == m_lge and m_lge != m_cp
    assert abs(m_lge / m_cp - 1.0) < 2e-3

    air = composition.define_composition(y_Nitrogen=0.79, y_Oxygen=0.21)
    assert solve(air)[1] == "coolprop"
    assert solve(CP.AbstractState("HEOS", "Methane"))[1] == "coolprop"
    try:
        solve(AS, viscosity="nonsense")
    except ValueError:
        pass
    else:
        raise AssertionError("a bad viscosity name was accepted")
    print(f"[network-viscosity] LGE {m_lge:.5f} kg/s, CoolProp {m_cp:.5f} kg/s "
          f"({m_lge / m_cp - 1.0:+.3%}); air and pure methane use CoolProp")


def _test_failed_hinted_flash():
    """A phase-hinted flash that CoolProp cannot solve raises RuntimeError,
    which the solvers catch, not CoolProp's ValueError."""
    import composition
    from compressible_flow import _build_phase_limits, _safe_update_PT

    AS = composition.define_composition(
        y_Methane=0.95, y_Ethane=0.05, eos="GERG2008")
    limits = _build_phase_limits(AS)
    assert limits[0] is not None
    try:
        _safe_update_PT(AS, 1.0e6, 800.0, *limits)   # GERG2008 stops at 700 K
    except RuntimeError as exc:
        assert "phase hint" in str(exc)
    else:
        raise AssertionError("a GERG2008 state at 800 K was accepted")
    _safe_update_PT(AS, 1.0e6, 300.0, *limits)       # AS still usable
    print("[failed-hinted-flash] GERG2008 at 800 K raises RuntimeError")


def _test_gerg2008():
    """GERG2008 states work end to end: names any backend accepts, an
    envelope traced on GERG2008, conductivity from the HEOS scratch state,
    and a network answer close to HEOS's (both with LGE viscosity)."""
    import composition
    import compressible_flow as cf
    import vessel_heat
    from compressible_flow import Line_Segment

    gas = dict(y_Methane=0.9, y_Ethane=0.05, y_Propane=0.03, y_n_Butane=0.02)
    mdot = {}
    for eos in ("HEOS", "GERG2008"):
        AS = composition.define_composition(**gas, eos=eos)
        assert composition.component_names(AS) == [
            "Methane", "Ethane", "n-Propane", "n-Butane"]
        net = Compressible_Network()
        net.add_node("in", P=6.0e6, T=300.0)
        net.add_node("out", P=5.5e6)
        net.add_edge("pipe", "in", "out", Line_Segment(
            roughness=ureg.Quantity(0.00015, "ft"),
            id_val=ureg.Quantity(6.065, "inch"),
            length=ureg.Quantity(5000.0, "ft"), elevation_change=0.0))
        result = net.solve(AS, viscosity="LGE")
        assert result["converged"]
        mdot[eos] = result["mdot_kgs"]["pipe"]
        _safe_update_PT(AS, 5.0e6, 300.0, *_build_phase_limits(AS))
        k = vessel_heat._conductivity(AS)
        assert 0.03 < k < 0.05
    assert cf._trace_order(AS) == ("GERG2008", "PR")
    T_cric = _build_phase_limits(AS)[0]
    assert abs(T_cric - 260.5) < 1.0
    assert abs(mdot["GERG2008"] / mdot["HEOS"] - 1.0) < 1e-3
    print(f"[gerg2008] T_cric = {T_cric:.2f} K; mdot {mdot['GERG2008']:.5f} "
          f"vs HEOS {mdot['HEOS']:.5f} kg/s; k = {k:.4f} W/m/K")


def _test_phase_hint_below_cricondentherm():
    """Below the cricondentherm _safe_update_PT classifies every state from
    the traced envelope instead of leaving CoolProp to search for the
    phase: gas below the dew curve and dense/liquid above the bubble /
    upper dew curve get a phase hint (same root as an unhinted flash), and
    states inside the envelope are refused at once.  An unhinted PR flash
    near the bubble branch used to take ~9 s and hung a network solve."""
    import time as _time
    import CoolProp.CoolProp as CP
    import composition
    from compressible_flow import (
        _build_phase_limits, _dew_bounds, _safe_update_PT, _ENVELOPE_MARGIN,
    )

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.02,
        y_n_Butane=0.01, y_CarbonDioxide=0.02, eos="PR",
    )
    limits = _build_phase_limits(AS)
    T_cric, P_bar = limits[0], limits[1]

    # Gas side: hinted flash reproduces the unhinted root.
    T = 0.85 * T_cric
    P_low, P_high = _dew_bounds(AS, T)
    P_gas = 0.5 * P_low
    AS.update(CP.PT_INPUTS, P_gas, T)
    rho_plain = AS.rhomass()
    _safe_update_PT(AS, P_gas, T, *limits)
    assert AS.phase() == CP.iphase_gas
    assert abs(AS.rhomass() - rho_plain) <= 1e-9 * rho_plain

    # Inside the envelope (and inside the margin band): refused at once.
    for P_in in (math.sqrt(P_low * P_high),
                 P_low * (1.0 + 0.5 * _ENVELOPE_MARGIN)):
        t0 = _time.perf_counter()
        try:
            _safe_update_PT(AS, P_in, T, *limits)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"state {P_in:.4g} Pa / {T:.1f} K inside "
                                 f"the envelope was not refused")
        assert _time.perf_counter() - t0 < 0.1

    # ...except during network iterations, which get the metastable gas
    # root there so trial steps can pass through the dome smoothly.
    with _metastable_gas_inside_envelope():
        t0 = _time.perf_counter()
        _safe_update_PT(AS, 1.5 * P_low, T, *limits)
        assert AS.phase() == CP.iphase_gas
        assert _time.perf_counter() - t0 < 0.1
    assert _inside_envelope(AS, 1.5 * P_low, T)

    # Dense / liquid side of a cold isotherm: hinted, fast, liquid density.
    # 0.8 * T_cric (~196 K): this PR gas's envelope is traced on PR, whose
    # bubble branch stops at ~184 K; colder than that the bubble pressure is
    # unknown and dense states are refused rather than liquid-hinted
    # (_dew_table, improvements.md item 40).
    T_cold = 0.8 * T_cric
    _P_lo_cold, P_bubble = _dew_bounds(AS, T_cold)
    P_liq = min(2.0 * P_bubble, 0.9 * P_bar)
    t0 = _time.perf_counter()
    _safe_update_PT(AS, P_liq, T_cold, *limits)
    t_liq = _time.perf_counter() - t0
    assert AS.rhomass() > 200.0 and t_liq < 0.1

    # No state on a coarse trial-state grid falls through to a slow
    # unhinted flash.
    worst = 0.0
    for T_g in range(80, 320, 10):
        for P_g in (1e4, 1e5, 3e5, 1e6, 3e6, 6e6, 9e6):
            t0 = _time.perf_counter()
            try:
                _safe_update_PT(AS, P_g, float(T_g), *limits)
            except RuntimeError:
                pass
            worst = max(worst, _time.perf_counter() - t0)
    print(f"[phase-hint] T_cric={T_cric:.1f} K; at {T:.1f} K envelope spans "
          f"{P_low:.4g}-{P_high:.4g} Pa; liquid flash {t_liq*1e3:.2f} ms; "
          f"worst grid flash {worst*1e3:.2f} ms")
    assert worst < 0.5


def _test_inverse_orifice_below_cricondentherm():
    """Single-edge network with an Orifice between two P-spec nodes, for a
    rich gas that is colder than its cricondentherm but below its dew
    pressure (dry gas): 3 bar, 15 K under a ~307 K cricondentherm.

    The orifice inverse solve needs choked_mass_flux, whose entropy
    root-search used to be floored at the cricondentherm and so raised
    TwoPhaseIsentropeError for every such gas; the floor is now the top of
    the envelope at the pressure in question.  Recovers the mdot of a
    direct forward Orifice.dP_dT call.
    """
    from compressible_flow import Orifice
    import composition

    AS = composition.define_composition(
        y_Methane=0.78, y_Ethane=0.10, y_Propane=0.07, y_n_Butane=0.03,
        y_n_Pentane=0.02, eos="PR",
    )
    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)

    P_vessel_Pa = 3.0e5
    T_vessel    = T_cric - 15.0

    orifice = Orifice(Di=0.05, Do=0.02, Cd_override=0.62, name="ORF-cold")
    A_pipe  = math.pi * orifice.Di_si ** 2 / 4.0

    # Forward ground truth, as in _test_inverse_single_relief_valve.
    mdot_ref = 0.05
    _safe_update_PT(AS, P_vessel_Pa, T_vessel, T_cric, P_bar, T_c, P_c)
    fs_ref = FlowState(
        AS, mdot=mdot_ref, A=A_pipe, z=0.0,
        T_cricondentherm=T_cric, P_cricondenbar=P_bar,
        T_critical=T_c, P_critical=P_c,
    )
    orifice.dP_dT(fs_ref)
    P_target = fs_ref.P

    net = Compressible_Network()
    net.add_node("vessel", P=P_vessel_Pa, T=T_vessel)
    net.add_node("vent",   P=P_target)
    net.add_edge("orifice", "vessel", "vent", orifice)

    result = net.solve(AS, mdot_init_kgs=0.02)
    assert result["converged"]

    mdot_solved = result["mdot_kgs"]["orifice"]
    rel_err = abs(mdot_solved - mdot_ref) / mdot_ref
    print(f"[inv-orifice-cold]  T_cric = {T_cric:.1f} K, vessel "
          f"{P_vessel_Pa/1e5:.1f} bar / {T_vessel:.1f} K, vent "
          f"{P_target/1e5:.4f} bar")
    print(f"[inv-orifice-cold]  ground-truth mdot = {mdot_ref:.6f} kg/s, "
          f"network solve = {mdot_solved:.6f} kg/s, rel err = {rel_err:.2e}")
    assert rel_err < 1e-4


def _test_generic_fitting():
    """Generic Fitting (fitting_correlations registry), compressible.

    1. Equivalence: Fitting reproduces compressible Valve and
       Contraction_Expansion outlet (P, T) exactly, forward and through
       _reversed_component (same kernel, compressible_changing_area_K).
       Bend uses compressible_K's linearized fast path, so it agrees to
       ~1e-4 of the dP rather than exactly.
    2. Inverse: dmdot_dT(P_out(dP_dT)) recovers mdot (Re-dependent and
       Re-independent correlations).
    3. Diverging gas tee as two leg fittings beside a lossless junction,
       outlet flows fixed so the solved split equals the assumed one.
       Each leg's reported outlet state equals a direct dP_dT walk from
       the solved junction state.
    4. save()/load() round trip reproduces the solve.
    """
    import os
    import tempfile
    import fluids.fittings as ff
    import composition
    from compressible_flow import (
        Bend, Contraction_Expansion, Fitting, Line_Segment, Valve,
        _viscosity_or_LGE,
    )

    AS = composition.define_composition(
        y_Methane=0.9, y_Ethane=0.05, y_Propane=0.02,
        y_n_Butane=0.01, y_CarbonDioxide=0.02, eos="PR",
    )
    limits = _build_phase_limits(AS)
    T_cric, P_bar, T_c, P_c = limits
    P_in = ureg.Quantity(500.0, "psi").to("Pa").magnitude
    T_in = 300.0

    def inlet_fs(A, mdot):
        _safe_update_PT(AS, P_in, T_in, *limits)
        return FlowState(AS, mdot, A=A, z=0.0,
                         T_cricondentherm=T_cric, P_cricondenbar=P_bar,
                         T_critical=T_c, P_critical=P_c)

    def walk(comp, mdot=2.0):
        fs = inlet_fs(comp.inlet_area_si, mdot)
        comp.dP_dT(fs)
        return fs.P, fs.T

    # --- 1. equivalence --------------------------------------------------------
    D1, D2 = 0.0650, 0.0779
    pairs = [
        (Fitting("K_gate_valve_Crane", {"D1": D1, "D2": D2, "angle": 20}),
         Valve(Di=D2, K=ff.K_gate_valve_Crane(D1=D1, D2=D2, angle=20)), 1e-12),
        (Fitting("contraction_sharp", {"Di1": D2, "Di2": D1}),
         Contraction_Expansion(Di_US=D2, Di_DS=D1), 1e-12),
        (Fitting("diffuser_sharp", {"Di1": D1, "Di2": D2}),
         Contraction_Expansion(Di_US=D1, Di_DS=D2), 1e-12),
        (Fitting("bend_rounded", {"Di": D2, "angle": 90, "bend_diameters": 1.5,
                                  "roughness": 4.5e-5}),
         Bend(Di=D2, ang_deg=90, bend_dias=1.5, roughness=4.5e-5), 1e-3),
    ]
    for fit, ref, tol in pairs:
        for label, a, b in (
            ("fwd", fit, ref),
            ("rev", _reversed_component(fit), _reversed_component(ref)),
        ):
            (Pa, Ta), (Pb, Tb) = walk(a), walk(b)
            rel = abs(Pa - Pb) / abs(Pb - P_in)
            print(f"[c-fitting-equiv]  {fit.correlation:20s} {label}: "
                  f"dP {Pa - P_in:+9.2f} vs {Pb - P_in:+9.2f} Pa "
                  f"(rel {rel:.1e}, dT {Ta - Tb:+.1e} K)")
            assert rel < tol and abs(Ta - Tb) < 1e-3

    # --- 2. inverse round trip ---------------------------------------------------
    for fit in (pairs[0][0], pairs[1][0], pairs[3][0]):
        P_out, _ = walk(fit, mdot=2.0)
        fs = inlet_fs(fit.inlet_area_si, 0.0)
        fit.dmdot_dT(fs, P_out)
        rel = abs(fs.mdot - 2.0) / 2.0
        print(f"[c-fitting-dmdot]  {fit.correlation:20s} rel err {rel:.1e}")
        assert rel < 1e-5

    # --- 2b. Hooper2K: inch units, and zero flow ------------------------------
    # K the Fitting applied must be the direct fluids value at the inlet Re
    # with Di converted to inches.
    ell = "Elbow, 90°, Standard (R/D = 1), Screwed"
    hk = Fitting("Hooper2K", {"Di": D2, "name": ell})
    fs = inlet_fs(hk.inlet_area_si, 2.0)
    mu = _viscosity_or_LGE(fs.AS, fs.T, fs.rho)
    hk.dP_dT(fs, mu=mu)
    K_direct = ff.Hooper2K(Di=D2 / 0.0254, Re=hk.reynolds(2.0, mu), name=ell)
    print(f"[c-fitting-2K]  Hooper2K K_raw={hk.K_raw_last:.6f}, "
          f"direct {K_direct:.6f}")
    assert abs(hk.K_raw_last - K_direct) < 1e-12

    # mdot = 0: the K1/Re term must not divide by zero and the state must
    # not change (walk_edge does not catch ZeroDivisionError).
    fs0 = inlet_fs(hk.inlet_area_si, 0.0)
    hk.dP_dT(fs0)
    print(f"[c-fitting-2K]  zero-flow dP_dT: dP = {fs0.P - P_in:.3g} Pa")
    assert fs0.P == P_in and fs0.T == T_in

    # --- 3. diverging tee --------------------------------------------------------
    D_run, D_br = ureg.Quantity(4.026, "inch"), ureg.Quantity(3.068, "inch")
    m_run, m_br = 1.0, 1.5
    f_branch = m_br / (m_run + m_br)              # 0.6: both leg K > 0
    tee_run = Fitting("K_run_diverging_Crane",
                      {"D_run": D_run, "D_branch": D_br},
                      branch_fraction=f_branch, name="tee-run")
    tee_br  = Fitting("K_branch_diverging_Crane",
                      {"D_run": D_run, "D_branch": D_br},
                      branch_fraction=f_branch, name="tee-branch")

    def pipe(D, L_ft, name):
        return Line_Segment(roughness=ureg.Quantity(0.00015, "ft"), id_val=D,
                            length=ureg.Quantity(L_ft, "ft"),
                            elevation_change=ureg.Quantity(0.0, "ft"),
                            name=name)

    net = Compressible_Network()
    net.add_node("IN",    P=P_in, T=T_in)
    net.add_node("J",     diameter=D_run)
    net.add_node("OUT_R", Q_ext=-m_run)
    net.add_node("OUT_B", Q_ext=-m_br)
    net.add_edge("header", "IN", "J",    [pipe(D_run, 500.0, "hdr")])
    net.add_edge("run",    "J", "OUT_R", [tee_run, pipe(D_run, 1000.0, "p-run")])
    net.add_edge("branch", "J", "OUT_B", [tee_br,  pipe(D_br,  1000.0, "p-br")])
    _safe_update_PT(AS, P_in, T_in, *limits)
    res = net.solve(AS)
    assert res["converged"]

    P_J, T_J = res["P_Pa"]["J"], res["T_K"]["J"]
    A_run = math.pi * D_run.to("m").magnitude ** 2 / 4.0
    for comp, edge, mdot in ((tee_run, "run", m_run), (tee_br, "branch", m_br)):
        _safe_update_PT(AS, P_J, T_J, *limits)
        fs = FlowState(AS, mdot, A=A_run, z=0.0,
                       T_cricondentherm=T_cric, P_cricondenbar=P_bar,
                       T_critical=T_c, P_critical=P_c)
        comp.dP_dT(fs)
        P_net, T_net = res["component_outlet_PT"][edge][0]
        print(f"[c-fitting-tee]  {comp.name:10s} K_raw={comp.K_raw_last:+.4f}  "
              f"dP {P_net - P_J:+9.2f} Pa (direct {fs.P - P_J:+9.2f}), "
              f"dT {T_net - T_J:+.3f} K")
        assert abs(P_net - fs.P) < 1e-3 and abs(T_net - fs.T) < 1e-6

    # --- 4. persistence ----------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "gas_tee.hydnet.json")
        net.save(path)
        net2 = Compressible_Network.load(path)
    _safe_update_PT(AS, P_in, T_in, *limits)
    res2 = net2.solve(AS)
    errP = abs(res2["P_Pa"]["J"] - P_J)
    print(f"[c-fitting-tee]  save/load round trip: junction P err {errP:.1e} Pa")
    assert errP < 1e-3


if __name__ == "__main__":
    _test_generic_fitting()
    print()
    _test_single_segment_forward()
    print()
    _test_parallel_two_branches()
    print()
    _test_mixing_junction()
    print()
    _test_orifice_subsonic()
    print()
    _test_orifice_choke()
    print()
    _test_inverse_single_relief_valve()
    print()
    _test_inverse_multi_component_choke()
    print()
    _test_check_valve_forward()
    print()
    _test_check_valve_sealed()
    print()
    _test_check_valve_junction_sealed()
    print()
    _test_inverse_relief_from_junction()
    print()
    _test_inverse_connector_to_pspec()
    print()
    _test_downhill_injection_well()
    print()
    _test_looped_gathering_defaults()
    print()
    _test_continuation_always()
    print()
    _test_phase_limits_disk_cache()
    _test_dew_table_branches()
    _test_phase_limits_hang_guard()
    print()
    _test_viscosity_after_two_phase_state()
    _test_network_viscosity_choice()
    _test_failed_hinted_flash()
    _test_gerg2008()
    print()
    _test_phase_hint_below_cricondentherm()
    print()
    _test_inverse_orifice_below_cricondentherm()
