"""fitting_correlations.py

Registry of K-factor correlations for the generic ``Fitting`` component
(component_classes.Base_Fitting -> incompressible.Fitting /
compressible_flow.Fitting).

Why a registry instead of calling fluids.fittings functions by name
-------------------------------------------------------------------
The fluids correlations are not interchangeable.  The function signature
alone does not say:

  * which velocity head K is referenced to.  Crane valves use the pipe
    diameter ``D2``; ``contraction_*`` use the downstream ("following")
    pipe; ``diffuser_*`` use the upstream (smaller) pipe; Crane tees use
    the *combined* stream in ``D_run``.
  * which unit a length is in.  ``Hooper2K`` wants ``Di`` in inches,
    ``Darby3K`` wants ``Di`` in meters.
  * which diameter the Reynolds number belongs to, and which correlation
    describes the same hardware with the flow reversed (a sharp
    contraction run backwards is a sharp expansion).

Each ``KCorrelation`` entry records that metadata once.  ``evaluate_K``
is the single place a raw correlation K is re-referenced to the fitting's
own inlet velocity head, which is the convention every other component in
this repo uses (incompressible ``dP_loss = -K * rho * v_in^2 / 2``;
``compressible_changing_area_K`` takes K referenced to inlet).

Reference-head conversion
-------------------------
A loss written against some reference velocity head,

    dP_loss = K_raw * rho * v_ref^2 / 2,

is the same loss written against the inlet head when

    K_in * v_in^2 = K_raw * v_ref^2.

With v = Q / A and A proportional to D^2:

    K_in = K_raw * (Q_ref / Q_in)^2 * (D_in / D_ref)^4

For an ordinary fitting Q_ref = Q_in.  For one leg of a tee the reference
stream is the combined flow, so with f = Q_branch / Q_combined:

    branch leg :  Q_ref / Q_in = 1 / f
    run leg    :  Q_ref / Q_in = 1 / (1 - f)

The fluids tee functions only use the ratio Q_branch / (Q_run + Q_branch),
so they are called with Q_run = 1 - f and Q_branch = f.

Source for all correlations: the fluids library documentation,
https://fluids.readthedocs.io/fluids.fittings.html (each function's
"Returns" section states its reference diameter).

Extending
---------
``register_correlation(name, KCorrelation(...))`` adds an entry.  ``func``
may be any callable returning a float K, not only a fluids function.
Check-valve correlations are deliberately *not* registered: a generic
Fitting never seals, so use ``CheckValve`` for anything that must block
reverse flow.
"""

import inspect
from dataclasses import dataclass
from typing import Callable

import fluids.fittings as ff

_INCH_M = 0.0254

# Arguments the Fitting supplies itself; never taken from the user's params.
_INJECTED_ARGS = ("Re", "Q_run", "Q_branch")


@dataclass(frozen=True)
class KCorrelation:
    """Metadata for one K-factor correlation.

    Attributes:
        func         : callable returning K.  Called with keyword arguments
                       only: the user's params (SI, except ``inch_lengths``),
                       plus ``Re`` and/or ``Q_run``/``Q_branch`` when this
                       entry asks for them.
        D_in, D_out  : param names holding the fitting's inlet / outlet
                       pipe diameter.  They set the inlet/outlet flow areas
                       that the network uses for area matching.
        D_ref        : param name of the diameter whose velocity head the
                       correlation's K is referenced to.
        lengths      : param names that are lengths.  Accepted as pint
                       Quantities or SI floats [m] and stored in meters.
                       Must include D_in, D_out, D_ref and Re_D.
        inch_lengths : subset of ``lengths`` that ``func`` expects in inches.
        Re_D         : param name of the diameter the Reynolds number is
                       evaluated at, or None if the correlation does not
                       take Re.
        split_leg    : None, "run" or "branch".  Set for tee correlations,
                       which need the component's ``branch_fraction``.
        area_change  : None, "contraction" (needs D_in > D_out) or
                       "expansion" (needs D_in < D_out).
        methods      : valid ``method=`` strings, or None if the
                       correlation has no method argument (or none needs
                       checking).  Used to validate input and to drop a
                       method the ``reverse`` counterpart does not support.
        reverse      : name of the registry entry describing the same
                       hardware with the flow reversed, or None if the
                       fitting is symmetric.
        swap         : pairs of param names exchanged when building the
                       reversed fitting (e.g. ``(("Di1", "Di2"),)``).
        description  : one-line human description.
    """

    func: Callable[..., float]
    D_in: str
    D_out: str
    D_ref: str
    lengths: tuple = ()
    inch_lengths: tuple = ()
    Re_D: str | None = None
    split_leg: str | None = None
    area_change: str | None = None
    methods: tuple | None = None
    reverse: str | None = None
    swap: tuple = ()
    description: str = ""

    @property
    def uses_Re(self):
        return self.Re_D is not None


CORRELATIONS: dict[str, KCorrelation] = {}


def register_correlation(name, entry):
    """Add (or replace) a registry entry after checking its metadata is
    self-consistent.

    Args:
        name  : str.  Name used in ``Fitting(correlation=name, ...)`` and
                stored in save files.
        entry : KCorrelation.
    """
    if not isinstance(entry, KCorrelation):
        raise TypeError("register_correlation: entry must be a KCorrelation.")
    needed = {entry.D_in, entry.D_out, entry.D_ref}
    if entry.Re_D is not None:
        needed.add(entry.Re_D)
    missing = needed - set(entry.lengths)
    if missing:
        raise ValueError(
            f"register_correlation({name!r}): {sorted(missing)} must be "
            f"listed in `lengths`."
        )
    swap_names = {n for pair in entry.swap for n in pair}
    if not swap_names <= set(entry.lengths):
        raise ValueError(
            f"register_correlation({name!r}): swap names "
            f"{sorted(swap_names - set(entry.lengths))} must be listed in "
            f"`lengths`."
        )
    if not set(entry.inch_lengths) <= set(entry.lengths):
        raise ValueError(
            f"register_correlation({name!r}): inch_lengths must be a "
            f"subset of lengths."
        )
    if entry.split_leg not in (None, "run", "branch"):
        raise ValueError(
            f"register_correlation({name!r}): split_leg must be None, "
            f"'run' or 'branch' (got {entry.split_leg!r})."
        )
    if entry.area_change not in (None, "contraction", "expansion"):
        raise ValueError(
            f"register_correlation({name!r}): area_change must be None, "
            f"'contraction' or 'expansion' (got {entry.area_change!r})."
        )
    CORRELATIONS[name] = entry


def get_correlation(name):
    """Return the registry entry for ``name`` or raise a helpful KeyError."""
    try:
        return CORRELATIONS[name]
    except KeyError:
        raise KeyError(
            f"Unknown K correlation {name!r}.  Registered correlations: "
            f"{', '.join(sorted(CORRELATIONS))}.  Use "
            f"fitting_correlations.register_correlation() to add one."
        ) from None


def correlation_arguments(entry):
    """Return (required, accepted) user-param names for a registry entry.

    ``accepted`` is every keyword ``func`` takes, minus the arguments the
    Fitting injects itself (Re, Q_run, Q_branch).  ``required`` is the
    accepted arguments without a default, plus the D_in / D_out / D_ref
    diameters (always needed to size the flow areas, even where the fluids
    function makes them optional).
    """
    sig = inspect.signature(entry.func)
    accepted = set()
    required = set()
    for p in sig.parameters.values():
        if p.name in _INJECTED_ARGS:
            continue
        accepted.add(p.name)
        if p.default is inspect.Parameter.empty:
            required.add(p.name)
    required |= {entry.D_in, entry.D_out, entry.D_ref}
    return required, accepted


def evaluate_K(name, params_si, Re=None, branch_fraction=None):
    """Evaluate a registered correlation and re-reference K to the inlet.

    Args:
        name            : registry name.
        params_si       : dict of the correlation's keyword arguments, with
                          every length in meters.
        Re              : Reynolds number at the entry's ``Re_D`` diameter.
                          Required when the entry uses Re; ignored otherwise.
        branch_fraction : Q_branch / Q_combined in (0, 1).  Required for
                          tee entries; ignored otherwise.

    Returns:
        (K_in, K_raw) : K referenced to the fitting's inlet velocity head
                        (may be negative for some tee legs; the caller
                        decides how to treat that), and the correlation's
                        own K as returned by ``func``.
    """
    entry = get_correlation(name)

    kwargs = {}
    for key, val in params_si.items():
        kwargs[key] = val / _INCH_M if key in entry.inch_lengths else val

    if entry.uses_Re:
        if Re is None:
            raise ValueError(f"evaluate_K({name!r}): this correlation needs Re.")
        kwargs["Re"] = Re

    flow_ratio = 1.0          # Q_ref / Q_in
    if entry.split_leg is not None:
        f = branch_fraction
        kwargs["Q_run"]    = 1.0 - f
        kwargs["Q_branch"] = f
        flow_ratio = 1.0 / f if entry.split_leg == "branch" else 1.0 / (1.0 - f)

    K_raw = float(entry.func(**kwargs))
    D_in  = params_si[entry.D_in]
    D_ref = params_si[entry.D_ref]
    K_in  = K_raw * flow_ratio ** 2 * (D_in / D_ref) ** 4
    return K_in, K_raw


# ---------------------------------------------------------------------------
# Built-in entries
# ---------------------------------------------------------------------------

# Crane valves: K referenced to the pipe ID (D2, or D for single-diameter
# valves).  fd is left to fluids' default, the Crane fully turbulent
# friction factor for that pipe size, so K is Re-independent.  Valves with
# a reduced seat (D1 < D2) are treated as symmetric under flow reversal.
for _name, _desc in (
    ("K_gate_valve_Crane",  "Gate valve (Crane); D1 seat, D2 pipe, angle = reducer angle"),
    ("K_globe_valve_Crane", "Globe valve (Crane); D1 seat, D2 pipe"),
    ("K_ball_valve_Crane",  "Ball valve (Crane); D1 seat, D2 pipe, angle = reducer angle"),
    ("K_plug_valve_Crane",  "Plug valve (Crane); D1 port, D2 pipe, angle, style 0-2"),
    ("K_angle_valve_Crane", "Angle valve (Crane); D1 seat, D2 pipe, style 0-2"),
):
    register_correlation(_name, KCorrelation(
        func=getattr(ff, _name), D_in="D2", D_out="D2", D_ref="D2",
        lengths=("D1", "D2"), description=_desc,
    ))

for _name, _desc in (
    ("K_butterfly_valve_Crane", "Butterfly valve (Crane); D pipe, style 0-2"),
    ("K_diaphragm_valve_Crane", "Diaphragm valve (Crane); D pipe, style 0 weir / 1 straight"),
):
    register_correlation(_name, KCorrelation(
        func=getattr(ff, _name), D_in="D", D_out="D", D_ref="D",
        lengths=("D",), description=_desc,
    ))

# Bends: Re-dependent, referenced to the pipe ID.
register_correlation("bend_rounded", KCorrelation(
    func=ff.bend_rounded, D_in="Di", D_out="Di", D_ref="Di",
    lengths=("Di", "rc", "roughness", "L_unimpeded"), Re_D="Di",
    methods=("Rennels", "Crane", "Crane standard", "Miller", "Ito", "Swamee"),
    description="Rounded bend; angle [deg], bend_diameters or rc",
))
register_correlation("bend_miter", KCorrelation(
    func=ff.bend_miter, D_in="Di", D_out="Di", D_ref="Di",
    lengths=("Di", "roughness", "L_unimpeded"), Re_D="Di",
    methods=("Rennels", "Crane", "Miller", "Blevins"),
    description="Single-joint miter bend; angle [deg]",
))

# Area changes.  Contractions are referenced to the downstream pipe,
# diffusers to the upstream (smaller) pipe.  Re and roughness belong to
# the upstream ("original") pipe in all four.  Each runs backwards as its
# counterpart with Di1 and Di2 exchanged.
_DI_SWAP = (("Di1", "Di2"),)
register_correlation("contraction_sharp", KCorrelation(
    func=ff.contraction_sharp, D_in="Di1", D_out="Di2", D_ref="Di2",
    lengths=("Di1", "Di2", "roughness"), Re_D="Di1",
    area_change="contraction", methods=("Rennels", "Hooper", "Crane"),
    reverse="diffuser_sharp", swap=_DI_SWAP,
    description="Sharp-edged contraction Di1 -> Di2",
))
register_correlation("diffuser_sharp", KCorrelation(
    func=ff.diffuser_sharp, D_in="Di1", D_out="Di2", D_ref="Di1",
    lengths=("Di1", "Di2", "roughness"), Re_D="Di1",
    area_change="expansion", methods=("Rennels", "Hooper"),
    reverse="contraction_sharp", swap=_DI_SWAP,
    description="Sudden expansion Di1 -> Di2",
))
register_correlation("contraction_conical", KCorrelation(
    func=ff.contraction_conical, D_in="Di1", D_out="Di2", D_ref="Di2",
    lengths=("Di1", "Di2", "l", "roughness"), Re_D="Di1",
    area_change="contraction",
    methods=("Rennels", "Hooper", "Crane", "Swamee", "Idelchik",
             "Blevins", "Miller"),
    reverse="diffuser_conical", swap=_DI_SWAP,
    description="Conical contraction Di1 -> Di2; give l or angle [deg]",
))
register_correlation("diffuser_conical", KCorrelation(
    func=ff.diffuser_conical, D_in="Di1", D_out="Di2", D_ref="Di1",
    lengths=("Di1", "Di2", "l", "roughness"), Re_D="Di1",
    area_change="expansion",
    methods=("Rennels", "Hooper", "Crane", "Swamee", "Idelchik", "Miller"),
    reverse="contraction_conical", swap=_DI_SWAP,
    description="Conical diffuser Di1 -> Di2; give l or angle [deg]",
))

# Crane tees and wyes.  K is referenced to the combined stream in D_run.
# A branch-leg fitting sits on the branch pipe (D_branch); a run-leg
# fitting sits on the run pipe (D_run).  Reversing the flow through one leg
# turns a diverging tee into a converging one (and vice versa) with the
# same split fraction.
for _leg, _ptype in (("branch", "D_branch"), ("run", "D_run")):
    for _mode, _other in (("converging", "diverging"), ("diverging", "converging")):
        register_correlation(f"K_{_leg}_{_mode}_Crane", KCorrelation(
            func=getattr(ff, f"K_{_leg}_{_mode}_Crane"),
            D_in=_ptype, D_out=_ptype, D_ref="D_run",
            lengths=("D_run", "D_branch"), split_leg=_leg,
            reverse=f"K_{_leg}_{_other}_Crane",
            description=(
                f"Tee/wye {_leg} leg, {_mode} flow (Crane); angle [deg], "
                f"needs branch_fraction"
            ),
        ))

# Two- and three-K methods: Re-dependent, look fittings up by `name`.
register_correlation("Hooper2K", KCorrelation(
    func=ff.Hooper2K, D_in="Di", D_out="Di", D_ref="Di",
    lengths=("Di",), inch_lengths=("Di",), Re_D="Di",
    description="Hooper 2-K method; `name` from fluids' Hooper table or K1/Kinfty",
))
register_correlation("Darby3K", KCorrelation(
    func=ff.Darby3K, D_in="Di", D_out="Di", D_ref="Di",
    lengths=("Di",), Re_D="Di",
    description="Darby 3-K method; `name` from fluids' Darby table or K1/Ki/Kd",
))

del _name, _desc, _leg, _ptype, _mode, _other
