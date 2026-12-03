"""Heat-transfer coefficients for the gas inside a pressure vessel.

Used by transient.py for the gas <-> wall exchange during blowdown and
filling.  Pure functions of an AbstractState already at the bulk gas state;
nothing here mutates that state.

Natural convection
------------------
Measurements inside vessels being discharged agree with ordinary natural-
convection correlations (Nu as a function of Ra only); adding a Reynolds
number does not improve the fit.  See Woodfield, Monde & Mitsutake (2007),
"Measurement of averaged heat transfer coefficients in high-pressure vessel
during charging with hydrogen, nitrogen or argon gas", J. Thermal Science
and Technology 2(2) 180-191,
https://www.jstage.jst.go.jp/article/jtst/2/2/2_2_180/_article, and the
HydDown manual, https://andr1976.github.io/HydDown/manual.html .

The same paper finds that *filling* is mixed convection (the inlet jet
matters).  That correlation is not implemented yet; transient.py warns when
a vessel fills with the natural-convection coefficient (improvements.md T8).

The correlations are the Churchill & Chu forms, taken from the `ht`
library rather than re-typed here (documented with their equations at
https://ht.readthedocs.io/en/latest/ht.conv_free_immersed.html):

  * vertical vessel:   Nu_L = [0.825 + 0.387 Ra_L^(1/6) /
                               (1 + (0.492/Pr)^(9/16))^(8/27)]^2
                       with L = vessel height (vertical plate form).
  * horizontal vessel: Nu_D = [0.60 + 0.387 Ra_D^(1/6) /
                               (1 + (0.559/Pr)^(9/16))^(8/27)]^2
                       with D = vessel inside diameter.

Both are smooth across the laminar / turbulent transition, which keeps the
ODE right-hand side smooth for the step-size controller.  They are written
for an isothermal surface *outside* a body; applying them to the inside
wall of a closed vessel is the usual engineering approximation (HydDown and
the BLOWDOWN code of Haque et al. do the same).  At Ra ~ 1e10 the vertical
form gives about 10 % less than the 0.13 Ra^(1/3) turbulent correlation
HydDown uses.

Property evaluation: bulk gas state (P, T_gas).  A film-temperature state
would need an extra flash per right-hand-side evaluation, and close to the
dew line that flash can land inside the two-phase envelope.
"""

import math

import CoolProp.CoolProp as CP
import ht.conv_free_immersed as _free

import composition
from compressible_flow import _viscosity_or_LGE

_GRAVITY = 9.80665   # m/s^2

# Backends whose conductivity() raises (the cubic EOS backends) are
# remembered here, as _viscosity_or_LGE does for viscosity, so the
# HEOS fallback is chosen once rather than on every call.
_CONDUCTIVITY_SUPPORTED = {}
_HEOS_SCRATCH = {}


def _conductivity(AS):
    """Thermal conductivity [W/m/K] at AS's current state.

    The PR / SRK / GERG2008 backends have no transport properties.  For them the
    conductivity is evaluated on a scratch HEOS state of the same
    composition at the same (P, T).
    """
    key = (AS.backend_name(), tuple(AS.fluid_names()))
    if _CONDUCTIVITY_SUPPORTED.get(key) is not False:
        try:
            k = AS.conductivity()
            _CONDUCTIVITY_SUPPORTED[key] = True
            if math.isfinite(k) and k > 0.0:
                return k
        except Exception:
            _CONDUCTIVITY_SUPPORTED[key] = False

    names = tuple(composition.component_names(AS))
    heos = _HEOS_SCRATCH.get(names)
    if heos is None:
        heos = CP.AbstractState("HEOS", "&".join(names))
        _HEOS_SCRATCH[names] = heos
    if len(names) > 1:
        heos.set_mole_fractions(list(AS.get_mole_fractions()))
    heos.specify_phase(CP.iphase_gas)
    try:
        heos.update(CP.DmolarT_INPUTS, AS.rhomolar(), AS.T())
        k = heos.conductivity()
    except Exception as exc:
        raise RuntimeError(
            f"vessel_heat: thermal conductivity is unavailable for "
            f"{'&'.join(names)} on the {AS.backend_name()} backend or on "
            f"HEOS.  Pass a numeric h_inner to the Vessel instead of 'calc'."
        ) from exc
    finally:
        heos.unspecify_phase()
    return k


def rayleigh_prandtl(AS, T_wall, L):
    """(Ra, Pr) for natural convection between the bulk gas (AS's current
    state) and a wall at T_wall, over characteristic length L [m].

        Gr = g * beta * |T_wall - T_gas| * L^3 / nu^2,   nu = mu / rho
        Pr = cp * mu / k,                                 Ra = Gr * Pr

    beta is the real-gas isobaric expansion coefficient (1/T for an ideal
    gas).
    """
    T_gas = AS.T()
    rho = AS.rhomass()
    mu = _viscosity_or_LGE(AS, T_gas, rho)
    k = _conductivity(AS)
    cp = AS.cpmass()
    beta = AS.isobaric_expansion_coefficient()
    nu = mu / rho
    Gr = _GRAVITY * abs(beta) * abs(T_wall - T_gas) * L ** 3 / nu ** 2
    Pr = cp * mu / k
    return Gr * Pr, Pr


def h_inner_natural(AS, T_wall, L, orientation="vertical"):
    """Inside-wall natural-convection coefficient [W/m^2/K].

    Args:
        AS          : AbstractState at the bulk gas state (not mutated
                      unless the PR conductivity fallback is used, which
                      works on a separate scratch state).
        T_wall      : inner wall temperature [K].
        L           : characteristic length [m] -- vessel height for a
                      vertical vessel, inside diameter for a horizontal
                      one.
        orientation : "vertical" or "horizontal".

    Returns:
        h [W/m^2/K].  Tends to the conduction limit (Nu = 0.825^2 or
        0.60^2) as T_wall -> T_gas, so it never returns zero.
    """
    Ra, Pr = rayleigh_prandtl(AS, T_wall, L)
    Gr = Ra / Pr
    if orientation == "vertical":
        Nu = _free.Nu_vertical_plate_Churchill(Pr, Gr)
    elif orientation == "horizontal":
        Nu = _free.Nu_horizontal_cylinder_Churchill_Chu(Pr, Gr)
    else:
        raise ValueError(
            f"h_inner_natural: orientation must be 'vertical' or "
            f"'horizontal', got {orientation!r}"
        )
    return Nu * _conductivity(AS) / L
