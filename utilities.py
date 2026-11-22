from component_classes import (
    ureg,
)
import math
import CoolProp.CoolProp as CP
from CoolProp.CoolProp import AbstractState
import composition

def phase_env():
    """Generates a phase envelope diagram for a given composition"""
    import matplotlib.pyplot as plt
    AS_g = composition.define_composition(
        y_Methane = 0.9,
        y_Ethane = 0.05,
        y_Propane=0.02,
        y_n_Butane = 0.01,
        y_CarbonDioxide= 0.02,
        eos = "HEOS"
        )
    try:
        AS_g.build_phase_envelope("dummy")
        PE = AS_g.get_phase_envelope_data()
        plt.plot(PE.T, PE.p, '-', label='Composition')
        plt.xlabel('Temperature [K]')
    except ValueError as VE:
        print(VE)

    plt.ylabel('Pressure [Pa]')
    plt.yscale('log')
    plt.title('Phase Envelope for Selected Composition')
    plt.legend(loc='lower right', shadow=True)
    plt.savefig('methane-ethane.png')


def gas_properties(
    P         = ureg.Quantity(3000, "psi"),      #Absoulute pressure, NOT GAUGE
    T         = ureg.Quantity(300, "K"),
    AS        = None,                            #CoolProp AbstractState; None -> default composition below
    ID        = ureg.Quantity(8.125, "inch"),
    flow_rate = ureg.Quantity(1000, "mscf/day"),
    ):
    """Calculates basic gas properties for gas at a given pressure, temperature, and composition. Optionally can also take a line ID and flow rate to calculate velocity and Mach number"""
    if AS is None:
        AS = composition.define_composition(
            y_Methane = 0.8,
            y_Ethane = 0.11,
            y_Propane=0.05,
            y_n_Butane = 0.02,
            y_CarbonDioxide= 0.02,
            eos = "HEOS"
            )

    A    = math.pi * ID**2 / 4.0

    AS.update(CP.PT_INPUTS, P.to("Pa").magnitude, T.to("K").magnitude)
    rho_mass = ureg.Quantity(AS.rhomass(), "kg/m^3")
    rho_molar = ureg.Quantity(AS.rhomolar(), "mol/m^3")
    molar_mass = ureg.Quantity(AS.molar_mass(), "kg/mol")
    velocity = flow_rate/(rho_molar * A)
    speed_of_sound = ureg.Quantity(AS.speed_sound(), "m/s")

    print('\n')
    print(f'Inputs: P = {P.to('psi')}, T = {T.to('degF')}')
    print('\n')
    print(f'Outputs: \n'
        f'Molar mass of gas = {molar_mass.to("g/mol")}\n'
        f'Mass Density = {rho_mass.to("lb/ft^3")}\n'
        f'Molar density = {rho_molar.to("mol/ft^3")}\n'
        f'Compressibility = {AS.compressibility_factor()}\n'
        f'Flowing velocity = {velocity.to("ft/s")}\n'
        f'Speed of sound = {speed_of_sound.to("ft/s")}\n'
        f'Mach number = {(velocity/speed_of_sound).to("")}' #converts to dimensionless

        )


def amount_of_gas_static_line(
    P  = ureg.Quantity(1000, "psi"),       #Absoulute pressure, NOT GAUGE
    T  = ureg.Quantity(300, "K"),
    ID = ureg.Quantity(8.125, "inch"),
    dL = ureg.Quantity(10000.0, "feet"),
    AS = None,                             #CoolProp AbstractState; None -> default composition below
    ):
    """
    Calculates the amount of gas (molar/standard volume and mass) in a pipeline at a given pressure and temperature at static conditions.
    You can change the units in the print statements to whatever makes sense for your particular situation.
    Note that this calculation does not account for density changes due to elevation change or flowing pressure drop.
    """
    if AS is None:
        AS = composition.define_composition(
            y_Methane = 0.9,
            y_Ethane = 0.05,
            y_Propane=0.02,
            y_n_Butane = 0.01,
            y_CarbonDioxide= 0.02,
            eos = "HEOS"
            )

    A   = math.pi * ID**2 / 4.0
    AS.update(CP.PT_INPUTS, P.to("Pa").magnitude, T.to("K").magnitude)
    rho_mass = AS.rhomass()
    rho_molar = AS.rhomolar()
    #mass = volume * density = A * L * rho_mass
    mass_gas = A * dL * ureg.Quantity(rho_mass, "kg/m^3")
    moles_gas = A * dL * ureg.Quantity(rho_molar, "mol/m^3") 

    print('\n')
    print(f'Inputs: P = {P.to('psi')}, T = {T.to('degF')}')
    print('\n')
    print(f'Contents at static conditions:')
    print(f' Volume = {(A*dL).to("oil_bbl")}') 
    print(f' Gas mass in line = {mass_gas.to("lb")}')
    print(f' Gas quantity = {moles_gas.to("mscf") }')
    

def compressibility_curve_fit(
    P_min     = ureg.Quantity(200, "psi"),       #GAUGE pressure (psig)
    P_max     = ureg.Quantity(1200, "psi"),      #GAUGE pressure (psig)
    T         = ureg.Quantity(60, "degF"),
    AS        = None,                            #CoolProp AbstractState; None -> composition from csv_path
    csv_path  = "private/gas_injection_composition.csv",
    n_points  = 51,
    P_atm     = ureg.Quantity(14.696, "psi"),
    plot_file = "compressibility_vs_pressure.png",
    ):
    """
    Calculates the compressibility factor Z over a range of gauge pressures at a fixed temperature,
    fits a quadratic Z = a*P^2 + b*P + c (P in psig), plots both, and reports the fit parameters.
    Returns (a, b, c) as plain floats for P in psig.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    if AS is None:
        AS = composition.define_composition_from_csv(csv_path, eos="HEOS")

    P_gauge_psi = np.linspace(P_min.to("psi").magnitude, P_max.to("psi").magnitude, n_points)
    T_K = T.to("K").magnitude

    Z = np.empty_like(P_gauge_psi)
    for i, P_psig in enumerate(P_gauge_psi):
        P_abs_Pa = ureg.Quantity(P_psig + P_atm.to("psi").magnitude, "psi").to("Pa").magnitude
        AS.update(CP.PT_INPUTS, P_abs_Pa, T_K)
        Z[i] = AS.compressibility_factor()

    a, b, c = np.polyfit(P_gauge_psi, Z, 2)
    Z_fit = np.polyval([a, b, c], P_gauge_psi)
    r_squared = 1.0 - np.sum((Z - Z_fit)**2) / np.sum((Z - Z.mean())**2)
    max_abs_err = np.max(np.abs(Z - Z_fit))

    print('\n')
    print(f'Inputs: P = {P_min.to("psi").magnitude:g} to {P_max.to("psi").magnitude:g} psig, T = {T.to("degF")}')
    print('\n')
    print(f'Quadratic fit Z = a*P^2 + b*P + c  (P in psig):\n'
        f' a = {a:.6e} 1/psi^2\n'
        f' b = {b:.6e} 1/psi\n'
        f' c = {c:.6f}\n'
        f' R^2 = {r_squared:.6f}\n'
        f' Max |Z - Z_fit| = {max_abs_err:.2e}')

    plt.figure()
    plt.plot(P_gauge_psi, Z, 'o', markersize=4, label='CoolProp (HEOS)')
    plt.plot(P_gauge_psi, Z_fit, '-', label=f'Fit: Z = {a:.3e}P² {"+" if b >= 0 else "−"} {abs(b):.3e}P {"+" if c >= 0 else "−"} {abs(c):.4f}')
    plt.xlabel('Pressure [psig]')
    plt.ylabel('Compressibility factor Z [-]')
    plt.title(f'Compressibility at {T.to("degF").magnitude:g} °F')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    print(f'\nPlot saved to {plot_file}')

    return a, b, c


def erosional_velocity(density = ureg.Quantity(62.3, "lb/ft^3"), 
    C_factor =  ureg.Quantity(100.0, "(lb^(1/2))/(ft^(1/2)*s)")):
    """Erosional velocity is often calculated with this formula, which originated in API RP 14E. This guideline is commonly used despite its flaws, 
    and may in some cases be too conservative while in others not conservative enough.
    
    Defaults to C-factor of 100 sqrt(lb/(ft/s^2)), the conservative recommended value for continuous service in a corrosive flow environment.
    C = 125 for intermittent service, and can be 150-250 for non-corrosive services. 
    """
    v_erosion = C_factor / density**0.5
    return v_erosion

if __name__ == "__main__":
    #amount_of_gas_static_line()
    # erosional_velocity()
    compressibility_curve_fit()
