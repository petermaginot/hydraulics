"""
A selection of solved problems from various textbooks, used to validate the program's output for different scenarios
"""

import CoolProp.CoolProp as CP
from CoolProp.CoolProp import AbstractState
import composition
from component_classes import ureg
import math
import os

def test_deNevers8_10():
    from compressible_flow import (
        Line_Segment, Bend, Contraction_Expansion, _build_phase_limits,
        _safe_update_PT, compressible_changing_area_K,
        compressible_pipe_segment, FlowState,
    )
    #Example 8.10 on pages 315-317 in "Fluid Mechanics for Chemical Engineers, 3rd Ed" by Noel de Nevers
    #Adiabatic flow with friction (Fanno flow)
    #Given P0 (stagnation) = 30 psia, T0 (stagnation) = 200 F find flow rate if receiving reservoir P3 = 18 psia
    #Flow accelerates through a frictionless nozzle into an 8 ft long section of 1" Schedule 40 pipe
    #Example uses a two-iteration Fanno flow calculation and finds mass flow rate to be 0.317 lb/s. 
    #The textbook solution for the outlet conditions is T=622 degrees R, outlet velocity = 675.5 ft/s and the Mach number = 0.553, mass flow rate = 0.317 lbm/s
    #Note that the textbook edition I have has a typo for the SI unit solution, listing it as 1.44 kg/s rather than the correct 0.144 kg/s.
    P_target = ureg.Quantity(18, "psi").to("Pa").magnitude
    P0    = ureg.Quantity(30, "psi").to("Pa").magnitude    # Pa
    T0 = ureg.Quantity(200, "degF").to("degK").magnitude    # K
    OD_pipe    = ureg.Quantity(1.315, "inch").to("m").magnitude
    WT_pipe = ureg.Quantity(0.133, "inch").to("m").magnitude
    ID_pipe = OD_pipe - 2 * WT_pipe
    eps_gas  = ureg.Quantity(0.00015, "ft").to("m").magnitude
    dL_gas   = ureg.Quantity(8.0,    "feet").to("m").magnitude
    dz_gas   = ureg.Quantity(0.0,    "feet").to("m").magnitude
    AS = composition.define_composition(
        y_Nitrogen = 0.79,
        y_Oxygen = 0.21,
        eos = "HEOS"
        )
    phase_limits = _build_phase_limits(AS)
    T_cricondentherm, P_cricondenbar, T_critical, P_critical = phase_limits
    _safe_update_PT(AS, P0, T0, *phase_limits)

    A_0 = 10000
    A_1 = math.pi * ID_pipe**2/4

    Q_scfd = ureg.Quantity(100, "mscf/day")  # initial guess
    tolerance_Pa = ureg.Quantity(0.01, "psi").to("Pa").magnitude

    print(f'\nInputs: P0 = {ureg.Quantity(P0,"Pa").to("psi"):.3f}, T0 = {ureg.Quantity(T0,"degK").to("degF"):.3f}')
    print(f'Target: P_target = {ureg.Quantity(P_target,"Pa").to("psi"):.3f}\n')

    # Bisection bracket in mscf/day; None until that side has been evaluated
    Q_low = None   # highest Q tried that gives P_2 > P_target (need more flow)
    Q_high = None  # lowest Q tried that gives P_2 < P_target (need less flow)

    for iteration in range(30):
        mdot = Q_scfd.to("mol/s").magnitude * AS.molar_mass()

        _safe_update_PT(AS, P0, T0, *phase_limits)

        #For point 0 to point 1, gas undergoes isentropic acceleration through ideal converging nozzle.
        #Assume a very large upstream area so velocity is approximately zero; K = 0 (lossless)
        fs = FlowState(
            AS, mdot, A=A_0, z=0.0,
            T_cricondentherm=T_cricondentherm, P_cricondenbar=P_cricondenbar,
            T_critical=T_critical, P_critical=P_critical,
        )
        compressible_changing_area_K(fs, A_out=A_1, K=0)
        P_1 = AS.p()

        # fs has fs.A == A_1 after the area change; reuse it for the pipe.
        compressible_pipe_segment(
            fs,
            dL=dL_gas, dz=dz_gas, D_h=ID_pipe, roughness=eps_gas,
            isothermal=False,
        )

        #At point 2, the pressure will be the same as point 3. The temperature won't be the same,
        #since it will lose all of its velocity head and dump that energy into heat, but the problem doesn't ask for that.
        P_2 = AS.p()
        T_2 = AS.T()
        v_2 = mdot / AS.rhomass() / A_1
        m_2 = v_2 / AS.speed_sound()
        error_psi = ureg.Quantity(P_2 - P_target, "Pa").to("psi").magnitude

        print(f'Iteration {iteration + 1}: Q = {Q_scfd.to("mscf/day"):.3f}, mdot = {ureg.Quantity(mdot,"kg/s").to("lb/s"):.4f}')
        print(f'  P_1 = {ureg.Quantity(P_1,"Pa").to("psi"):.4f}')
        print(f'  P_2 = {ureg.Quantity(P_2,"Pa").to("psi"):.4f}, T_2 = {ureg.Quantity(T_2,"degK").to("degR"):.2f}')
        print(f'  v_2 = {ureg.Quantity(v_2,"m/s").to("ft/s"):.2f}, Mach = {m_2:.4f}, P_error = {error_psi:+.4f} psi\n')


        if abs(P_2 - P_target) < tolerance_Pa:
            print(f'Converged after {iteration + 1} iteration(s).')
            break

        # Update bisection bracket: higher Q → more pressure drop → lower P_2
        Q_val = Q_scfd.to("mscf/day").magnitude
        if P_2 > P_target:
            Q_low = Q_val   # need more flow; record as lower bound
        else:
            Q_high = Q_val  # need less flow; record as upper bound

        if Q_low is not None and Q_high is not None:
            # Both bracket sides known — bisect to guarantee convergence
            Q_scfd = ureg.Quantity((Q_low + Q_high) / 2, "mscf/day")
        else:
            # Only one side bracketed yet — scale proportionally to find the other side quickly
            Q_scfd = Q_scfd * (P_2 / P_target)
    print('Textbook solution: mass flow rate = 0.317 lbm/s, outlet velocity = 675.5 ft/s, outlet temperature = 622 deg R, Mach #=0.553')

def test_deNevers6_42():
    #Problem 6.42 on page 233 in "Fluid Mechanics for Chemical Engineers, 3rd Ed" by Noel de Nevers. 
    #Water flowing 1500 gal/min in a 50 ft long horizontal 10" pipe containing two standard (short radius) 90 degree elbows and a swing-type check valve.
    #Estimate the pressure drop using the K-based or equivalent length based methods (this test will only use the fluids library K-based method).
    #Assumptions (not given in the problem statement): water at ~68 F (rho = 62.3 lb/ft^3, mu = 1.0 cP), 10" Sch 40 commercial
    #steel pipe (ID = 10.02 in, roughness = 0.00015 ft). Elbows use the repo's Bend class with r/D = 1 (short radius, Rennels
    #correlation); the swing check uses Crane's conventional swing check (K = 100 f_T, angled=True), as in test_deNevers6_11.
    #Expected deviation: pipe friction matches the textbook, but the fitting losses are ~40% lower. The textbook uses
    #size-independent K values (elbow 0.74, swing check 2.0), which are roughly what Crane's f_T scaling gives for a 1" fitting
    #(30 f_T = 0.68, 100 f_T = 2.25). Crane, Hooper 2-K and Darby 3-K all reduce K with size; at 10" (f_T = 0.0134) they give
    #elbow K ~ 0.40-0.44 (threaded/standard) and swing check K ~ 1.34-1.65. The textbook's L/D values (32, 110) imply
    #inconsistent friction factors (0.74/32 = 0.023 vs 2.0/110 = 0.018), which is why its K and L/D answers differ by 20%;
    #the L/D answer is lower because it applies the actual 10" pipe f (~0.015). The Bend class (Rennels) models a smooth
    #r/D = 1 bend (K = 0.28, same as a flanged/welded elbow in Hooper/Darby); method='Crane standard' (30 f_T = 0.40) would
    #better match a cast/threaded "standard elbow" and add ~0.06 psi.
    from incompressible import Incompressible_Fluid, Line_Segment, Bend, CheckValve
    from fluids.fittings import K_swing_check_valve_Crane

    water = Incompressible_Fluid(density=ureg.Quantity(62.3, "lb/ft^3"), viscosity=ureg.Quantity(1.0, "cP"))
    ID = ureg.Quantity(10.02, "inch")
    D_si = ID.to("m").magnitude
    roughness = ureg.Quantity(0.00015, "ft")
    flow_rate = ureg.Quantity(1500, "gal/min")

    K_check = K_swing_check_valve_Crane(D=D_si, angled=True)

    elbows = [Bend(ID, 90, 1.0, name=f'90 deg std elbow {i+1}', roughness=roughness) for i in range(2)]
    components = [Line_Segment(roughness=roughness, id_val=ID, length=ureg.Quantity(50, "ft"),
                               elevation_change=0.0, name='50 ft 10" pipe'),
                  *elbows,
                  CheckValve(ID, K=K_check, name='swing check valve')]

    Q = flow_rate.to("m^3/s").magnitude
    v = Q / (math.pi * D_si**2 / 4)
    Re = water.density_si * v * D_si / water.viscosity_si
    K_elbow = -elbows[0].dP(water, flow_rate) / (0.5 * water.density_si * v**2)
    print(f'  v = {ureg.Quantity(v, "m/s").to("ft/s"):.2f~P}, Re = {Re:.4g}')
    print(f'  K elbow (Bend class) = {K_elbow:.3f}, K swing check = {K_check:.3f}')
    dP = _chain_dP(components, water, flow_rate)
    print(f'  Total dP = {ureg.Quantity(-dP, "Pa").to("psi"):.3f~P}')
    print('Textbook solution: dP = 0.910 psi (L/D method: elbow L/D = 32, swing check L/D = 110), '
          '1.103 psi (K method: elbow K = 0.74, swing check K = 2.0)')
    print('Pipe friction agrees with the textbook; the difference is in the fittings. The textbook K values are size-independent and')
    print('match roughly a 1" fitting, while the fluids library (Crane f_T scaling) gives lower K for a 10" pipe (elbow 0.28 smooth bend /')
    print('0.40 Crane standard, swing check 1.34). The textbook L/D answer is lower than its K answer because it uses the actual 10" pipe f.')


def test_ZuckerBiblarz5_7():
    from compressible_flow import (
        Line_Segment, Bend, Contraction_Expansion, _build_phase_limits,
        _safe_update_PT, compressible_changing_area_K,
        compressible_pipe_segment, FlowState,
    )
    #Example on pages 124-126 in "Fundamentals of Gas Dynamics, 2nd Ed" by Robert Zucker and Oscar Biblarz
    #Isentropic changing area flow
    #Air at stagnation conditions of 100 psia and 600 deg R flows through a nozzle into a receiver at 80.2 psia
    #Find final Mach number, temperature and velocity
    #Assume an arbitrary large area initially for stagnation conditions, and a significantly smaller area for final conditions
    A0 = 1000
    A1 = 1

    mdot = 1000 #kg/s, initial guess, iterate it until pressure matches target

    P0    = ureg.Quantity(100, "psi").to("Pa").magnitude    # Pa
    T0 = ureg.Quantity(600, "degR").to("degK").magnitude    # K

    P_target  = ureg.Quantity(80.2, "psi").to("Pa").magnitude    # Pa

    AS = composition.define_composition(
        y_Nitrogen = 0.79,
        y_Oxygen = 0.21,
        eos = "HEOS"
        )

    phase_limits = _build_phase_limits(AS)
    T_cricondentherm, P_cricondenbar, T_critical, P_critical = phase_limits

    tolerance_Pa = ureg.Quantity(0.01, "psi").to("Pa").magnitude

    # Bisection bracket in mscf/day; None until that side has been evaluated
    mdot_low = None   # highest flow rate tried that gives P_2 > P_target (need more flow)
    mdot_high = None  # lowest flow rate tried that gives P_2 < P_target (need less flow)

    for iteration in range(30):
        _safe_update_PT(AS, P0, T0, *phase_limits)

        #For point 0 to point 1, gas undergoes isentropic acceleration through ideal converging nozzle.
        #Assume a very large upstream area so velocity is approximately zero; K = 0 (lossless)
        fs = FlowState(
            AS, mdot, A=A0, z=0.0,
            T_cricondentherm=T_cricondentherm, P_cricondenbar=P_cricondenbar,
            T_critical=T_critical, P_critical=P_critical,
        )
        compressible_changing_area_K(fs, A_out=A1, K=0)

        P_1 = AS.p()
        T_1 = AS.T()
        v_1 = mdot / AS.rhomass() / A1
        m_1 = v_1 / AS.speed_sound()
        error_psi = ureg.Quantity(P_1 - P_target, "Pa").to("psi").magnitude

        print(f'Iteration {iteration + 1}: mdot = {ureg.Quantity(mdot,"kg/s").to("lb/s"):.4f}')
        print(f'  P_0 = {ureg.Quantity(P0,"Pa").to("psi"):.4f}')
        print(f'  P_1 = {ureg.Quantity(P_1,"Pa").to("psi"):.4f}, T_1 = {ureg.Quantity(T_1,"degK").to("degR"):.2f}')
        print(f'  v_1 = {ureg.Quantity(v_1,"m/s").to("ft/s"):.2f}, Mach = {m_1:.4f}, P_error = {error_psi:+.4f} psi\n')


        if abs(P_1 - P_target) < tolerance_Pa:
            print(f'Converged after {iteration + 1} iteration(s).')
            break

        # Update bisection bracket: higher mdot → more pressure drop → lower P_2
        mdot_val = mdot
        if P_1 > P_target:
            mdot_low = mdot_val   # need more flow; record as lower bound
        else:
            mdot_high = mdot_val  # need less flow; record as upper bound

        if mdot_low is not None and mdot_high is not None:
            # Both bracket sides known — bisect to guarantee convergence
            mdot = (mdot_low + mdot_high) / 2
        else:
            # Only one side bracketed yet — scale proportionally to find the other side quickly
            mdot = mdot * (P_1 / P_target)
    print('Textbook solution: outlet velocity = 663 ft/s, outlet temperature = 563 deg R, Mach #=0.57')

def test_ZuckerBiblarz9_3():
    from compressible_flow import (_build_phase_limits, _safe_update_PT, compressible_changing_area_K,
        compressible_pipe_segment, FlowState,
    )
    #Example 9.3 on pages 259-260 in "Fundamentals of Gas Dynamics, 2nd Ed" by Robert Zucker and Oscar Biblarz
    #Adiabatic flow with friction (Fanno flow)
    #Air flowing at P1 = 20 psia, T1 = 70 F , v1 = 406 ft/s in a 6" diameter galvanized iron duct (absolute roughness = 0.0005 ft)
    #Find final Mach number, temperature, pressure after 70 feet
    
    P0    = ureg.Quantity(20, "psi").to("Pa").magnitude    # Pa
    T0 = ureg.Quantity(70, "degF").to("degK").magnitude    # K
    ID_pipe = ureg.Quantity(6, "inch").to("m").magnitude    # m
    eps_gas  = ureg.Quantity(0.0005, "ft").to("m").magnitude
    v_1   = ureg.Quantity(406.0,    "ft/s").to("m/s").magnitude
    dL_gas   = ureg.Quantity(70.0,    "feet").to("m").magnitude
    dz_gas   = ureg.Quantity(0.0,    "feet").to("m").magnitude

    #Create abstract state object with fluid composition
    AS = composition.define_composition(
        y_Nitrogen = 0.79,
        y_Oxygen = 0.21,
        eos = "HEOS"
        )
    phase_limits = _build_phase_limits(AS)
    T_cricondentherm, P_cricondenbar, T_critical, P_critical = phase_limits

    #Update abstract state with pressure and temperature
    _safe_update_PT(AS, P0, T0, *phase_limits)

    A_1 = math.pi * ID_pipe**2/4
    #First find volumetric flow rate
    Vdot_1 = v_1 * A_1

    #convert to mass flow rate
    mdot = Vdot_1 * AS.rhomass()

    print(f'\nInputs: P0 = {ureg.Quantity(P0,"Pa").to("psi"):.3f}, T0 = {ureg.Quantity(T0,"degK").to("degF"):.3f}')

    #Create a flow state object to contain the fluid properties and flow rate
    fs = FlowState(
        AS, mdot, A=A_1, z=0.0,
        T_cricondentherm=T_cricondentherm, P_cricondenbar=P_cricondenbar,
        T_critical=T_critical, P_critical=P_critical,
    )
    #Call function to calculate dP and dT and apply to abstract state/flow state object. Could alternatively create a line segment object and call dP_dT function.
    compressible_pipe_segment(
        fs,
        dL=dL_gas, dz=dz_gas, D_h=ID_pipe, roughness=eps_gas,
        isothermal=False,
    )

    #Extract results from updated abstract state object.
    P_2 = AS.p()
    T_2 = AS.T()
    v_2 = mdot / AS.rhomass() / A_1
    m_2 = v_2 / AS.speed_sound()

    print(f'Outputs:  P_2 = {ureg.Quantity(P_2,"Pa").to("psi"):.4f}, T_2 = {ureg.Quantity(T_2,"degK").to("degR"):.2f}, Mach = {m_2:.4f}')

    print(f'Textbook ideal gas solution: P_2 = 11.28 psia, T_2 = 505 deg R, Mach #=0.623')

def test_ZuckerBiblarz10_3():
    #Example 10.3 on pages 296-297 in "Fundamentals of Gas Dynamics, 2nd Ed" by Robert Zucker and Oscar Biblarz
    #Flow with heat transfer (Rayleigh flow)
    #Air flowing at P1 = 10.0 psia, T1 = 400 R , v1 = 402 ft/s. 50 btu/lbm of heat is added to the gas.
    #Rayleigh flow assumes no friction, so we will use roughness = 0, L = 0.01 m, and ID = 1 m
    #Find final Mach number, temperature, pressure
    from compressible_flow import (
        Line_Segment, Bend, Contraction_Expansion, _build_phase_limits,
        _safe_update_PT, compressible_changing_area_K,
        compressible_pipe_segment, FlowState,
    )
    P2    = ureg.Quantity(10, "psi").to("Pa").magnitude    # Pa
    T2 = ureg.Quantity(400, "degR").to("degK").magnitude    # K
    ID_pipe = 1.0    # m
    eps_gas  = ureg.Quantity(0.0, "ft").to("m").magnitude
    v_2   = ureg.Quantity(402.0,    "ft/s").to("m/s").magnitude
    dL_gas   = 0.01 #m
    dz_gas   = ureg.Quantity(0.0,    "feet").to("m").magnitude
    AS = composition.define_composition(
        y_Nitrogen = 0.79,
        y_Oxygen = 0.21,
        eos = "HEOS"
        )
    phase_limits = _build_phase_limits(AS)
    T_cricondentherm, P_cricondenbar, T_critical, P_critical = phase_limits
    _safe_update_PT(AS, P2, T2, *phase_limits)

    A_2 = math.pi * ID_pipe**2/4
    mdot = v_2 * A_2 * AS.rhomass()

    dq = ureg.Quantity(50, "Btu/lb").to("J/kg").magnitude * mdot

    print(f'\nInputs: P2 = {ureg.Quantity(P2,"Pa").to("psi"):.3f}, T2 = {ureg.Quantity(T2,"degK").to("degR"):.3f}')

    fs = FlowState(
        AS, mdot, A=A_2, z=0.0,
        T_cricondentherm=T_cricondentherm, P_cricondenbar=P_cricondenbar,
        T_critical=T_critical, P_critical=P_critical,
    )
    compressible_pipe_segment(
        fs,
        dL=dL_gas, dz=dz_gas, D_h=ID_pipe, roughness=eps_gas,
        isothermal=False, q_wall=dq,
    )

    P_3 = AS.p()
    T_3 = AS.T()
    v_3 = mdot / AS.rhomass() / A_2
    m_3 = v_3 / AS.speed_sound()

    print(f'Outputs:  P_3 = {ureg.Quantity(P_3,"Pa").to("psi"):.4f}, T_3 = {ureg.Quantity(T_3,"degK").to("degR"):.2f}, Mach = {m_3:.4f}')

    print(f'Textbook ideal gas solution: P_3 = 8.19 psia, T_3 = 580 deg R, Mach #=0.603') 

def dP_fittings():
    from math import pi
    import fluids.units as fittings
    from fluids.units import u as ureg

    ID_pipe = ureg.Quantity(3.068, "inch")

    rho = ureg.Quantity(49.0, "lb/ft^3")
    flow_rate = ureg.Quantity(10000, "oil_bbl/day")
    area = (ID_pipe**2)/4*pi

    velocity = flow_rate / area

    K_globe = fittings.K_globe_valve_Crane(D1=ID_pipe, D2=ID_pipe)
    K_swing_check = fittings.K_swing_check_valve_Crane(D= ID_pipe, angled=True)

    dP_globe = velocity**2 * K_globe * rho / 2
    dP_check = velocity**2 * K_swing_check * rho / 2

    print(f'Globe valve K factor: {K_globe}, pressure drop: {dP_globe.to("psi")}')
    print(f'Check valve K factor: {K_swing_check}, pressure drop: {dP_check.to("psi")}')


def test_deNevers6_11():
    #Example 6.11 and 6.12 on page 203-204 in "Fluid Mechanics for Chemical Engineers, 3rd Ed" by Noel de Nevers
    #Calculate the pressure drop across 3000 ft of 3" pipe, two globe valves, a swing check valve, and nine standard radius 90 degree elbows.abs
    #Note that in my copy of the book, the solution to 6.12 has a typo, it multiplies the globe valve K factor by 3 instead of 2, which affects the results. Instead of 31 psi, it should be 23 psi drop across the fittings.

    from parallel import parallel_incompressible
    from incompressible import Line_Segment, Bend, Incompressible_Fluid, Valve
    from component_classes import ureg

    from fluids import fittings
    ID_pipe = ureg.Quantity(3.068, "inch").to("m").magnitude
    eps  = ureg.Quantity(0.00015, "ft").to("m").magnitude
    pipe_length = ureg.Quantity(3000, "ft").to("m").magnitude
    mu = ureg.Quantity(50, "cP").to("Pa*s").magnitude
    rho = ureg.Quantity(62.3, "lb/ft^3").to("kg/m^3").magnitude
    flow_rate = ureg.Quantity(300, "gal/min")


    #Initialize classes
    fittinglist = []    
    #Pipe
    PipeSeg = Line_Segment(roughness= eps, id_val = ID_pipe, length= pipe_length, elevation_change = 0)
    fittinglist.append(PipeSeg)

    #globe valves
    K_globe = fittings.K_globe_valve_Crane(D1=ID_pipe, D2=ID_pipe)
    print(f'Globe valve K = {K_globe}')
    GlobeValve1 = Valve(ID_pipe, K_globe, 'Globe valve 1')
    GlobeValve2 = Valve(ID_pipe, K_globe, 'Globe valve 2')
    fittinglist.append(GlobeValve1)
    fittinglist.append(GlobeValve2)

    #swing check
    K_swing_check = fittings.K_swing_check_valve_Crane(D= ID_pipe, angled=True)
    SwingCheck = Valve(ID_pipe, K_swing_check, 'Check')
    fittinglist.append(SwingCheck)

    print(f'Check valve K = {K_swing_check}')
    #elbows
    Elbows = []
    for i in range(9):
        fittinglist.append(Bend(ID_pipe, 90, 1, str(i)))

    Fld = Incompressible_Fluid(density = rho, viscosity = mu)

    dP, flow_fractions = parallel_incompressible([fittinglist], fluid = Fld, total_flow_rate = flow_rate )
    dP_pipe = ureg.Quantity(PipeSeg.dP(Fld, flow_rate), "Pa")
    dP_fittings = ureg.Quantity(dP, "Pa") - dP_pipe
    print(f'Overall pressure drop:{ ureg.Quantity(dP, "Pa").to("psi")}')
    print(f'Pipe friction = {dP_pipe.to("psi")}, fitting friction = {dP_fittings.to("psi")}')
    print('Textbook solution = 529 psi overall, 484 psi due to pipe, 45 psi due to fittings using equivalent lengths (6.11) and 23 psi* using sum of K values (6.12)')
    print('Pipe friction estimate agrees well, but the textbook K values for fittings are appreciably different from those calculated by the fluids library (Kglobe = 6.3 vs 5.9, Kcheck = 2.0 vs 1.7, Kelbow = 0.74 vs 0.54.')
    print('*Note that in my copy of the book, the solution to 6.12 has a typo, it multiplies the globe valve K factor by 3 instead of 2. The 31 psi drop across the fittings shown in the text is incorrect, it should be 23 psi drop across the fittings.')

def test_deNevers6_4():
    #Example 6.4 on page 188 in "Fluid Mechanics for Chemical Engineers, 3rd Ed" by Noel de Nevers
    #Calculate the pressure drop across 3000 ft of 3" pipe

    from incompressible import Line_Segment, Incompressible_Fluid
    from component_classes import ureg
    ID_pipe = ureg.Quantity(3.068, "inch").to("m").magnitude
    eps  = ureg.Quantity(0.00015, "ft").to("m").magnitude
    pipe_length = ureg.Quantity(3000, "ft").to("m").magnitude
    mu = ureg.Quantity(50, "cP").to("Pa*s").magnitude
    rho = ureg.Quantity(62.3, "lb/ft^3").to("kg/m^3").magnitude
    flow_rate = ureg.Quantity(300, "gal/min")

    PipeSeg = Line_Segment(roughness= eps, id_val = ID_pipe, length= pipe_length, elevation_change = 0)
    Fld = Incompressible_Fluid(density = rho, viscosity = mu)
    dP = PipeSeg.dP(Fld, flow_rate)
    print( ureg.Quantity(dP, "Pa").to("psi"))
    print('Textbook solution dP = 484 psi')

# ---------------------------------------------------------------------------
# Crane TP-410 Chapter 4 incompressible examples
# ---------------------------------------------------------------------------
# Fluid properties are the values printed in each textbook solution so that the
# comparison isolates the hydraulics.  Valve K factors come from the Crane
# correlations in fluids.fittings (which compute f_T from Colebrook for clean
# steel, so they differ slightly from Crane's tabulated f_T); true radiused
# bends use the repo's Bend class (Rennels correlation, Re-dependent); threaded
# standard elbows use the generic Fitting class with the fluids Darby 3-K
# correlation (Re-dependent; K ~ 30 f_T in fully turbulent flow).

G_SI = 9.80665  # m/s^2

def _chain_dP(components, fluid, flow_rate):
    """Sum component dP [Pa] along a series chain, printing each contribution."""
    total = 0.0
    for c in components:
        dP = c.dP(fluid, flow_rate)
        total += dP
        label = c.name if getattr(c, "name", None) else type(c).__name__
        print(f'    {label:<28s} dP = {ureg.Quantity(dP, "Pa").to("psi"):.4f~P}')
    return total

def _crane_ball_valve_K(d1, d2, theta_in_deg, theta_out_deg, fT):
    #Crane TP-410 p. A-28 Formula 5, expanded for unequal inlet/outlet cone angles as shown in
    #Example 4-6 step 3. fluids.fittings.K_ball_valve_Crane only accepts a single angle.
    #K2 = [K1 + 0.8 sin(theta_in/2)(1-beta^2) + 2.6 sin(theta_out/2)(1-beta^2)^2] / beta^4, K1 = 3 f_T
    beta = d1 / d2
    K1 = 3.0 * fT
    return (K1
            + 0.8 * math.sin(math.radians(theta_in_deg / 2)) * (1 - beta**2)
            + 2.6 * math.sin(math.radians(theta_out_deg / 2)) * (1 - beta**2)**2) / beta**4

def _crane_4_6_system(fluid):
    #Shared system for Crane examples 4-6 and 4-7: tank with 22 ft average head discharging to atmosphere through
    #a flush sharp-edged entrance, 200 ft of 3" Sch 40 pipe, a 3" flanged reduced-port ball valve (2-3/8" seat,
    #16 deg conical inlet, 30 deg conical outlet), and six 3" standard 90 deg threaded elbows.
    #Solved as a two-node network with fixed pressures at the tank bottom and the discharge.
    from network import Network
    from incompressible import Line_Segment, Valve, Fitting
    from fluids.fittings import ft_Crane

    ID = ureg.Quantity(3.068, "inch")
    D_si = ID.to("m").magnitude
    roughness = ureg.Quantity(0.00015, "ft")
    fT = ft_Crane(D_si)

    K_ball = _crane_ball_valve_K(2.375, 3.068, 16.0, 30.0, fT)
    print(f'  f_T = {fT:.4f} (textbook 0.018), K ball valve = {K_ball:.3f} (textbook 0.58)')

    elbows = [Fitting("Darby3K", {"Di": ID, "name": "Elbow, 90°, threaded, standard, (r/D = 1)"},
                      name=f'threaded elbow {i+1}') for i in range(6)]
    components = [Valve(ID, K=0.5, name='entrance (sharp, flush)'),
                  Line_Segment(roughness=roughness, id_val=ID, length=ureg.Quantity(200, "ft"),
                               elevation_change=0.0, name='200 ft 3" pipe'),
                  Valve(ID, K=K_ball, name='reduced port ball valve')]
    components += elbows
    components.append(Valve(ID, K=1.0, name='exit'))

    P_atm = ureg.Quantity(14.696, "psi").to("Pa").magnitude
    P_tank = P_atm + fluid.density_si * G_SI * ureg.Quantity(22, "ft").to("m").magnitude

    #Since this one is being solved implicitly, we can use the Network function of this package to solve for the flow rate that gives the known pressure drop (22 ft head)
    net = Network()
    net.add_node("tank", P=P_tank)
    net.add_node("atmosphere", P=P_atm)
    net.add_edge("line", "tank", "atmosphere", components)
    result = net.solve_for_flow_rate(fluid, inlet="tank", outlet="atmosphere",
                                     P_inlet=P_tank, P_outlet=P_atm)

    Q = result["Q_ext_m3s"]["tank"]
    v = Q / (math.pi * D_si**2 / 4)
    Re = fluid.density_si * v * D_si / fluid.viscosity_si
    K_elbow = elbows[0]._K_at(fluid, Q)
    print(f'  Re = {Re:.4g}, K threaded elbow (Darby 3-K) = {K_elbow:.3f} (textbook 0.54, turbulent)')
    print(f'  v = {ureg.Quantity(v, "m/s").to("ft/s"):.3f~P}, Q = {ureg.Quantity(Q, "m^3/s").to("gal/min"):.1f~P}')

def test_Crane_4_6():
    #Crane TP-410 example 4-6 (page 4-3): water at 60 F discharges from a tank with 22 ft average head to atmosphere
    #through the system described in _crane_4_6_system. Find velocity in the pipe and discharge rate in gpm.
    #Textbook uses fixed turbulent f = 0.018 for the pipe; the repo computes f from Colebrook at the solved Re.
    from incompressible import Incompressible_Fluid
    water = Incompressible_Fluid(density=ureg.Quantity(62.371, "lb/ft^3"), viscosity=ureg.Quantity(1.1, "cP"))
    _crane_4_6_system(water)
    print('Textbook solution: v = 8.5 ft/s, Q = 196 gpm')

def test_Crane_4_7():
    #Crane TP-410 example 4-7 (page 4-4): S.A.E. 10 lube oil at 60 F flows through the system of example 4-6 at the
    #same 22 ft head. Find velocity and flow rate in gpm. Flow is laminar (Re ~ 1040), f = 64/Re for the pipe.
    #The textbook holds every fitting K at its turbulent value. Here the threaded elbows use the Darby 3-K correlation,
    #whose laminar K1/Re term raises each elbow to K ~ 1.33 at Re ~ 1015 (vs 0.54), so the solved flow comes out
    #~5% below the textbook (v ~ 4.88 ft/s, Q ~ 112 gpm). Holding the elbows at 30 f_T instead gives ~122 gpm.
    #The entrance, exit and ball valve stay on fixed K, as in the textbook.
    from incompressible import Incompressible_Fluid
    oil = Incompressible_Fluid(density=ureg.Quantity(54.64, "lb/ft^3"), viscosity=ureg.Quantity(100, "cP"))
    _crane_4_6_system(oil)
    print('Textbook solution: v = 5.13 ft/s, Q = 118 gpm (Re = 1040)')

def test_Crane_4_8():
    #Crane TP-410 example 4-8 (page 4-4): S.A.E. 70 lube oil at 100 F flows at 600 barrels/hour through 200 ft of
    #8" Sch 40 pipe containing an 8" conventional globe valve with full area seat. Find the pressure drop.
    from incompressible import Incompressible_Fluid, Line_Segment, Valve
    from fluids.fittings import K_globe_valve_Crane

    oil = Incompressible_Fluid(density=ureg.Quantity(56.1, "lb/ft^3"), viscosity=ureg.Quantity(470, "cP"))
    ID = ureg.Quantity(7.981, "inch")
    D_si = ID.to("m").magnitude
    flow_rate = ureg.Quantity(600, "oil_bbl/hr")

    K_globe = K_globe_valve_Crane(D_si, D_si)
    print(f'  K globe valve = {K_globe:.3f} (textbook 4.76)')

    components = [Line_Segment(roughness=ureg.Quantity(0.00015, "ft"), id_val=ID, length=ureg.Quantity(200, "ft"),
                               elevation_change=0.0, name='200 ft 8" pipe'),
                  Valve(ID, K=K_globe, name='globe valve')]
    Q = flow_rate.to("m^3/s").magnitude
    Re = oil.density_si * Q / (math.pi * D_si**2 / 4) * D_si / oil.viscosity_si
    print(f'  Re = {Re:.4g}')
    dP = _chain_dP(components, oil, flow_rate)
    print(f'  Total dP = {ureg.Quantity(-dP, "Pa").to("psi"):.3f~P}')
    print('Textbook solution: Re = 318, dP = 2.85 psi')

def test_Crane_4_9():
    #Crane TP-410 example 4-9 (page 4-5): S.A.E. 70 lube oil at 100 F flows through 5" Sch 40 pipe at 600 gpm.
    #P1 -> 5" Class 150 gate valve (full area seat, wide open) -> 175 ft horizontal -> 5" weld elbow (5" R) ->
    #50 ft vertical riser -> 5" Class 150 angle valve (full area seat, wide open) -> 75 ft horizontal -> P2 (elevation 50 ft).
    #Find velocity and the pressure difference P1 - P2. Flow is laminar (Re ~ 718).
    #The weld elbow uses the repo's Bend class, whose Re-dependent K differs from Crane's fixed 20 f_T in laminar flow
    #(K ~ 1.0 vs 0.32), but the elbow is a small part of the total so P1 - P2 still agrees within ~1%.
    from incompressible import Incompressible_Fluid, Line_Segment, Valve, Bend
    from fluids.fittings import K_gate_valve_Crane, K_angle_valve_Crane

    oil = Incompressible_Fluid(density=ureg.Quantity(56.1, "lb/ft^3"), viscosity=ureg.Quantity(470, "cP"))
    ID = ureg.Quantity(5.047, "inch")
    D_si = ID.to("m").magnitude
    roughness = ureg.Quantity(0.00015, "ft")
    flow_rate = ureg.Quantity(600, "gal/min")

    K_gate = K_gate_valve_Crane(D_si, D_si, angle=0.0)
    K_angle = K_angle_valve_Crane(D_si, D_si, style=1)   # style 1 = 150 f_T
    print(f'  K gate valve = {K_gate:.3f} (textbook 0.128), K angle valve = {K_angle:.3f} (textbook 2.40)')

    elbow = Bend(ID, 90, 1.0, name='weld elbow', roughness=roughness)
    components = [Valve(ID, K=K_gate, name='gate valve'),
                  Line_Segment(roughness=roughness, id_val=ID, length=ureg.Quantity(175, "ft"),
                               elevation_change=0.0, name='175 ft horizontal'),
                  elbow,
                  Line_Segment(roughness=roughness, id_val=ID, length=ureg.Quantity(50, "ft"),
                               elevation_change=ureg.Quantity(50, "ft"), name='50 ft riser'),
                  Valve(ID, K=K_angle, name='angle valve'),
                  Line_Segment(roughness=roughness, id_val=ID, length=ureg.Quantity(75, "ft"),
                               elevation_change=0.0, name='75 ft horizontal')]

    Q = flow_rate.to("m^3/s").magnitude
    v = Q / (math.pi * D_si**2 / 4)
    Re = oil.density_si * v * D_si / oil.viscosity_si
    K_elbow = -elbow.dP(oil, flow_rate) / (0.5 * oil.density_si * v**2)
    print(f'  Re = {Re:.4g}, K weld elbow (Bend class) = {K_elbow:.3f} (textbook 0.32)')
    dP = _chain_dP(components, oil, flow_rate)
    print(f'  v = {ureg.Quantity(v, "m/s").to("ft/s"):.2f~P}, P1 - P2 = {ureg.Quantity(-dP, "Pa").to("psi"):.2f~P}')
    print('Textbook solution: Re = 718, v = 9.6 ft/s, P1 - P2 = 56.6 psi')

def test_Crane_4_11():
    #Crane TP-410 example 4-11 (page 4-6): water at 180 F flows at 15 gpm through a flat heating coil of 1" Sch 40
    #pipe: 18 ft of straight pipe, two 90 deg bends and seven 180 deg bends, all with 4" bend radius.
    #Find the pressure drop from A to B. Bends use the repo's Bend class (textbook uses Crane r/d = 4 bend K).
    #Expected deviation: the Bend class (Rennels correlation via fluids.bend_rounded, with steel roughness) gives
    #K ~ 0.27 / 0.45 for the 90 / 180 deg bends vs Crane's 0.32 / 0.55, so the total comes out ~1.74 psi vs the
    #textbook 1.91 psi. Passing method='Crane' to Bend gives K ~ 0.30 / 0.52 and closes most of the gap.
    #Pipe friction agrees closely (f = 0.024 in both).
    from incompressible import Incompressible_Fluid, Line_Segment, Bend

    water = Incompressible_Fluid(density=ureg.Quantity(60.57, "lb/ft^3"), viscosity=ureg.Quantity(0.34, "cP"))
    ID = ureg.Quantity(1.049, "inch")
    D_si = ID.to("m").magnitude
    flow_rate = ureg.Quantity(15, "gal/min")
    bend_dias = 4.0 / 1.049
    roughness = ureg.Quantity(0.00015, "ft")

    components = [Line_Segment(roughness=roughness, id_val=ID, length=ureg.Quantity(18, "ft"),
                               elevation_change=0.0, name='18 ft 1" pipe')]
    components += [Bend(ID, 90, bend_dias, name=f'90 deg bend {i+1}', roughness=roughness) for i in range(2)]
    components += [Bend(ID, 180, bend_dias, name=f'180 deg bend {i+1}', roughness=roughness) for i in range(7)]

    Q = flow_rate.to("m^3/s").magnitude
    v = Q / (math.pi * D_si**2 / 4)
    Re = water.density_si * v * D_si / water.viscosity_si
    vel_head = 0.5 * water.density_si * v**2
    K_90 = -components[1].dP(water, flow_rate) / vel_head
    K_180 = -components[3].dP(water, flow_rate) / vel_head
    print(f'  Re = {Re:.4g}, K 90 deg bend = {K_90:.3f} (textbook 0.32), '
          f'K 180 deg bend = {K_180:.3f} (textbook 0.553)')
    dP = _chain_dP(components, water, flow_rate)
    print(f'  Total dP = {ureg.Quantity(-dP, "Pa").to("psi"):.3f~P}')
    print('Textbook solution: Re = 1.3e5, dP = 1.91 psi')
    print('The deviation between the Crane textbook and calculated solutions occurs due to the use of different correlations for the loss coefficient for bends.')
    print('This repo uses a more modern correlation via the python fluids library, while the Crane textbook uses an older correlation')

def test_Crane_4_12():
    #Crane TP-410 example 4-12 (page 4-7): 60 ft of 12" Sch 40 steel pipe containing a standard gate valve 10 ft from
    #the entrance discharges 60 F water to atmosphere from a reservoir. The entrance projects inward into the
    #reservoir and its center line is 12 ft below the water level. Find the diameter of a thin-plate orifice that
    #restricts the velocity to 10 ft/s with the gate valve wide open.
    #The repo's Orifice computes K from the Reader-Harris-Gallagher Cd (corner taps) via
    #fluids.flow_meter.discharge_coefficient_to_K, rather than Crane's chart-based K ~ (1-beta^2)/(C^2 beta^4),
    #so a bore within a few percent of the textbook value is expected.
    import warnings
    from scipy.optimize import brentq
    from incompressible import Incompressible_Fluid, Line_Segment, Valve, Orifice
    from fluids.fittings import K_gate_valve_Crane, entrance_distance

    water = Incompressible_Fluid(density=ureg.Quantity(62.371, "lb/ft^3"), viscosity=ureg.Quantity(1.1, "cP"))
    ID = ureg.Quantity(11.938, "inch")
    D_si = ID.to("m").magnitude
    WT_si = ureg.Quantity(0.406, "inch").to("m").magnitude
    roughness = ureg.Quantity(0.00015, "ft")
    v_target = ureg.Quantity(10, "ft/s").to("m/s").magnitude
    flow_rate = ureg.Quantity(v_target * math.pi * D_si**2 / 4, "m^3/s")
    dP_available = water.density_si * G_SI * ureg.Quantity(12, "ft").to("m").magnitude

    K_entrance = entrance_distance(D_si, t=WT_si, method='Crane')
    K_gate = K_gate_valve_Crane(D_si, D_si, angle=0.0)
    print(f'  K entrance = {K_entrance:.3f} (textbook 0.78), K gate valve = {K_gate:.3f} (textbook 0.10)')

    fixed_components = [Valve(ID, K=K_entrance, name='entrance (inward projecting)'),
                        Line_Segment(roughness=roughness, id_val=ID, length=ureg.Quantity(10, "ft"),
                                     elevation_change=0.0, name='10 ft 12" pipe'),
                        Valve(ID, K=K_gate, name='gate valve'),
                        Line_Segment(roughness=roughness, id_val=ID, length=ureg.Quantity(50, "ft"),
                                     elevation_change=0.0, name='50 ft 12" pipe'),
                        Valve(ID, K=1.0, name='exit')]
    dP_fixed = sum(c.dP(water, flow_rate) for c in fixed_components)
    K_fixed = -dP_fixed / (0.5 * water.density_si * v_target**2)
    print(f'  K total excluding orifice = {K_fixed:.3f} (textbook 2.72)')

    # Find the bore that consumes the remaining head at the target velocity.
    def residual(Do_si):
        return Orifice(D_si, Do_si).dP(water, flow_rate) + dP_fixed + dP_available

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Do_si = brentq(residual, 0.3 * D_si, 0.95 * D_si, xtol=1e-7)

    K_orifice = -Orifice(D_si, Do_si).dP(water, flow_rate) / (0.5 * water.density_si * v_target**2)
    print(f'  K orifice = {K_orifice:.3f} (textbook 5.0)')
    print(f'  Orifice bore = {ureg.Quantity(Do_si, "m").to("inch"):.2f~P}, beta = {Do_si / D_si:.3f}')
    print('Textbook solution: orifice bore = 8.1 in, beta = 0.68')

def test_Crane_4_13():
    #Crane TP-410 example 4-13 (page 4-7): fuel oil with density 0.815 g/cm^3 and kinematic viscosity 2.7 cSt flows
    #through 30 m of 50 mm ID steel pipe at 7.0 L/s. Find head loss in meters of fluid and pressure drop in
    #kg/cm^2, bar, and MPa.
    from incompressible import Incompressible_Fluid, Line_Segment

    rho = ureg.Quantity(0.815, "g/cm^3")
    nu = ureg.Quantity(2.7, "centistokes")
    oil = Incompressible_Fluid(density=rho, viscosity=(rho * nu).to("Pa*s"))
    ID = ureg.Quantity(50, "mm")
    flow_rate = ureg.Quantity(7.0, "L/s")

    pipe = Line_Segment(roughness=ureg.Quantity(0.00015, "ft"), id_val=ID, length=ureg.Quantity(30, "m"),
                        elevation_change=0.0)
    D_si = ID.to("m").magnitude
    v = flow_rate.to("m^3/s").magnitude / (math.pi * D_si**2 / 4)
    Re = v * D_si / nu.to("m^2/s").magnitude
    dP = -ureg.Quantity(pipe.dP(oil, flow_rate), "Pa")
    h_L = dP.magnitude / (oil.density_si * G_SI)
    print(f'  v = {v:.3f} m/s, Re = {Re:.4g}')
    print(f'  h_L = {h_L:.2f} m, dP = {dP.to("kgf/cm^2"):.3f~P}, {dP.to("bar"):.3f~P}, {dP.to("MPa"):.4f~P}')
    print('Textbook solution: v = 3.566 m/s, Re = 6.6e4, h_L = 8.95 m, dP = 0.729 kg/cm^2, 0.715 bar, 0.0715 MPa')

def test_Crane_4_14():
    #Crane TP-410 example 4-14 (page 4-8): water at 60 F flows at 400 gpm. P1 -> 110 ft of 4" Sch 40 pipe ->
    #5" x 4" reducing welding elbow (7.5" R) -> 75 ft 5" vertical riser -> 5" welding elbow (7.5" R) ->
    #150 ft of 5" Sch 40 pipe -> P2 at elevation 75 ft. Find velocity in both pipe sizes and P1 - P2.
    #The reducing elbow is modeled as Crane does: a sudden enlargement followed by a straight-size 5" elbow.
    #Contraction_Expansion includes the Bernoulli static-pressure recovery, i.e. the textbook (v2^2 - v1^2)/2g term.
    from incompressible import Incompressible_Fluid, Line_Segment, Bend, Contraction_Expansion

    water = Incompressible_Fluid(density=ureg.Quantity(62.371, "lb/ft^3"), viscosity=ureg.Quantity(1.1, "cP"))
    ID_4 = ureg.Quantity(4.026, "inch")
    ID_5 = ureg.Quantity(5.047, "inch")
    roughness = ureg.Quantity(0.00015, "ft")
    flow_rate = ureg.Quantity(400, "gal/min")
    bend_dias = 7.5 / 5.047

    elbow_5 = Bend(ID_5, 90, bend_dias, name='5" weld elbow', roughness=roughness)
    components = [Line_Segment(roughness=roughness, id_val=ID_4, length=ureg.Quantity(110, "ft"),
                               elevation_change=0.0, name='110 ft 4" pipe'),
                  Contraction_Expansion(ID_4, ID_5, name='4" -> 5" enlargement'),
                  Bend(ID_5, 90, bend_dias, name='5" x 4" reducing elbow', roughness=roughness),
                  Line_Segment(roughness=roughness, id_val=ID_5, length=ureg.Quantity(75, "ft"),
                               elevation_change=ureg.Quantity(75, "ft"), name='75 ft 5" riser'),
                  elbow_5,
                  Line_Segment(roughness=roughness, id_val=ID_5, length=ureg.Quantity(150, "ft"),
                               elevation_change=0.0, name='150 ft 5" pipe')]

    Q = flow_rate.to("m^3/s").magnitude
    v_4 = Q / (math.pi * ID_4.to("m").magnitude**2 / 4)
    v_5 = Q / (math.pi * ID_5.to("m").magnitude**2 / 4)
    K_elbow = -elbow_5.dP(water, flow_rate) / (0.5 * water.density_si * v_5**2)
    print(f'  v (4") = {ureg.Quantity(v_4, "m/s").to("ft/s"):.2f~P}, v (5") = {ureg.Quantity(v_5, "m/s").to("ft/s"):.2f~P}')
    print(f'  K 5" weld elbow (Bend class) = {K_elbow:.3f} (textbook 0.22)')
    dP = _chain_dP(components, water, flow_rate)
    print(f'  P1 - P2 = {ureg.Quantity(-dP, "Pa").to("psi"):.2f~P}')
    print('Textbook solution: v (4") = 10.08 ft/s, v (5") = 6.42 ft/s, P1 - P2 = 39.0 psi')

def test_Crane_4_15():
    #Crane TP-410 example 4-15 (page 4-9): water at 70 F is pumped at 100 gpm through 500 ft of 3" Sch 40 pipe
    #containing a 3" standard gate valve, a 2-1/2" globe lift check valve with wing-guided disc installed with
    #reducers in 3" pipe, and four 3" standard 90 deg threaded elbows, discharging to atmosphere 400 ft above the
    #pump. Find the total discharge head H and the brake horsepower for a pump with 70% efficiency.
    #For an incompressible single-diameter chain the order of components doesn't affect the total, so the pipe is
    #represented as one 500 ft segment rising 400 ft.
    from incompressible import Incompressible_Fluid, Line_Segment, Valve, CheckValve
    from fluids.fittings import ft_Crane, K_gate_valve_Crane, K_lift_check_valve_Crane

    water = Incompressible_Fluid(density=ureg.Quantity(62.305, "lb/ft^3"), viscosity=ureg.Quantity(0.95, "cP"))
    ID = ureg.Quantity(3.068, "inch")
    D_si = ID.to("m").magnitude
    D_valve_si = ureg.Quantity(2.469, "inch").to("m").magnitude
    flow_rate = ureg.Quantity(100, "gal/min")
    efficiency = 0.70

    fT = ft_Crane(D_si)
    K_elbow = 30.0 * fT
    K_gate = K_gate_valve_Crane(D_si, D_si, angle=0.0)
    K_check = K_lift_check_valve_Crane(D_valve_si, D_si, angled=False)
    print(f'  f_T = {fT:.4f} (textbook 0.018), K elbow = {K_elbow:.3f} (textbook 0.54), '
          f'K gate = {K_gate:.3f} (textbook 0.14), K check = {K_check:.2f} (textbook 27.0)')

    components = [Valve(ID, K=K_gate, name='gate valve'),
                  CheckValve(ID, K=K_check, name='lift check valve'),
                  Line_Segment(roughness=ureg.Quantity(0.00015, "ft"), id_val=ID, length=ureg.Quantity(500, "ft"),
                               elevation_change=ureg.Quantity(400, "ft"), name='500 ft 3" pipe (+400 ft)')]
    components += [Valve(ID, K=K_elbow, name=f'threaded elbow {i+1}') for i in range(4)]
    components.append(Valve(ID, K=1.0, name='exit'))

    dP = _chain_dP(components, water, flow_rate)
    H = -dP / (water.density_si * G_SI)
    bhp = -dP * flow_rate.to("m^3/s").magnitude / efficiency
    print(f'  H = {ureg.Quantity(H, "m").to("ft"):.1f~P}, bhp = {ureg.Quantity(bhp, "W").to("hp"):.2f~P}')
    print('Textbook solution: h_L = 21 ft, H = 421 ft, bhp = 15.2')

def test_Crane_4_17():
    #Crane TP-410 example 4-17 (page 4-10): crude oil, 30 deg API at 15.6 C with a viscosity of 75 SSU (12.5 cP), flows
    #through 12" Sch 30 steel pipe at 1900 barrels/hour. The pipeline is 50 miles long with discharge 2000 ft above
    #the pump inlet. Find the brake horsepower of a pump with 67% efficiency.
    from incompressible import Incompressible_Fluid, Line_Segment

    oil = Incompressible_Fluid.from_api_gravity(30, ureg.Quantity(12.5, "cP"))
    ID = ureg.Quantity(12.09, "inch")
    D_si = ID.to("m").magnitude
    roughness = ureg.Quantity(0.00015, "ft")
    length = ureg.Quantity(50, "mile")
    flow_rate = ureg.Quantity(1900, "oil_bbl/hr")
    efficiency = 0.67

    flat = Line_Segment(roughness=roughness, id_val=ID, length=length, elevation_change=0.0)
    rising = Line_Segment(roughness=roughness, id_val=ID, length=length, elevation_change=ureg.Quantity(2000, "ft"))

    Q = flow_rate.to("m^3/s").magnitude
    Re = oil.density_si * Q / (math.pi * D_si**2 / 4) * D_si / oil.viscosity_si
    dP_friction = -flat.dP(oil, flow_rate)
    dP_total = -rising.dP(oil, flow_rate)
    h_L = dP_friction / (oil.density_si * G_SI)
    H = dP_total / (oil.density_si * G_SI)
    bhp = dP_total * Q / efficiency
    print(f'  rho = {ureg.Quantity(oil.density_si, "kg/m^3").to("lb/ft^3"):.2f~P}, Re = {Re:.4g}')
    print(f'  Friction dP = {ureg.Quantity(dP_friction, "Pa").to("psi"):.1f~P}, h_L = {ureg.Quantity(h_L, "m").to("ft"):.0f~P}')
    print(f'  H = {ureg.Quantity(H, "m").to("ft"):.0f~P}, bhp = {ureg.Quantity(bhp, "W").to("hp"):.0f~P}')
    print('Textbook solution: rho = 54.64 lb/ft^3, Re = 24300, dP = 533 psi, h_L = 1405 ft, H = 3405 ft, bhp = 1496 (say 1500)')

def test_Crane_4_25():
    #Crane TP-410 example 4-25 (page 4-16): a rectangular concrete overflow aqueduct, 25 ft high and 16.5 ft wide, with
    #absolute roughness 0.01 ft, runs 1000 ft from a reservoir. The reservoir surface is 200 ft above the outlet.
    #Find the discharge rate in cfs for 60 F water. Sharp-edged entrance (K = 0.5) and exit to atmosphere (K = 1.0).
    #The duct is a noncircular Line_Segment (hydraulic diameter 4*R_H = 4*A/P_wetted). The 200 ft of head is applied as
    #the reservoir node pressure, so the duct is entered as horizontal to avoid counting the elevation twice.
    #Entrance and exit are Valve components; a Valve only uses Di to compute flow area, so they are given the
    #area-equivalent diameter sqrt(4A/pi) so that their velocity head matches the duct velocity q/A.
    #Expected deviation in Re only: the textbook's Re = 473 q rho / (R_H mu) is the circular-pipe formula, which implicitly
    #uses a flow area of pi*D_h^2/4 = 310 ft^2 instead of the actual 412.5 ft^2, overstating Re by ~1.33x
    #(1.64e8 vs rho*v*D_h/mu = 1.24e8). The flow is fully turbulent either way, so f and the discharge are unaffected.
    from network import Network
    from incompressible import Incompressible_Fluid, Line_Segment, Valve

    water = Incompressible_Fluid(density=ureg.Quantity(62.371, "lb/ft^3"), viscosity=ureg.Quantity(1.1, "cP"))
    height = ureg.Quantity(25, "ft").to("m").magnitude
    width = ureg.Quantity(16.5, "ft").to("m").magnitude
    area = height * width
    D_h = 4 * area / (2 * (height + width))
    D_area_equiv = math.sqrt(4 * area / math.pi)

    duct = Line_Segment(roughness=ureg.Quantity(0.01, "ft"), flow_area=area, hydraulic_diameter=D_h,
                        noncircular=True, length=ureg.Quantity(1000, "ft"), elevation_change=0.0, name='aqueduct')
    components = [Valve(D_area_equiv, K=0.5, name='entrance (sharp)'),
                  duct,
                  Valve(D_area_equiv, K=1.0, name='exit')]
    print(f'  Hydraulic radius = {ureg.Quantity(D_h / 4, "m").to("ft"):.2f~P} (textbook 4.97 ft), '
          f'D_h = {ureg.Quantity(D_h, "m").to("ft"):.2f~P} (textbook 19.88 ft)')

    P_atm = ureg.Quantity(14.696, "psi").to("Pa").magnitude
    P_reservoir = P_atm + water.density_si * G_SI * ureg.Quantity(200, "ft").to("m").magnitude

    net = Network()
    net.add_node("reservoir", P=P_reservoir)
    net.add_node("outlet", P=P_atm)
    net.add_edge("aqueduct", "reservoir", "outlet", components)

    # The solver's default 10 kg/s starting guess is ~5 orders of magnitude too small for this aqueduct and it stalls,
    # so seed it from a rough head-loss estimate with an assumed f = 0.02: v = sqrt(2 g h / (K_entrance + K_exit + f L/D_h)).
    K_estimate = 0.5 + 1.0 + 0.02 * duct.profile[-1][0] / D_h
    v_estimate = math.sqrt(2 * (P_reservoir - P_atm) / water.density_si / K_estimate)
    result = net.solve_for_flow_rate(water, inlet="reservoir", outlet="outlet",
                                     P_inlet=P_reservoir, P_outlet=P_atm,
                                     mdot_init_kgs=water.density_si * v_estimate * area)

    Q = result["Q_ext_m3s"]["reservoir"]
    v = Q / area
    Re = water.density_si * v * D_h / water.viscosity_si
    f = -2 * duct.dP(water, ureg.Quantity(Q, "m^3/s")) * D_h / (duct.profile[-1][0] * water.density_si * v**2)
    print(f'  Re = {Re:.3g}, f = {f:.4f} (textbook 0.017)')
    print(f'  v = {ureg.Quantity(v, "m/s").to("ft/s"):.2f~P}, Q = {ureg.Quantity(Q, "m^3/s").to("ft^3/s"):.0f~P}')
    print('Textbook solution: Re = 1.64e8, f = 0.017, Q = 30500 cfs')

def test_Crane_4_16():
    #Crane TP 410 example 4-16. Air at 65 psig, 110 F flows through 75 ft of 1" S/40 pipe at 100 scf/minute rate. Find pressure drop and velocity in ft/minute
    from compressible_flow import (
        Line_Segment, Bend, Contraction_Expansion, _build_phase_limits,
        _safe_update_PT, compressible_changing_area_K,
        compressible_pipe_segment, _resolve_mdot, FlowState,
    )

    roughness = ureg.Quantity(0.00015, "ft")
    seg_length = ureg.Quantity(75, "ft")
    OD = ureg.Quantity(1.315, "inch")
    WT = ureg.Quantity(0.133, "inch")
    ID = OD - 2*WT
    viscosity = None #use the abstract state viscosity
    area = ID**2/4*math.pi

    seg = Line_Segment(roughness = roughness, id_val = ID, length = seg_length, elevation_change=0.0)

    P_in = ureg.Quantity(65+14.696, "psi").to("Pa").magnitude #65 psig
    T_in = ureg.Quantity(115, "degF").to("degK").magnitude   # K

    AS = composition.define_composition(
        y_Nitrogen = 0.79,
        y_Oxygen = 0.21,
        eos = "HEOS"
    )
    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)

    AS.update(CP.PT_INPUTS, P_in, T_in)

    Q_scfd = ureg.Quantity(100.0, "scf/min")

    mdot = _resolve_mdot(Q_scfd, AS)

    v_in = ureg.Quantity(mdot / AS.rhomass() / area.to("m^2").magnitude, "m/s").to("ft/min")


    print(f'  inlet: P={ureg.Quantity(P_in,"Pa").to("psi"):.4f}, T={T_in:.4g} K, v_in = {v_in}')
    fs = FlowState(
        AS, mdot, A=seg.inlet_area_si, z=0.0,
        T_cricondentherm=T_cric, P_cricondenbar=P_bar,
        T_critical=T_c, P_critical=P_c,
    )
    seg.dP_dT(fs, isothermal=True, mu=viscosity)
 
    P_out = AS.p()
    T_out = AS.T()

    rho_out = AS.rhomass()
    area_out = seg.profile[-1][3]
    v_out = _resolve_mdot(Q_scfd, AS) / (rho_out * area_out)
    Ma_out = v_out / AS.speed_sound()

    print(f'  outlet: P={ureg.Quantity(P_out,"Pa").to("psi"):.4f} psi, v = {ureg.Quantity(v_out,"m/s").to("ft/min"):.4f}, T = {T_out}K')
    print(f'dP = {ureg.Quantity(P_out-P_in,"Pa").to("psi"):.4f}')
    print('Textbook solution: 3367 ft/min upstream, 3483 ft/min downstream, dP = 2.61 psi')

def test_Crane_4_10():
    #Crane example 4-10 - pressure drop of 600 psig, 850F steam through 400 ft of 6" S/80 pipe at 90,000 lb/hr rate. 
    # The problem statement doesn't say what sequence the fittings are in, so we will just evaluate pipe -> elbows -> valves
    from compressible_flow import (
        Line_Segment, Bend, Contraction_Expansion, Valve,
        _build_phase_limits, _safe_update_PT, compressible_changing_area_K,
        compressible_pipe_segment, _resolve_mdot, FlowState,
    )
    import fluids.units as fittings
    roughness = ureg.Quantity(0.00015, "ft")
    seg_length = ureg.Quantity(400, "ft")
    OD = ureg.Quantity(6.625, "inch")
    WT = ureg.Quantity(0.432, "inch")
    ID = OD - 2*WT
    viscosity = None #use the abstract state viscosity
    area = ID**2/4*math.pi

    
    #initialize components
    #line segment
    seg = Line_Segment(roughness = roughness, id_val = ID, length = seg_length, elevation_change=0.0)
    
    #three elbows
    elbow = []
    for i in range(3):
        elbow.append(Bend(Di=ID, ang_deg = 90, bend_dias=1.5))
    
    #6x4 gate valve - "angle" given as 2 * arctan(0.110) = 12.56 degrees in problem statement
    k_gate = fittings.K_gate_valve_Crane(D1=ureg.Quantity(4.0, "inch"), D2 = ID, angle=12.56*ureg.degrees) 
    print(f'K gate valve = {k_gate}')
    Gate_valve = Valve(Di = ID, K = k_gate)

    #6" y-pattern globe valve - seat diameter 0.9x ID of S/80 pipe
    k_globe = fittings.K_angle_valve_Crane(D1 = 0.9*ID, D2 = ID)
    print(f'K globe valve = {k_globe}')
    Globe_valve = Valve(Di = ID, K = k_globe)

    P_in = ureg.Quantity(600+14.696, "psi").to("Pa").magnitude #600 psig
    T_in = ureg.Quantity(850, "degF").to("degK").magnitude   # K

    AS = composition.define_composition(
        y_Water = 1.0,
        eos = "HEOS"
    )
    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)

    AS.update(CP.PT_INPUTS, P_in, T_in)

    mass_flow_rate = ureg.Quantity(90000.0, "lb/hr")

    mdot = _resolve_mdot(mass_flow_rate, AS)

    v_in = mdot / AS.rhomass() / area.to("m^2").magnitude

    Ma_in = v_in /AS.speed_sound()

    print(f'  inlet: P={ureg.Quantity(P_in,"Pa").to("psi"):.4f}, T={T_in:.4g} K, Ma={Ma_in:.4f}')

    P_cur = P_in
    fs = FlowState(
        AS, mdot, A=seg.inlet_area_si, z=0.0,
        T_cricondentherm=T_cric, P_cricondenbar=P_bar,
        T_critical=T_c, P_critical=P_c,
    )
    seg.dP_dT(fs, isothermal=False)

    print(f' dP pipe={ureg.Quantity(AS.p() - P_cur,"Pa").to("psi"):.4f} psid')
    P_cur = AS.p()
    #three elbows
    for i in range(3):
        elbow[i].dP_dT(fs)
        print(f' dP elbow {i+1}={ureg.Quantity(AS.p() - P_cur,"Pa").to("psi"):.4f} psid')
        P_cur = AS.p()

    Gate_valve.dP_dT(fs)
    print(f' dP gate={ureg.Quantity(AS.p() - P_cur,"Pa").to("psi"):.4f} psid')
    P_cur = AS.p()
    Globe_valve.dP_dT(fs)
    print(f' dP globe={ureg.Quantity(AS.p() - P_cur,"Pa").to("psi"):.4f} psid')
    P_cur = AS.p()
    P_out = AS.p()
    T_out = AS.T()

    rho_out = AS.rhomass()
    area_out = seg.profile[-1][3]
    v_out = mdot / (rho_out * area_out)
    Ma_out = v_out / AS.speed_sound()

    print(f'  outlet: P={ureg.Quantity(P_out,"Pa").to("psi"):.4f} psi, v = {ureg.Quantity(v_out,"m/s").to("ft/s"):.4f}, T = {T_out}K')
    print(f'dP = {ureg.Quantity(P_out-P_in,"Pa").to("psi"):.4f}')
    print('Textbook solution: 40.1 psi drop')




def test_Crane_4_18():
    #Crane 4-18 example:
    #Natural gas pipeline, 14" diameter Schedule 20 pipe, 100 miles long. Inlet pressure 1300 psia, outlet pressure 300 psia, average temperature 40 F (isothermal assumption)
    #Gas composition 75% methane, 21% ethane, 4% propane. 
    #Find flow rate in MMSCFD. Textbook gives three solutions, using Simplified Compressible Flow formula, Weymouth formula, and Panhandle formula.
    from compressible_flow import (
        Line_Segment, Bend, Contraction_Expansion, _build_phase_limits,
        _safe_update_PT, compressible_changing_area_K,
        compressible_pipe_segment, _resolve_mdot, FlowState,
    )
    csv_path = os.path.join(os.path.dirname(__file__), "Pipe_profiles/testprofile_crane.csv")
    roughness = ureg.Quantity(0.00015, "ft")
    seg_length = ureg.Quantity(100, "miles")
    OD = ureg.Quantity(14.0, "inch")
    WT = ureg.Quantity(0.312, "inch")
    ID = OD - 2*WT
    # viscosity = 1.1e-5 #Pa*s, given in problem.
    viscosity = None #use the abstract state viscosity

    seg = Line_Segment(roughness = roughness, id_val = ID, length = seg_length, elevation_change=0.0)
    P_target = ureg.Quantity(300, "psi").to("Pa").magnitude
    P_in = ureg.Quantity(1300, "psi").to("Pa").magnitude
    T_in = ureg.Quantity(40, "degF").to("degK").magnitude   # K

    AS = composition.define_composition(
        y_Methane = 0.75,
        y_Ethane = 0.21,
        y_Propane=0.04,
        eos = "HEOS"
    )
    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)

    tolerance_Pa = ureg.Quantity(0.01, "psi").to("Pa").magnitude

    Q_mmscfd = 125.5  # initial guess, iterate until P_out matches P_target

    # Bisection bracket in mmscf/day; None until that side has been evaluated
    Q_low = None   # highest Q tried that gives P_out > P_target (need more flow)
    Q_high = None  # lowest Q tried that gives P_out < P_target (need less flow)

    for iteration in range(30):
        AS.update(CP.PT_INPUTS, P_in, T_in)
        Q_scfd = ureg.Quantity(Q_mmscfd, "mmscf/day")
        print(f'Guess: {Q_scfd}')
        rho_in = AS.rhomass()
        area_in = seg.profile[0][3]
        v_in = _resolve_mdot(Q_scfd, AS) / (rho_in * area_in)
        Ma_in = v_in / AS.speed_sound()

        try:
            fs = FlowState(
                AS, _resolve_mdot(Q_scfd, AS), A=seg.inlet_area_si, z=0.0,
                T_cricondentherm=T_cric, P_cricondenbar=P_bar,
                T_critical=T_c, P_critical=P_c,
            )
            seg.dP_dT(fs, isothermal=True, mu=viscosity)
        except RuntimeError as e:
            # Flow too high — segment failed to converge (likely approaching choked flow)
            print(f'Iteration {iteration + 1}: Q = {Q_mmscfd:.4f} mmscf/day — solver failed, treating as upper bound')
            print(f'  ({e})\n')
            Q_high = Q_mmscfd
            if Q_low is not None:
                Q_mmscfd = (Q_low + Q_high) / 2
            else:
                Q_mmscfd = Q_mmscfd / 2
            continue

        P_out = AS.p()
        T_out = AS.T()

        rho_out = AS.rhomass()
        area_out = seg.profile[-1][3]
        v_out = _resolve_mdot(Q_scfd, AS) / (rho_out * area_out)
        Ma_out = v_out / AS.speed_sound()

        P_out_psi = ureg.Quantity(P_out, "Pa").to("psi").magnitude
        dP_psi = ureg.Quantity(P_out - P_in, "Pa").to("psi").magnitude
        error_psi = ureg.Quantity(P_out - P_target, "Pa").to("psi").magnitude

        print(f'Iteration {iteration + 1}: Q = {Q_mmscfd:.4f} mmscf/day')
        print(f'  inlet: P={ureg.Quantity(P_in,"Pa").to("psi"):.4f}, T={T_in:.4g} K, Ma={Ma_in:.4f}')
        print(f'  outlet: P={P_out_psi:.4g} psi, T={T_out:.4g} K, Ma={Ma_out:.4f}')
        print(f'  dP = {dP_psi:.4f} psi, P_error = {error_psi:+.4f} psi\n')

        if abs(P_out - P_target) < tolerance_Pa:
            print(f'Converged after {iteration + 1} iteration(s).')
            break

        # Higher Q → more pressure drop → lower P_out
        if P_out > P_target:
            Q_low = Q_mmscfd   # need more flow; record as lower bound
        else:
            Q_high = Q_mmscfd  # need less flow; record as upper bound

        if Q_low is not None and Q_high is not None:
            Q_mmscfd = (Q_low + Q_high) / 2
        else:
            Q_mmscfd = Q_mmscfd * (P_out / P_target)
    print('The textbook solution is given using 3 methods --\n Isothermal equation: 107.8 mmscfd, Weymouth equation: 105. 1 mmscfd, Panhandle equation: 128.2 mmscfd')

def test_Crane_4_20():
    #Steam header at 170 psia with saturated steam feeds a 30 feet of 2" Sch-40 pipe with one SR 90 ell and fully open convention plug type disc globe valve. End of pipe is at atmospheric pressure.
    #Find flow rate in lb/hr
    #NOTE this problem is a dead end for this program, because it starts as saturated vapor and immediately goes two-phase upon expansion. Two-phase fluids are not currently supported but are subject for future improvment.
    from compressible_flow import (
        Line_Segment, Bend, Contraction_Expansion, Valve,
        _build_phase_limits, _safe_update_PT, compressible_changing_area_K,
        compressible_pipe_segment, _resolve_mdot, FlowState,
    )
    from fluids import fittings
    roughness = ureg.Quantity(0.00015, "ft")
    seg_length = ureg.Quantity(30, "ft")
    OD = ureg.Quantity(2.375, "inch")
    WT = ureg.Quantity(0.154, "inch")
    P_in = ureg.Quantity(170, "psi").to("Pa").magnitude
    ID = OD - 2*WT

    fitting_list = []

    seg = Line_Segment(roughness = roughness, id_val = ID, length = seg_length, elevation_change=0.0)
    fitting_list.append(seg)

    elbow = Bend(Di = ID, ang_deg = 90, bend_dias = 1.0)
    fitting_list.append(elbow)

    k_valve = fittings.K_globe_valve_Crane(D1 = ID.to("m").magnitude, D2 = ID.to("m").magnitude)

    valve = Valve(Di = ID, K = k_valve)
    fitting_list.append(valve)


    M_target = 0.97


    AS = composition.define_composition(
        y_Water = 1,
        eos = "HEOS"
    )
    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)
    
    tolerance_Ma = 0.002

    mdot =   ureg.Quantity(100, "lb/hr") # initial guess, iterate until P_out matches P_target

    # Bisection bracket on mass flow rate; None until that side has been evaluated
    mdot_low = None   # highest mdot tried that gives P_out > P_target (need more flow)
    mdot_high = None  # lowest mdot tried that gives P_out < P_target (need less flow)

    for iteration in range(30):
        AS.update(CP.PQ_INPUTS, P_in, 1.0)
        print(f'Guess: {mdot}')
        rho_in = AS.rhomass()
        area_in = seg.profile[0][3]
        v_in = _resolve_mdot(mdot, AS) / (rho_in * area_in)
        Ma_in = v_in / AS.speed_sound()

        try:
            fs = FlowState(
                AS, _resolve_mdot(mdot, AS), A=seg.inlet_area_si, z=0.0,
                T_cricondentherm=T_cric, P_cricondenbar=P_bar,
                T_critical=T_c, P_critical=P_c,
            )
            seg.dP_dT(fs, isothermal=False)
            #next, the elbow
            elbow.dP_dT(fs)
            #and the valve
            valve.dP_dT(fs)
        except RuntimeError as e:
            # Flow too high — segment failed to converge (likely approaching choked flow)
            print(f'Iteration {iteration + 1}: mdot = {mdot.to("lb/hr").magnitude:.4f} lb/hr — solver failed, treating as upper bound')
            print(f'  ({e})\n')
            mdot_high = mdot
            if mdot_low is not None:
                mdot = (mdot_low + mdot_high) / 2
            else:
                mdot = mdot / 2
            continue

        P_out = AS.p()
        T_out = AS.T()

        rho_out = AS.rhomass()
        area_out = seg.profile[-1][3]
        v_out = _resolve_mdot(mdot, AS) / (rho_out * area_out)
        Ma_out = v_out / AS.speed_sound()


        error_Ma = Ma_out - M_target

        print(f'Iteration {iteration + 1}: mdot = {mdot.to("lb/hr").magnitude:.4f} lb/hr')
        print(f'  inlet:  P={ureg.Quantity(P_in,"Pa").to("psi"):.4f}, Ma={Ma_in:.4f}')
        print(f'  outlet: P={ureg.Quantity(P_out,"Pa").to("psi"):.4f}, T={T_out:.4g} K, Ma={Ma_out:.4f}')
        print(f'  Ma_error = {error_Ma:+.4f}\n')

        if abs(error_Ma) < tolerance_Ma:
            print(f'Converged after {iteration + 1} iteration(s).')
            break

        # Higher mdot → higher outlet Mach
        if Ma_out < M_target:
            mdot_low = mdot   # need more flow; record as lower bound
        else:
            mdot_high = mdot  # need less flow; record as upper bound

        if mdot_low is not None and mdot_high is not None:
            mdot = (mdot_low + mdot_high) / 2
        else:
            mdot = mdot * (M_target / Ma_out)

def test_Crane_4_21():
    #Fanno flow example from Crane textbook. 125 psig/139.696 psia coke oven gas at 140 F with a specific gravity of 0.42 flows through
    # 20 ft of 3" Sch 40 pipe to atmosphere.
    import warnings
    from compressible_flow import (
        Line_Segment, Contraction_Expansion,
        _build_phase_limits, _safe_update_PT, _safe_flowstate_update_PT,
        FlowState, _fanno_choke_mdot, _ideal_gas_G_max,
    )
    from fluids import fittings
    roughness = ureg.Quantity(0.00015, "ft")
    seg_length = ureg.Quantity(20, "ft")
    OD = ureg.Quantity(3.5, "inch")
    WT = ureg.Quantity(0.216, "inch")
    # Crane gives the 139.7 psia / 140 F header as STAGNATION conditions, with
    # a K=0.5 sharp-entrance loss into the pipe (Crane total K = f*L/D + 0.5
    # entrance + 1.0 exit = 2.87; the exit term does not affect a choked exit).
    P0 = ureg.Quantity( 125.0 + 14.696, "psi").to("Pa").magnitude   # stagnation P
    T0 = ureg.Quantity(140.0, "degF").to("K").magnitude             # stagnation T
    ID = OD - 2*WT

    #The textbook gives no composition for the coke oven gas, so we will just guess a plausible composition that has
    # a similar specific gravity and ratio of specific heats. This mix has gamma = 1.35 and sg = 0.413.
    AS = composition.define_composition(
        y_Methane         = 0.3,
        y_Ethane          = 0.03,
        y_Nitrogen        = 0.07,
        y_Hydrogen        = 0.5,
        y_CarbonDioxide   = 0.03,
        y_CarbonMonoxide  = 0.07,
        eos = "HEOS")
    
    
    # Model the header as a near-stagnation reservoir (large area, v~=0) and the
    # pipe entrance as a sharp contraction to the pipe ID.  The contraction
    # converts the stagnation state to the pipe-inlet static state AND applies
    # the entrance loss; contraction_sharp from a huge area gives K ~= 0.5.
    A_big   = 1.0                                  # m^2, arbitrarily large reservoir
    Di_US   = ureg.Quantity((4.0 * A_big / math.pi) ** 0.5, "m")
    entrance = Contraction_Expansion(Di_US=Di_US, Di_DS=ID)
    seg = Line_Segment(roughness=roughness, id_val=ID, length=seg_length,
                       elevation_change=0.0)

    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)
    _safe_update_PT(AS, P0, T0, T_cric, P_bar, T_c, P_c)

    K_entrance = fittings.contraction_sharp(Di1=Di_US.to("m").magnitude,
                                            Di2=ID.to("m").magnitude)
    print(f'Gas spec. gravity = {(AS.molar_mass() / 0.02896546):.3f}') #air molar mass = 0.02896546 kg/mol
    print(f'Gamma = {AS.cpmolar()/AS.cvmolar():.4f}')
    print(f'Entrance contraction K (downstream-referenced) = {K_entrance:.4f}')

    fs = FlowState(
        AS, 0.0, A=A_big, z=0.0,
        T_cricondentherm=T_cric, P_cricondenbar=P_bar,
        T_critical=T_c, P_critical=P_c,
        )

    # Forward chain: re-anchor to the stagnation reservoir, then march the
    # sharp entrance and the pipe.  seg.dP_dT raises at its Ma>=0.98 reactive
    # gate, so the largest mdot the chain passes is the choked flow rate.
    def forward_at_mdot(mdot_trial):
        _safe_flowstate_update_PT(fs, P0, T0)
        fs.A    = A_big
        fs.z    = 0.0
        fs.mdot = mdot_trial
        entrance.dP_dT(fs)
        seg.dP_dT(fs)

    # Loose upper bound on the choke: ideal-gas sonic mass flux at the pipe
    # area.  The true Fanno choke is lower; _fanno_choke_mdot bisects down to it.
    A_pipe          = seg.profile[-1][3]
    mdot_infeasible = _ideal_gas_G_max(AS) * A_pipe
    mdot_seed       = 0.1 * mdot_infeasible

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mdot_choke, P_exit, T_exit, *_ = _fanno_choke_mdot(
            forward_at_mdot, fs,
            mdot_seed=mdot_seed,
            mdot_infeasible=mdot_infeasible,
        )

    ndot = ureg.Quantity(mdot_choke / AS.molar_mass(), 'mol/s').to('scf/h')
    print(f'Choked flow rate: {ndot:.4e}  '
          f'(pipe exit P={ureg.Quantity(P_exit, "Pa").to("psi").magnitude:.1f} psia, '
          f'T={T_exit:.1f} K, Ma~0.98)')
    print('Crane textbook solution: 1.028e6 scfh')

def test_Crane_4_22():
    #Fanno flow example from Crane textbook. Air measured at 19.3 psig/34 psia at 100 F flows through
    # 10 ft of 1/2" Sch 80 pipe to atmosphere.
    import warnings
    from compressible_flow import (
        Line_Segment, Contraction_Expansion,
        _build_phase_limits, _safe_update_PT, _safe_flowstate_update_PT,
        FlowState, _solve_mdot_for_outlet_P, _fanno_choke_mdot, _ideal_gas_G_max,
    )
    from fluids import fittings
    roughness = ureg.Quantity(0.00015, "ft")
    seg_length = ureg.Quantity(10, "ft")
    OD = ureg.Quantity(0.84, "inch")
    WT = ureg.Quantity(0.147, "inch")
    # Crane gives the 19.3 psig / 100 F conditions as FLOWING conditions
    # Crane total K = f*L/D + 1.0 exit = 7.04.
    P0 = ureg.Quantity( 19.3 + 14.696, "psi").to("Pa").magnitude   # initial P
    T0 = ureg.Quantity(100.0, "degF").to("K").magnitude             # initial T
    ID = OD - 2*WT
    P2 = ureg.Quantity(14.696, "psi").to("Pa").magnitude            #Outlet pressure

    A_pipe = math.pi * (ID**2)/4.0
    A_pipe_si = A_pipe.to("m^2").magnitude

    AS = composition.define_composition(
        y_Oxygen         = 0.21,
        y_Nitrogen       = 0.79,
        eos = "HEOS")

  
    A_big   = 1.0                                  # m^2, arbitrarily large exit conditions
    Di_DS   = ureg.Quantity((4.0 * A_big / math.pi) ** 0.5, "m")

    seg = Line_Segment(roughness=roughness, id_val=ID, length=seg_length, elevation_change=0.0)
    sharp_exit = Contraction_Expansion(Di_US=ID, Di_DS=Di_DS)

    T_cric, P_bar, T_c, P_c = _build_phase_limits(AS)
    _safe_update_PT(AS, P0, T0, T_cric, P_bar, T_c, P_c)

    K_exit = fittings.diffuser_sharp(Di1=ID.to("m").magnitude, Di2 = Di_DS.magnitude)

    print(f'Gamma = {AS.cpmolar()/AS.cvmolar():.4f}')
    print(f'Exit expansion K (upstream-referenced) = {K_exit:.4f}')

    fs = FlowState(
        AS, 0.0, A=A_pipe_si, z=0.0,
        T_cricondentherm=T_cric, P_cricondenbar=P_bar,
        T_critical=T_c, P_critical=P_c,
        )

    # Forward chain: re-anchor to the inlet conditions, then march the
    # pipe and sharp exit.  seg.dP_dT raises at its Ma>=0.98 reactive
    # gate, so the largest mdot the chain passes is the choked flow rate.
    def forward_at_mdot(mdot_trial):
        _safe_flowstate_update_PT(fs, P0, T0)
        fs.A    = A_pipe_si
        fs.z    = 0.0
        fs.mdot = mdot_trial
        seg.dP_dT(fs)

        #Note that including the sharp expansion is basically pointless. The K-factor should be about 1.0
        #which means that all of the kinetic energy will just be dumped into thermal energy without any corresponding
        #increase in pressure. But I'll keep it in for the sake of matching the Crane problem setup.
        sharp_exit.dP_dT(fs)

    # Loose upper bound on the choke: ideal-gas sonic mass flux at the pipe area
    A_pipe_exit     = seg.profile[-1][3]
    mdot_infeasible = _ideal_gas_G_max(AS) * A_pipe_exit
    mdot_seed       = 0.1 * mdot_infeasible

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mdot_choke, P_exit, T_exit, *_ = _fanno_choke_mdot(
            forward_at_mdot, fs,
            mdot_seed=mdot_seed,
            mdot_infeasible=mdot_infeasible,
        )

    #Now we have the max choked flow rate, feed that to the function that solves mdot for the outlet pressure.

    mdot_solved = _solve_mdot_for_outlet_P(fs, P2, forward_at_mdot, mdot_choke)

    # Alternative option - just use the dmdot_dT function, ignoring the expansion. Should give essentially the same answer
    # since a K=1 expansion just dumps all of the kinetic energy without increasing pressure.
    # seg.dmdot_dT(fs, P2)
    # mdot_solved = fs.mdot

    #Next, we need to re-run the solved flow rate to find the pipe exit conditions - we didn't record them the first time around as 
    # we were solving for the flow rate to match the given outlet pressure.

    _safe_flowstate_update_PT(fs, P0, T0)
    fs.A    = A_pipe_si
    fs.z    = 0.0
    fs.mdot = mdot_solved
    seg.dP_dT(fs)
    Ma_pipe_exit = fs.Ma
    P_pipe_exit  = fs.P
    T_pipe_exit  = fs.T

    ndot = ureg.Quantity(mdot_solved / AS.molar_mass(), 'mol/s').to('scf/min')
    print(f'Calculated flow rate: {ndot:.4e}  '
          f'(pipe exit P={ureg.Quantity(P_pipe_exit, "Pa").to("psi").magnitude:.1f} psia, '
          f'T={T_pipe_exit:.1f} K, Ma = {Ma_pipe_exit:.4f})')
    print('Crane textbook solution: 62.7 scfm')

    

def test_Crane_7_36():
    #Crane TP-410 (2009) example 7-36, as quoted in the fluids library documentation for
    #K_run_diverging_Crane / K_branch_diverging_Crane (https://fluids.readthedocs.io/fluids.fittings.html):
    #a DN150 schedule 80 wye (Di = 0.146 m) has 1515 L/min of water exiting the straight leg and 950 L/min
    #exiting through a 45 deg branch.  Textbook loss coefficients (referenced to the combined inlet stream):
    #branch K = 0.4640, run K = -0.06809.
    #Exercises the generic Fitting: each leg is a separate component that only sees its own flow, so the
    #split is supplied as branch_fraction and K is re-referenced from the combined stream to the leg's own
    #inlet velocity head.  The negative run K is clamped to zero (pressure gain ignored).
    import warnings
    from incompressible import Incompressible_Fluid, Fitting

    water = Incompressible_Fluid(density=ureg.Quantity(998.0, "kg/m^3"), viscosity=ureg.Quantity(1.0, "cP"))
    Di = ureg.Quantity(0.146, "m")
    Q_run = ureg.Quantity(1515.0, "L/min")
    Q_br = ureg.Quantity(950.0, "L/min")
    f_br = (Q_br / (Q_run + Q_br)).to("").magnitude
    geom = {"D_run": Di, "D_branch": Di, "angle": 45}

    run = Fitting("K_run_diverging_Crane", geom, branch_fraction=f_br, name="run leg")
    branch = Fitting("K_branch_diverging_Crane", geom, branch_fraction=f_br, name="branch leg")

    A = math.pi * Di.to("m").magnitude ** 2 / 4.0
    v_comb = (Q_run + Q_br).to("m^3/s").magnitude / A
    rho = water.density_si
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dP_run = run.dP(water, Q_run)
    dP_br = branch.dP(water, Q_br)
    dP_br_hand = -branch.K_raw_last * 0.5 * rho * v_comb ** 2

    print(f'  branch fraction = {f_br:.4f}, combined-stream velocity = {v_comb:.3f} m/s')
    print(f'  K branch = {branch.K_raw_last:.4f} (textbook 0.4640)')
    print(f'  K run    = {run.K_raw_last:.5f} (textbook -0.06809)')
    print(f'  branch leg dP = {dP_br:.2f} Pa (K_branch * rho * v_comb^2 / 2 = {dP_br_hand:.2f} Pa)')
    print(f'  run leg dP    = {dP_run:.2f} Pa (negative K clamped to 0; warned: {len(caught) == 1})')
    assert abs(branch.K_raw_last - 0.4640) < 5e-4 and abs(run.K_raw_last + 0.06809) < 5e-5
    assert abs(dP_br - dP_br_hand) < 1e-9 * abs(dP_br_hand) and dP_run == 0.0
    print('Textbook solution: K branch = 0.4640, K run = -0.06809')

if __name__ == "__main__":

    print('Zucker & Biblarz unnumbered example in section 5.7 (isentropic converging nozzle):')
    test_ZuckerBiblarz5_7()

    print('--------------------------------------------------------')
    print('Zucker & Biblarz example 9.3 (Fanno flow):')
    test_ZuckerBiblarz9_3()

    print('--------------------------------------------------------')
    print('de Nevers example 8.10 (isentropic converging nozzle and Fanno flow):')
    test_deNevers8_10()

    print('--------------------------------------------------------')
    print('Zucker & Biblarz example 10.3 (Rayleigh flow):')
    test_ZuckerBiblarz10_3()

    print('--------------------------------------------------------')
    print('de Nevers example 6.11 and 6.12 (incompressible fluid friction with pipe and fittings):')
    test_deNevers6_11()

    print('--------------------------------------------------------')
    print('de Nevers example 6.4 (incompressible fluid friction with pipe):')
    test_deNevers6_4()

    print('--------------------------------------------------------')
    print('de Nevers problem 6.42 (incompressible water through pipe, elbows and swing check):')
    test_deNevers6_42()

    incompressible_crane_tests = [
        ('4-6',  'reduced port ball valve, tank discharge', test_Crane_4_6),
        ('4-7',  'laminar lube oil, tank discharge',        test_Crane_4_7),
        ('4-8',  'laminar lube oil, globe valve',           test_Crane_4_8),
        ('4-9',  'laminar lube oil with elevation',         test_Crane_4_9),
        ('4-11', 'water heating coil bends',                test_Crane_4_11),
        ('4-12', 'orifice sizing',                          test_Crane_4_12),
        ('4-13', 'SI units fuel oil',                       test_Crane_4_13),
        ('4-14', 'Bernoulli with pipe size change',         test_Crane_4_14),
        ('4-15', 'pump head and horsepower',                test_Crane_4_15),
        ('4-17', 'crude oil pipeline pump sizing',          test_Crane_4_17),
        ('4-25', 'rectangular concrete aqueduct',           test_Crane_4_25),
        ('7-36', 'diverging wye, generic tee Fitting',      test_Crane_7_36),
    ]
    for number, description, test_fn in incompressible_crane_tests:
        print('--------------------------------------------------------')
        print(f'\nCrane TP410 example {number} ({description})')
        test_fn()

    print('--------------------------------------------------------')
    print('\nCrane TP410 example 4-18')
    test_Crane_4_18()

    print('--------------------------------------------------------')
    print('\nCrane TP410 example 4-16')
    test_Crane_4_16()

    print('--------------------------------------------------------')
    print('\nCrane TP410 example 4-10')
    test_Crane_4_10()

    print('--------------------------------------------------------')
    print('\nCrane TP410 example 4-20 (KNOWN FAILING TEST DUE TO TWO PHASE FLOW)') 
    test_Crane_4_20() #Known failing test

    print('--------------------------------------------------------')
    print('\nCrane TP410 example 4-21')
    test_Crane_4_21()

    print('--------------------------------------------------------')
    print('\nCrane TP410 example 4-22')
    test_Crane_4_22()


