import matplotlib.pyplot as plt
import numpy as np
from control.matlab import *
from control.timeresp import *
import math
#Import Tn from thrust.py file
from thrust import Thrust
from cg_excursion import CGCalculator
from data_extraction import df

# Constants
rho0 = 1.225
p0 = 101325
lambd = -0.0065
Temp0 = 288.15
R = 287.05
g = 9.80665
th0 = 1
S = 30
c = 2.0569
gamma = 1.4
CmTc = -0.0064

datasets = {
    "our_data": {
        "minit": 6054.414877,
        "Tempm": [275.3, 276.4, 273.8, 272.5, 276, 277.3, 279],
        "hp0": [x * 0.3048 for x in [7968, 8196, 8493, 8796, 8026, 7601, 6975]],
        "Vc": [x * 0.514444 for x in [160, 149, 139, 129, 170, 179, 189]],
        "alpha0": [x * math.pi / 180 for x in [4.61667, 5.4667, 6.6, 7.7333, 4, 3.4, 2.9]],
        "Wf": [x * 0.453592 for x in [474.5, 489, 509, 525.5, 549, 569.5, 589]],
        "Ffl": [x * 0.000125998 for x in [430.5, 426, 422.5, 417, 432.5, 437, 447]],
        "Ffr": [x * 0.000125998 for x in [458, 451, 447, 444.5, 459.5, 465.5, 473.5]],
        "de": [x * math.pi / 180 for x in [0.35, 0.05, -0.35, -0.8, 0.7, 0.9, 1.15]],
        "Fe": [-1, -18, -27.5, -35.5, 15.5, 53, 60.5],
        "Tempmcg": [276.8, 276.8],
        "hp0cg": [x * 0.3048 for x in [7431.66, 7292]],
        "Vccg": [x * 0.514444 for x in [160, 159]],
        "alpha0cg": [x * math.pi / 180 for x in [4.533, 4.72]],
        "Wfcg": [x * 0.453592 for x in [616.5, 658]],
        "Fflcg": [x * 0.000125998 for x in [436, 438.5]],
        "Ffrcg": [x * 0.000125998 for x in [464.5, 465.5]],
        "decg": [x * math.pi / 180 for x in [0.4, -0.1]],
        "Fecg": [-1, -32.5],
       
    },
    "ref_data": {
        "minit": 6156.7482,
        "Tempm": [273.8, 275.9, 277.8, 274.3, 273.2],
        "hp0": [x * 0.3048 for x in [6993.3, 6436, 5763.3, 6341.7, 6708.3]],
        "Vc": [x * 0.514444 for x in [165, 179.8, 192.5, 144, 131.83]],
        "alpha0": [x * math.pi / 180 for x in [4.5167, 3.6, 3, 6.2, 7.5167]],
        "Wf": [x * 0.453592 for x in [562.5, 587, 609, 661, 682.5]],
        "Ffl": [x * 0.000125998 for x in [446.5, 457.5, 470.5, 454, 455]],
        "Ffr": [x * 0.000125998 for x in [476, 483.5, 495.5, 484, 475]],
        "de": [x * math.pi / 180 for x in [0.3, 0.8, 1.1, -0.4, -1]],
        "Fe": [-2, 23, 60, -33, -38],
        "Tempmcg": [275, 275.5],
        "hp0cg": [x * 0.3048 for x in [6316.7, 6364]],
        "Vccg": [x * 0.514444 for x in [162, 162]],
        "alpha0cg": [x * math.pi / 180 for x in [4.6667, 4.72]],
        "Wfcg": [x * 0.453592 for x in [707.5, 741]],
        "Fflcg": [x * 0.000125998 for x in [456, 456]],
        "Ffrcg": [x * 0.000125998 for x in [483.5, 485]],
        "decg": [x * math.pi / 180 for x in [0.3, -0.2]],
       
    }
}
#-------------------------------------------------------------- CHANGE FROM OUR DATA TO REF DATA ------------------------------------------------------------

selected_data = datasets["our_data"]  # Change this to "ref_data" to switch datasets
dcg =  CGCalculator.delta_cg_ref if selected_data == datasets["ref_data"] else CGCalculator.delta_cg
print(dcg)
#------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def compute_pressure(hp0):
    return p0 * (1 + (lambd * hp0) / Temp0) ** (-g / (lambd * R))

def compute_mach_number(p, Vc, gamma=1.4):
    return np.sqrt((2 / (gamma - 1)) * ((1 + (p0 / p) * ((1 + ((gamma - 1) / (2 * gamma)) * (rho0 / p0) * Vc**2) ** (gamma / (gamma - 1)) - 1)) ** ((gamma - 1) / gamma) - 1))

def compute_true_velocity(M, Temp):
    a = np.sqrt(1.4 * R * Temp)
    Vtrue = M * a
    return Vtrue

def temp_correction(Tempm,M):
    return Tempm/(1+((gamma-1)/2)*M**2)

def compute_V_equivalent(Vtrue,rho):
    return Vtrue*np.sqrt(rho/rho0)

def compute_V_reduced(Veq, Ws, W):
    return Veq*np.sqrt(Ws/W)

def compute_CN(W, rho, Vtrue, S):
    return W/(0.5*rho*Vtrue**2*S)

def compute_cmde(CN, dcg, decg1, decg2, c): 
    return -(CN*(dcg))/((decg1 - decg2)*c)

def compute_current_weight(minit , Wf):
    return (minit - Wf)*g

def compute_rho(p, Temp):
    return p/(R*Temp)

def return_CMDE(selected_data):
    minit = selected_data["minit"]
    Tempmcg = selected_data["Tempmcg"]
    hp0cg = selected_data["hp0cg"]
    Vccg = selected_data["Vccg"]
    alpha0cg = selected_data["alpha0cg"]
    Wfcg = selected_data["Wfcg"]
    Fflcg = selected_data["Fflcg"]
    Ffrcg = selected_data["Ffrcg"]
    decg = selected_data["decg"]

    Wcn = compute_current_weight(minit , Wfcg[-1])
    pcg = compute_pressure(hp0cg[-1])
    Mcg = compute_mach_number(pcg, Vccg[-1], gamma)
    Tempcg = temp_correction(Tempmcg[-1], Mcg)
    Vtruecg = compute_true_velocity(Mcg, Tempcg)
    rhocg = compute_rho(pcg, Tempcg)
    CN = compute_CN(Wcn, rhocg, Vtruecg, S)
    Cmde = compute_cmde(CN, dcg, decg[-1], decg[-2], c) 
    return Cmde

def compute_Vt_Veq_Ver(selected_data):

    minit = selected_data["minit"]
    Tempm = selected_data["Tempm"]
    hp0 = selected_data["hp0"]
    Vc = selected_data["Vc"]
    alpha0 = selected_data["alpha0"]
    Wf = selected_data["Wf"]
    Ffl = selected_data["Ffl"]
    Ffr = selected_data["Ffr"]
    de = selected_data["de"]
    Fe = selected_data["Fe"]

    Vt = []          #True airspeed
    VEq = []         #Equivalent airspeed
    VEr = []         #Reduced equivalent airspeed
    for i in range (0, len(Tempm)):
        
        W = compute_current_weight(minit , Wf[i])
        Ws = 60500
        gamma = 1.4
        p = compute_pressure(hp0[i])
        M = compute_mach_number(p, Vc[i], gamma)
        Temp = temp_correction(Tempm[i], M)
        rho = compute_rho(p, Temp)
        
        Vtrue = compute_true_velocity(M, Temp)
        Vt.append(Vtrue)
        Veq = compute_V_equivalent(Vtrue,rho)
        VEq.append(Veq)
        Ver = compute_V_reduced(Veq, Ws, W)
        VEr.append(Ver)
    return np.array(Vt), np.array(VEq), np.array(VEr)

def de_vs_alpha0_curve(de, alpha0, Cmde):
    m, b = np.polyfit(alpha0, de, 1)

    best_fit_x = np.linspace(min(alpha0), max(alpha0), 100)
    best_fit_y = m * best_fit_x + b

    plt.scatter(alpha0, de, color='blue', label="Data Points")

    plt.plot(best_fit_x, best_fit_y, color='red', label="Best Fit Line")

    plt.plot([0, min(alpha0)], [b, m * min(alpha0) + b], color='red')

    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.xlabel("Alpha [rad]")
    plt.ylabel("D_e")
    plt.title("Elevator Trim Curve")

    plt.text(max(alpha0) * 0.55, min(de) * -1.5, f"De_a - (Slope): {m:.5f} ", color='red', fontsize=12, weight='bold')

    plt.legend()
    plt.gca().invert_yaxis() 
    plt.show()

    slopede_a = m
    Cmalpha = - Cmde*slopede_a
    print("Cmde = ", Cmde)
    print("Cma = ", Cmalpha)

def compute_reduced_elevator_def(Cmde, selected_data):
    
    minit = selected_data["minit"]
    Tempm = selected_data["Tempm"]
    hp0 = selected_data["hp0"]
    Vc = selected_data["Vc"]
    alpha0 = selected_data["alpha0"]
    Wf = selected_data["Wf"]
    Ffl = selected_data["Ffl"]
    Ffr = selected_data["Ffr"]
    de = selected_data["de"]
    Fe = selected_data["Fe"]

    DEqrl = [] 
    
    for i in range (len(Tempm)):
        
        W = compute_current_weight(minit , Wf[i])
        
        gamma = 1.4
        p = compute_pressure(hp0[i])
        M = compute_mach_number(p, Vc[i], gamma)
        Temp = temp_correction(Tempm[i], M)
        
        rho = compute_rho(p, Temp)

        Tempalt = Temp0 + lambd*hp0[i]

        Vtrue = compute_true_velocity(M, Temp)

        Tl = Thrust.compute(hp0[i], M, Temp - Tempalt, Ffl[i])
        Tr = Thrust.compute(hp0[i], M, Temp - Tempalt, Ffr[i])                            
        
        Tt = Tr + Tl

        Tc = Tt/(rho*Vtrue**2*0.69**2)
        Tcs = (2*Thrust.compute(hp0[i], M, Temp - Tempalt, 0.048))/(rho*Vtrue**2*0.69**2)      
        DEqr = de[i] - (1/Cmde)*CmTc*(Tcs - Tc)
        DEqrl.append(DEqr)
    return np.array(DEqrl)

def dEr_reduced_vs_V_equivalent_reduced(VEr, DEqrl):
    a, b, c = np.polyfit(VEr, DEqrl, 2)

    best_fit_x = np.linspace(min(VEr), max(VEr), 100)
    best_fit_y = a*best_fit_x**2 + b*best_fit_x + c

    plt.scatter(VEr, DEqrl, color='blue', label="Data Points")

    plt.plot(best_fit_x, best_fit_y, color='red', label="Best Fit Quadratic Curve")

    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.xlabel(" $\widetilde{{V}}_e$  [m/s]")  
    plt.ylabel("$\delta^*_e$  [rad]")
    plt.title("Elevator Trim Curve $\delta^*_e - \widetilde{{V}}_e$")

    plt.legend()
    plt.gca().invert_yaxis()  

    plt.show()

def compute_reduced_control_force(selected_data):

    minit = selected_data["minit"]
    Tempm = selected_data["Tempm"]
    Wf = selected_data["Wf"]
    Fe = selected_data["Fe"]

    Ferl = []

    for i in range (len(Tempm)):
        
        W = (minit - Wf[i])*g
        Ws = 60500
        Fer = Fe[i] * W/Ws
        Ferl.append(Fer)
    return np.array(Ferl)

def Fe_reduced_vs_V_equivalent_reduced(VEr, Ferl):
    a, b, c = np.polyfit(VEr, Ferl, 2)

    best_fit_x = np.linspace(min(VEr), max(VEr), 100)
    best_fit_y = a * best_fit_x**2 + b * best_fit_x + c

    plt.scatter(VEr, Ferl, color='blue', label="Data Points")

    plt.plot(best_fit_x, best_fit_y, color='red', label="Best Fit Quadratic Curve")

    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.xlabel(" $\widetilde{{V}}_e$  [m/s]")  
    plt.ylabel("$F_e^*$  [N]")
    plt.title("Elevator Control Force Curve $F_e^* - \widetilde{{V}}_e$")

    plt.legend() 
    plt.gca().invert_yaxis()  # Invert Y-axis
    plt.show()


Cmde = return_CMDE(selected_data)
Vt, VEq, VEr = compute_Vt_Veq_Ver(selected_data)
de_vs_alpha0_curve(selected_data["de"], selected_data["alpha0"], Cmde)
DEqrl = compute_reduced_elevator_def(Cmde, selected_data)
dEr_reduced_vs_V_equivalent_reduced(VEr, DEqrl)
Ferl = compute_reduced_control_force(selected_data)
Fe_reduced_vs_V_equivalent_reduced(VEr, Ferl)

