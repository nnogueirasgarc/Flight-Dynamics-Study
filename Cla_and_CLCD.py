import matplotlib.pyplot as plt
import numpy as np
from control.matlab import *
from control.timeresp import *
import math
#Import Tn from thrust.py file
from thrust import Thrust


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
b = 15.911
AR = b**2 / S

datasets = {
    "our_data": {
        "minit": 6054.414877,
        "Tempm" : [x * 1 for x in [281, 278.8, 277, 275.3, 274, 273.3]],
        "hp0" :  [x * 0.3048 for x in [8000, 7990, 8000, 8000, 8000, 8050]],
        "Vc": [x * 0.514444 for x in [250, 221, 191, 161, 128, 112]],
        "alpha0" :[1.2, 1.9, 3.1, 4.7, 8, 10.8],
        "Wf":  [x * 0.453592 for x in [264, 301, 331, 362, 387, 420]],
        "Ffl":  [x * 0.000125998 for x in [753, 626.5, 512, 429, 383, 406]],
        "Ffr": [x * 0.000125998 for x in [788, 666, 537, 464, 415, 436]],
       
    },
    "ref_data": {
        "minit": 6156.7482,
        "Tempm" :  [x * 1 for x in [281.7, 279.8, 277.9, 276.35, 274.9, 274.18]],
        "hp0" : [x * 0.3048 for x in [5000, 5000, 5001.667, 4993.33, 5085, 5136.667]],
        "Vc" :  [x * 0.514444 for x in [245, 224.667, 195.667, 161.1667, 129, 111]],
        "alpha0" : [x * 1  for x in [1.4, 1.9667, 2.8, 4.81667, 8.0333, 11.0833]],
        "Wf" : [x * 0.453592 for x in [294, 327.667, 343, 381, 413, 467.5]],
        "Ffl" : [x * 0.000125998 for x in [769, 668, 588, 481, 452, 455]],
        "Ffr" : [x * 0.000125998 for x in [805, 699, 626, 510, 479, 485]],

       
    }
}
#-------------------------------------------------------------- CHANGE FROM OUR DATA TO REF DATA ------------------------------------------------------------

selected_data = datasets["our_data"]  # Change this to "ref_data" to switch datasets

#------------------------------------------------------------------------------------------------------------------------------------------------------------------------


def compute_pressure(hp0, p0, lambd, Temp0, g, R):
    return p0 * (1 + (lambd * hp0) / Temp0) ** (-g / (lambd * R))

# Function to compute Mach number
def compute_mach_number(p, Vc, gamma=1.4):
    return np.sqrt((2 / (gamma - 1)) * ((1 + (p0 / p) * ((1 + ((gamma - 1) / (2 * gamma)) * (rho0 / p0) * Vc**2) ** (gamma / (gamma - 1)) - 1)) ** ((gamma - 1) / gamma) - 1))

# Function to compute true velocity
def compute_true_velocity(M, Temp):
    a = np.sqrt(1.4 * R * Temp)
    Vtrue = M * a
    return Vtrue

# Function to compute Cl
def compute_cl(W, Vtrue, rho, S):
    return W / (0.5 * rho * Vtrue**2 * S)

# Function to compute Cd
def compute_cd(T, Vtrue, rho, S):
    return T / (0.5 * rho * Vtrue**2 * S)

# Function to calculate and plot Cl vs alpha
def cl_alpha_curve(alpha0, Cl):
    m, b = np.polyfit(alpha0, Cl, 1)
    best_fit_x = np.linspace(min(alpha0), max(alpha0), 100)
    best_fit_y = m * best_fit_x + b

    y_pred = m * np.array(alpha0) + b
    r_squared = 1 - np.sum((Cl - y_pred) ** 2) / np.sum((Cl - np.mean(Cl)) ** 2)
    r_value = np.sqrt(r_squared) if m > 0 else -np.sqrt(r_squared) 

    plt.scatter(alpha0, Cl, color='blue', label="Data Points")
    plt.plot(best_fit_x, best_fit_y, color='red', label="Best Fit Line")

    CLa = m
    print(f"CLa :", CLa)    
    print(f"Correlation coefficient (r): {r_value:.4f}")

    plt.xlabel("\u03B1 [deg]")
    plt.ylabel("Cl")
    plt.title("Cl-\u03B1 Curve")
    plt.text(max(Cl) * 7, min(alpha0) * 0.35, f"Cla : {m:.4f}", color='red', fontsize=12, weight='bold')
    plt.legend()
    plt.show()

def cl_squared_cd_curve(Cd, Cl):
    Cl_squared = Cl**2
    m, b = np.polyfit(Cd, Cl_squared, 1)
    x_intercept = -b / m
    best_fit_x = np.linspace(x_intercept, max(Cd), 100)
    best_fit_y = m * best_fit_x + b

    plt.scatter(Cd, Cl_squared, color='blue', label="Data Points")
    plt.plot(best_fit_x, best_fit_y, color='red', label="Best Fit Line")
    plt.axvline(x=x_intercept, color='green', linestyle="dashed", label=f"X-Intercept: {x_intercept:.5f}")

    x1 = min(Cd)
    x2 = x1 + 0.02
    y1 = m * x1 + b
    y2 = m * x2 + b

    plt.plot([x1, x2], [y1, y1], 'k--')
    plt.plot([x2, x2], [y1, y2], 'k--')
    plt.text((x1 + x2 - 0.005) / 2, y1, f'Run: {x2 - x1:.3f}', fontsize=10, verticalalignment='bottom')
    plt.text(x2 + 0.0008, (y1 + y2) / 2, f'Rise: {y2 - y1:.3f}', fontsize=10, horizontalalignment='left')
    plt.text(x2 + 0.006, y2, f"Slope = {m:.4f}", fontsize=12, color='red', fontweight='bold')

    oswaldf = calculate_oswaldf(m, AR)
    print("oswaldf :", oswaldf)
    print("CD0 :", x_intercept)

    CD0 = x_intercept

    plt.xlabel("Cd")
    plt.ylabel("Cl²")
    plt.title("Cl²-Cd Curve")
    plt.legend()
    plt.show()
    return CD0, oswaldf

def calculate_oswaldf(m, AR):
    return m / (AR * math.pi)

def process_data(selected_data):

    minit = selected_data["minit"]
    Tempm = selected_data["Tempm"]
    hp0 = selected_data["hp0"]
    Vc = selected_data["Vc"]
    alpha0 = selected_data["alpha0"]
    Wf = selected_data["Wf"]
    Ffl = selected_data["Ffl"]
    Ffr = selected_data["Ffr"]

    Cl = []
    Cd = []

    for i in range(len(Tempm)):
        W = (minit - Wf[i]) * g
        p = compute_pressure(hp0[i], p0, lambd, Temp0, g, R)
        gamma = 1.4
        M = compute_mach_number(p, Vc[i], gamma)
        Temp = Tempm[i] / (1 + ((1.4 - 1) / 2) * M**2)
        rho = p / (R * Temp)
        a = math.sqrt(gamma*R*Temp)

        Vtrue = compute_true_velocity(M, Temp)

        CL = compute_cl(W, Vtrue, rho, S)
        Cl.append(CL)

        Tempalt = Temp0 + lambd * hp0[i]
        Tl = Thrust.compute(hp0[i], M, Temp - Tempalt, Ffl[i])
        Tr = Thrust.compute(hp0[i], M, Temp - Tempalt, Ffr[i])
        T = Tr + Tl
        CD = compute_cd(T, Vtrue, rho, S)
        Cd.append(CD)

    return np.array(Cl), np.array(Cd), np.array(alpha0)

def recalc_cd(CD0, oswaldf, Cl, selected_data):
    tempm = selected_data["Tempm"]
    cdnew = []
    for i in range(len(tempm)):
        Cd = CD0 + (Cl[i]**2 / (math.pi * AR * oswaldf))
        cdnew.append(Cd)
    return np.array(cdnew)

def cl_cd_curve(Cd, Cl):
    plt.scatter(Cd, Cl, color='blue', label="Data Points")
    
    a, b, c = np.polyfit(Cd, Cl, 2)

    best_fit_x = np.linspace(0.024, max(Cd), 100)
    best_fit_y = a * best_fit_x**2 + b * best_fit_x + c

    plt.plot(best_fit_x, best_fit_y, color='red', label="Best Fit Quadratic Curve")

    plt.xlabel("Cd")
    plt.ylabel("Cl")
    plt.title("Lift Drag Polar Curve")
    plt.legend()
    plt.show()
   

Cl, Cd, alpha0 = process_data(selected_data)

cl_alpha_curve(alpha0, Cl)

CD0, oswaldf = cl_squared_cd_curve(Cd, Cl)

Cdnew = recalc_cd(CD0, oswaldf, Cl, selected_data)

cl_cd_curve(Cdnew, Cl)

Cl, Cd, alpha0 = process_data(selected_data)

