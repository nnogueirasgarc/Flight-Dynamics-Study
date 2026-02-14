import numpy as np
from matplotlib import pyplot as plt
from control import *
from control.matlab import ss
from scipy.signal import lsim
import math

def calculate_constants():
    hp0 = 3000
    V0 = 100
    alpha0 = 0
    th0 = 0
    m = 5500
    e = 0.8
    CD0 = 0.1
    CLa = 1.2
    Cma = -1.2
    Cmde = -1
    S = 30.00
    Sh = 0.2 * S
    lh = 0.71 * 5.968
    c = 2.0569
    b = 15.911
    rho0 = 1.2250
    lambd = -0.0065
    Temp0 = 288.15
    R = 287.05
    g = 9.81
    rho = rho0 * ((1 + (lambd * hp0 / Temp0))) ** (-((g / (lambd * R)) + 1))
    W = m * g
    muc = m / (rho * S * c)
    mub = m / (rho * S * b)
    KX2 = 0.019
    KZ2 = 0.042
    KXZ = 0.002
    KY2 = 1.25 * 1.114
    CL = 2 * W / (rho * V0 ** 2 * S)
    CD = CD0 + (CLa * alpha0) ** 2 / (math.pi * b ** 2 / S * e)
    return muc, mub, KX2, KZ2, KXZ, KY2, CL, CD, V0, b, CLa, e, S, c, rho, W, g

def calculate_stability_derivatives():
    CXu = -0.09500
    CXa = +0.47966
    CXadot = +0.08330
    CXq = -0.28170
    CXde = -0.03728
    CZu = -0.37616
    CZa = -5.74340
    CZadot = -0.00350
    CZq = -5.66290
    CZde = -0.69612
    Cm0 = +0.0297
    Cmu = +0.06990
    Cmadot = +0.17800
    Cmq = -8.79415
    CmTc = -0.0064
    CYb = -0.7500
    CYbdot = 0
    CYp = -0.0304
    CYr = +0.8495
    CYda = -0.0400
    CYdr = +0.2300
    Clb = -0.10260
    Clp = -0.71085
    Clr = +0.23760
    Clda = -0.23088
    Cldr = +0.03440
    Cnb = +0.1348
    Cnbdot = 0
    Cnp = -0.0602
    Cnr = -0.2061
    Cnda = -0.0120
    Cndr = -0.0939
    return CXu, CXa, CXadot, CXq, CXde, CZu, CZa, CZadot, CZq, CZde, Cm0, Cmu, Cmadot, Cmq, CmTc, CYb, CYbdot, CYp, CYr, CYda, CYdr, Clb, Clp, Clr, Clda, Cldr, Cnb, Cnbdot, Cnp, Cnr, Cnda, Cndr

def calculate_matrices(muc, mub, KX2, KZ2, KXZ, CL, CD, V0, b, CLa, e, S, c, rho, W, g,
                       CYb, CYbdot, CYp, CYr, CYda, CYdr, Clb, Clp, Clr, Clda, Cldr, Cnb, Cnp, Cnr, Cnda, Cndr):
    C1 = np.matrix([[(CYbdot - 2 * mub) * b / V0, 0, 0, 0],
                    [0, -b / (2 * V0), 0, 0],
                    [0, 0, -4 * mub * KX2 * b / V0, 4 * mub * KXZ * b / V0],
                    [Cnb * b / V0, 0, 4 * mub * KXZ * b / V0, -4 * mub * KZ2 * b / V0]])

    C2 = np.matrix([[CYb, CL, CYp, (CYr - 4 * mub)],
                    [0, 0, 1, 0],
                    [Clb, 0, Clp, Clr],
                    [Cnb, 0, Cnp, Cnr]])

    C3 = np.matrix([[CYda, CYdr], [0, 0], [Clda, Cldr], [Cnda, Cndr]])

    A = -np.linalg.inv(C1) @ C2
    B = -np.linalg.inv(C1) @ C3
    return A, B

def define_state_space_system(A, B):
    C = np.transpose(np.matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))
    D = np.transpose(np.matrix([[0, 0, 0, 0], [0, 0, 0, 0]]))
    sys = ss(A, B, C, D)
    eig_vals, eig_vecs = np.linalg.eig(A)
    return sys, eig_vals

def simulate_motion(sys, time, x0, U):
    t, y = forced_response(sys, U=U, T=time, X0=x0)
    return t, y

def plot_results(t_dutch, y_dutch, t_dutchnew, y_dutchnew, V0, b):
    fig, axs = plt.subplots(1, 3, figsize=(12, 10))

    # Dutch Roll Plots
    axs[0].plot(t_dutch, y_dutch[0, :], label="Sideslip angle (β)")
    axs[1].plot(t_dutch, y_dutch[1, :], label="Bank angle (φ)")
    axs[2].plot(t_dutch, y_dutch[3, :]*(2*V0/b), label="Yaw Rate (r)")

    # Dutch Roll Plots with new values
    axs[0].plot(t_dutchnew, y_dutchnew[0, :], label="Sideslip angle (β) New")
    axs[1].plot(t_dutchnew, y_dutchnew[1, :], label="Bank angle (φ) New")
    axs[2].plot(t_dutchnew, y_dutchnew[3, :]*(2*V0/b), label="Yaw Rate (r) New")

    # Formatting
    for ax in axs.flatten():
        ax.legend()
        ax.set_xlabel("Time [s]")
        ax.grid()

    axs[0].set_ylabel("Dutch Roll")
    axs[1].set_ylabel("Aperiodic Roll")
    axs[2].set_ylabel("Spiral Motion")

    plt.tight_layout()
    plt.show()
    
def calculate_damping_ratio(eigenvalues):
    damping_ratios = -np.real(eigenvalues) / np.abs(eigenvalues)
    return damping_ratios

def plot_damping_ratios(damping_ratios, damping_ratios_new):
    fig, ax = plt.subplots()
    ax.plot(damping_ratios, 'o-', label='Original Damping Ratios')
    ax.plot(damping_ratios_new, 's-', label='New Damping Ratios')
    ax.set_xlabel('Mode')
    ax.set_ylabel('Damping Ratio')
    ax.legend()
    ax.grid()
    plt.show()

def main():
    muc, mub, KX2, KZ2, KXZ, KY2, CL, CD, V0, b, CLa, e, S, c, rho, W, g = calculate_constants()
    CXu, CXa, CXadot, CXq, CXde, CZu, CZa, CZadot, CZq, CZde, Cm0, Cmu, Cmadot, Cmq, CmTc, CYb, CYbdot, CYp, CYr, CYda, CYdr, Clb, Clp, Clr, Clda, Cldr, Cnb, Cnbdot, Cnp, Cnr, Cnda, Cndr = calculate_stability_derivatives()
    A, B = calculate_matrices(muc, mub, KX2, KZ2, KXZ, CL, CD, V0, b, CLa, e, S, c, rho, W, g,
                              CYb, CYbdot, CYp, CYr, CYda, CYdr, Clb, Clp, Clr, Clda, Cldr, Cnb, Cnp, Cnr, Cnda, Cndr)
    sys, eig_vals = define_state_space_system(A, B)

    # New values for Dutch Roll
    CYbnew = -1.5
    Cnrnew = -0.2
    Anew, Bnew = calculate_matrices(muc, mub, KX2, KZ2, KXZ, CL, CD, V0, b, CLa, e, S, c, rho, W, g,
                                    CYbnew, CYbdot, CYp, CYr, CYda, CYdr, Clb, Clp, Clr, Clda, Cldr, Cnb, Cnp, Cnrnew, Cnda, Cndr)
    sysnew, eig_valsnew = define_state_space_system(Anew, Bnew)

    print(sys)
    print("Eigenvalues of lateral motion:", eig_vals)
    print(sysnew)
    print("Eigenvalues of lateral motion (new):", eig_valsnew)
    
    damping_ratios = calculate_damping_ratio(eig_vals)
    damping_ratios_new = calculate_damping_ratio(eig_valsnew)

    time = np.linspace(0, 100, 1000)
    t_dutch = np.linspace(0, 10, 1000)

    x0_dutch = np.array([0, 0, 0, 0])

    Udutch = np.zeros((2, len(time)))
    Udutch[1, 50:100] = 0.02
    Udutch[1, 100:200] = -0.01
    Udutch[0, 100:300] = -0.005
    Udutch[1, 200:400] = np.linspace(-0.01, 0, 200)

    t_dutch, y_dutch = simulate_motion(sys, t_dutch, x0_dutch, Udutch)
    t_dutchnew, y_dutchnew = simulate_motion(sysnew, t_dutch, x0_dutch, Udutch)

    plot_results(t_dutch, y_dutch, t_dutchnew, y_dutchnew, V0, b)
    plot_damping_ratios(damping_ratios, damping_ratios_new)

if __name__ == "__main__":
    main()