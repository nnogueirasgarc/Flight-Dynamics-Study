import numpy as np
from matplotlib import pyplot as plt
from control import *
from control.matlab import ss
from scipy.signal import lsim
import math

y_roll = None
y_spiral= None
y_dutch = None
class Asymmetry:
    def init(self):
        self.y_roll = None
        self.y_spiral = None
        self.y_dutch = None
    
    def calculate_constants(data):
        # There are two sets of data, reference data and our data, make an if statement to choose between them
        if data == "reference":
            hp0 = 6332.1*0.3048
            V0 = 176.91*0.514444
            alpha0 = 4.93*math.pi/180
            th0 = 0
            m = 6156.7482
            e = 0.6791700326990066
            CD0 = 0.022674261476882923
            CLa = 0.07957165036380112
            Cma = -0.8626658494622762
            Cmde = -1.871687672400532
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
            return muc, mub, KX2, KZ2, KXZ, CL, CD, V0, b, CLa, e, S, c, rho, W, g
        else:
            hp0 = 7800*0.3048
            V0 = 151*0.514444
            alpha0 = 4.9*math.pi/180
            th0 = 0
            m = 6054.414877
            e = 0.7884991454471038
            CD0 = 0.021015903335444355
            CLa = 0.07872868336230567
            Cma =  -0.8154469265875132
            Cmde =  -2.0414439848639887
            S = 30
            Sh = 0.2 * S
            lh = 0.71 * 5.968
            c = 2.0569
            b = 15.911
            rho0 = 1.225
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
            return muc, mub, KX2, KZ2, KXZ, CL, CD, V0, b, CLa, e, S, c, rho, W, g
    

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

        C3 = -np.matrix([[CYda, CYdr], [0, 0], [Clda, Cldr], [Cnda, Cndr]])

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

    def plot_results(t_dutch, t_dutchr, y_dutch_ref, y_dutch_our, Udutch, Udutchr, t_roll,t_rollr, y_roll_ref, y_roll_our, Uroll, Urollr, t_spiral,t_spiralr, y_spiral_ref, y_spiral_our, Uspiral, Uspiralr, V0, b):
        fig, axs = plt.subplots(4, 3, figsize=(12, 10))
        
        # Conversion factors

        # Dutch Roll Plots
        axs[0, 0].plot(t_dutchr, y_dutch_ref[0, :] , label="Sideslip angle (β) - Ref", linestyle='--')
        axs[0, 0].plot(t_dutch, y_dutch_our[0, :] , label="Sideslip angle (β) - Our")
        axs[0, 1].plot(t_dutchr, y_dutch_ref[1, :] , label="Bank angle (φ) - Ref", linestyle='--')
        axs[0, 1].plot(t_dutch, y_dutch_our[1, :] , label="Bank angle (φ) - Our")
        axs[0, 2].plot(t_dutchr, y_dutch_ref[3, :] , label="Yaw Rate (r) - Ref", linestyle='--')
        axs[0, 2].plot(t_dutch, y_dutch_our[3, :] , label="Yaw Rate (r) - Our")

        # Aperiodic Roll Plots
        axs[1, 0].plot(t_rollr, y_roll_ref[1, :] , label="Bank angle (φ) - Ref", linestyle='--')
        axs[1, 0].plot(t_roll, y_roll_our[1, :] , label="Bank angle (φ) - Our")
        axs[1, 1].plot(t_rollr, y_roll_ref[2, :] , label="Roll Rate (p) - Ref", linestyle='--')
        axs[1, 1].plot(t_roll, y_roll_our[2, :] , label="Roll Rate (p) - Our")

        # Spiral Motion Plots
        axs[2, 0].plot(t_spiralr, y_spiral_ref[1, :] , label="Bank Angle (φ) - Ref", linestyle='--')
        axs[2, 0].plot(t_spiral, y_spiral_our[1, :] , label="Bank Angle (φ) - Our")
        axs[2, 1].plot(t_spiralr, y_spiral_ref[3, :] , label="Yaw Rate (r) - Ref", linestyle='--')
        axs[2, 1].plot(t_spiral, y_spiral_our[3, :] , label="Yaw Rate (r) - Our")

        # Input Plots
        axs[3, 0].plot(t_dutch, Udutch[1, :], label="Rudder Deflection (δr) - Our")
        axs[3, 0].plot(t_dutchr, Udutchr[1, :], label="Rudder Deflection (δr) - Ref", linestyle='--')
        axs[3, 0].set_ylabel("Dutch Roll Inputs")

        axs[3, 1].plot(t_roll, Uroll[0, :], label="Aileron Deflection (δa) - Our")
        axs[3, 1].plot(t_rollr, Urollr[0, :], label="Aileron Deflection (δa) - Ref", linestyle='--')
        axs[3, 1].set_ylabel("Aperiodic Roll Inputs")

        axs[3, 2].plot(t_spiral, Uspiral[0, :], label="Aileron Deflection (δa) - Our")
        axs[3, 2].plot(t_spiralr, Uspiralr[0, :], label="Aileron Deflection (δa) - Ref", linestyle='--')
        axs[3, 2].set_ylabel("Spiral Motion Inputs")
        
        # Formatting
        for ax in axs.flatten():
            ax.legend()
            ax.set_xlabel("Time [s]")
            ax.grid()

        axs[0, 0].set_ylabel("Dutch Roll")
        axs[1, 0].set_ylabel("Aperiodic Roll")
        axs[2, 0].set_ylabel("Spiral Motion")
        axs[3, 0].set_xlabel("Inputs")

        plt.tight_layout()
        plt.show()
        
    def plot_eigenmotion_parameters(aperiodic_roll_params, dutch_roll_params, spiral_params):
        fig, ax = plt.subplots()
        ax.axis('tight')
        ax.axis('off')
        table_data = [
            ["Parameter", "Aperiodic Roll", "Dutch Roll", "Spiral Motion"],
            ["Eigenvalues", aperiodic_roll_params['eigenvalues'], dutch_roll_params['eigenvalues'], spiral_params['eigenvalues']],
            ["Period (s)", aperiodic_roll_params['period'], dutch_roll_params['period'], spiral_params['period']],
            ["Time Constant (s)", aperiodic_roll_params['time_constant'], dutch_roll_params['time_constant'], spiral_params['time_constant']],
            ["Time to Half Amplitude (s)", aperiodic_roll_params['time_half'], dutch_roll_params['time_half'], spiral_params['time_half']],
            ["Damping Ratio", aperiodic_roll_params['damping_ratio'], dutch_roll_params['damping_ratio'], spiral_params['damping_ratio']]
        ]
        table = ax.table(cellText=table_data, loc='center', cellLoc='center', colWidths=[0.2, 0.3, 0.3, 0.3])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.2)
        plt.show()

    def main(self, plot = False):
        global  y_roll, y_spiral, y_dutch
        # Reference data
        muc_r, mub_r, KX2_r, KZ2_r, KXZ_r, CL_r, CD_r, V0_r, b_r, CLa_r, e_r, S_r, c_r, rho_r, W_r, g_r = Asymmetry.calculate_constants('reference')
        CXu_r, CXa_r, CXadot_r, CXq_r, CXde_r, CZu_r, CZa_r, CZadot_r, CZq_r, CZde_r, Cm0_r, Cmu_r, Cmadot_r, Cmq_r, CmTc_r, CYb_r, CYbdot_r, CYp_r, CYr_r, CYda_r, CYdr_r, Clb_r, Clp_r, Clr_r, Clda_r, Cldr_r, Cnb_r, Cnbdot_r, Cnp_r, Cnr_r, Cnda_r, Cndr_r = Asymmetry.calculate_stability_derivatives()
        A_r, B_r = Asymmetry.calculate_matrices(muc_r, mub_r, KX2_r, KZ2_r, KXZ_r, CL_r, CD_r, V0_r, b_r, CLa_r, e_r, S_r, c_r, rho_r, W_r, g_r,
                                                CYb_r, CYbdot_r, CYp_r, CYr_r, CYda_r, CYdr_r, Clb_r, Clp_r, Clr_r, Clda_r, Cldr_r, Cnb_r, Cnp_r, Cnr_r, Cnda_r, Cndr_r)
        sys_r, eig_vals_r = Asymmetry.define_state_space_system(A_r, B_r)

        # Our data
        muc, mub, KX2, KZ2, KXZ, CL, CD, V0, b, CLa, e, S, c, rho, W, g = Asymmetry.calculate_constants('our_data')
        CXu, CXa, CXadot, CXq, CXde, CZu, CZa, CZadot, CZq, CZde, Cm0, Cmu, Cmadot, Cmq, CmTc, CYb, CYbdot, CYp, CYr, CYda, CYdr, Clb, Clp, Clr, Clda, Cldr, Cnb, Cnbdot, Cnp, Cnr, Cnda, Cndr = Asymmetry.calculate_stability_derivatives()
        A, B = Asymmetry.calculate_matrices(muc, mub, KX2, KZ2, KXZ, CL, CD, V0, b, CLa, e, S, c, rho, W, g,
                                            CYb, CYbdot, CYp, CYr, CYda, CYdr, Clb, Clp, Clr, Clda, Cldr, Cnb, Cnp, Cnr, Cnda, Cndr)
        sys, eig_vals = Asymmetry.define_state_space_system(A, B)

        #print(sys)
        #print("Eigenvalues of lateral motion:", eig_vals)
        
        #Arrange eigenvalues for the three cases (Spiral motion -> lowest damping, Dutch Roll -> complex eigenvalues, Aperiodic Roll -> highest damping)
        #Arrange the eigenvalues in order (reference data)
        eig_vals_r = np.round(eig_vals_r, 2)
        eig_vals_r = np.sort(eig_vals_r)
        eig_vals_aperiodicroll_r = eig_vals_r[0]      #Aperiodic Roll, highest damping
        eig_vals_dutch_r = eig_vals_r[1:3]            #Dutch Roll, complex eigenvalues, oscillatory
        eig_vals_spiral_r = eig_vals_r[3]             #Spiral Motion, lowest damping
        
        #Arrange the eigenvalues in order (our data)
        eig_vals = np.round(eig_vals, 2)
        eig_vals = np.sort(eig_vals)
        eig_vals_aperiodicroll = eig_vals[0]      #Aperiodic Roll, highest damping
        eig_vals_dutch = eig_vals[1:3]            #Dutch Roll, complex eigenvalues, oscillatory
        eig_vals_spiral = eig_vals[3]             #Spiral Motion, lowest damping

        #print("Eigenvalues of Aperiodic Roll:", eig_vals_aperiodicroll)
        #print("Eigenvalues of Dutch Roll:", eig_vals_dutch)
        #print("Eigenvalues of Spiral Motion:", eig_vals_spiral)
        
        # Calculate the period of the eigenmotions
        if np.imag(eig_vals_aperiodicroll) == 0:
            aperiodic_roll_period = "inf"
            spiral_period = "inf"
            dutch_period = 2 * math.pi / np.abs(np.imag(eig_vals_dutch[0]))


        else:
            aperiodic_roll_period = 2 * math.pi / np.abs(np.imag(eig_vals_aperiodicroll))
            dutch_period = 2 * math.pi / np.abs(np.imag(eig_vals_dutch[0]))
            spiral_period = 2 * math.pi / np.abs(np.imag(eig_vals_spiral))
        
        # Calculate the time constants of the eigenmotions
        aperiodic_roll_time_constant = 1 / np.real(eig_vals_aperiodicroll)
        dutch_time_constant = 1 / np.real(eig_vals_dutch[0])
        spiral_time_constant = 1 / np.real(eig_vals_spiral)
        
        # Calculate the time to half amplitude of the eigenmotions
        aperiodic_roll_time_half = -0.69 / np.real(eig_vals_aperiodicroll)
        dutch_time_half = -0.69 / np.real(eig_vals_dutch[0])
        spiral_time_half = -0.69 / np.real(eig_vals_spiral)
        
        # Calculate the damping ratio of the eigenmotions
        aperiodic_roll_damping_ratio = -np.real(eig_vals_aperiodicroll) / np.abs(eig_vals_aperiodicroll)
        dutch_damping_ratio = -np.real(eig_vals_dutch[0]) / np.abs(eig_vals_dutch[0])
        spiral_damping_ratio = -np.real(eig_vals_spiral) / np.abs(eig_vals_spiral)
        
        aperiodic_roll_params = {
            'eigenvalues': eig_vals_aperiodicroll,
            'period': aperiodic_roll_period,
            'time_constant': aperiodic_roll_time_constant,
            'time_half': aperiodic_roll_time_half,
            'damping_ratio': aperiodic_roll_damping_ratio
        }

        dutch_roll_params = {
            'eigenvalues': eig_vals_dutch,
            'period': dutch_period,
            'time_constant': dutch_time_constant,
            'time_half': dutch_time_half,
            'damping_ratio': dutch_damping_ratio
        }

        spiral_params = {
            'eigenvalues': eig_vals_spiral,
            'period': spiral_period,
            'time_constant': spiral_time_constant,
            'time_half': spiral_time_half,
            'damping_ratio': spiral_damping_ratio
        }


        # Time vectors for different motions
        time = np.linspace(0, 100, 1000)
        t_dutch = np.linspace(0, 10.5, 105)
        t_roll = np.linspace(0, 18, 180)
        t_spiral = np.linspace(0, 112, 1120)

        t_dutchr = np.linspace(0, 10.5, 105)
        t_rollr = np.linspace(0, 16, 160)
        t_spiralr = np.linspace(0, 82, 820)

        # Initial conditions for each motion
        x0_dutch = np.array([0, 0, 0, 0])
        x0_roll = np.array([0, 40*np.pi/180, 2*np.pi/180*b/(2*V0), 0])  # Initial bank angle of 0.1 rad
        x0_spiral = np.array([0, -7*np.pi/180, 0, 0])

        x0_dutchr = np.array([0, -1.3*np.pi/180, 0, 0])
        x0_rollr = np.array([0, 29*np.pi/180, 0.4*np.pi/180*b/(2*V0), 0])  # Initial bank angle of 0.1 rad
        x0_spiralr = np.array([0, 8.5*np.pi/180, 0, 0])
        # Control inputs for each motion
        # Dutch Roll input
        Udutch = np.zeros((2, len(t_dutch)))
        Udutchr = np.zeros((2, len(t_dutchr)))
        # # Initial rudder "kick" to generate sideslip (β)
        # Udutch[1, 50:100] = 0.02  # Small rudder deflection for a short duration
        # Udutch[1, 100:200] = -0.01  # Slight opposite rudder to keep it oscillating
        # # Aileron response (lags behind rudder input)
        #Udutch[0, :99] = -deltaa*np.pi/180 # Aileron deflection to counteract roll
        # # Gradual return of rudder to zero
        # Udutch[1, 200:400] = np.linspace(-0.01, 0, 200)  # Smooth decay of rudder input
        #Udutch[1, :99] = -deltar*np.pi/180
        #Udutchr[1, :99]= -deltar*np.pi/180*b/(2*V0)
        
        Udutch[1, 1:15] = -9.1*np.pi/180
        Udutch[1, 15:30] = 15.1*np.pi/180
        Udutch[1, 30:40] = -8.44*np.pi/180
        Udutch[1, 40:45] = 2.44*np.pi/180
        Udutch[1, 45:50] = -0.5*np.pi/180
        Udutch[1, 55:65] = -1.2*np.pi/180
        Udutch[1, 65:70] = 1.4*np.pi/180
        Udutch[1, 75:80] = 1.56*np.pi/180
        Udutch[1, 80:90] = -3.75*np.pi/180
        Udutch[1, 90:104] = 1.7*np.pi/180
        

        Asymmetry.input_dutch_our = Udutch
        Asymmetry.input_dutch_ref = Udutchr
    
        Udutchr[1, 1:20] = -5*np.pi/180
        Udutchr[1, 20:35] = 9.6*np.pi/180
        Udutchr[1, 35:45] = -7.1*np.pi/180
        Udutchr[1, 45:48] = 2.45*np.pi/180
        Udutchr[1, 48:52] = -0.55*np.pi/180
        Udutchr[1, 57:63] = -1.5*np.pi/180
        Udutchr[1, 63:73] = 4.06*np.pi/180
        Udutchr[1, 73:88] = -2.2*np.pi/180
       
       
        
        # Aperiodic roll input
        Uroll = np.zeros((2, len(t_roll)))
        Urollr = np.zeros((2, len(t_rollr)))

        Uroll[0, 1:15] = 0.15*np.pi/180
        Uroll[0, 15:167] = -2.2*np.pi/180
        Uroll[0, 167:179] =  (1.17+1.5)*np.pi/180

        
        Urollr[0, 13:141] = -1.8*np.pi/180
        Urollr[0, 141:159] =  4.35*np.pi/180

        Asymmetry.input_roll_our = Uroll
        Asymmetry.input_roll_ref = Urollr
        # Uroll[0, :100] = deflections["deltaa"][28661:28761]
        # Urollr[0, :100] = deflections_ref["deltaa"][26011:26111]

        # Spiral motion input
        Uspiral = np.zeros((2, len(t_spiral)))
        Uspiralr = np.zeros((2, len(t_spiralr)))
        #Uspiral[0, :100] = deflections["deltaa"][29751:29851]
        #Uspiralr[0, :100] = deflections_ref["deltaa"][29751:29851]
        Uspiral[0, 1:1119] = 0.1*np.pi/180
        Uspiralr[0, 1:819] = 0.06*np.pi/180
        
        Asymmetry.input_spiral_our = Uspiral
        Asymmetry.input_spiral_ref = Uspiralr
        #State variables
        # y1 = beta, y2 = phi, y3 =  roll rate (p), y4 = yaw rate (r)

        # Simulate motions for reference data
        Asymmetry.t_dutchr, Asymmetry.y_dutch_ref = Asymmetry.simulate_motion(sys_r, t_dutchr, x0_dutchr, Udutchr)
        Asymmetry.t_rollr, Asymmetry.y_roll_ref = Asymmetry.simulate_motion(sys_r, t_rollr, x0_rollr, Urollr)
        Asymmetry.t_spiralr, Asymmetry.y_spiral_ref = Asymmetry.simulate_motion(sys_r, t_spiralr, x0_spiralr, Uspiralr)
        #Convert the outputs to degrees
        Asymmetry.y_dutch_ref = Asymmetry.y_dutch_ref * 180 / np.pi
        Asymmetry.y_roll_ref = Asymmetry.y_roll_ref * 180 / np.pi
        Asymmetry.y_spiral_ref = Asymmetry.y_spiral_ref * 180 / np.pi
        #Multiply the rates by 2V0/b
        Asymmetry.y_dutch_ref[2, :] = Asymmetry.y_dutch_ref[2, :] * 2*V0_r/b_r
        Asymmetry.y_dutch_ref[3, :] = Asymmetry.y_dutch_ref[3, :] * 2*V0_r/b_r
        Asymmetry.y_roll_ref[2, :] = Asymmetry.y_roll_ref[2, :] * 2*V0_r/b_r
        Asymmetry.y_roll_ref[3, :] = Asymmetry.y_roll_ref[3, :] * 2*V0_r/b_r
        Asymmetry.y_spiral_ref[2, :] = Asymmetry.y_spiral_ref[2, :] * 2*V0_r/b_r
        Asymmetry.y_spiral_ref[3, :] = Asymmetry.y_spiral_ref[3, :] * 2*V0_r/b_r
        
        # Simulate motions for our data
        Asymmetry.t_dutch, Asymmetry.y_dutch_our = Asymmetry.simulate_motion(sys, t_dutch, x0_dutch, Udutch)
        Asymmetry.t_roll, Asymmetry.y_roll_our = Asymmetry.simulate_motion(sys, t_roll, x0_roll, Uroll)
        Asymmetry.t_spiral, Asymmetry.y_spiral_our = Asymmetry.simulate_motion(sys, t_spiral, x0_spiral, Uspiral)
        #Convert the outputs to degrees
        Asymmetry.y_dutch_our = Asymmetry.y_dutch_our * 180 / np.pi
        Asymmetry.y_roll_our = Asymmetry.y_roll_our * 180 / np.pi
        Asymmetry.y_spiral_our = Asymmetry.y_spiral_our * 180 / np.pi
        #Multiply the rates by 2V0/b
        Asymmetry.y_dutch_our[2, :] = Asymmetry.y_dutch_our[2, :] * 2*V0/b
        Asymmetry.y_dutch_our[3, :] = Asymmetry.y_dutch_our[3, :] * 2*V0/b
        Asymmetry.y_roll_our[2, :] = Asymmetry.y_roll_our[2, :] * 2*V0/b
        Asymmetry.y_roll_our[3, :] = Asymmetry.y_roll_our[3, :] * 2*V0/b
        Asymmetry.y_spiral_our[2, :] = Asymmetry.y_spiral_our[2, :] * 2*V0/b
        Asymmetry.y_spiral_our[3, :] = Asymmetry.y_spiral_our[3, :] * 2*V0/b
        
        if plot == True:
            Asymmetry.plot_eigenmotion_parameters(aperiodic_roll_params, dutch_roll_params, spiral_params)
            Asymmetry.plot_results(Asymmetry.t_dutch,Asymmetry.t_dutchr, Asymmetry.y_dutch_ref, Asymmetry.y_dutch_our, Udutch, Udutchr, Asymmetry.t_roll,Asymmetry.t_rollr, Asymmetry.y_roll_ref, Asymmetry.y_roll_our, Uroll, Urollr, Asymmetry.t_spiral,Asymmetry.t_spiralr, Asymmetry.y_spiral_ref, Asymmetry.y_spiral_our, Uspiral, Uspiralr, V0, b)
        else:
            pass

asymmetry = Asymmetry()
asymmetry.main()