import numpy as np
from matplotlib import pyplot as plt
from control import *
from control.matlab import ss
import math

class Symmetry:
    def init(self):
        self.yout_phugoid = None
        self.yout_short_period = None 
    @staticmethod
    def calculate_constants(data):
        # There are two sets of data, reference data and our data, make an if statement to choose between them
        if data == 'reference':
            hp0 = 6332.1*0.3048
            V0 = 96.2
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
            return muc, mub, KX2, KZ2, KXZ, KY2, CL, CD, V0, b, CLa, e, S, c, rho, W, g, Cma, Cmde
        else:
            hp0 = 7800*0.3048
            V0 = 91.7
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
            return muc, mub, KX2, KZ2, KXZ, KY2, CL, CD, V0, b, CLa, e, S, c, rho, W, g, Cma, Cmde
    @staticmethod
    def calculate_stability_derivatives():
        CXu = -0.09500
        CXa = +0.47966
        CXadot = +0.08330
        CXq = -0.28170
        CXde = -0.03728
        CZu = -0.7
        CZa = -5
        #CZu = -0.37616
        #CZa = -5.74340
        CZadot = -0.00350
        CZq = -5.66290
        CZde = -0.69612
        Cm0 = +0.0297
        Cmu = +0.06990
        Cmadot = +0.17800
        Cmq = -8.79415
        CmTc = -0.0064
        return CXu, CXa, CXadot, CXq, CXde, CZu, CZa, CZadot, CZq, CZde, Cm0, Cmu, Cmadot, Cmq, CmTc
    @staticmethod
    def calculate_matrices(muc, KY2, c, V0, CXu, CXa, CZ0, CXq, CZu, CZa, CX0, CZq, Cmu, Cma, Cmq, CZadot, Cmadot, CXde, CZde, Cmde):
        C1 = np.matrix([[-2 * muc * c / V0, 0, 0, 0],
                        [0, (CZadot - 2 * muc) * c / V0, 0, 0],
                        [0, 0, -c / V0, 0],
                        [0, Cmadot * c / V0, 0, -2 * muc * KY2 * c / V0]])

        C2 = np.matrix([[CXu, CXa, CZ0, CXq],
                        [CZu, CZa, -CX0, CZq + 2 * muc],
                        [0, 0, 0, 1],
                        [Cmu, Cma, 0, Cmq]])

        C3 = np.matrix([[CXde], [CZde], [0], [Cmde]])

        A = -np.linalg.inv(C1) @ C2
        B = -np.linalg.inv(C1) @ C3
        return A, B
    @staticmethod
    def define_state_space_system(A, B):
        C = np.transpose(np.matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))
        D = np.transpose(np.matrix([[0, 0, 0, 0]]))
        sys = ss(A, B, C, D)
        eigenvalues = np.linalg.eigvals(A)
        return sys, eigenvalues
    @staticmethod
    def simulate_motion(sys, time, x0, U):
        t, y = forced_response(sys, U=U, T=time, X0=x0)
        return t, y
    
    @staticmethod
    def plot_results(time, yout_phugoid_ref, yout_phugoid_our, timeshort, yout_short_period_ref, yout_short_period_our):
        rad_to_deg = 180 / np.pi
        rad_per_s_to_deg_per_s = 180 / np.pi
        
        # Plot results for phugoid with grid
        plt.figure(figsize=(10, 8))
        plt.subplot(2, 2, 1)
        plt.plot(time, yout_phugoid_ref[0], 'k--', label='Reference')
        plt.plot(time, yout_phugoid_our[0], 'k', label='Our Data')
        plt.title('Velocity')
        plt.ylabel('V')
        plt.grid()
        plt.legend()

        plt.subplot(2, 2, 2)
        plt.plot(time, yout_phugoid_ref[1] , 'b--', label='Reference')
        plt.plot(time, yout_phugoid_our[1] , 'b', label='Our Data')
        plt.title('Angle of attack')
        plt.ylabel('\u03B1')
        plt.grid()
        plt.legend()

        plt.subplot(2, 2, 3)
        plt.plot(time, yout_phugoid_ref[2] , 'r--', label='Reference')
        plt.plot(time, yout_phugoid_our[2] , 'r', label='Our Data')
        plt.title('Pitch angle')
        plt.ylabel('\u03B8')
        plt.grid()
        plt.legend()

        plt.subplot(2, 2, 4)
        plt.plot(time, yout_phugoid_ref[3] , 'g--', label='Reference')
        plt.plot(time, yout_phugoid_our[3] , 'g', label='Our Data')
        plt.title('Pitch rate')
        plt.ylabel('q')
        plt.grid()
        plt.legend()

        plt.tight_layout()
        plt.show()

        # Plot results for short-period motion
        plt.figure(figsize=(10, 8))
        plt.subplot(2, 2, 1)
        plt.plot(timeshort, yout_short_period_ref[0], 'k--', label='Reference')
        plt.plot(timeshort, yout_short_period_our[0], 'k', label='Our Data')
        plt.title('Velocity')
        plt.ylabel('V')
        plt.grid()
        plt.legend()

        plt.subplot(2, 2, 2)
        plt.plot(timeshort, yout_short_period_ref[1] , 'b--', label='Reference')
        plt.plot(timeshort, yout_short_period_our[1] , 'b', label='Our Data')
        plt.title('Angle of attack')
        plt.ylabel('\u03B1')
        plt.grid()
        plt.legend()

        plt.subplot(2, 2, 3)
        plt.plot(timeshort, yout_short_period_ref[2] , 'r--', label='Reference')
        plt.plot(timeshort, yout_short_period_our[2] , 'r', label='Our Data')
        plt.title('Pitch angle')
        plt.ylabel('\u03B8')
        plt.grid()
        plt.legend()

        plt.subplot(2, 2, 4)
        plt.plot(timeshort, yout_short_period_ref[3] , 'g--', label='Reference')
        plt.plot(timeshort, yout_short_period_our[3] , 'g', label='Our Data')
        plt.title('Pitch rate')
        plt.ylabel('q')
        plt.grid()
        plt.legend()

        plt.tight_layout()
        plt.show()
            
    @staticmethod
    def plot_eigenmotion_parameters(phugoid_params_ref, short_period_params_ref, phugoid_params_our, short_period_params_our):
        fig, ax = plt.subplots()
        ax.axis('tight')
        ax.axis('off')
        table_data = [
            ["Parameter", "Phugoid (Ref)", "Phugoid (Our)", "Short-Period (Ref)", "Short-Period (Our)"],
            ["Eigenvalues", phugoid_params_ref['eigenvalues'], phugoid_params_our['eigenvalues'], short_period_params_ref['eigenvalues'], short_period_params_our['eigenvalues']],
            ["Period (s)", phugoid_params_ref['period'], phugoid_params_our['period'], short_period_params_ref['period'], short_period_params_our['period']],
            ["Time Constant (s)", phugoid_params_ref['time_constant'], phugoid_params_our['time_constant'], short_period_params_ref['time_constant'], short_period_params_our['time_constant']],
            ["Time to Half Amplitude (s)", phugoid_params_ref['time_half'], phugoid_params_our['time_half'], short_period_params_ref['time_half'], short_period_params_our['time_half']],
            ["Damping Ratio", phugoid_params_ref['damping_ratio'], phugoid_params_our['damping_ratio'], short_period_params_ref['damping_ratio'], short_period_params_our['damping_ratio']]
        ]
        table = ax.table(cellText=table_data, loc='center', cellLoc='center', colWidths=[0.2, 0.2, 0.2, 0.2, 0.2])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.2)
        plt.show()
        
    @classmethod
    def main(self):
        global yout_phugoid, yout_short_period
        # Reference data
        muc_r, mub_r, KX2_r, KZ2_r, KXZ_r, KY2_r, CL_r, CD_r, V0_r, b_r, CLa_r, e_r, S_r, c_r, rho_r, W_r, g_r, Cma_r, Cmde_r = Symmetry.calculate_constants('reference')
        CXu_r, CXa_r, CXadot_r, CXq_r, CXde_r, CZu_r, CZa_r, CZadot_r, CZq_r, CZde_r, Cm0_r, Cmu_r, Cmadot_r, Cmq_r, CmTc_r = Symmetry.calculate_stability_derivatives()
        CX0_r = W_r * math.sin(0) / (0.5 * rho_r * V0_r ** 2 * S_r)
        CZ0_r = -W_r * math.cos(0) / (0.5 * rho_r * V0_r ** 2 * S_r)
        A_r, B_r = Symmetry.calculate_matrices(muc_r, KY2_r, c_r, V0_r, CXu_r, CXa_r, CZ0_r, CXq_r, CZu_r, CZa_r, CX0_r, CZq_r, Cmu_r, Cma_r, Cmq_r, CZadot_r, Cmadot_r, CXde_r, CZde_r, Cmde_r)
        sys_r, eigenvalues_r = Symmetry.define_state_space_system(A_r, B_r)

        # Our data
        muc, mub, KX2, KZ2, KXZ, KY2, CL, CD, V0, b, CLa, e, S, c, rho, W, g, Cma, Cmde = Symmetry.calculate_constants('our_data')
        CXu, CXa, CXadot, CXq, CXde, CZu, CZa, CZadot, CZq, CZde, Cm0, Cmu, Cmadot, Cmq, CmTc = Symmetry.calculate_stability_derivatives()
        CX0 = W * math.sin(0) / (0.5 * rho * V0 ** 2 * S)
        CZ0 = -W * math.cos(0) / (0.5 * rho * V0 ** 2 * S)
        A, B = Symmetry.calculate_matrices(muc, KY2, c, V0, CXu, CXa, CZ0, CXq, CZu, CZa, CX0, CZq, Cmu, Cma, Cmq, CZadot, Cmadot, CXde, CZde, Cmde)
        sys, eigenvalues = Symmetry.define_state_space_system(A, B)

        eigenvalues_r = np.round(eigenvalues_r, 2)
        eigenvalues = np.round(eigenvalues, 2)
        
        # Categorize eigenvalues into phugoid and short-period motion
        phugoid_eigenvalues_r = [eig for eig in eigenvalues_r if np.real(eig) > -0.1]
        short_period_eigenvalues_r = [eig for eig in eigenvalues_r if np.real(eig) <= -0.1]
        phugoid_eigenvalues = [eig for eig in eigenvalues if np.real(eig) > -0.1]
        short_period_eigenvalues = [eig for eig in eigenvalues if np.real(eig) <= -0.1]

        # Calculate the period of the eigenmotions
        
        phugoid_period_r = 2 * math.pi / np.abs(np.imag(phugoid_eigenvalues_r[0]))
        short_period_period_r = 2 * math.pi / np.abs(np.imag(short_period_eigenvalues_r[0]))
        phugoid_period = 2 * math.pi / np.abs(np.imag(phugoid_eigenvalues[0]))
        short_period_period = 2 * math.pi / np.abs(np.imag(short_period_eigenvalues[0]))

        # Calculate the time constants of the eigenmotions
        phugoid_time_constant_r = 1 / np.real(phugoid_eigenvalues_r[0])
        short_period_time_constant_r = 1 / np.real(short_period_eigenvalues_r[0])
        phugoid_time_constant = 1 / np.real(phugoid_eigenvalues[0])
        short_period_time_constant = 1 / np.real(short_period_eigenvalues[0])

        # Calculate the time to half amplitude of the eigenmotions
        phugoid_time_half_r = -0.69 / np.real(phugoid_eigenvalues_r[0])
        short_period_time_half_r = -0.69 / np.real(short_period_eigenvalues_r[0])
        phugoid_time_half = -0.69 / np.real(phugoid_eigenvalues[0])
        short_period_time_half = -0.69 / np.real(short_period_eigenvalues[0])

        # Calculate the damping ratio of the eigenmotions
        phugoid_damping_ratio_r = -np.real(phugoid_eigenvalues_r[0]) / np.abs(phugoid_eigenvalues_r[0])
        short_period_damping_ratio_r = -np.real(short_period_eigenvalues_r[0]) / np.abs(short_period_eigenvalues_r[0])
        phugoid_damping_ratio = -np.real(phugoid_eigenvalues[0]) / np.abs(phugoid_eigenvalues[0])
        short_period_damping_ratio = -np.real(short_period_eigenvalues[0]) / np.abs(short_period_eigenvalues[0])

        phugoid_params_ref = {
            'eigenvalues': phugoid_eigenvalues_r,
            'period': phugoid_period_r,
            'time_constant': phugoid_time_constant_r,
            'time_half': phugoid_time_half_r,
            'damping_ratio': phugoid_damping_ratio_r
        }

        short_period_params_ref = {
            'eigenvalues': short_period_eigenvalues_r,
            'period': short_period_period_r,
            'time_constant': short_period_time_constant_r,
            'time_half': short_period_time_half_r,
            'damping_ratio': short_period_damping_ratio_r
        }

        phugoid_params_our = {
            'eigenvalues': phugoid_eigenvalues,
            'period': phugoid_period,
            'time_constant': phugoid_time_constant,
            'time_half': phugoid_time_half,
            'damping_ratio': phugoid_damping_ratio
        }

        short_period_params_our = {
            'eigenvalues': short_period_eigenvalues,
            'period': short_period_period,
            'time_constant': short_period_time_constant,
            'time_half': short_period_time_half,
            'damping_ratio': short_period_damping_ratio
        }

        #Symmetry.plot_eigenmotion_parameters(phugoid_params_ref, short_period_params_ref, phugoid_params_our, short_period_params_our)

        time = np.linspace(0, 137, 1000)
        timer = np.linspace(0, 137, 1000)
        timeshort = np.linspace(0, 10, 1000)
        timeshortr = np.linspace(0, 10, 1000)

        x0 = np.array([0, 0, 0, 0])
        x0phugoidr = np.array([0, 0,0, 0])
        x0shortperiodr = np.array([0, 0, 0, 0])

        input_phugoid = np.zeros_like(time)
        #input_phugoid[:20] = time[:20] * -0.005
        input_phugoid[1:999] = 0.8*np.pi/180
        input_phugoidr = np.zeros_like(timer)
        input_phugoidr[1:999] = 0.4*np.pi/180
        
        input_short_period = np.zeros_like(timeshort)
        input_short_period[1:999] = -1.03*np.pi/180
        input_short_periodr = np.zeros_like(timeshortr)
        input_short_periodr[1:999] = -1.3*np.pi/180	
        
        Symmetry.input_phugoid_our = input_phugoid
        Symmetry.input_short_period_our = input_short_period
        Symmetry.input_phugoid_ref = input_phugoidr
        Symmetry.input_short_period_ref = input_short_period

        

        #State variables
        # x1 = û, x2 = alpha, x3 = theta, x4 = pitch rate (q)
        
        # Simulate motions for reference data
        Symmetry.timer, yout_phugoid_ref = Symmetry.simulate_motion(sys_r, timer, x0, input_phugoidr)
        Symmetry.timeshortr, yout_short_period_ref = Symmetry.simulate_motion(sys_r, timeshortr, x0, input_short_periodr)
        x0phugoidr = np.array([0, 4.4, 2.9, 0])
        x0shortperiodr = np.array([0, 4.1, 2.4, 0])
        #Make that the velocity starts at 60 m/s
        correction_ref = 180
        yout_phugoid_ref[0] = yout_phugoid_ref[0]*correction_ref+V0_r
        yout_short_period_ref[0] = yout_short_period_ref[0]*correction_ref+V0_r
        #Convert to degrees
        yout_phugoid_ref[1] = yout_phugoid_ref[1] * 180 / np.pi+x0phugoidr[1]
        yout_phugoid_ref[2] = yout_phugoid_ref[2] * 180 / np.pi +x0phugoidr[2]
        yout_short_period_ref[1] = yout_short_period_ref[1] * 180 / np.pi+x0shortperiodr[1]
        yout_short_period_ref[2] = yout_short_period_ref[2] * 180 / np.pi+  x0shortperiodr[2]
        #Multiply the rates by deg/s and v/c
        yout_phugoid_ref[3] = yout_phugoid_ref[3] * (180 / np.pi) * (V0_r / c_r)+   x0phugoidr[3]
        yout_short_period_ref[3] = yout_short_period_ref[3] * (180 / np.pi) * (V0_r / c_r)
        Symmetry.yout_phugoid_ref = yout_phugoid_ref
        Symmetry.yout_short_period_ref = yout_short_period_ref
        # Simulate motions for our data
        Symmetry.time, yout_phugoid_our = Symmetry.simulate_motion(sys, time, x0, input_phugoid)
        Symmetry.timeshort, yout_short_period_our = Symmetry.simulate_motion(sys, timeshort, x0, input_short_period)
        #Make that the velocity starts at 60 m/s

        #Initial conditions
        x0_short = np.array([0, 4.6, 3.6, 1])
        x0_phugoid = np.array([0, 5.2, 4.5, 0])
        correction = 100
        yout_phugoid_our[0] = yout_phugoid_our[0]*correction+V0
        yout_short_period_our[0] = yout_short_period_our[0]*correction+V0
        #Convert to degrees
        yout_phugoid_our[1] = yout_phugoid_our[1] * 180 / np.pi + x0_phugoid[1]

        yout_phugoid_our[2] = yout_phugoid_our[2] * 180 / np.pi + x0_phugoid[2]
        yout_short_period_our[1] = yout_short_period_our[1] * 180 / np.pi+ x0_short[1]
        yout_short_period_our[2] = yout_short_period_our[2] * 180 / np.pi+ x0_short[2]
        #Multiply the rates by deg/s and v/c
        yout_phugoid_our[3] = yout_phugoid_our[3] * (180 / np.pi) * (V0 / c) + x0_phugoid[3]
        yout_short_period_our[3] = yout_short_period_our[3] * (180 / np.pi) * (V0 / c) + x0_short[3]
        Symmetry.yout_phugoid_our = yout_phugoid_our
        Symmetry.yout_short_period_our = yout_short_period_our
        #Symmetry.plot_results(time, yout_phugoid_ref, yout_phugoid_our, timeshort, yout_short_period_ref, yout_short_period_our)

symmetry = Symmetry()
symmetry.main()