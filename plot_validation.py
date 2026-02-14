import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from Symmetric import Symmetry
from Asymmetry import Asymmetry
from data_extraction import results, results_ref, phugoid, short_period, roll, spiral, dutch_roll_YD, phugoid_ref, short_period_ref, roll_ref, spiral_ref, dutch_roll_YD_ref



#Transpose Symmetry and Asymmetry results to match the format of the results dictionary

results_sim = {
    "phugoid": Symmetry.yout_phugoid_our[:],
    "short_period": Symmetry.yout_short_period_our[:],
    "roll": Asymmetry.y_roll_our[1:],
    "spiral": Asymmetry.y_spiral_our[1:],
    "dutch_roll_YD": Asymmetry.y_dutch_our[1:]
}

results_sim_ref = {
    "phugoid": Symmetry.yout_phugoid_ref[:],
    "short_period": Symmetry.yout_short_period_ref[:],
    "roll": Asymmetry.y_roll_ref[1:],
    "spiral": Asymmetry.y_spiral_ref[1:],
    "dutch_roll_YD": Asymmetry.y_dutch_ref[1:]
}

input_sim = {
    "phugoid": Symmetry.input_phugoid_our,
    "short_period": Symmetry.input_short_period_our,
    "roll": Asymmetry.input_roll_our[0,:],
    "spiral": Asymmetry.input_spiral_our[0,:],
    "dutch_roll_YD": Asymmetry.input_dutch_our[1,:]
}
input_sim_ref = {
    "phugoid": Symmetry.input_phugoid_ref,
    "short_period": Symmetry.input_short_period_ref,
    "roll": Asymmetry.input_roll_ref[0,:],
    "spiral": Asymmetry.input_spiral_ref[0,:],
    "dutch_roll_YD": Asymmetry.input_dutch_ref[1,:]
}
# plot the graphs for the different motions
periodssave = {
    "phugoid": [],
    "short_period": [],
    "dutch_roll_YD": []
}
periodssave_ref = {
    "phugoid": [],
    "short_period": [],
    "dutch_roll_YD": []
}
for motion in results:
    if results[motion] is not None:
        i = 0
        if motion == "dutch_roll_YD":
            time = dutch_roll_YD['time']
            time_sim = Asymmetry.t_dutch
            k = 3
            motionname = "Dutch Roll with Yaw Damping for our model"
            h = 0
            column1 = "Ahrs1_Roll"
                
        elif motion == "roll":
            time = roll['time']
            time_sim = Asymmetry.t_roll
            k = 3
            motionname = "Aperiodic Roll for our model"
            h = 1
            
        elif motion == "spiral":
            time = spiral['time']
            time_sim = Asymmetry.t_spiral
            k = 3
            motionname = "Spiral for our model"
            h = 1

        elif motion == "phugoid":
            time = phugoid['time']
            time_sim = Symmetry.time
            k = 4
            motionname = "Phugoid for our model"
            h = 0
            column1 = "Ahrs1_Pitch"

        elif motion == "short_period":
            time = short_period['time']
            time_sim = Symmetry.timeshort
            k = 4
            motionname = "Short Period for our model"
            h = 0
            column1 = "vane_AOA"

        time = [t - time.iloc[0] for t in time]
        #fig, axs = plt.subplots(1, k, figsize=(25, 5))

        for column in results[motion]:
            if column == "Dadc1_tas":
                columnname = "True Airspeed"
            elif column == "vane_AOA":
                columnname = "Angle of Attack"
            elif column == "Ahrs1_Pitch":
                columnname = "Pitch Angle"
            elif column == "Ahrs1_bPitchRate":
                columnname = "Pitch Rate"
            elif column == "Ahrs1_Roll":
                columnname = "Roll Angle"
            elif column == "Ahrs1_bRollRate":
                columnname = "Roll Rate"
            elif column == "Ahrs1_bYawRate":
                columnname = "Yaw Rate"

            #axs[i].plot(time, results[motion][column], label=f"{columnname} experimental")
            #axs[i].plot(time_sim, results_sim[motion][i], label=f"{columnname} simulation")
            #axs[i].legend()
            i+=1
            if h == 0 and column == column1:
                peaks, _ = find_peaks(results[motion][column1])  # Find peaks in AoA data"])
                peak_times = [time[p] for p in peaks] # Time values at peaks
                periods = np.diff(peak_times)  # Time differences between consecutive peaks

                # Average period
                avg_period = np.mean(periods)

                #print(f"Estimated Period for {motion} our: {avg_period:.4f} seconds")
                periodssave[motion].append(avg_period)
                #resultst = np.array(results[motion][column1])

                #result_peak = [resultst[p] for p in peaks]
          
                # Plot to visualize
                #plt.plot(time, results[motion][column1])
                #plt.plot(peak_times, result_peak, "ro", label="Peaks")
                #plt.legend()
                #plt.show()
                
    #plt.suptitle(motionname, fontsize=16)


for motion in results:
    if results[motion] is not None:
        i = 0
        if motion == "dutch_roll_YD":
            time_ref = dutch_roll_YD_ref['time']
            time_simr = Asymmetry.t_dutchr
            k = 3
            motionname = "Dutch Roll with Yaw Damping for reference model"
            h = 0
            column1 = "Ahrs1_Roll"
                
        elif motion == "roll":
            time_ref = roll_ref['time']
            time_simr = Asymmetry.t_rollr
            k = 3
            motionname = "Aperiodic Roll for reference model"
            h = 1
            
        elif motion == "spiral":
            time_ref = spiral_ref['time']
            time_simr = Asymmetry.t_spiralr
            k = 3
            motionname = "Spiral for reference model"
            h = 1

        elif motion == "phugoid":
            time_ref = phugoid_ref['time']
            time_simr = Symmetry.time
            k = 4
            motionname = "Phugoid for reference model"
            column1 = "Ahrs1_Pitch"
            h = 0

        elif motion == "short_period":
            time_ref = short_period_ref['time']
            time_simr = Symmetry.timeshort
            k = 4
            motionname = "Short Period for reference model"
            column1 = "vane_AOA"
            h = 0

        time_ref = [t - time_ref.iloc[0] for t in time_ref]
        #fig, axs = plt.subplots(1, k, figsize=(18, 5))
        for column in results[motion]:
            if column == "Dadc1_tas":
                columnname = "True Airspeed"
            elif column == "vane_AOA":
                columnname = "Angle of Attack"
            elif column == "Ahrs1_Pitch":
                columnname = "Pitch Angle"
            elif column == "Ahrs1_bPitchRate":
                columnname = "Pitch Rate"
            elif column == "Ahrs1_Roll":
                columnname = "Roll Angle"
            elif column == "Ahrs1_bRollRate":
                columnname = "Roll Rate"
            elif column == "Ahrs1_bYawRate":
                columnname = "Yaw Rate"

            #axs[i].plot(time_ref, results_ref[motion][column], label=f"{columnname} experimental")
            #axs[i].plot(time_simr, results_sim_ref[motion][i], label=f"{columnname} simulation")
            #axs[i].legend()
            i+=1
            if h == 0 and column == column1:
                peaks_ref, _ = find_peaks(results_ref[motion][column1])  # Find peaks in AoA data"])
                peak_times_ref = [time_ref[p] for p in peaks_ref]
                
                if motion == "phugoid":
                    peaks_ref = [peaks_ref[0], peaks_ref[2], peaks_ref[3]]
                    peak_times_ref = [peak_times_ref[0], peak_times_ref[2], peak_times_ref[3]]
                # Average period
                periods_ref = np.diff(peak_times_ref)
                avg_period_ref = np.mean(periods_ref)

                #print(f"Estimated Period for {motion} reference: {avg_period_ref:.4f} seconds")
                periodssave_ref[motion].append(avg_period_ref)

                #resultst_ref = np.array(results_ref[motion][column1])

                #result_peak_ref = [resultst_ref[p] for p in peaks_ref]
                
                # Plot to visualize
                #plt.plot(time_ref, results_ref[motion][column1])
                #plt.plot(peak_times_ref, result_peak_ref, "ro", label="Peaks")
                #plt.legend()
                #plt.show()
        #I want to give a title to each row of plots
    #plt.suptitle(motionname, fontsize=16)

'''
#plot the inputs

for motion in results:
    if results[motion] is not None:  
        if motion == "dutch_roll_YD":
            time = dutch_roll_YD['time']
            time_sim = Asymmetry.t_dutch
            name = "Delta Rudder"
            motionname = "Dutch Roll with Yaw Damping for our model"
            
        elif motion == "roll":
            time = roll['time']
            time_sim = Asymmetry.t_roll
            name = "Delta Aileron"
            motionname = "Aperiodic Roll for our model"
            
        elif motion == "spiral":
            time = spiral['time']
            time_sim = Asymmetry.t_spiral
            name = "Delta Aileron"
            motionname = "Spiral for our model"

        elif motion == "phugoid":
            time = phugoid['time']
            time_sim = Symmetry.time
            name = "Delta Elevator"
            motionname = "Phugoid for our model"

        elif motion == "short_period":
            time = short_period['time']
            time_sim = Symmetry.timeshort
            name = "Delta Elevator"
            motionname = "Short Period for our model"

        time = [t - time.iloc[0] for t in time]
        fig, axs = plt.subplots(1, 1, figsize=(12, 10))
        plt.suptitle(f"Input for {motionname}: {name}", fontsize=16)
        axs.plot(time_sim, input_sim[motion])


#plot the inputs

for motion in results_ref:
    if results_ref[motion] is not None:  
        if motion == "dutch_roll_YD":
            time = dutch_roll_YD_ref['time']
            time_sim = Asymmetry.t_dutchr
            name = "Delta Rudder"
            motionname = "Dutch Roll with Yaw Damping for reference model"
            
        elif motion == "roll":
            time = roll_ref['time']
            time_sim = Asymmetry.t_rollr
            name = "Delta Aileron"
            motionname = "Aperiodic Roll for reference model"
            
        elif motion == "spiral":
            time = spiral_ref['time']
            time_sim = Asymmetry.t_spiralr
            name = "Delta Aileron"
            motionname = "Spiral for reference model"

        elif motion == "phugoid":
            time = phugoid_ref['time']
            time_sim = Symmetry.time
            name = "Delta Elevator"
            motionname = "Phugoid for reference model"

        elif motion == "short_period":
            time = short_period_ref['time']
            time_sim = Symmetry.timeshort
            name = "Delta Elevator"
            motionname = "Short Period for reference model"

        time = [t - time.iloc[0] for t in time]
        fig, axs = plt.subplots(1, 1, figsize=(12, 10))
        plt.suptitle(f"Input for {motionname}: {name}", fontsize=16)
        axs.plot(time_sim, input_sim_ref[motion])

'''	
plt.show()

P_pour = 0
P_pref = 0

P_sour = 0
P_sref = 0

P_dour = 0
P_dref = 0