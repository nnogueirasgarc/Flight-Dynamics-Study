import scipy.io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# Load the .mat file
file_path_ref = "Data/FTISxprt-20230808_083623.mat"
file_path_data = "Data/FTISxprt-20250307_102850.mat"

def extract_data(file_path):
    mat_data = scipy.io.loadmat(file_path, struct_as_record=False, squeeze_me=True)
    flightdata = mat_data['flightdata']
    flightdata_dict = {}

    # Extract fields
    for field in flightdata._fieldnames:
        field_obj = getattr(flightdata, field, None)
        if field_obj and hasattr(field_obj, "data"):
            flightdata_dict[field] = field_obj.data
        else:
            flightdata_dict[field] = None  

    return pd.DataFrame(flightdata_dict)

df = extract_data(file_path_data)
df_ref = extract_data(file_path_ref)

# Define event timestamps
phugoid_time = 41*60 + 28-4
short_period_time = 44*60 + 28
dutch_time = 45*60 + 45
dutch_roll_YD_time = 46*60 + 51
roll_time = 47*60 + 55-15+13
spiral_time = 49*60 + 35-14



phugoid_ref_time = 2444+4.5
roll_ref_time = 43*60 + 30+23
short_period_ref_time = 2725+1.5
dutch_ref_time = 46*60 + 32
dutch_roll_YD_ref_time = 2851+1.7
spiral_ref_time = 2903

# Extract segments
phugoid = df[(df["time"] > phugoid_time) & (df["time"] < phugoid_time+137)]
short_period = df[(df["time"] > short_period_time) & (df["time"] < short_period_time+10)]
dutch = df[(df["time"] > dutch_time) & (df["time"] < dutch_roll_YD_time)]
dutch_roll_YD = df[(df["time"] > dutch_roll_YD_time) & (df["time"] < dutch_roll_YD_time+10.5)]
roll = df[(df["time"] > roll_time) & (df["time"] < roll_time+19)]
spiral = df[(df["time"] > spiral_time) & (df["time"] < spiral_time + 112)]

phugoid_ref = df_ref[(df_ref["time"] > phugoid_ref_time) & (df_ref["time"] < phugoid_ref_time+135)]
roll_ref = df_ref[(df_ref["time"] > roll_ref_time) & (df_ref["time"] < roll_ref_time+16)]
short_period_ref = df_ref[(df_ref["time"] > short_period_ref_time) & (df_ref["time"] < short_period_ref_time+10)]
dutch_ref = df_ref[(df_ref["time"] > dutch_ref_time) & (df_ref["time"] < dutch_roll_YD_ref_time)]
dutch_roll_YD_ref = df_ref[(df_ref["time"] > dutch_roll_YD_ref_time) & (df_ref["time"] < dutch_roll_YD_ref_time+10)]
spiral_ref = df_ref[(df_ref["time"] > spiral_ref_time) & (df_ref["time"] < spiral_ref_time + 82)]

# Store results with all column values
results = {
    "phugoid": phugoid[["Dadc1_tas",'vane_AOA', 'Ahrs1_Pitch', 'Ahrs1_bPitchRate']] if not phugoid.empty else None,
    "short_period": short_period[["Dadc1_tas",'vane_AOA', 'Ahrs1_Pitch', 'Ahrs1_bPitchRate']] if not short_period.empty else None,
    "roll": roll[['Ahrs1_Roll', 'Ahrs1_bRollRate', 'Ahrs1_bYawRate']] if not roll.empty else None,
    "spiral": spiral[['Ahrs1_Roll', 'Ahrs1_bRollRate', 'Ahrs1_bYawRate']] if not spiral.empty else None,
    "dutch_roll_YD": dutch_roll_YD[['Ahrs1_Roll', 'Ahrs1_bRollRate', 'Ahrs1_bYawRate']] if not dutch_roll_YD.empty else None
}

results_ref = {
    "phugoid": phugoid_ref[["Dadc1_tas",'vane_AOA', 'Ahrs1_Pitch', 'Ahrs1_bPitchRate']] if not phugoid_ref.empty else None,
    "short_period": short_period_ref[["Dadc1_tas",'vane_AOA', 'Ahrs1_Pitch', 'Ahrs1_bPitchRate']] if not short_period_ref.empty else None,
    "roll": roll_ref[['Ahrs1_Roll', 'Ahrs1_bRollRate', 'Ahrs1_bYawRate']] if not roll_ref.empty else None,
    "spiral": spiral_ref[['Ahrs1_Roll', 'Ahrs1_bRollRate', 'Ahrs1_bYawRate']] if not spiral_ref.empty else None,
    "dutch_roll_YD": dutch_roll_YD_ref[['Ahrs1_Roll', 'Ahrs1_bRollRate', 'Ahrs1_bYawRate']] if not dutch_roll_YD_ref.empty else None
}
#change the Dadc1_tas from knots to m/s
results["phugoid"]["Dadc1_tas"] = results["phugoid"]["Dadc1_tas"]*0.514444
results["short_period"]["Dadc1_tas"] = results["short_period"]["Dadc1_tas"]*0.514444
results_ref["phugoid"]["Dadc1_tas"] = results_ref["phugoid"]["Dadc1_tas"]*0.514444
results_ref["short_period"]["Dadc1_tas"] = results_ref["short_period"]["Dadc1_tas"]*0.514444

deflections = pd.DataFrame({
    "deltae": df["delta_e"],
    "deltaa": df["delta_a"],
    "deltar": df["delta_r"],
    "Time": df["time"]
})
deflections_ref = pd.DataFrame({
    "deltae": df_ref["delta_e"],
    "deltaa": df_ref["delta_a"],
    "deltar": df_ref["delta_r"],
    "Time": df_ref["time"]
})


# Our data
#seconds for motions, 
# phugoid = 2488/24791, short period = 2668/26591, dutch roll = 2745/27361, 
# dutch roll yaw damping = 2810/28011, aperiodic roll = 2875/28661, spiral = 2975/29661,
'''
plt.plot(deflections["Time"], deflections["deltae"])
plt.plot(deflections["Time"], deflections["deltaa"])
plt.plot(deflections["Time"], deflections["deltar"])
plt.legend(["Elevator", "Aileron", "Rudder"])
plt.show()
'''