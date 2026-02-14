from statsmodels.stats.weightstats import ztest
import numpy as np
from scipy.stats import norm
from Symmetric import Symmetry
from Asymmetry import Asymmetry
from data_extraction import results, results_ref
from plot_validation import periodssave, periodssave_ref

# Define constants
alpha = 0.05  # Significance level

# Define aerodynamic coefficients (comparison values)
CLa = 0.07872868336230567
Cd0 = 0.021015903335444355
oswaldf = 0.7884991454471038
Cmde = -2.0414439848639887
Cma = -0.8154469265875132

CLa_ref = 0.07957165036380112
Cd0_ref = 0.022674261476882923
oswaldf_ref = 0.6791700326990066
Cmde_ref = -1.871687672400532
Cma_ref = -0.8626658494622762

# Symmetric and Asymmetric Flight Motion Data
yout_phugoid = {
    "vane_AOA": Symmetry.yout_phugoid_our[1,:],
    "Ahrs1_Pitch": Symmetry.yout_phugoid_our[2,:],
    "Ahrs1_bPitchRate": Symmetry.yout_phugoid_our[3,:]
}
yout_short_period = {
    "vane_AOA": Symmetry.yout_short_period_our[1,:],
    "Ahrs1_Pitch": Symmetry.yout_short_period_our[2,:],
    "Ahrs1_bPitchRate": Symmetry.yout_short_period_our[3,:]
}
y_roll = {
    "Ahrs1_Roll": Asymmetry.y_roll_our[1,:],
    "Ahrs1_bRollRate": Asymmetry.y_roll_our[2,:],
    "Ahrs1_bYawRate": Asymmetry.y_roll_our[3,:]
}
y_spiral = {
    "Ahrs1_Roll": Asymmetry.y_spiral_our[1,:], 
    "Ahrs1_bRollRate": Asymmetry.y_spiral_our[2,:],
    "Ahrs1_bYawRate": Asymmetry.y_spiral_our[3,:]
}
y_dutch_roll_YD = {
    "Ahrs1_Roll": Asymmetry.y_dutch_our[1,:],
    "Ahrs1_bRollRate": Asymmetry.y_dutch_our[2,:],
    "Ahrs1_bYawRate": Asymmetry.y_dutch_our[3,:]
}

# Organize results into a dictionary
results_calculated = {
    "phugoid": yout_phugoid,
    "short_period": yout_short_period,
    "roll": y_roll,
    "spiral": y_spiral,
    "dutch_roll_YD": y_dutch_roll_YD,
}
results_data = [CLa, Cd0, oswaldf, Cmde, Cma]
ref_results_data = [CLa_ref, Cd0_ref, oswaldf_ref, Cmde_ref, Cma_ref]

periods_real = {
    "phugoid": [41.888],
    "short_period": [2.651],
    "dutch_roll_YD": [3.119]
}
periods_real_ref = {
    "phugoid": [41.888],
    "short_period": [2.426],
    "dutch_roll_YD": [3.115]
}

# Compute percentage differences
def compute_percentage_difference(data, ref_data):
    return abs(((data-ref_data) / ref_data)) * 100

for motion in periodssave:
    print(f"\nComparing {motion} motion for our flight:")
    statistical_difference = compute_percentage_difference(periods_real[motion][0],periodssave[motion][0])
    print(f"Statistical Difference Period(%):{statistical_difference}%")


print("\n")
for motion in periodssave:
    print(f"\nComparing {motion} motion for reference flight:")
    statistical_difference_ref = compute_percentage_difference(periods_real_ref[motion][0],periodssave_ref[motion][0])
    print(f"Statistical Difference Period(%):{statistical_difference_ref}%")


'''	
# Monte Carlo Simulation Function
def monte_carlo_simulation(results, calculated, alpha):
    comparison_results = {}
    rejections = 0
    for motion in results.keys():  # Iterate over motion types
        print(f"\nComparing {motion} motion:")

        # Extract motion data dictionary
        sim_data_dict = calculated[motion]  # Dictionary of NumPy arrays
        exp_data_dict = results[motion]  # Dictionary of NumPy arrays

        for variable in sim_data_dict.keys():  # Iterate over variables (e.g., "vane_AOA", "Ahrs1_Pitch")
            print(f"  → Comparing variable: {variable}")

            if variable not in exp_data_dict:
                print(f"  ✗ Skipping {variable} (not found in experimental data)")
                continue

            data_sim = np.array(sim_data_dict[variable])  # Convert to NumPy array
            data_exp = np.array(exp_data_dict[variable])  # Convert to NumPy array

            if data_sim.shape[0] == 0 or data_exp.shape[0] == 0:
                print(f"  ✗ Skipping {variable} (empty dataset)")
                continue

            # Compute mean difference
            mean_sim = np.mean(data_sim)
            mean_exp = np.mean(data_exp)
            mean_diff = abs(mean_sim - mean_exp) / abs(mean_sim)

            # Run Z-test
            try:
                z_stat, p_value = ztest(data_sim, data_exp)
            except Exception as e:
                print(f"  ✗ Z-test failed for {variable}: {e}")
                continue

            # Store results
            comparison_results[f"{motion}_{variable}"] = {
                "mean_simulated": mean_sim,
                "mean_experimental": mean_exp,
                "mean_diff": mean_diff * 100,  # Convert to percentage
                "p_value": p_value
            }

            # Print results
            print(f"    Mean Simulated: {mean_sim:.5f}")
            print(f"    Mean Experimental: {mean_exp:.5f}")
            print(f"    Mean Difference: {mean_diff * 100:.3f}%")

            if mean_diff <= 0.05:  # Check if within 5% tolerance
                print("    ✓ Mean difference within ±5% tolerance.")
            else:
                print("    ✗ Mean difference exceeds ±5% tolerance.")

            if p_value > alpha:
                print("    ✓ Distributions are statistically similar (p > 0.05).")
            else:
                print("    ✗ Distributions are statistically different (p < 0.05).")
            if p_value < alpha:
                rejections += 1
    print(f"\nTotal rejections: {rejections} out of {len(comparison_results)} comparisons.")

    return comparison_results


# Run Monte Carlo Simulation
comparison_results = monte_carlo_simulation(results_ref, results_calculated, alpha)
comparison_results = monte_carlo_simulation(results, results_calculated, alpha)
'''