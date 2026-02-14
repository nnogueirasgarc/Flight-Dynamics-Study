import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from data_extraction import df, df_ref

class CGCalculator:
    def __init__(self,mass_pass, df, ref, init_fuel):
        self.mass_pass = mass_pass
        self.distances = [131, 131, 214, 214, 251, 251, 288, 288, 170]
        self.bem = 9197
        self.xcg_datum = 291.28
        self.df = df
        self.ref = ref
        self.init_fuel = init_fuel
        self.ramp_mass = None
        self.dfuel = pd.read_excel("Data/airplane_moment_data.xlsx", sheet_name='Sheet1')
        self.delta_cg = None
        self.delta_cg_ref = None
        self.convert_inches_to_meters = 0.0254
        self.convert_kg_to_lbs = 2.20462
        
    def calculate_change_cg(self):
        self.mass_pass = [mass * self.convert_kg_to_lbs for mass in self.mass_pass]
        moments_payload = np.array(self.mass_pass) * np.array(self.distances)
        moments_payload_sum = sum(moments_payload)
        total_mass_wof = sum(self.mass_pass) + self.bem
        moment_zfm = moments_payload_sum + self.bem * self.xcg_datum
        #print("total_mass_wof",total_mass_wof,"moment_zfm",moment_zfm,"moments_payload_sum",moments_payload_sum, "total_payload",sum(self.mass_pass))  
        self.ramp_mass = total_mass_wof+self.init_fuel
        #print("ramp_mass",self.ramp_mass)
        self.distances[6]= 131

        moments_payload_new = np.array(self.mass_pass) * np.array(self.distances)
        moments_payload_sum_new = sum(moments_payload_new)
        moment_zfm_new = moments_payload_sum_new + self.bem * self.xcg_datum
        #print("moment_zfm_new",moment_zfm_new,"moments_payload_sum_new",moments_payload_sum_new)


        fuel_used = self.df['lh_engine_FU'] + self.df['rh_engine_FU']
        
        momentary_airplane_mass = pd.DataFrame({
            "time": self.df['time'],
            "mass_kg": (total_mass_wof - fuel_used)
        })
        
        if not self.ref:
            time_start, time_end = 39 * 60, 39 * 60 + 30
        else:
            
            time_start, time_end = 39 * 60 + 40, 40 * 60 + 10
        


        cesar_change = int(momentary_airplane_mass[momentary_airplane_mass['time'] == time_start].index[0])
        cesar_change_back = int(momentary_airplane_mass[momentary_airplane_mass['time'] == time_end].index[0])
        
        fuel_mass = self.dfuel["mass_fuel"].values
        fuel_moment = self.dfuel["moment_due_fuel"].values

        moment_interpolator = interp1d(fuel_mass, fuel_moment, kind='linear', fill_value="extrapolate")
        
        total_momentary_moments = [
            (moment_zfm + moment_interpolator(self.init_fuel - fuel_used[j]))
            for j in range(len(fuel_used))
        ]
        
        cg_datum = [total_momentary_moments[i] / momentary_airplane_mass['mass_kg'][i] for i in range(len(momentary_airplane_mass))]
        
        total_momentary_moments_new = [
            (moment_zfm_new + moment_interpolator(self.init_fuel - fuel_used[cesar_change + j])) 
            for j in range(cesar_change_back - cesar_change)
        ]
        
        cg_datum_new = [total_momentary_moments_new[i] / momentary_airplane_mass['mass_kg'][i+cesar_change] for i in range(len(total_momentary_moments_new))]

        delta_cg = [cg_datum_new[i] - cg_datum[cesar_change + i] for i in range(cesar_change_back - cesar_change)]
        
        for i in range(cesar_change_back - cesar_change):
            cg_datum[cesar_change + i] = cg_datum_new[i]

        
        fuel_used_unit = 616.5 if not self.ref else 707.5
        fuel_used_new_unit = 658 if not self.ref else 741
        #print("fuel_used_unit",fuel_used_unit,"fuel_used_new_unit",fuel_used_new_unit)
        momentary_airplane_mass_unit = self.ramp_mass - fuel_used_unit
        moments_fuel = moment_interpolator(self.init_fuel - fuel_used_unit)
        moments_fuel_new = moment_interpolator(self.init_fuel - fuel_used_new_unit)
        #print("momentary_airplane_mass_unit",momentary_airplane_mass_unit)
        #print("moments_fuel",moments_fuel,"moments_fuel_new",moments_fuel_new)
        total_momentary_moments_unit = moment_zfm + moments_fuel
        total_momentary_moments_new_unit = moment_zfm_new + moments_fuel_new
        #print("total_momentary_moments_unit",total_momentary_moments_unit,"total_momentary_moments_new_unit",total_momentary_moments_new_unit)
        cg_datum_unit = total_momentary_moments_unit / momentary_airplane_mass_unit
        cg_datum_new_unit = total_momentary_moments_new_unit / momentary_airplane_mass_unit
        #print("cg_datum_unit",cg_datum_unit,"cg_datum_new_unit",cg_datum_new_unit)

        delta_cg_unit = cg_datum_new_unit - cg_datum_unit

        delta_cg_unit = delta_cg_unit * self.convert_inches_to_meters
        
        if not self.ref:
            CGCalculator.delta_cg=delta_cg_unit
        else:
            CGCalculator.delta_cg_ref=delta_cg_unit
        self.verify_cg(delta_cg_unit, delta_cg)
        return 
    def verify_cg(self, delta_cg_unit, delta_cg):
        """Verification method to check CG consistency."""
        assert not all(cg > 0 for cg in delta_cg), "Error: Positive delta CG detected!"
        assert (abs(delta_cg_unit) < 0.1), "Error: Unreasonable CG shift detected (> 0.1 metres)!"
        print("Verification passed: CG values are within expected range.")

# Instantiate the class and perform calculations
mass_passengers = [91,75,56,67,69,76,81,81,62]
delta_cg_calc = CGCalculator(mass_passengers, df, False, 2700)
delta_cg_calc.calculate_change_cg()

mass_passengers_ref = [101,90, 70,79,69,75, 82,82,67]
delta_cg_ref_calc = CGCalculator(mass_passengers_ref, df_ref, True, 2800)
delta_cg_ref_calc.calculate_change_cg()
  
#print(CGCalculator.delta_cg, CGCalculator.delta_cg_ref)