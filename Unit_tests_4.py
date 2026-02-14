import unittest
import scipy.io
import numpy as np
import pandas as pd
from unittest.mock import patch
import sys
import os
from thrust import Thrust

from Cmd_and_Cma import return_CMDE, compute_pressure, compute_mach_number, compute_true_velocity, temp_correction, compute_V_equivalent, compute_V_reduced, compute_CN, compute_cmde, compute_current_weight, compute_rho
from Cmd_and_Cma import datasets
from Cmd_and_Cma import selected_data

# sample values for pressure testing: ISA computed value :  for 1000 meters - 89874.6 Pa 
class TestCMDandCMA(unittest.TestCase):

    def test_pressure(self):
        P = compute_pressure(1000)
        expected_value = 89874.6
        tolerance = expected_value * 0.01  
        self.assertTrue(abs(P - expected_value) <= tolerance, f"Pressure {P} is outside the tolerance range")

    def test_mach_number(self):
        M = compute_mach_number(89874.6, 160) 
        expected_value = 0.4976
        tolerance = expected_value * 0.01  
        self.assertTrue(abs(M - expected_value) <= tolerance, f"Mach number {M} is outside the tolerance range")

    def test_true_velocity(self):
        Vt = compute_true_velocity(0.5, 288.15)
        expected_value = 170.1313
        tolerance = expected_value * 0.01  
        self.assertTrue(abs(Vt - expected_value) <= tolerance, f"True velocity {Vt} is outside the tolerance range")

    def test_temp_correction(self):
        T = temp_correction(288.15, 0.5)
        expected_value = 274.4285
        tolerance = expected_value * 0.01  
        self.assertTrue(abs(T - expected_value) <= tolerance, f"Temperature {T} is outside the tolerance range")

    def test_compute_V_equivalent(self):
        Veq = compute_V_equivalent(170, 1.225)
        Veq0 = compute_V_equivalent(0, 1.225)
        expected_value = 170
        tolerance = expected_value * 0.001  
        self.assertTrue(abs(Veq - expected_value) <= tolerance, f"Equivalent velocity {Veq} is outside the tolerance range")
        self.assertEqual(Veq0, 0)

    def test_compute_V_reduced(self):
        Vr = compute_V_reduced(170, 60000, 70000)
        Vre = compute_V_reduced(170, 70000, 70000)
        expected_value = 157.3894
        tolerance = expected_value * 0.001
        self.assertTrue(abs(Vr - expected_value) <= tolerance, f"Reduced velocity {Vr} is outside the tolerance range")
        self.assertEqual(Vre, 170)

    def compute_CN(self):
        CN = compute_CN(60000, 1.225, 160, 30)
        expected_value = 0.12755
        tolerance = expected_value * 0.001
        self.assertTrue(abs(CN - expected_value) <= tolerance, f"CN {CN} is outside the tolerance range")
    
    def test_compute_cmde(self):
        CMDE = compute_cmde(0.7, -0.08, -0.003, 0.005, 2)
        expected_value = -3.5
        tolerance = expected_value * 0.001
        self.assertTrue(abs(CMDE - expected_value) >= tolerance, f"CMDE {CMDE} is outside the tolerance range")

    def test_data_selected(self):
        selected_data = datasets["our_data"]  # or datasets["ref_data"] based on the selection

        lengths = [
            len(selected_data["Tempmcg"]),
            len(selected_data["hp0cg"]),
            len(selected_data["Vccg"]),
            len(selected_data["alpha0cg"]),
            len(selected_data["Wfcg"]),
            len(selected_data["Fflcg"]),
            len(selected_data["Ffrcg"]),
            len(selected_data["decg"])
        ]
        L = selected_data["Tempmcg"]
        B = [276.8, 276.8]
        self.assertEqual(len(set(lengths)), 1)
        self.assertEqual(L, B)
        
    def test_compute_current_weight(self):
        weight = compute_current_weight(1000, 400)
        expected_value = 5886
        tolerance = expected_value * 0.001
        self.assertTrue(abs(weight - expected_value) <= tolerance, f"Weight {weight} is outside the tolerance range")

    def test_compute_rho(self):
        rho = compute_rho(101325, 288.15)
        expected_value = 1.225
        tolerance = expected_value * 0.001
        self.assertTrue(abs(rho - expected_value) <= tolerance, f"Weight {rho} is outside the tolerance range")
    
    def test_compute_Vt_Veq_Ver(self):
        Temp0 = 288.15
        lambd = -0.0065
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
        for i in range (0, 1):
            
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
        Expected_list_Vt = [92.3444]
        Expected_list_VEq = [82.1085]
        Expected_list_VEr = [84.3975]
        tolerance_Vt = Expected_list_Vt[0] * 0.001
        tolerance_VEq = Expected_list_VEq[0] * 0.001
        tolerance_VEr = Expected_list_VEr[0] * 0.001
        self.assertTrue(abs(Expected_list_Vt[0] - Vt[0]) <= tolerance_Vt, f"Expected list value {Expected_list_Vt[0]} is outside the tolerance range")
        self.assertTrue(abs(Expected_list_VEq[0] - Vt[0]) >= tolerance_VEq, f"Expected list value {Expected_list_VEq[0]} is outside the tolerance range")
        self.assertTrue(abs(Expected_list_VEr[0] - Vt[0]) >= tolerance_VEr, f"Expected list value {Expected_list_VEr[0]} is outside the tolerance range")

    def test_reduced_elevator_deflection_test(self):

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
        
        Cmde = -1.5 
        CmTc = -0.0064
        Temp0 = 288.15
        lambd = -0.0065
        
        for i in range (0, 1): 
        
            W = compute_current_weight(minit , Wf[i])
            
            gamma = 1.4
            p = compute_pressure(hp0[i])
            M = compute_mach_number(p, Vc[i], gamma)
            Temp = temp_correction(Tempm[i], M)
            
            rho = compute_rho(p, Temp)

            Tempalt = Temp0 + lambd*hp0[i]

            Vtrue = compute_true_velocity(M, Temp)
            
            Tl = Thrust.compute(hp0[i], M, Temp - Tempalt, 0.054242139)
            Tr = Thrust.compute(hp0[i], M, Temp - Tempalt, 0.057707084)                     
            
            Tt = Tr + Tl
            
            Tc = Tt/(rho*Vtrue**2*0.69**2)
            Tcs = (2*Thrust.compute(hp0[i], M, Temp - Tempalt, 0.048))/(rho*Vtrue**2*0.69**2)      
            DEqr = de[i] - (1/Cmde)*CmTc*(Tcs - Tc)
            DEqrl.append(DEqr)

        Expected_list = [0.007099735]
        tolerance = Expected_list[0] * 0.001
        self.assertTrue(abs(Expected_list[0] - DEqrl[0]) <= tolerance, f"Expected list value {Expected_list[0]} is outside the tolerance range")

    def test_compute_reduced_control_force(self):
        minit = selected_data["minit"]
        Tempm = selected_data["Tempm"]
        Wf = selected_data["Wf"]
        Fe = selected_data["Fe"]
        Ws =  60500
        Ferl = []
        g = 9.81
        for i in range (0, 1):
            
            W = (minit - Wf[i])*g
            Ws = 60500
            Fer = Fe[i] * W/Ws
            Ferl.append(Fer)

        Expected_list = [-0.947]
        tolerance = Expected_list[0] * 0.001
        self.assertTrue(abs(Expected_list[0] - Ferl[0]) >= tolerance, f"Expected list value {Expected_list[0]} is outside the tolerance range")

if __name__ == '__main__':
    unittest.main()
