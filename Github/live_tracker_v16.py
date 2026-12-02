#live_tracker_v15.py
#Replace matplotlib with PyQt

# Python Built-in Libraries
import queue
import threading
import sys
import numpy as np
from numba import njit
import pandas as pd
import os
from pyqtgraph.Qt import QtWidgets
import ctypes

#Third-Party Communication
import rtde_receive
import rtde_control

#Custom Python Libraries
sys.path.append(r"C:\Users\giorg\Documents\University\Thesis\Libraries") #Make sure to set your path!
from CSRL_math import * 
from CSRL_orientation import * 
import robot_config 
from live_gui_v2 import live_GUI
from ur_safety import SafetyController 
from impedance_control_v12 import ImpedanceController
from normalize_shape import normalize_shape 
from gka_class import GaussianKernelApproximation
from optimizer import pso_optimizer
from methods import *

#Global constants
MAX_ERR = 0.1
# ROBOT_IP = "172.17.0.2" #tailscale simulator ip
ROBOT_IP = "192.168.1.60" #real robot ip

INSTR_SAVE_DIR_RAW = r"C:\Users\giorg\Documents\University\Thesis\Trajectories\instr\raw"
INSTR_SAVE_DIR_GKA = r"C:\Users\giorg\Documents\University\Thesis\Trajectories\instr\gka"
STD_SAVE_DIR_PSO = r"C:\Users\giorg\Documents\University\Thesis\Trajectories\student\pso"
STD_SAVE_DIR_CP = r"C:\Users\giorg\Documents\University\Thesis\Trajectories\student\cp"
STD_SAVE_DIR_CSS = r"C:\Users\giorg\Documents\University\Thesis\Trajectories\student\css"
os.makedirs(INSTR_SAVE_DIR_RAW, exist_ok=True)
os.makedirs(INSTR_SAVE_DIR_GKA, exist_ok=True)
os.makedirs(STD_SAVE_DIR_PSO, exist_ok=True)
os.makedirs(STD_SAVE_DIR_CP, exist_ok=True)
os.makedirs(STD_SAVE_DIR_CSS, exist_ok=True)

t_l = 1.0  # Lower bound: start trusting PSO at 2.0s
t_u = 3.0  # Upper bound: fully trust PSO at 5.0s

w_max = 0.9  # Maximum inertia weight
w_min = 0.4  # Minimum inertia weight
dt = 0.002
tau = 0.0064 #ms
alpha = tau/(tau+dt)  # Low-pass filter coefficient for velocity smoothing

#A function to calculate the blue trajectory 
def blue_traj(raw_points):

    raw_data = np.array(raw_points) 
    traj_matrix = raw_data[:, :3]  # X, Y, Z coordinates
    t_array = raw_data[:, 3]       # Time array

    T_total = t_array[-1]
    P_0 = traj_matrix[0]
    P_t = traj_matrix[-1]
    sigma_j = t_array / T_total

    P_lin = P_0 + np.outer(sigma_j, (P_t - P_0))
    V_lin = (P_t - P_0) / T_total
    residual_traj = traj_matrix - P_lin

    gka = GaussianKernelApproximation(residual_traj, t_array, N_kernels=30, kernel_type='gaussian')
    gka_traj , gka_traj_dot = gka.get_approximation()
    blue_traj = P_lin + gka_traj
    blue_traj_dot = V_lin + gka_traj_dot

    pblue_x = blue_traj[:, 0]
    pblue_y = blue_traj[:, 1]
    pblue_z = blue_traj[:, 2]
    pblue_t = t_array
    vx_blue = blue_traj_dot[:, 0]
    vy_blue = blue_traj_dot[:, 1]
    vz_blue = blue_traj_dot[:, 2]
    return gka,blue_traj_dot, P_0, P_t, T_total, pblue_x, pblue_y, pblue_z, pblue_t, vx_blue, vy_blue, vz_blue

#Compare the student's trajectory to the blue trajectory and calculate the error
def calculate_trajectory_error(student_data, pblue_x, pblue_y, pblue_z, pblue_t):
   
    student_x = student_data[:, 0]
    student_y = student_data[:, 1]
    student_z = student_data[:, 2]
    student_t = student_data[:, 3]

    interp_x = np.interp(student_t, pblue_t, pblue_x)
    interp_y = np.interp(student_t, pblue_t, pblue_y)
    interp_z = np.interp(student_t, pblue_t, pblue_z)

    point_errors = np.sqrt((student_x - interp_x)**2 + 
                           (student_y - interp_y)**2 + 
                           (student_z - interp_z)**2)
    
    return np.mean(point_errors)

#Tests the PSO parameters by calculating the error between the scaled student trajectory and the blue trajectory
@njit(fastmath=True, nogil=True)
def pso_cost(scalers, user_x, user_y, user_z, user_t, pblue_x, pblue_y, pblue_z, pblue_t):
    sx, sy, sz, st = scalers
    
    scaled_user_t = np.maximum(0.0 , (user_t / st)) 
    
    int_instr_x = np.interp(scaled_user_t, pblue_t, pblue_x)
    int_instr_y = np.interp(scaled_user_t, pblue_t, pblue_y)
    int_instr_z = np.interp(scaled_user_t, pblue_t, pblue_z)

    u_x0 = user_x[0]
    u_y0 = user_y[0]
    u_z0 = user_z[0]

    scaled_u_x = ((user_x - u_x0) * sx) + u_x0
    scaled_u_y = ((user_y - u_y0) * sy) + u_y0
    scaled_u_z = ((user_z - u_z0) * sz) + u_z0

    diff_x = int_instr_x - scaled_u_x
    diff_y = int_instr_y - scaled_u_y
    diff_z = int_instr_z - scaled_u_z
    mean_error = np.mean(np.sqrt(diff_x**2 + diff_y**2 + diff_z**2))
    return mean_error

@njit(fastmath=True, nogil=True)
def pso_function(user_x, user_y, user_z, user_t, pblue_x, pblue_y, pblue_z, pblue_t, num_p, max_iter, omega, phip, phig, b_min_arr, b_max_arr, initial_guess):
    w_min = 0.4
    w_max = 0.9
    num_d = 4 #number of scalers(sx , sy , sz , st)
    
    #initialize position array
    pos = np.zeros((num_p, num_d))

    #randomly scatter the particles to look for the best scaler
    for p in range(num_p):
        for d in range(num_d):
            pos[p, d] = np.random.rand() * (b_max_arr[d] - b_min_arr[d]) + b_min_arr[d]
            
    pos[0] = initial_guess.copy()
    vel = np.zeros((num_p, num_d))
    
    pbest_pos = pos.copy()
    pbest_costs = np.zeros(num_p)
    
    for i in range(num_p):
        pbest_costs[i] = pso_cost(pos[i], user_x, user_y, user_z, user_t, 
                                    pblue_x, pblue_y, pblue_z, pblue_t)
        
    gbest_idx = np.argmin(pbest_costs) #which particle has the best cost
    gbest_cost = pbest_costs[gbest_idx] #what is the best cost from the best particle
    gbest_pos = pbest_pos[gbest_idx].copy() #declare the best position of the best particle

    convergence_curve = np.zeros(max_iter)
    
    for i in range(max_iter): 
        current_omega = w_max - ((w_max - w_min) / max_iter) * i
        for p in range(num_p):
            r1 = np.random.rand(num_d)
            r2 = np.random.rand(num_d)
            
            vel[p] = current_omega * vel[p] + phip * r1 * (pbest_pos[p] - pos[p]) + phig * r2 * (gbest_pos - pos[p])

            #clip to ensure the particles stay within the bounds
            for d in range(num_d):
                pos[p, d] = pos[p, d] + vel[p, d]
                if pos[p, d] < b_min_arr[d]: 
                    pos[p, d] = b_min_arr[d]
                elif pos[p, d] > b_max_arr[d]: 
                    pos[p, d] = b_max_arr[d]
                
            cost = pso_cost(pos[p], user_x, user_y, user_z, user_t, pblue_x, pblue_y, pblue_z, pblue_t)
            
            if cost < pbest_costs[p]:
                pbest_costs[p] = cost
                pbest_pos[p] = pos[p].copy()
        
        current_gbest_idx = np.argmin(pbest_costs)
        if pbest_costs[current_gbest_idx] < gbest_cost:
            gbest_cost = pbest_costs[current_gbest_idx]
            gbest_pos = pbest_pos[current_gbest_idx].copy()

        convergence_curve[i] = gbest_cost 
                    
    return gbest_pos, gbest_cost, convergence_curve

def get_g_factor(t, t_l, t_u):
    duration = t_u - t_l
    t_eval = t - t_l
    # get5thOrder returns a matrix; [0, 0] extracts the base scalar value
    g = get5thOrder(t_eval, [1.0], [0.0], duration)[0, 0]
    return g

def get_blended_time(t, t_opt, g):
    t_prime = (t_opt * (1.0 - g)) + (t * g)
    return t_prime

def set_timer_res_ms(ms=0.5):
    ntdll = ctypes.WinDLL("ntdll")
    coarsest, finest, cur = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_ulong()
    ntdll.NtQueryTimerResolution(ctypes.byref(coarsest), ctypes.byref(finest), ctypes.byref(cur))
    ntdll.NtSetTimerResolution(int(ms * 10000), True, ctypes.byref(cur))
    print(f"Windows timer resolution: {cur.value / 10000:.3f} ms (finest available {finest.value / 10000:.3f} ms)")
set_timer_res_ms(0.5)

@njit(fastmath=True, nogil=True)
def find_closest_point(px, py, current_x, current_y):
    min_dist = 1e9
    best_idx = 0
    for i in range(len(px)):
        dist_sq = np.sqrt((px[i] - current_x)**2 + (py[i] - current_y)**2)
        if dist_sq < min_dist:
            min_dist = dist_sq
            best_idx = i
    return best_idx

@njit(fastmath=True, nogil=True)
def find_closest_state_space(px, py, vx, vy, current_x, current_y, current_vx, current_vy):
    w_pos = 1.0
    w_vel = 0.1 
    min_cost = 1e9
    best_idx = 0
    
    for i in range(len(px)):
        dist_p = np.sqrt((px[i] - current_x)**2 + (py[i] - current_y)**2)
        dist_v = np.sqrt((vx[i] - current_vx)**2 + (vy[i] - current_vy)**2)
        cost = (w_pos * dist_p) + (w_vel * dist_v)
        
        if cost < min_cost:
            min_cost = cost
            best_idx = i
            
    return best_idx

def main():
    stop_event = threading.Event()
    data_lock = threading.Lock()
    live_data_queue = queue.Queue(maxsize=2)

    shared_state = {
        "gka_traj": None,
        "active_method":1,
        "P_0": None,
        "P_t": None,
        "T_total": None,
        "instr_centroid": np.zeros(3),
        "MAX_ERR": MAX_ERR,
        "live_best_scale": np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        "live_score_text": "Live Score: --%",
        "live_cost_val": None,
        "pso_convergence": None,
        "hist_t": [],
        "hist_cost": [],
        "hist_sx": [],
        "hist_sy": [],
        "hist_st": [],
        "hist_t_est": [],
        "hist_g": [],
        "plot_q": False,
        "plot_w": False,
        "plot_g": False,
        "plot_p": False,
        "plot_t": False
    }

    inst_start = np.zeros(3)

    #Pre-compile Numba Engines
    print("\nPre-compiling Numba engines... Please wait.")
    dummy_data = np.zeros(10) 
    b_min_arr = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    b_max_arr = np.array([2.5, 2.5, 2.5, 2.5], dtype=np.float64)
    init_guess = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)

    _, _,_ = pso_function(
        dummy_data, dummy_data, dummy_data, dummy_data,  #User
        dummy_data, dummy_data, dummy_data, dummy_data,  #Blue
        10, 2, 0.6, 1.5, 1.5, b_min_arr, b_max_arr, init_guess
    )
    _ = get_g_factor(0.0, 1.0, 3.0)
    _ = find_closest_point(dummy_data, dummy_data, 0.0, 0.0)
    _ = find_closest_state_space(dummy_data, dummy_data, dummy_data, dummy_data, 0.0, 0.0, 0.0, 0.0)
    strided = np.zeros((10, 3))[:, 0]
    _ = find_closest_point(strided, strided, 0.0, 0.0)
    _ = find_closest_state_space(strided, strided, strided, strided, 0.0, 0.0, 0.0, 0.0)
    print("Numba engines compiled!")

    #Connect to Robot
    try:
        rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
        rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
        rtde_r.getActualQ()
        print("Robot connected successfully.")
    except Exception as e:
        print("Connection failed:", e)
        sys.exit(1)

    #Initialize Custom Classes
    safety = SafetyController(rtde_c, stop_event)
    safety.register_signals()

    imp_ctrl = ImpedanceController(
        robot_ip=ROBOT_IP,
        rtde_c=rtde_c,
        rtde_r=rtde_r,
        robot_model=robot_config.ur3e,
        q_home=robot_config.q_home,
        stop_event=stop_event,
        data_lock=data_lock,
        live_data_queue=live_data_queue,
        safety_controller=safety,
        shared_state= shared_state,
        method=shared_state["active_method"],
        run_scalers=[shared_state["live_best_scale"]],
        find_closest=find_closest_point,
        find_closest_state=find_closest_state_space
    )

    #Start Background Threads
    imp_thread = threading.Thread(target=imp_ctrl.run_loop, daemon=True)
    imp_thread.start()

    opt_thread = threading.Thread(
        target=pso_optimizer, 
        args=(stop_event, data_lock, live_data_queue, shared_state, pso_function),
        daemon=True
    )
    opt_thread.start()

    print("\n--- APP STARTED ---")
    print("Move the robot arm manually.")
    print("Select the Plot window and press keys:")
    print("  'd' - Toggle recording Demo")
    print("  'r' - Toggle recording Run")
    print("  'h' - Move robot back to Home position")
    print("  'i' - Free Demo")
    print("  'u' - Free Run")
    print("  'p' - Autoplay Trajectory for Demonstration")
    print("  'z' - Save the current instructor's demo to a CSV file")
    print("  'a' - Save the current student's run to a CSV file")
    print("  'l' - Load an instructor's demo from a CSV file")
    print("  'c' - Clear data and GUI")
    print("  'e' - Exit the application")

    app = QtWidgets.QApplication(sys.argv)
    gui = live_GUI(imp_ctrl, shared_state, data_lock, stop_event, 
                   blue_traj,calculate_trajectory_error, pso_function)
    gui.show()
    app.exec()
    for f in (find_closest_point, find_closest_state_space, pso_function):
        print(f"{f.__name__}: {len(f.signatures)} compiled versions")

    print("\nInitiating shutdown.")
    imp_thread.join()
    opt_thread.join()
    print("App closed safely.")

if __name__ == "__main__":
    main()