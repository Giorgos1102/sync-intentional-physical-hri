import gc
import queue
import numpy as np
import threading
from CSRL_orientation import logError, rot2quat
import ctypes
from ctypes import wintypes

#Raise thread priority to time-critical on Windows
def raise_thread_priority():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentThread.restype = wintypes.HANDLE
    k32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
    k32.SetThreadPriority.restype = wintypes.BOOL
    k32.GetThreadPriority.argtypes = [wintypes.HANDLE]
    k32.GetThreadPriority.restype = ctypes.c_int
    h = k32.GetCurrentThread()
    if not k32.SetThreadPriority(h, 15):          # 15 = THREAD_PRIORITY_TIME_CRITICAL
        print(f"SetThreadPriority failed, error {ctypes.get_last_error()}")
    return k32.GetThreadPriority(h)

class ImpedanceController:
    def __init__(self, robot_ip, rtde_c, rtde_r, robot_model, q_home, stop_event, data_lock, live_data_queue, safety_controller, shared_state, method, run_scalers, find_closest, find_closest_state):
        # Hardware & Kinematics
        self.rtde_c = rtde_c
        self.rtde_r = rtde_r
        self.robot = robot_model
        self.q_home = q_home
        self.p_home = np.zeros(3)
        self.best_scalers = np.array([1.0, 1.0, 1.0, 1.0])
        self.run_scalers = run_scalers if run_scalers is not None else [self.best_scalers]

        # Threading & Safety
        self.stop_event = stop_event
        self.data_lock = data_lock
        self.live_data_queue = live_data_queue
        self.safety = safety_controller
        self.shared_state = shared_state
        self.find_closest = find_closest
        self.find_closest_state = find_closest_state

        # Control Parameters
        self.dt = 0.002
        self.K = np.zeros((6, 6))  #Impedance stiffness
        self.Kd = np.zeros((6, 6)) #Impedance damping
        self.K[0:3, 0:3] = np.diag([0, 0, 0])
        self.K[3:6, 3:6] = np.diag([20, 20, 20])
        self.Kd[0:3, 0:3] = np.diag([2*np.sqrt(self.K[0,0]), 2*np.sqrt(self.K[1,1]), 2*np.sqrt(self.K[2,2])])
        self.Kd[3:6, 3:6] = np.diag([2*np.sqrt(self.K[3,3]), 2*np.sqrt(self.K[4,4]), 2*np.sqrt(self.K[5,5])])

        self.K_mode_3 = np.zeros((6, 6))
        self.Kd_mode_3 = np.zeros((6, 6))
        self.K_mode_3[0, 0] = 0.0
        self.K_mode_3[1, 1] = 0.0
        self.K_mode_3[2, 2] = 2000.0
        self.K_mode_3[3, 3] = 30.0 
        self.K_mode_3[4, 4] = 30.0 
        self.K_mode_3[5, 5] = 30.0 
        self.Kd_mode_3[0, 0] = 0
        self.Kd_mode_3[1, 1] = 0
        self.Kd_mode_3[2, 2] = 4 * np.sqrt(self.K_mode_3[2, 2])
        self.Kd_mode_3[3, 3] = 2 * np.sqrt(self.K_mode_3[3, 3])
        self.Kd_mode_3[4, 4] = 2 * np.sqrt(self.K_mode_3[4, 4])
        self.Kd_mode_3[5, 5] = 2 * np.sqrt(self.K_mode_3[5, 5])
        
        #K_mode_4 = 120
        self.K_mode_4_1 = np.zeros((6, 6))
        self.Kd_mode_4_1 = np.zeros((6, 6))
        self.K_mode_4_1[0, 0] = 250.0 
        self.K_mode_4_1[1, 1] = 250.0 
        self.K_mode_4_1[2, 2] = 1000.0
        self.K_mode_4_1[3, 3] = 60.0 
        self.K_mode_4_1[4, 4] = 60.0 
        self.K_mode_4_1[5, 5] = 60.0 
        self.Kd_mode_4_1[0, 0] = 4 * np.sqrt(self.K_mode_4_1[0, 0])
        self.Kd_mode_4_1[1, 1] = 4 * np.sqrt(self.K_mode_4_1[1, 1])
        self.Kd_mode_4_1[2, 2] = 4 * np.sqrt(self.K_mode_4_1[2, 2])
        self.Kd_mode_4_1[3, 3] = 2 * np.sqrt(self.K_mode_4_1[3, 3])
        self.Kd_mode_4_1[4, 4] = 2 * np.sqrt(self.K_mode_4_1[4, 4])
        self.Kd_mode_4_1[5, 5] = 2 * np.sqrt(self.K_mode_4_1[5, 5])

        self.K_mode_4_2 = np.zeros((6, 6))
        self.Kd_mode_4_2 = np.zeros((6, 6))
        self.K_mode_4_2[0, 0] = 50.0 
        self.K_mode_4_2[1, 1] = 50.0 
        self.K_mode_4_2[2, 2] = 1000.0
        self.K_mode_4_2[3, 3] = 60.0 
        self.K_mode_4_2[4, 4] = 60.0 
        self.K_mode_4_2[5, 5] = 60.0 
        self.Kd_mode_4_2[0, 0] = 4 * np.sqrt(self.K_mode_4_2[0, 0])
        self.Kd_mode_4_2[1, 1] = 4 * np.sqrt(self.K_mode_4_2[1, 1])
        self.Kd_mode_4_2[2, 2] = 4 * np.sqrt(self.K_mode_4_2[2, 2])
        self.Kd_mode_4_2[3, 3] = 2 * np.sqrt(self.K_mode_4_2[3, 3])
        self.Kd_mode_4_2[4, 4] = 2 * np.sqrt(self.K_mode_4_2[4, 4])
        self.Kd_mode_4_2[5, 5] = 2 * np.sqrt(self.K_mode_4_2[5, 5])

        self.K_mode_4_3 = np.zeros((6, 6))
        self.Kd_mode_4_3 = np.zeros((6, 6))
        self.K_mode_4_3[0, 0] = 120.0 
        self.K_mode_4_3[1, 1] = 120.0 
        self.K_mode_4_3[2, 2] = 1000.0
        self.K_mode_4_3[3, 3] = 60.0 
        self.K_mode_4_3[4, 4] = 60.0 
        self.K_mode_4_3[5, 5] = 60.0 
        self.Kd_mode_4_3[0, 0] = 4 * np.sqrt(self.K_mode_4_3[0, 0])
        self.Kd_mode_4_3[1, 1] = 4 * np.sqrt(self.K_mode_4_3[1, 1])
        self.Kd_mode_4_3[2, 2] = 4 * np.sqrt(self.K_mode_4_3[2, 2])
        self.Kd_mode_4_3[3, 3] = 2 * np.sqrt(self.K_mode_4_3[3, 3])
        self.Kd_mode_4_3[4, 4] = 2 * np.sqrt(self.K_mode_4_3[4, 4])
        self.Kd_mode_4_3[5, 5] = 2 * np.sqrt(self.K_mode_4_3[5, 5])

        self.K_mode_5 = np.zeros((6, 6))
        self.Kd_mode_5 = np.zeros((6, 6))
        self.K_mode_5[0, 0] = 500.0
        self.K_mode_5[1, 1] = 500.0
        self.K_mode_5[2, 2] = 2000.0
        self.K_mode_5[3, 3] = 20.0
        self.K_mode_5[4, 4] = 20.0
        self.K_mode_5[5, 5] = 20.0
        self.Kd_mode_5[0, 0] = 4*np.sqrt(self.K_mode_5[0, 0])
        self.Kd_mode_5[1, 1] = 4*np.sqrt(self.K_mode_5[1, 1])
        self.Kd_mode_5[2, 2] = 4*np.sqrt(self.K_mode_5[2, 2])
        self.Kd_mode_5[3, 3] = 2*np.sqrt(self.K_mode_5[3, 3])
        self.Kd_mode_5[4, 4] = 2*np.sqrt(self.K_mode_5[4, 4])
        self.Kd_mode_5[5, 5] = 2*np.sqrt(self.K_mode_5[5, 5])

        #State Variables
        self.robot_mode = "IMPEDANCE"
        self.recording_mode = 0
        self.demo_start_time = 0.0
        self.run_start_time = 0.0

        #Data Storage
        self.demo_points = []
        self.demo_forces = []
        self.plot_demo_x, self.plot_demo_y, self.plot_demo_z = [], [], []
        self.run_path_raw = []
        self.run_forces = []
        self.plot_run_x, self.plot_run_y, self.plot_run_z = [], [], []
        self.run_scalers = []
        self.run_pblue = []
        self.run_p_dot_raw = []
        self.run_p_dot_filt = []
        self.run_vblue = []
        self.run_vblue_target = np.zeros(3)

        #Target Coordinates
        self.pd = np.zeros(3) 
        self.live_p = np.zeros(3)

        self.raw_data_queue = queue.Queue()
        self.logger_running = True
        self.logger_thread = threading.Thread(target=self.logger_worker, daemon=True)
        self.logger_thread.start()

    def set_mode(self, mode: str):
        self.robot_mode = mode

    def set_recording_mode(self, mode: int):
        self.recording_mode = mode
        if mode != 0:
            gc.disable()
        else:
            gc.enable()

    def logger_worker(self):
        while self.logger_running:
            try:
                data = self.raw_data_queue.get(timeout=0.1)
                
                if data[0] == 'demo':
                    _, px, py, pz, elapsed, fx, fy, fz = data
                    with self.data_lock:
                        self.demo_points.append([px, py, pz, elapsed])
                        self.demo_forces.append([fx, fy, fz])
                        self.plot_demo_x.append(px)
                        self.plot_demo_y.append(py)
                        self.plot_demo_z.append(pz)
                        
                elif data[0] == 'run':
                    _, p, elapsed, p_dot_raw, p_dot, F, pd_val, vblue, method, scalers = data
                    
                    with self.data_lock: 
                        self.run_path_raw.append([p[0], p[1], p[2], elapsed])
                        self.run_pblue.append(list(pd_val))
                        self.run_vblue.append(vblue)
                        self.run_p_dot_raw.append(list(p_dot_raw))
                        self.run_p_dot_filt.append(list(p_dot))
                        self.run_forces.append(F)
                        
                        self.plot_run_x.append(p[0])
                        self.plot_run_y.append(p[1])
                        self.plot_run_z.append(p[2])
                        
                        if method == 1:
                            self.run_scalers.append(scalers)
                            
                        current_len = len(self.run_path_raw)

                    if current_len > 0 and current_len % 25 == 0:
                        step = max(1, current_len // 400)
                        
                        with self.data_lock:
                            raw_list_copy = self.run_path_raw[::step]
                            
                        live_pts = np.asarray(raw_list_copy)
                        
                        if len(live_pts) > 0:
                            live_xyz = live_pts[:, :3]
                            try:
                                #Send finished array to the GUI/Optimizer
                                self.live_data_queue.put_nowait((
                                    live_xyz[:, 0].copy(), 
                                    live_xyz[:, 1].copy(), 
                                    live_xyz[:, 2].copy(), 
                                    live_pts[:, 3].copy()
                                ))

                            except queue.Full:
                                pass

            except queue.Empty:
                continue

    def run_loop(self):
        try: 
            print(f"Control thread priority: {raise_thread_priority()}")
            q0 = np.array(self.rtde_r.getActualQ()) 
            g0 = self.robot.fkine(q0)
            p_center = np.array(g0.t)
            Qnew = rot2quat(np.array(g0.R))
            p_prev = np.array(g0.t)
            p_dot_prev = np.zeros(3)
            e, e_dot = np.zeros(6), np.zeros(6)
            pd_dot = np.zeros(3)

            prv_cmd_mode = -1
            while not self.stop_event.is_set():
                # HOMING
                if self.robot_mode == "HOMING":
                    print("\nHoming back to start position")
                    self.rtde_c.speedStop()
                    self.rtde_c.moveJ(self.q_home, 1.0, 1.0) 
                        
                    q_new = np.array(self.rtde_r.getActualQ())
                    g_new = self.robot.fkine(q_new)
                    Qnew = rot2quat(np.array(g_new.R))
                    p_center = np.array(g_new.t)
                    self.pd = np.array(g_new.t)
                    pd = self.pd.copy()
                    p_prev = np.array(g_new.t)
                    p_dot_prev = np.zeros(3)
                    e, e_dot = np.zeros(6), np.zeros(6)

                    print("Homing Complete. Back to Impedance control.")
                    self.robot_mode = "IMPEDANCE"
                    continue

                # IMPEDANCE CONTROL TIMING
                t_period = self.rtde_c.initPeriod()
                t_now = self.rtde_r.getTimestamp()

                elapsed = 0.0
                
                if self.recording_mode == 3: 
                    if self.demo_start_time == 0.0:
                        self.demo_start_time = t_now
                    elapsed = t_now - self.demo_start_time
                
                elif self.recording_mode == 4: 
                    if self.run_start_time == 0.0:
                        self.run_start_time = t_now
                    elapsed = t_now - self.run_start_time

                elif self.recording_mode == 5:
                    if self.run_start_time == 0.0:
                        self.run_start_time = t_now
                    elapsed = t_now - self.run_start_time

                elapsed = round(elapsed, 4)
                pd = p_center.copy()
                pd_dot = np.zeros(3)

                #MODE 3: FREE INSTRUCTOR DEMO
                if self.recording_mode == 3: 
                    pd_dot = np.zeros(3)
                    pd = p.copy() if 'p' in locals() else pd
                    p_center = p.copy() if 'p' in locals() else p_center
                    
                    with self.data_lock:
                        pd[2] = self.p_home[2]
                        
                    self.pd = pd.copy()
                
                #MODE 4: STUDENT FREE RUN (PSO / CLOSEST POINT / CLOSEST STATE)
                elif self.recording_mode == 4: 
                    with self.data_lock:
                        pb_x = self.shared_state.get("pblue_x")
                        pb_y = self.shared_state.get("pblue_y")
                        pb_z = self.shared_state.get("pblue_z")
                        pb_t = self.shared_state.get("pblue_t")
                        vel_mat = self.shared_state.get("blue_vel_matrix")
                        current_method = self.shared_state.get("active_method", 1)
                        scalers = self.shared_state.get("live_best_scale", np.array([1.0, 1.0, 1.0, 1.0]))
                        T_total = self.shared_state.get("T_total", 0.0)

                    if pb_x is not None and len(pb_x) > 0:
                        current_p = p.copy() if 'p' in locals() else p_center.copy()
                        current_v = p_dot.copy() if 'p_dot' in locals() else np.zeros(3)

                        #METHOD 1: PSO 
                        if current_method == 1:
                            st = scalers[3]
                            scaled_t = elapsed / st
                            t_eval = min(scaled_t, T_total)
                            
                            pd[0] = np.interp(t_eval, pb_t, pb_x)
                            pd[1] = np.interp(t_eval, pb_t, pb_y)
                            
                            if vel_mat is not None and t_eval <= T_total:
                                pd_dot[0] = np.interp(t_eval, pb_t, vel_mat[:, 0]) / st
                                pd_dot[1] = np.interp(t_eval, pb_t, vel_mat[:, 1]) / st
                                pd_dot[2] = 0.0
                            else:
                                pd_dot = np.zeros(3)

                        #METHOD 2: CLOSEST POINT
                        elif current_method == 2:
                            best_idx = self.find_closest(pb_x, pb_y, current_p[0], current_p[1])
                            
                            pd[0] = pb_x[best_idx]
                            pd[1] = pb_y[best_idx]
                            
                            if vel_mat is not None:
                                pd_dot[0] = vel_mat[best_idx, 0]
                                pd_dot[1] = vel_mat[best_idx, 1]
                                pd_dot[2] = 0.0
                                
                        #METHOD 3: CLOSEST STATE SPACE
                        elif current_method == 3:
                            if vel_mat is not None:
                                vx = vel_mat[:, 0]
                                vy = vel_mat[:, 1]
                            else:
                                vx = np.zeros_like(pb_x)
                                vy = np.zeros_like(pb_y)
                                
                            best_idx = self.find_closest_state(
                                pb_x, pb_y, vx, vy, 
                                current_p[0], current_p[1], current_v[0], current_v[1]
                            )
                            
                            pd[0] = pb_x[best_idx]
                            pd[1] = pb_y[best_idx]
                            
                            if vel_mat is not None:
                                pd_dot[0] = vel_mat[best_idx, 0]
                                pd_dot[1] = vel_mat[best_idx, 1]
                                pd_dot[2] = 0.0

                        #Force Z to stay locked at home height
                        pd[2] = self.p_home[2]
                        self.pd = pd.copy()
                        self.run_vblue_target = pd_dot.copy()
                        
                    else:
                        pd = p.copy() if 'p' in locals() else p_center.copy()
                        pd[2] = self.p_home[2]
                        pd_dot = np.zeros(3)
                        self.pd = pd.copy()

                #MODE 5: AUTOPLAY DEMO
                elif self.recording_mode == 5:
                    with self.data_lock:
                        pb_x = self.shared_state.get("pblue_x")
                        pb_y = self.shared_state.get("pblue_y")
                        pb_z = self.shared_state.get("pblue_z")
                        vel_mat = self.shared_state.get("blue_vel_matrix")
                        T_total = self.shared_state.get("T_total", 0.0)

                    if pb_x is not None and len(pb_x) > 0 and T_total > 0:
                        progress = min(elapsed / T_total, 1.0)
                        idx = int(progress * (len(pb_x) - 1))
                        
                        pd[0] = pb_x[idx]
                        pd[1] = pb_y[idx]
                        pd[2] = pb_z[idx]
                        
                        if vel_mat is not None and len(vel_mat) > idx:
                            pd_dot = vel_mat[idx].copy()
                        else:
                            pd_dot = np.zeros(3)
                            
                        self.pd = pd.copy()
                    else:
                        pd = p.copy() if 'p' in locals() else p_center.copy()
                        pd[2] = self.p_home[2]
                        pd_dot = np.zeros(3)
                        self.pd = pd.copy()
                
                else:
                    pd = p.copy() if 'p' in locals() else p_center.copy()
                    with self.data_lock:
                        pd[2] = self.p_home[2]
                    self.pd = pd.copy()

                #PHYSICAL STATE MEASUREMENT
                q = np.array(self.rtde_r.getActualQ())
                g = self.robot.fkine(q)
                p = np.array(g.t)
                J = self.robot.jacob0(q)
                
                R = np.array(g.R)
                Q = rot2quat(R)

                p_dot_raw = (p - p_prev) / self.dt
                p_dot = 0.9 * p_dot_prev + 0.1 * p_dot_raw
                p_prev, p_dot_prev = p.copy(), p_dot_raw

                self.live_p = p.copy()

                #IMPEDANCE MATH
                e[0:3] = p - pd
                e_dot[0:3] = p_dot - pd_dot
                eo1 = logError(Q, Qnew)
                eo2 = logError(Q, -Qnew)

                if np.linalg.norm(eo1) < np.linalg.norm(eo2):
                    e[3:6] = eo1
                else:
                    e[3:6] = eo2
                
                #GAIN SELECTION
                if self.recording_mode == 3:
                    K_active = self.K_mode_3
                    Kd_active = self.Kd_mode_3

                elif self.recording_mode == 4:
                    if current_method == 1:
                        K_active = self.K_mode_4_1
                        Kd_active = self.Kd_mode_4_1
                    elif current_method == 2:
                        K_active = self.K_mode_4_2
                        Kd_active = self.Kd_mode_4_2
                    else:
                        K_active = self.K_mode_4_3
                        Kd_active = self.Kd_mode_4_3

                elif self.recording_mode == 5:
                    K_active = self.K_mode_5
                    Kd_active = self.Kd_mode_5

                else:
                    K_active = self.K
                    Kd_active = self.Kd

                #CALCULATE FINAL FORCE & SEND COMMANDS
                F = -(K_active @ e) - (Kd_active @ e_dot)

                #Real life Robot
                if self.recording_mode in [3,4,5]:
                    tau = J.T @ F
                    self.rtde_c.directTorque(tau, True)

                elif self.recording_mode == 0:
                    if prv_cmd_mode != 0:
                        self.rtde_c.speedStop()

                prv_cmd_mode = self.recording_mode

                #DATA LOGGING & QUEUE PUSHING
                if self.recording_mode == 3: 
                    try:
                        self.raw_data_queue.put_nowait(('demo', p[0], p[1], p[2], elapsed, F[0], F[1], F[2]))
                    except queue.Full:
                        pass
                        
                elif self.recording_mode == 4: 
                    current_active_method = self.shared_state.get("active_method", 1)
                    current_scalers = self.shared_state.get("live_best_scale", np.array([1.0, 1.0, 1.0, 1.0]))
                    
                    try:
                        self.raw_data_queue.put_nowait((
                            'run', p.copy(), elapsed, p_dot_raw.copy(), p_dot.copy(), F[0:3].copy(), 
                            self.pd.copy(), self.run_vblue_target.copy(), current_active_method, current_scalers.copy()
                        ))
                    except queue.Full:
                        pass

                self.rtde_c.waitPeriod(t_period)
                
        except Exception as e:
            print(f"\n[CRITICAL ERROR IN ROBOT THREAD]: {e}\n")
        finally:
            self.logger_running = False
            self.safety.safe_shutdown()