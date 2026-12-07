# live_gui.py
import pyqtgraph.opengl as gl
from pyqtgraph.Qt import QtCore, QtWidgets
import numpy as np
import pandas as pd
import os
import threading

#Global constants for saving directories change these to your desired paths
INSTR_SAVE_DIR_RAW = r"C:\Users\giorg\Documents\University\Thesis\Trajectories\instr\raw"
INSTR_SAVE_DIR_GKA = r"C:\Users\giorg\Documents\University\Thesis\Trajectories\instr\gka"
STD_SAVE_DIR_PSO = r"C:\Users\giorg\Documents\University\Thesis\Trajectories\student\pso"
STD_SAVE_DIR_CP = r"C:\Users\giorg\Documents\University\Thesis\Trajectories\student\cp"
STD_SAVE_DIR_CSS = r"C:\Users\giorg\Documents\University\Thesis\Trajectories\student\css"

class live_GUI(gl.GLViewWidget):
    def __init__(self, imp_ctrl, shared_state, data_lock, stop_event, blue_traj_func, calc_traj_err, pso_func):
        super().__init__()

        self.imp_ctrl = imp_ctrl
        self.shared_state = shared_state
        self.data_lock = data_lock
        self.stop_event = stop_event
        self.blue_traj = blue_traj_func
        self.calculate_trajectory_error = calc_traj_err
        self.pso_function = pso_func

        self.setWindowTitle("Live Tracker GUI")
        self.setCameraPosition(distance=1.5, elevation=90, azimuth=-90)

        grid = gl.GLGridItem()
        grid.scale(0.1, 0.1, 0.1)
        self.addItem(grid)

        #Point for live robot position (magenta)
        self.live_robot_point = gl.GLScatterPlotItem(pos = np.empty((0,3)), color=(0.78,0.08,0.5,1), size=10)
        self.addItem(self.live_robot_point)

        #Raw instrustor demo (white)
        self.line_instr = gl.GLLinePlotItem(pos=np.empty((0,3)), color=(1,1,1,1), width=3, antialias=True)
        self.addItem(self.line_instr)

        #GKA instructor trajectory (cyan)
        self.line_gka = gl.GLLinePlotItem(pos=np.empty((0,3)), color=(0,1,1,1), width=3, antialias=True)
        self.addItem(self.line_gka)

        #Student run trajectory (red)
        self.line_std = gl.GLLinePlotItem(pos=np.empty((0,3)), color=(1,0,0,0.5), width=3, antialias=True)
        self.addItem(self.line_std)

        #Scaled student trajectory (green)
        self.line_scaled = gl.GLLinePlotItem(pos=np.empty((0,3)), color=(0,1,0,1), width=3, antialias=True)
        self.addItem(self.line_scaled)

        #Blue target dot (yellow)
        self.blue_point = gl.GLScatterPlotItem(pos=np.empty((0,3)), color=(1,1,0,1), size=10)
        self.addItem(self.blue_point)

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_plot)
        #Refresh rate: 15 Hz (66 ms)
        self.timer.start(66)  

    def update_plot(self):
        #Display the trajectory in the gui as a trajectory of 2000 points to avoid performance drop
        def decimate(lst, max_pts=2000):
            n = len(lst)
            if n <= max_pts:
                return lst[:]
            step = n // max_pts
            out = lst[::step]            
            if (n - 1) % step:
                out.append(lst[n - 1])   #always keep the newest point
            return out

        with self.data_lock:
            rec_mode = self.imp_ctrl.recording_mode
            current_method = self.shared_state.get("active_method", 1)

            if self.imp_ctrl.p_home is not None:
                home_z = self.imp_ctrl.p_home[2]
            else:
                home_z = 0.0

            #Shallow-copy the growing lists (2000 points max)
            demo_x = decimate(self.imp_ctrl.plot_demo_x)
            demo_y = decimate(self.imp_ctrl.plot_demo_y)

            run_x = decimate(self.imp_ctrl.plot_run_x)
            run_y = decimate(self.imp_ctrl.plot_run_y)

            pb_x = self.shared_state.get("pblue_x")
            pb_y = self.shared_state.get("pblue_y")
            pb_z = self.shared_state.get("pblue_z")

            live_scale = self.shared_state["live_best_scale"].copy()

            pd_coords = getattr(self.imp_ctrl, 'pd', None)
            if pd_coords is not None:
                pd_snap = pd_coords.copy()
            else:
                pd_snap = None

            live_p = getattr(self.imp_ctrl, 'live_p', None)
            if live_p is not None:
                live_p_snap = live_p.copy()
            else:
                live_p_snap = None
        self.blue_point.setVisible(False)

        #INSTRUCTOR DEMO (White Line)
        if rec_mode == 3:
            x = np.array(demo_x)
            y = np.array(demo_y)
            if len(x) > 1:
                z = np.full(len(x), home_z)
                pts = np.column_stack([x, y, z])
                self.line_instr.setData(pos=pts)

        #GKA TRAJECTORY (Cyan Line)
        if rec_mode != 3:
            if pb_x is not None and len(pb_x) > 1:
                pts = np.column_stack([pb_x, pb_y, pb_z])
                self.line_gka.setData(pos=pts)
                self.line_instr.setData(pos=np.empty((0,3)))

        #STUDENT RUN & SCALING (Red & Green Lines)
        sx = np.array(run_x)
        sy = np.array(run_y)
        if len(sx) > 1:
            sz = np.full(len(sx), home_z)
            pts = np.column_stack([sx, sy, sz])
            self.line_std.setData(pos=pts)

            if current_method == 1:
                live_sx, live_sy, live_sz, live_st = live_scale
                x0, y0 = sx[0], sy[0]
                scaled_x = ((sx - x0) * live_sx) + x0
                scaled_y = ((sy - y0) * live_sy) + y0
                scaled_pts = np.column_stack([scaled_x, scaled_y, sz])
                self.line_scaled.setData(pos=scaled_pts)
            else:
                self.line_scaled.setData(pos=np.empty((0,3)))
        else:
            self.line_std.setData(pos=np.empty((0,3)))
            self.line_scaled.setData(pos=np.empty((0,3)))

        #THE BLUE TARGET DOT
        if pd_snap is not None and len(pd_snap) >= 3:
            pt = np.array([[pd_snap[0], pd_snap[1], pd_snap[2]]])
            self.blue_point.setData(pos=pt)

        if live_p_snap is not None and len(live_p_snap) >= 3:
            pt_yellow = np.array([[live_p_snap[0], live_p_snap[1], home_z]])
            self.live_robot_point.setData(pos=pt_yellow)

        #VISIBILITY PER MODE
        if rec_mode == 3:
            self.live_robot_point.setVisible(True)
            self.line_instr.setVisible(True)
            self.line_gka.setVisible(True)
            self.line_std.setVisible(False)
            self.line_scaled.setVisible(False)
            self.blue_point.setVisible(False)

        elif rec_mode == 4:
            self.live_robot_point.setVisible(True)
            self.line_instr.setVisible(False)
            self.line_gka.setVisible(True)
            self.line_std.setVisible(True)
            self.line_scaled.setVisible(True)
            self.blue_point.setVisible(True)

        elif rec_mode == 5:
            self.live_robot_point.setVisible(True)
            self.line_instr.setVisible(False)
            self.line_gka.setVisible(True)
            self.line_std.setVisible(False)
            self.line_scaled.setVisible(False)
            self.blue_point.setVisible(False)

    def keyPressEvent(self, event):
        key = event.text().lower()

        #HOMING
        if key == 'h':
            if self.imp_ctrl.recording_mode == 0:
                print("HOMING and resetting tracking...")
                self.imp_ctrl.set_mode("HOMING")
                with self.data_lock:
                    self.shared_state["local_window_idx"] = 0
                    pb_x = self.shared_state.get("pblue_x")
                    pb_y = self.shared_state.get("pblue_y")
                    pb_z = self.shared_state.get("pblue_z")
                    if pb_x is not None and len(pb_x) > 0:
                        self.imp_ctrl.pd = np.array([pb_x[0], pb_y[0], pb_z[0]])
            else:
                print("ERROR: Stop recording before homing!")

        #FREE DEMO
        elif key == 'i':
            if self.imp_ctrl.recording_mode == 0:
                print("RECORDING FREE DEMO (Instructor). Drag the arm! Press 'i' again to stop.")
                with self.data_lock:
                    self.imp_ctrl.demo_points.clear()
                    self.imp_ctrl.demo_forces.clear()
                    self.imp_ctrl.plot_demo_x.clear()
                    self.imp_ctrl.plot_demo_y.clear()
                    self.imp_ctrl.plot_demo_z.clear()

                    self.imp_ctrl.p_home = self.imp_ctrl.live_p.copy()

                self.imp_ctrl.demo_start_time = 0.0
                
                self.imp_ctrl.set_recording_mode(3)

            elif self.imp_ctrl.recording_mode == 3:
                print("FREE DEMO SAVED.")
                self.imp_ctrl.set_recording_mode(0)
                phome = self.imp_ctrl.p_home
                gka, gka_traj_dot, P_0, P_t, T_total, pblue_x, pblue_y, pblue_z, pblue_t, vx_blue, vy_blue, vz_blue = self.blue_traj(self.imp_ctrl.demo_points)
                pblue_z = np.full(len(pblue_x), phome[2]) 
                dummy_t = np.array([0.0], dtype=np.float64)
                _ = gka.get_values(dummy_t)
                print("Warming up PSO memory layouts... Please wait.")
                dummy_u = np.zeros_like(pblue_x)
                
                b_min_arr = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
                b_max_arr = np.array([2.5, 2.5, 2.5, 2.5], dtype=np.float64)
                init_guess = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
                
                _, _ = self.pso_function(
                    dummy_u, dummy_u, dummy_u, dummy_u,  
                    pblue_x, pblue_y, pblue_z, pblue_t,  
                    2, 1, 0.6, 1.5, 1.5, b_min_arr, b_max_arr, init_guess
                )
                print("PSO memory layouts warmed up.")

                with self.data_lock:
                    self.shared_state["gka"] = gka   
                    self.shared_state["P_0"] = P_0
                    self.shared_state["P_t"] = P_t
                    self.shared_state["T_total"] = T_total
                    self.shared_state["gka_traj_dot"] = gka_traj_dot
                    self.shared_state["pblue_x"] = pblue_x
                    self.shared_state["pblue_y"] = pblue_y
                    self.shared_state["pblue_z"] = pblue_z
                    self.shared_state["pblue_t"] = pblue_t
                    self.shared_state["blue_traj_matrix"] = np.column_stack((pblue_x, pblue_y, pblue_z))
                    self.shared_state["blue_vel_matrix"] = gka_traj_dot
                    self.shared_state["local_window_idx"] = 0
                    self.imp_ctrl.pd = np.array([pblue_x[0], pblue_y[0], pblue_z[0]])

        #FREE RUN
        elif key == 'u':
            if self.imp_ctrl.recording_mode == 0:
                q_now = np.array(self.imp_ctrl.rtde_r.getActualQ())
                distance_from_home = np.linalg.norm(q_now - np.asarray(self.imp_ctrl.q_home))
                if distance_from_home > 0.05: 
                    print("ERROR: Robot is not in home position. Please move the robot to home before starting free run.")
                    return
                else:
                    print("RECORDING FREE RUN (Student). Drag the arm! Press 'u' again to stop.")
                    with self.data_lock:
                        self.imp_ctrl.run_path_raw.clear() 
                        self.imp_ctrl.plot_run_x.clear()
                        self.imp_ctrl.plot_run_y.clear()
                        self.imp_ctrl.plot_run_z.clear()
                        self.imp_ctrl.run_forces.clear() 
                        self.imp_ctrl.run_pblue.clear()
                        self.imp_ctrl.run_vblue.clear()
                        self.imp_ctrl.run_p_dot_raw.clear()
                        self.imp_ctrl.run_p_dot_filt.clear()
                        self.imp_ctrl.run_scalers.clear()
                        self.shared_state["local_window_idx"] = 0
                        self.imp_ctrl.p_home = self.imp_ctrl.live_p.copy()
                    
                    self.imp_ctrl.run_start_time = 0.0
                    self.imp_ctrl.set_recording_mode(4)

            #STUDENT RUN
            elif self.imp_ctrl.recording_mode == 4:
                print("FREE RUN SAVED.")
                home_z = self.imp_ctrl.p_home[2]
                student_data = np.array(self.imp_ctrl.run_path_raw)
                student_data[:,2] = home_z

                with self.data_lock:
                    gka = self.shared_state.get("gka")
                    pb_x = self.shared_state.get("pblue_x")
                    pb_y = self.shared_state.get("pblue_y")
                    pb_z = self.shared_state.get("pblue_z")
                    pb_t = self.shared_state.get("pblue_t")

                    if gka is not None and pb_x is not None:
                        total_error = self.calculate_trajectory_error(student_data, pb_x, pb_y, pb_z, pb_t)
                        print(f"Student Evaluation Complete. Total Error: {total_error:.4f}")
                    else: 
                        print("Error: No Instructor Demo found. Please record 'i' first.")
                
                self.imp_ctrl.set_recording_mode(0)

        #SWITCH METHODS 
        #METHOD 1: PSO
        elif key == '1':
            self.shared_state["active_method"] = 1
            print("Active method set to 1: PSO")

        #METHOD 2: Closest Point
        elif key == '2':
            self.shared_state["active_method"] = 2
            print("Active method set to 2: Closest Point")

        #METHOD 3: Closest State Space
        elif key == '3':
            self.shared_state["active_method"] = 3
            print("Active method set to 3: Closest State Space")

        #SAVE INSTRUCTOR DATA
        elif key == 'z':
            with self.data_lock:
                if len(self.imp_ctrl.demo_points) == 0 or self.shared_state.get("pblue_x") is None:
                    print("No instructor demo data to save.")
                    return 
                
                gka_traj_dot = self.shared_state.get("blue_vel_matrix")
                pblue_x = self.shared_state.get("pblue_x")
                pblue_y = self.shared_state.get("pblue_y")
                pblue_z = self.shared_state.get("pblue_z")
                pblue_t = self.shared_state.get("pblue_t")

                instr_data_gka = np.column_stack((pblue_x, pblue_y, pblue_z, pblue_t, gka_traj_dot))
                instr_data_raw = np.column_stack((self.imp_ctrl.plot_demo_x, self.imp_ctrl.plot_demo_y, self.imp_ctrl.plot_demo_z, np.array(self.imp_ctrl.demo_points)[:,3]))

            gka_save_path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Instructor Demo (GKA)", INSTR_SAVE_DIR_GKA, "CSV Files (*.csv)")
            if not gka_save_path: return
            
            raw_save_path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Instructor Demo (RAW)", INSTR_SAVE_DIR_RAW, "CSV Files (*.csv)")
            if not raw_save_path: return

            def save_instructor():
                df_gka = pd.DataFrame(instr_data_gka, columns=['X', 'Y', 'Z', 'Time', 'Vx', 'Vy', 'Vz'])
                df_raw = pd.DataFrame(instr_data_raw, columns=['X', 'Y', 'Z', 'Time'])                
                df_gka.to_csv(gka_save_path, index=False)
                df_raw.to_csv(raw_save_path, index=False)
                print(f"Saved GKA to: {os.path.basename(gka_save_path)}")
                print(f"Saved RAW to: {os.path.basename(raw_save_path)}")

            threading.Thread(target=save_instructor, daemon=True).start()

        #SAVE STUDENT DATA
        elif key == 'a':
            with self.data_lock:
                if len(self.imp_ctrl.run_path_raw) == 0:
                    print("No student run data to save.")
                    return 

                std_x = np.array(self.imp_ctrl.plot_run_x)
                std_y = np.array(self.imp_ctrl.plot_run_y)
                std_z = np.array(self.imp_ctrl.plot_run_z)
                std_t = np.array(self.imp_ctrl.run_path_raw)[:,3] if len(self.imp_ctrl.run_path_raw) > 0 else np.array([])
                std_forces = np.array(self.imp_ctrl.run_forces)
                Fx, Fy, Fz = std_forces[:, 0], std_forces[:, 1], std_forces[:, 2]
                method = self.shared_state.get("active_method", 1)

                std_data = np.column_stack([std_x, std_y, std_z, std_t, Fx, Fy, Fz])

                n_run = len(std_x)
                logs = {"pblue": self.imp_ctrl.run_pblue, "vblue": self.imp_ctrl.run_vblue}
                if method == 1:
                    logs["scalers"] = self.imp_ctrl.run_scalers
                elif method == 3:
                    logs["p_dot_raw"] = self.imp_ctrl.run_p_dot_raw
                    logs["p_dot_filt"] = self.imp_ctrl.run_p_dot_filt
                for name, lst in logs.items():
                    if len(lst) != n_run:
                        print(f"WARNING: '{name}' has {len(lst)} rows but the run has {n_run}; "
                              f"saving placeholder values for it.")
                pblue_arr = np.array(self.imp_ctrl.run_pblue) if len(self.imp_ctrl.run_pblue) == len(std_x) else np.zeros((len(std_x),3))
                vblue_arr = np.array(self.imp_ctrl.run_vblue) if len(self.imp_ctrl.run_vblue) == len(std_x) else np.zeros((len(std_x), 3))
                
                if method == 1:
                    scalers_array = np.array(self.imp_ctrl.run_scalers) if len(self.imp_ctrl.run_scalers) == len(std_x) else np.full((len(std_x), 4), 1.0)
                    std_data_export = np.column_stack((std_data, pblue_arr, vblue_arr, scalers_array))
                    init_dir = STD_SAVE_DIR_PSO
                elif method == 2:
                    std_data_export = np.column_stack((std_data, pblue_arr, vblue_arr))
                    init_dir = STD_SAVE_DIR_CP
                elif method == 3:
                    v_raw_arr = np.array(self.imp_ctrl.run_p_dot_raw) if len(self.imp_ctrl.run_p_dot_raw) == len(std_x) else np.zeros((len(std_x), 3))
                    v_filt_arr = np.array(self.imp_ctrl.run_p_dot_filt) if len(self.imp_ctrl.run_p_dot_filt) == len(std_x) else np.zeros((len(std_x), 3))
                    std_data_export = np.column_stack((std_data, pblue_arr, vblue_arr, v_raw_arr, v_filt_arr))
                    init_dir = STD_SAVE_DIR_CSS

            save_path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Student Run", init_dir, "CSV Files (*.csv)")
            if not save_path: return

            def save_student():
                if method == 1:
                    df = pd.DataFrame(std_data_export, columns=['X', 'Y', 'Z', 'Time', 'Fx', 'Fy', 'Fz', 'Bx', 'By', 'Bz', 'Vbx', 'Vby', 'Vbz','sx','sy','sz','st'])
                elif method == 2:
                    df = pd.DataFrame(std_data_export, columns=['X', 'Y', 'Z', 'Time', 'Fx', 'Fy', 'Fz', 'Bx', 'By', 'Bz', 'Vbx', 'Vby', 'Vbz'])
                elif method == 3:
                    df = pd.DataFrame(std_data_export, columns=['X', 'Y', 'Z', 'Time', 'Fx', 'Fy', 'Fz', 'Bx', 'By', 'Bz', 'Vbx', 'Vby', 'Vbz', 'Vx', 'Vy', 'Vz', 'Vx_filt', 'Vy_filt', 'Vz_filt'])
                df.to_csv(save_path, index=False)
                print(f"Saved {os.path.basename(save_path)} successfully!")
            
            threading.Thread(target=save_student, daemon=True).start()

        #LOAD INSTRUCTOR DATA
        elif key == 'l':
            file_path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select Instructor GKA CSV", INSTR_SAVE_DIR_RAW, "CSV Files (*.csv);;All Files (*)")
            if not file_path: return
                
            def load():
                try: 
                    df_instr_raw = pd.read_csv(file_path)
                    raw_x = df_instr_raw['X'].to_numpy()
                    raw_y = df_instr_raw['Y'].to_numpy()
                    raw_z = df_instr_raw['Z'].to_numpy()
                    raw_t = df_instr_raw['Time'].to_numpy()
                    
                    loaded_points = np.column_stack([raw_x, raw_y, raw_z, raw_t]) 
                    gka, blue_traj_dot, P_0, P_t, T_total, pblue_x, pblue_y, pblue_z, pblue_t, vx_blue, vy_blue, vz_blue = self.blue_traj(loaded_points)
                    
                    with self.data_lock:
                        home_z = self.imp_ctrl.p_home[2]
                        raw_z = np.full(len(raw_x), home_z)

                        self.shared_state["gka"] = gka
                        self.shared_state["gka_traj_dot"] = blue_traj_dot
                        self.shared_state["P_0"] = P_0
                        self.shared_state["P_t"] = P_t
                        self.shared_state["T_total"] = T_total
                        self.shared_state["pblue_x"] = pblue_x
                        self.shared_state["pblue_y"] = pblue_y
                        self.shared_state["pblue_z"] = pblue_z
                        self.shared_state["pblue_t"] = pblue_t
                        self.shared_state["blue_traj_matrix"] = np.column_stack((raw_x, raw_y, raw_z))
                        self.shared_state["blue_vel_matrix"] = blue_traj_dot
                        self.shared_state["local_window_idx"] = 0
                        self.imp_ctrl.pd = np.array([pblue_x[0], pblue_y[0], pblue_z[0]])

                    print(f"Loaded {os.path.basename(file_path)} successfully!")
                except Exception as e:
                    print(f"\nERROR loading file: {e}")

            threading.Thread(target=load, daemon=True).start()

        #AUTOPLAY MODE
        elif key == 'p':
            if self.imp_ctrl.recording_mode == 0:
                print("Autoplay mode activated. Press 'p' again to stop.")
                with self.data_lock:
                    self.imp_ctrl.run_path_raw.clear()
                    self.imp_ctrl.plot_run_x.clear()
                    self.imp_ctrl.plot_run_y.clear()
                    self.imp_ctrl.plot_run_z.clear()
                    self.imp_ctrl.run_forces.clear() 
                    self.imp_ctrl.run_pblue.clear()
                    self.imp_ctrl.run_vblue.clear()
                    self.imp_ctrl.run_p_dot_raw.clear()
                    self.imp_ctrl.run_p_dot_filt.clear()
                    self.shared_state["local_window_idx"] = 0
                self.imp_ctrl.run_start_time = 0.0
                self.imp_ctrl.set_recording_mode(5)
            elif self.imp_ctrl.recording_mode == 5:
                print("AUTOPLAY STOPPED.")
                self.imp_ctrl.set_recording_mode(0)

        #CLEAR DATA
        elif key == 'c':
            if self.imp_ctrl.recording_mode == 0:
                print('Clearing all recorded data and resetting GUI...')
                with self.data_lock:
                    #Clear Instructor Demo Data
                    self.imp_ctrl.demo_points.clear()
                    self.imp_ctrl.demo_forces.clear()
                    self.imp_ctrl.plot_demo_x.clear()
                    self.imp_ctrl.plot_demo_y.clear()
                    self.imp_ctrl.plot_demo_z.clear()
                    
                    #Clear Student Run Data
                    self.imp_ctrl.run_path_raw.clear()
                    self.imp_ctrl.plot_run_x.clear()
                    self.imp_ctrl.plot_run_y.clear()
                    self.imp_ctrl.plot_run_z.clear()
                    self.imp_ctrl.run_forces.clear() 
                    self.imp_ctrl.run_pblue.clear()
                    self.imp_ctrl.run_vblue.clear()
                    self.imp_ctrl.run_p_dot_raw.clear()
                    self.imp_ctrl.run_p_dot_filt.clear()
                    self.imp_ctrl.run_scalers.clear()
                    
                    #Clear Computed Trajectories (Erases the cyan line)
                    self.shared_state["pblue_x"] = None
                    self.shared_state["pblue_y"] = None
                    self.shared_state["pblue_z"] = None
                    self.shared_state["pblue_t"] = None
                    self.shared_state["blue_vel_matrix"] = None
                    self.shared_state["blue_traj_matrix"] = None
                    self.shared_state["gka"] = None
                    self.shared_state["local_window_idx"] = 0
                    self.shared_state["live_best_scale"] = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)

                    #Snap the virtual target back to the physical robot
                    if hasattr(self.imp_ctrl, 'live_p') and self.imp_ctrl.live_p is not None:
                        self.imp_ctrl.pd = self.imp_ctrl.live_p.copy()

                #Instantly clear the GUI plot lines
                self.line_instr.setData(pos=np.empty((0,3)))
                self.line_gka.setData(pos=np.empty((0,3)))
                self.line_std.setData(pos=np.empty((0,3)))
                self.line_scaled.setData(pos=np.empty((0,3)))

        #EXIT
        elif key == 'e':
            print("\nExit command received. Shutting down...")
            self.stop_event.set()
            QtWidgets.QApplication.quit()

        #CAMERA FALLBACK
        else:
            super().keyPressEvent(event)