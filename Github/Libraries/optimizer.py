#optimizer.py
import time
import queue
import numpy as np

def pso_optimizer(stop_event, data_lock, live_data_queue, shared_state, pso_function):
    print("Background Optimizer Thread ready.")
    pso_eval_count = 0
    pso_eval_time = 0.0
    
    while not stop_event.is_set():
        try:
            live_user_x, live_user_y, live_user_z, live_user_t = live_data_queue.get(timeout=0.5)
            
            with data_lock:
                active_method = shared_state.get("active_method", 1)
                pblue_x = shared_state.get("pblue_x")
                pblue_y = shared_state.get("pblue_y")
                pblue_z = shared_state.get("pblue_z")
                pblue_t = shared_state.get("pblue_t")
                MAX_ERR = shared_state.get("MAX_ERR", 1.0)
                init_guess = shared_state.get("live_best_scale", np.array([1.0, 1.0, 1.0, 1.0])).copy()

            if active_method != 1:
                continue
            
            if pblue_x is None:
                continue 
            
            if len(live_user_x) < 30:
                with data_lock:
                    shared_state["live_best_scale"] = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
                continue
            
            b_min_arr = np.array([0.7, 0.7, 0.7, 0.5], dtype=np.float64) #lower scaler limits
            b_max_arr = np.array([1.3, 1.3, 1.3, 2.5], dtype=np.float64) #upper scaler  limits
            
            start_pso = time.perf_counter()
            
            scalers, cost, convergence = pso_function(live_user_x, live_user_y, live_user_z, live_user_t, 
                                         pblue_x, pblue_y, pblue_z, pblue_t,
                                         num_p=6, max_iter=8, omega=0.6, phip=1.5, phig=1.5, 
                                         b_min_arr=b_min_arr, b_max_arr=b_max_arr, initial_guess=init_guess)
            
            pso_time_ms = (time.perf_counter() - start_pso) * 1000.0
            pso_eval_count += 1
            pso_eval_time += pso_time_ms

            if pso_eval_count >= 40:
                avg_time_ms = pso_eval_time / 40.0
                print(f"Average PSO execution time: {avg_time_ms:.3f} ms")
                pso_eval_count = 0
                pso_eval_time = 0.0

            s_x,s_y,s_z,s_t = scalers
            
            with data_lock:
                shared_state["live_best_scale"] = scalers 
                shared_state["pso_convergence"] = convergence
                shared_state["live_cost_val"] = cost

        except queue.Empty:
            continue
        except Exception as e:
            print(f"Optimizer Thread Error: {e}")