import numpy as np
from numba import njit

@njit(fastmath=True)
def closest_point(blue_traj, p_student, window,idx):
    
    N = len(blue_traj)
    best_i = idx
    best_dist = np.inf
    best_proj = blue_traj[idx]
    # start = max(0, last_idx - window)
    start = idx
    end = min(N, idx + window + 1)

    for i in range(start, end):
        point = blue_traj[i]
        dist = np.sum((p_student - point) ** 2)
        if dist < best_dist:
            best_dist = dist
            best_i = i
            best_proj = point

    return best_proj, best_i

def closest_state(blue_traj,blue_traj_dot, p_student, v_student, window, idx ):
    N = len(blue_traj)
    X_t = np.concatenate((blue_traj, blue_traj_dot), axis=1)
    X_s = np.concatenate((p_student.reshape(1,3), v_student.reshape(1,3)), axis=1)
    best_i = idx
    best_dist = np.inf
    best_proj = X_t[idx]
    # start = max(0, last_idx - window)
    start = idx
    end = min(N, idx + window + 1)

    for i in range(start, end):
        point = X_t[i]
        dist = np.sum((X_s - point) ** 2)
        if dist < best_dist:
            best_dist = dist
            best_i = i
            best_proj = point

    return best_proj, best_i

