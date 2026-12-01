import numpy as np

def rot_theta(q):
    return np.array([[1, 0, 0],
                     [0, np.cos(q), -np.sin(q)],
                     [0, np.sin(q), np.cos(q)]])

def rot_z(q):
    return np.array([[np.cos(q), -np.sin(q), 0],
                     [np.sin(q), np.cos(q), 0],
                     [0, 0, 1]])