import numpy as np
from inertia import *
from rotation_matrices import *

class Vizner:
    def __init__(self):
        self.params = {
            'l1': 1,
            'l2': 0.6,
            'l3': 1,
            'd': 0.2
        }

        self.actuators_limits = {
            'q1': (0, 2*np.pi),
            'q2': (-np.pi/2, np.pi/2),
            'q3': (0, self.params['l3'])
        }

        self.dymanics_params = {
            'density': 7800,
            'r': 0.02,
            'mass': {
                'l1': 7800 * self.params['l1'] * np.pi * 0.02**2,
                'd1': 7800 * self.params['d'] * np.pi *0.02**2,
                'l2': 7800 * self.params['l2'] * np.pi * 0.02**2,
                'l2_1': 7800 * self.params['l2'] * np.pi * 0.02**2,
                'd2': 7800 * self.params['d'] * np.pi *0.02**2,
                'l3': 7800 * self.params['l3'] * np.pi * 0.02**2
            }
        }

        self.local_inertia_tensors = {
            'l1': cylinder_inertia_tensor(self.dymanics_params['mass']['l1'], self.dymanics_params['r'], self.params['l1']),
            'd1': cylinder_inertia_tensor(self.dymanics_params['mass']['d1'], self.dymanics_params['r'], self.params['d']),
            'l2': cylinder_inertia_tensor(self.dymanics_params['mass']['l2'], self.dymanics_params['r'], self.params['l2']),
            'l2_1': cylinder_inertia_tensor(self.dymanics_params['mass']['l2_1'], self.dymanics_params['r'], self.params['l2']),
            'd2': cylinder_inertia_tensor(self.dymanics_params['mass']['d2'], self.dymanics_params['r'], self.params['d']),
            'l3': cylinder_inertia_tensor(self.dymanics_params['mass']['l3'], self.dymanics_params['r'], self.params['l3'])
        }  
        

    

    def forward_kinematics(self, q):
        q1 = q['q1']
        q2 = q['q2']
        q3 = q['q3']

        l1 = self.params['l1']
        l2 = self.params['l2']
        l3 = self.params['l3']
        d = self.params['d']

        l1_pos = [q1, 0, l1/2]
        d1_pos = [q1, 0, l1 + d/2]
        l2_pos = [q1, np.cos(q2) * l2/2, np.sin(q2) * l2/2 + l1]
        l2_1_pos = [q1, np.cos(q2) * l2/2, np.sin(q2) * l2/2 + l1 + d]
        d2_pos = [q1, np.cos(q2) * l2, np.sin(q2) * l2 + l1 + d/2]
        l3_pos = [q1, np.cos(q2) * l2, np.sin(q2) * l2 + l1 - q3 + l3/2]
        ee_pos = [q1, np.cos(q2) * l2, np.sin(q2) * l2 + l1 - q3]

        return {
            'l1': l1_pos,
            'd1': d1_pos,
            'l2': l2_pos,
            'l2_1': l2_1_pos,
            'd2': d2_pos,
            'l3': l3_pos,
            'end_effector': ee_pos
        }

    def __linear_velocity(self, q, q_dot):
        q1 = q['q1']
        q2 = q['q2']
        q3 = q['q3']
        
        q1_dot = q_dot['q1']
        q2_dot = q_dot['q2']
        q3_dot = q_dot['q3']

        l1 = self.params['l1']
        l2 = self.params['l2']
        l3 = self.params['l3']
        d = self.params['d']

        l1_vel = [q1_dot, 0, 0]
        d1_vel = [q1_dot, 0, 0]
        l2_vel =   [l2/2 * np.cos(q2) * q1_dot, -l2/2 * np.sin(q2) * q2_dot, l2/2 * np.cos(q2) * q2_dot]
        l2_1_vel = [l2/2 * np.cos(q2) * q1_dot, -l2/2 * np.sin(q2) * q2_dot, l2/2 * np.cos(q2) * q2_dot]
        d2_vel = [l2 * np.cos(q2) * q1_dot, -l2 * np.sin(q2) * q2_dot, l2 * np.cos(q2) * q2_dot]
        l3_vel = [l2 * np.cos(q2) * q1_dot, -l2 * np.sin(q2) * q2_dot, l2 * np.cos(q2) * q2_dot - q3_dot]
        ee_vel = [l2 * np.cos(q2) * q1_dot, -l2 * np.sin(q2) * q2_dot, l2 * np.cos(q2) * q2_dot - q3_dot]

        return {
            'l1': l1_vel,
            'd1': d1_vel,
            'l2': l2_vel,
            'l2_1': l2_1_vel,
            'd2': d2_vel,
            'l3': l3_vel,
            'end_effector': ee_vel
        }

    def __anular_velocity(self, q, q_dot):
        q1 = q['q1']
        q2 = q['q2']
        q3 = q['q3']
        
        q1_dot = q_dot['q1']
        q2_dot = q_dot['q2']
        q3_dot = q_dot['q3']

        l1 = self.params['l1']
        l2 = self.params['l2']
        l3 = self.params['l3']
        d = self.params['d']

        l1_vel = [0, 0, q1_dot]
        d1_vel = [0, 0, q1_dot]
        l2_vel =   [0, -q2_dot, q1_dot]
        l2_1_vel = [0, -q2_dot, q1_dot]
        d2_vel = [0, 0, q1_dot]
        l3_vel = [0, 0, q1_dot]
        ee_vel = [0, 0, q1_dot]

        return {
            'l1': l1_vel,
            'd1': d1_vel,
            'l2': l2_vel,
            'l2_1': l2_1_vel,
            'd2': d2_vel,
            'l3': l3_vel,
            'end_effector': ee_vel
        }