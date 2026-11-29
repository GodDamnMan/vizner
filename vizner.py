import numpy as np


class Vizner:
    def __init__(self):
        self.params = {
            'l1': 1,
            'l2': 1,
            'l3': 1,
            'd': 0.2
        }

        self.actuators = {
            'q1': 0,
            'q2': 0,
            'q3': 0
        }

        self.actuators_limits = {
            'q1': (0, 2*np.pi),
            'q2': (-np.pi/2, np.pi/2),
            'q3': (0, self.params['l3'])
        }

        self.position = {
            'l1': [0, 0, 0],
            'd1': [0, 0, 0],
            'l2': [0, 0, 0],
            'l2_1': [0, 0, 0],
            'd2': [0, 0, 0], 
            'l3': [0, 0, 0],
            'end_effector': [0, 0, 0]
        }


    def forward_kinematics(self, q1, q2, q3):
        self.actuators['q1'] = np.clip(q1, *self.actuators_limits['q1'])
        self.actuators['q2'] = np.clip(q2, *self.actuators_limits['q2'])
        self.actuators['q3'] = np.clip(q3, *self.actuators_limits['q3'])
        self.position = self.__forward_kinematics()
        
        return self.position
    

    def __forward_kinematics(self):
        q1 = self.actuators['q1']
        q2 = self.actuators['q2']
        q3 = self.actuators['q3']

        l1 = self.params['l1']
        l2 = self.params['l2']
        l3 = self.params['l3']
        d = self.params['d']

        l1_pos = [q1, 0, l1/2]
        d1_pos = [q1, 0, l1 + d/2]
        l2_pos = [q1, np.cos(q2) * l2/2, np.sin(q2) * l2 + l1]
        l2_1_pos = [q1, np.cos(q2) * l2/2, np.sin(q2) * l2 + l1 + d]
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

    