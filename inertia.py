import numpy as np



def cylinder_inertia_xx(m, r, h):
    return m * (0.25 * r**2 + 1/12 * h**2)

def cylinder_inertia_yy(m, r, h):
        return cylinder_inertia_xx(m, r, h)

def cylinder_inertia_zz(m, r, h):
        return 0.5 * m * r ** 2

def cylinder_inertia_tensor(m, r, h):
     return np.array([[cylinder_inertia_xx(m,r,h), 0, 0],
                      [0, cylinder_inertia_yy(m,r,h), 0],
                      [0, 0, cylinder_inertia_zz(m,r,h)]])