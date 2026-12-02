import numpy as np
import math as m

def angle_calculation(axis, distance, point, FOV):
    k = np.abs(point - axis)
    cm_per_pixel = (2 * distance * np.tan(m.radians(FOV / 2))) / (2*point)
    k = k * cm_per_pixel
    tg_alfa = k / distance
    alfa_rad = np.arctan(tg_alfa)
    alfa = m.degrees(alfa_rad)
    if axis > point:
        angle = 90 - alfa
    elif axis < point:
        angle = 90 + alfa
    else:
        angle = 90
    return angle

