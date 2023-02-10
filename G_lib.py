#==============================
#
#            PyGra
#                         v0.04
#==============================
# Python N-body Simuation class

import numpy as np
from tqdm import trange
from time import sleep


class G_body:
    # Newton's Gravitational Constant # km⋅M⊙−1⋅(km/s)**2
    G: np.float64 = 3.086*10**13/233 # approx 4.3009172706*3.086*10**10
    def __init__(self, pos: np.ndarray, vel:np.ndarray, mass:np.ndarray) -> None:
        self.pos=pos
        self.vel=vel
        self.mass=mass
        pass

    def print_G(self) -> str:
        print("G: ",self.G)
        pass
    
    # Get kinetic energy of the body
    def get_KE(self) -> np.float64:
        return 0.#0.5 * np.sum(np.dot(self.mass.T, self.vel*self.vel))
        pass
    
    # Get potencial of the body on certain distance
    def get_P(self, dist: np.ndarray) -> np.float64:
        try:
            return self.G*self.mass.T/np.sqrt(np.sum((self.pos-dist)*(self.pos-dist)))
        except ZeroDivisionError:
            #debug exception print
            print("Wrong meaning of the distance")
            return 0
        pass

    #Debug print properties function
    def debug_print(self) -> str:
        print("Debug print\nMy properties is:")
        print("positions: ",self.pos)
        print("velocities: ",self.vel)
        print("mass: ",self.mass)
        pass