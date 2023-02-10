#==============================
#
#            PyGra
#                         v0.04
#==============================
# Python N-body Simuation class

import numpy as np
from tqdm import trange
from time import sleep


class G_cluster(G_body):
    softening_cl: np.float64 = 1.*10**(-6)
    def __init__(self,N_cl: int, R_cl: np.float64, pos_cl: np.ndarray, vel_cl:np.ndarray, mass_cl:np.float64) -> None:
        #super().__init__(pos_cl, vel_cl, mass_cl)

        pass
    #Initial Condition for cluster's bodies positions (Uniform distibution)
    @classmethod
    def set_cl_uic(cls, p=np.random.uniform(0,1,(0,3)), soft=softening_cl):
        ip=np.append(p,np.random.uniform(soft,cls.R_cl,(cls.N_cl-len(p),3))*2-cls.R_cl,axis=0)
        fp=np.delete(ip,np.where(np.sum(ip**2,axis=1)>cls.R_cl**2), axis = 0)
        if not len(fp)-cls.N_cl==0:
            return cls.set_cl_uic(cls, fp)
        else: 
            return fp+cls.pos_cl

# General class for one object
class G_body:
    softening_b: np.float64 = 1.*10**(-6)
    # Newton's Gravitational Constant # km⋅M⊙−1⋅(km/s)**2
    G: np.float64 = 3.086*10**13/233 # approx 4.3009172706*3.086*10**10
    def __init__(self, pos: np.ndarray, vel:np.ndarray, mass:np.ndarray) -> None:
        self.pos=pos
        self.vel=vel
        self.mass=mass
        pass

    # Get kinetic energy of the body
    def get_KE(self) -> np.float64:
        return 0.5 * np.sum(np.dot(self.mass.T, self.vel*self.vel))
    
    # Get potencial of the body on certain distance
    def get_P(self, dist: np.ndarray,soft:np.float64=softening_b) -> np.float64:
        p:np.float64=0.
        try:
            np.seterr(divide='raise')
            p= (self.G*self.mass.T/np.sqrt(np.sum((self.pos-dist)*(self.pos-dist))+soft*soft))[0]
        except FloatingPointError:
            #debug exception print
            print("Wrong meaning of the distance")
        finally:
            return p

    #Debug print properties function
    def debug_print(self) -> str:
        print("Debug print\nMy properties is:")
        print("positions: ",self.pos)
        print("velocities: ",self.vel)
        print("mass: ",self.mass)
        pass