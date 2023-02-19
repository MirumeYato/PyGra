#==============================
#
#            PyGra
#                         v0.04
#==============================
# Python N-body Simuation class

from __future__ import annotations
from typing import Type
import numpy as np
from tqdm import trange
from time import sleep

# General class for one object\\
class G_body:
    softening_b: np.float64 = 1.*10**(-6)
    # Newton's Gravitational Constant # km⋅M⊙−1⋅(km/s)**2
    G: np.float64 = 3.086*10**13/233 # approx 4.3009172706*3.086*10**10
    def __init__(self, pos: np.ndarray, vel:np.ndarray, mass:np.ndarray) -> None:        
        # positions in [km]
        self.pos=pos
        # velosities in [km/s]
        self.vel=vel
        # masses in [M⊙]
        self.mass=mass
        pass

    # Add bodies to common class 
    def __add__(self,other: G_body) -> G_bodies:
        new_pos:np.ndarray= np.append(self.pos,other.pos,axis=0)
        new_vel:np.ndarray= np.append(self.vel,other.vel,axis=0)
        new_mass:np.ndarray= np.append(self.mass,other.mass,axis=0)
        return G_bodies(new_pos,new_vel,new_mass)
    
    def get_mass_center(self) -> np.ndarray:
        return self.pos
    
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

# General class for many objects
class G_bodies(G_body):
    def __init__(self, pos: np.ndarray, vel:np.ndarray, mass:np.ndarray) -> None:
        super().__init__(pos,vel,mass)
        pass
    # Number of bodies
    def __len__(self):
        return len(self.mass)
    
    def get_mass_center(self) -> np.ndarray:
        return np.sum(self.pos*self.mass,axis=0)/np.sum(self.mass)

# Calulation approximate of Time of relaxation 
def get_Time_rel(bodies: G_bodies)->np.float64:
    # N should be > than 2
    N:int = len(bodies)
    G:np.float64 = bodies.G
    R_cl:np.float64 = max(np.sqrt(np.sum(bodies.pos*bodies.pos,axis=1)))/2
    M_cl:np.float64 = np.sum(bodies.mass)
    return N/(25.5*np.log10(N/2))*np.sqrt(R_cl**(3)/(G*M_cl))

def get_Vel_orb(bodies_1: G_body, bodies_2: G_body,sm_axis:np.float64=-1., ecc: np.float64 = 0.):
    """
    Calculated velocities in apoapsis for elleptic orbit with semi-major axis {sm_axis}  and eccentriciry {ecc}. 
    By default sm_axis=1. [pc] and ecc=0.

    We imply no bodies size and use only sum of mass for calculations  
    """
    if sm_axis==-1.:
        sm_axis=np.sqrt(np.sum(bodies_1.get_mass_center()*bodies_1.get_mass_center()))/(1.+ecc)
    G:np.float64 = bodies_1.G
    M1:np.float64 = np.sum(bodies_1.mass)
    M2:np.float64 = np.sum(bodies_2.mass)
    return np.sqrt(G* (2*M1+2*M2)*(1-ecc)/(sm_axis*(1+ecc)))
   
   