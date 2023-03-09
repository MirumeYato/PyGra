#==============================
#
#            PyGra
#                         v0.04
#==============================
# Python N-body Simuation class
from __future__ import annotations

import sys
# adding Folder_2/subfolder to the system path
sys.path.insert(0, '/workspaces/Jupyter_Dockerbook/lib')
from parallel_calc_lib import getAcc_numba, getPE_numba


from typing import Type
import numpy as np
from tqdm import trange
from time import sleep
from matplotlib import pyplot as plt

# General class for one object\\
class G_body:
    softening_b: np.float64 = 1.0*10**(-6)
    # Newton's Gravitational Constant # km⋅M⊙−1⋅(km/s)**2
    G: np.float64 = 3.086*10**13/233.0 # approx 4.3009172706*3.086*10**10
    def __init__(self, mass:np.ndarray, pos: np.ndarray, vel:np.ndarray = np.array([[0.,0.,0.]])) -> None:        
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
        return G_bodies(new_mass,new_pos,new_vel)
    
    def get_mass_center(self) -> np.ndarray:
        return self.pos
    
    # Get kinetic energy of the body 
    # (each bodies if uses as G_bodies)
    def get_KE(self) -> np.ndarray:
        return 0.5 * np.sum(self.mass*self.vel*self.vel,axis=1)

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
    
    def update_position(self, time_delta:np.float64) -> None:
        """
        Updates the body's position based on its velocity and a given time delta.

        Parameters:
            time_delta : The amount of time that has passed since the last update.
        """
        self.pos += self.vel * time_delta

    def update_velocity(self, time_delta:np.float64,softening:np.float64=softening_b) -> None:
        """
        Updates the body's velocity based on a given acceleration.

        Parameters:
            acceleration: The acceleration to apply to the body.
        """
        self.vel += getAcc_numba( self.pos, self.mass.T[0], self.G, softening ) * time_delta
    
    #Debug print properties function
    def debug_print(self) -> str:
        print("Debug print\nMy properties is:")
        print("positions: ",self.pos)
        print("velocities: ",self.vel)
        print("mass: ",self.mass)
        pass

# General class for many objects
class G_bodies(G_body):
    def __init__(self, mass:np.ndarray, pos: np.ndarray, vel:np.ndarray) -> None:
        super().__init__(mass,pos,vel)
        pass
    # Number of bodies
    def __len__(self):
        return self.mass.shape[0]
    
    # Returns position of bodies's mass center
    def get_mass_center(self) -> np.ndarray:
        return np.sum(self.pos*self.mass,axis=0)/np.sum(self.mass)

    # Get potencial energy of each bodies in system
    def get_PE(self,soft:np.float64) -> np.ndarray:
        p= getPE_numba(self.pos,self.mass.T[0],self.G,soft)
        return p

    # Plot for bodies positions
    def plot_pos(self,flag_2D:str="All",flag_3D:bool=False) -> None:
        figx = plt.figure()
        figx.set_size_inches(18.5, 10.5)
        if flag_3D == True:
            axx = figx.add_subplot(141,projection='3d')
            axx.scatter(self.pos[:,0],self.pos[:,1],self.pos[:,2])
        if flag_2D == "All" or flag_2D == "xOy":
            axx2=figx.add_subplot(142,title="xOy")
            axx2.plot(self.pos[:,0],self.pos[:,1],".")
        if flag_2D == "All" or flag_2D == "yOz":
            axx3=figx.add_subplot(143,title="yOz")
            axx3.plot(self.pos[:,1],self.pos[:,2],".")
        if flag_2D == "All" or flag_2D == "xOz":
            axx4=figx.add_subplot(144,title="xOz")
            axx4.plot(self.pos[:,0],self.pos[:,2],".")
        plt.show()
    
    

#Class for clusters
class G_cluster(G_bodies):
    def __init__(self, mass_cl:np.float64, cluster_center: np.ndarray,bodies_num:np.int16) -> None:
        self.mass_cl:np.float64=mass_cl
        self.pos_center: np.ndarray=cluster_center

        self.mass:np.ndarray=np.empty((bodies_num,1),dtype=np.float64)
        self.pos:np.ndarray=np.empty((bodies_num,3),dtype=np.float64)
        self.vel:np.ndarray=np.empty((bodies_num,3),dtype=np.float64)
        super().__init__(self.mass,self.pos,self.vel)
        pass

    # Position init
    ### Position coordinat linar distribution of objects in ball-shaped claster
    def set_pos_linar_dist(self, R:np.float64=1., soft:np.float64=1.e8):
        n:int=len(self)
        phi:np.ndarray = np.random.rand(n) * 2 * np.pi
        r:np.ndarray = np.random.uniform(soft,R,n)
        theta:np.ndarray = np.arccos(np.random.uniform(-1,1,n))
        self.pos = np.array([r * np.sin(theta) * np.cos(phi)+self.pos_center[0,0], 
            r * np.sin(theta) * np.sin(phi)+self.pos_center[0,1],r * np.cos(theta)+self.pos_center[0,2]]).T

    ### Monte-carlo generator of uniform distributed coordinat positions of objects in ball-shaped claster
    def set_pos_uniform_dist(self, R:np.float64=1., p:np.ndarray=np.random.uniform(0,1,(0,3)), soft:np.float64=1.e8):
        n:int=len(self)
        ip:np.ndarray=np.append(p,np.random.uniform(0,R,(n-len(p),3))*np.sign(np.random.randn(n-len(p),3)),axis=0)
        fp:np.ndarray=np.delete(
            ip,np.where(np.array(np.sum(ip**2,axis=1)>R**2)+np.array(np.sum(ip**2,axis=1)<(soft)**2)), axis = 0)
        if not len(fp)-n==0:
            return self.set_pos_uniform_dist(R, fp)
        else: 
            self.pos= fp+self.pos_center
    
    # Mass init
    def set_mass_uniform_dist(self):
        n:int=len(self)
        self.mass=self.mass_cl*np.ones((n,1))/n
    
    # Velocities init
    ### Here main idea is to choose velocities propotional G(M_cl-m_i)/R
    def set_vel_delta_dist(self):
        n:int=len(self)
        self.vel = np.random.randn(n,3)
        # Norm calculation
        Norm=1/np.sqrt(np.sum(self.vel**2,axis=1))
        # Distances array
        distances=np.sqrt(np.sum(self.pos**2,axis=1))
        distances[distances < 1.* 10**8] = 1. # avoid ZeroDivizion error
        # Calculate Amplitude as G(M_cl-m_i)/R
        Amplitude=np.sqrt((self.mass_cl-self.mass.T)*self.G/distances)
        # Normalization
        Amplitude=Amplitude*Norm
        # Reshape
        Amplitude=np.ones((n,3))*(Amplitude).T
        Amplitude[distances < 1.* 10**8] = np.array([[0.,0.,0.]]) # Declare no movement for bodies in center
        self.vel=self.vel*Amplitude

    # If we want to add an object to cluster
    def add_object(self,object:G_body)-> None:
        self.mass=np.append(self.mass,object.mass,axis=0)
        self.pos=np.append(self.pos,object.pos,axis=0)
        self.vel=np.append(self.vel,object.vel,axis=0)
        self.mass_cl+=object.mass
    
    def NinShell(self,R_cl:np.float64) -> int:
        pos_in_shell=np.delete(self.pos, np.where(np.sum((self.pos-self.get_mass_center())**2,axis=1)>(R_cl)**2), axis = 0)
        return len(pos_in_shell)

# Calulation approximate of Time of relaxation 
def get_Time_rel(bodies: G_bodies)->np.float64:
    # N should be > than 2
    N:int = len(bodies)
    G:np.float64 = bodies.G
    R_cl:np.float64 = max(np.sqrt(np.sum(bodies.pos*bodies.pos,axis=1)))/2
    M_cl:np.float64 = np.sum(bodies.mass)
    return N/(25.5*np.log10(N/2))*np.sqrt(R_cl**(3)/(G*M_cl))

def get_Vel_orb(bodies_1: G_body, bodies_2: G_body, ecc: np.float64 = 0.):
    """
    Calculates velocities in apocenter for elleptic orbit with semi-major axis {sm_axis}  and eccentriciry {ecc}. 
    By default sm_axis has auto-definition [pc] and ecc=0.

    We imply no bodies size and use only sum of mass for calculations and distance between bodies.

    We interested to find velocities in center of mass system
    in system with center in one of the bodies formula is:
        v**2=G*(M1+M2)*(2/r-1/a), where r - relational distance between bodies
    and a is semi-major axis for orbit in this relative system.
    

    We want to work in centr of mass system, where both bodies have unique orbits parameters. 
        v_i**2=G*(M1+M2)*(2/r-1/(a1+a2))/(Mi/Mj+1)**2
    if masses not equal, than orbits is not symmetrical. 
    If you want to get orbit parameters for bodies_2 - swap order in function argument. 
    """
    
    distance:np.float64=np.sqrt(np.sum((bodies_1.get_mass_center()-bodies_2.get_mass_center())**2))
    G:np.float64 = bodies_1.G   
    M1:np.float64 = np.sum(bodies_1.mass)
    M2:np.float64 = np.sum(bodies_2.mass)

    # We get mass's center positions of each bodies
    # and define distance between them as (sm_axis_1+sm_axis_2)*(1+ecc) - apocenter 
    # or perecenter if ecc < 0
    sm_axis_1:np.float64 = distance/(1.+ecc)/(1.+M1/M2)
    sm_axis_2:np.float64 = distance/(1.+ecc)/(1.+M2/M1)

    # This function works only if ecc1 = ecc2 = ecc
    print(f"Debug: Orbit parameters is sm_axis_1 = {sm_axis_1:.3}, sm_axis_2 = {sm_axis_1:.3}")
    print(f" Eccetricity_1 = Eccetricity_2 = {ecc:.3}")
    
    # Orbit velocity vector lenth for bodies_1 is:
    return np.sqrt(G* (M1+M2) / (M1/M2+1)**2 *(2/distance - 1/(sm_axis_1+sm_axis_2)))
   
def get_Period_orb(bodies_1: G_body, bodies_2: G_body,time_delta:np.float64, ecc: np.float64 = 0.):
    # Work only in cases when ecc1 = ecc2 = ecc
    G:np.float64 = bodies_1.G
    M1:np.float64 = np.sum(bodies_1.mass)
    M2:np.float64 = np.sum(bodies_2.mass)

    distance:np.float64=np.sqrt(np.sum((bodies_1.get_mass_center()-bodies_2.get_mass_center())**2))

    # full formula is 2*np.pi * np.sqrt( (sm_axis_1+sm_axis_2)**3 / (G*(M1+M2)) ) / time_delta, 
    # where sm_axis is semi-major axis for each body in mass center
    
    return 2*np.pi * np.sqrt( (distance/(1.+ecc))**3 / (G*(M1+M2)) ) / time_delta