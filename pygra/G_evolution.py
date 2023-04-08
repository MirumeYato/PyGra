#===============================#
#                               #
#             PyGra             #
#                         v1.00 #
#================================
#  ::Python N-body Simuation::  #
#===============================#
#                               #
# Evolution class for           #
# simulation dynamic of Bodies. #
#                               #
#===============================#

from __future__ import annotations
import sys

import numpy as np
from typing import Type
import numpy.typing as npt

from tqdm import trange
from time import sleep
from matplotlib import pyplot as plt

# adding Folder_2/subfolder to the system path
sys.path.insert(0, '/workspaces/Jupyter_Dockerbook/')
from pygra.G_body import *
from pygra.G_solver import *


FloatArray = npt.NDArray[np.float64]


def Evolution_help() -> None:
    """ This is short introduction function into G_evolution """
    print("""
    Welcome to N-body simulation pakage PyGra!
    ...

    First of all you need to create G_body or class that inherits it.
    You can show at the '/pygra/scripts' examples of cration such objects.

    Secondly you need to set up every time point until last for simulation
    (recommended time delta is not bigger than 10**7 sec)

    Than you should use one of solution methods with method 'solve'
    ... 
    """)
    pass

class G_evolution(G_bodies):
    def __init__(self, objects : G_bodies, time_arr : FloatArray = np.empty(0, dtype=np.float64)) -> None:
        __evolution_moments : FloatArray = time_arr
        self.mass : FloatArray = objects.mass
        self.pos : FloatArray = objects.pos
        self.vel : FloatArray = objects.vel
        super().__init__(self.mass, self.pos, self.vel)
        pass
    
    def set_time_range(self, time_arr : FloatArray) -> None:
        """
        Set massive of compiling time. 
        It are moments that will be actually calculated (gives impact on accuracy) 
        """
        self.__evolution_moments = time_arr
        pass

    def __solve_nbl(self, method : str = 'dop853', 
                  _rtol: float = float(1e-15), _atol: float = float(1e-15)) -> tuple[FloatArray, FloatArray]:
        """ 
        Predict or simulate positions and velocities at times in 'evolution_moments'. 
        Recommended to use 'solve' method for simulation, as it well integrated at class.
        This method returns only positions and velocities as arrays.
               ...
        """
        return g_solver_nbl(method, self.mass, self.pos, self.vel, self.__evolution_moments, self.__G, 
                            self.__softening, _rtol, _atol)
    
    def __solve_scipy(self, method : str = '', 
                  _rtol: float = float(1e-15), _atol: float = float(1e-15)):
        """ 
        Predict or simulate positions and velocities at times in 'evolution_moments'. 
        Recommended to use 'solve' method for simulation, as it well integrated at class.
        But scipy here gives intrestiong instruments for result analysis.
        This method returns bunch object with the fields defined in documentation:
        https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html

        to get from this object position and velositios you need to use '.y' method
            vel_evol = result.y[:3*n,:].reshape(3, n, N)
            pos_evol = result.y[3*n:,:].reshape(3, n, N)
            where - '3' is number of axes, 'n' - number of bodies, 'N' - len of 'evolution_moments'
               ...
        """
        max_dt=np.max(self.__evolution_moments[:-1]-self.__evolution_moments[1:])
        return g_solver_scp(method, self.mass, self.pos, self.vel, self.__evolution_moments, max_dt,
                             self.__G, self.__softening, _rtol, _atol)
    
    def __solve_rk4(self) -> tuple[FloatArray, FloatArray]:
        """ 
        Predict or simulate positions and velocities at times in 'evolution_moments'. 
        Recommended to use 'solve' method for simulation, as it well integrated at class.
        This method returns only positions and velocities as arrays.
               ...
        """
        return g_solver_nbrk(self.mass, self.pos, self.vel, self.__evolution_moments, self.__G, self.__softening)
    
    def __solve_euler(self) -> tuple[FloatArray, FloatArray]:
        """ 
        Predict or simulate positions and velocities at times in 'evolution_moments'. 
        Recommended to use 'solve' method for simulation, as it well integrated at class.
        This method returns only positions and velocities as arrays.
               ...
        """
        return g_solver_nbe(self.mass, self.pos, self.vel, self.__evolution_moments, self.__G, self.__softening)        

    def solve(self, method : str = 'numbalsoda', sub_method = None,  
              _rtol: float = float(1e-15), _atol: float = float(1e-15)):
        """
        Solves the given equation using the specified method, or a default method if none is provided.
        
        Args:
        equation (str): The equation to solve.
        method (str, optional): The method to use for solving the equation. If None, a default method will be used.
        
        Returns:
        The solution to the equation.
        """
        # Parse the equation and extract the variables and operators
        # ...

        # Determine the method to use
        if method == 'numbalsoda':
            if sub_method == 'method1_ver_a':
                self.__solve_nbl('dop853', _rtol, _atol)
            elif sub_method == 'method1_ver_b':
                self.__solve_nbl('lsoda', _rtol, _atol)
            else:
                raise ValueError('Invalid sub-method specified for numbalsoda.')
        elif method == 'scipy':
            if sub_method == 'RK45':
                self.__solve_nbl('RK45', _rtol, _atol)
            elif sub_method == 'RK23':
                self.__solve_nbl('RK23', _rtol, _atol)
            elif sub_method == 'DOP853':
                self.__solve_nbl('DOP853', _rtol, _atol)
            elif sub_method == 'Radau':
                self.__solve_nbl('Radau', _rtol, _atol)
            elif sub_method == 'BDF':
                self.__solve_nbl('BDF', _rtol, _atol)
            elif sub_method == 'LSODA':
                self.__solve_nbl('LSODA', _rtol, _atol)
            else:
                raise ValueError('Invalid sub-method specified for scipy.')
        elif method == 'RK4':
            self.__solve_rk4()
        elif method == 'RK4':
            self.__solve_euler()
        else:
            raise ValueError('Invalid method specified.')