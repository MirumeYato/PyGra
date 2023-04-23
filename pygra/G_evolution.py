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
import os

import numpy as np
from typing import Type
from typing import Optional
import numpy.typing as npt

from tqdm import trange
from time import sleep
import h5py
import datetime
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

def file_naming(n_bodies: int = 0, max_kyr : float = 0, special_name : str = "") -> str:
    """
    Creates a unique file name for output files. 
    By default it will save data to path from 'G_evolution.directiry'
    with name shape gsim_{}b_{}kyr_D{} (if special_name = "").
    In else cases set your file name by this value

    Parameters:
    - special_name (str): An optional string to custom name creation.
    - n_bodies (int): Number of bodies ({}b)
    - max_kyr (float): Masximum time of simulation in [kyr] ({}kyr)
    (D{}) - date parameter

    Returns:
    - file_name (str): A string representing the unique file name.
    """
    # get the current date and time
    now = datetime.datetime.now()
    # create a unique file name
    if special_name != "" : file_name = special_name
    else: file_name = ('gsim_{}b_{:.2g}s_{}.h5'.format(n_bodies, max_kyr, now.strftime('%y%m%d_%H(%M)'))).replace('+', '')
    # print the file name
    return file_name

def save_data(file : str, mass : FloatArray, pos_t : FloatArray, vel_t : FloatArray, time : FloatArray) -> None:
    """
    Saves mass, position, and velocity data to an HDF5 file.

    Parameters:
    - file_name (str): The path+name of the file to be created.
    - mass (np.ndarray): A 1D NumPy array of mass values for each object.
    - pos_t (np.ndarray): A 3D NumPy array of position values for each object at each time step.
    - vel_t (np.ndarray): A 3D NumPy array of velocity values for each object at each time step.
    """
    # Get number of time steps and number of bodies
    N, n, k = pos_t.shape
    # debug: print(N,n,k)
    with h5py.File(file, 'w') as f:
        # create a group for the positions
        pos_group = f.create_group('positions')
        # create a dataset for the positions
        pos_dataset = pos_group.create_dataset('data', shape = (N, n, 3), 
                dtype = np.float64, compression = 'gzip', compression_opts = 9)
        # write the positions to the dataset
        pos_dataset[:] = pos_t

        # create a group for the velocities
        vel_group = f.create_group('velocities')
        # create a dataset for the velocities
        vel_dataset = vel_group.create_dataset('data', shape = (N, n, 3), 
                dtype = np.float64, compression = 'gzip', compression_opts = 9)
        # write the velocities to the dataset
        vel_dataset[:] = vel_t

        # create a group for the masses
        mass_group = f.create_group('masses')
        # create a dataset for the masses
        mass_dataset = mass_group.create_dataset('data', shape = (n, 1),  
                dtype = np.float64, compression = 'gzip', compression_opts = 9)
        # write the masses to the dataset
        mass_dataset[:] = mass

        # create a group for the masses
        time_group = f.create_group('time')
        # create a dataset for the masses
        time_dataset = time_group.create_dataset('data', shape = (N),  
                dtype = np.float64, compression = 'gzip', compression_opts = 9)
        # write the masses to the dataset
        time_dataset[:] = time
        print ("Debug: Data saved in " + file + " successfully")
        pass

def get_data(file, first_item : Optional[int] = None, 
             last_item : Optional[int] = None, step : Optional[int] = None) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """
    Open the HDF5 file with mass, position, and velocity data.

    Parameters:
    - file_name (str): The path+name of the file to be created.
    - mass (np.ndarray): A 1D NumPy array of mass values for each object.
    - pos_t (np.ndarray): A 3D NumPy array of position values for each object at each time step.
    - vel_t (np.ndarray): A 3D NumPy array of velocity values for each object at each time step.
    - step (int): If file is too big, than recommended to skip some data
    - step (int): If file is too big, than recommended to skip some data
    """
    # open the HDF5 file
    with h5py.File(file, 'r') as f:
        # read the positions dataset
        positions_array : FloatArray = f['positions/data'][first_item:last_item:step, :, :] # type: ignore
        # read the velocities dataset
        velocities_array : FloatArray = f['velocities/data'][first_item:last_item:step, :, :] # type: ignore
        # read the masses dataset
        mass_array : FloatArray = f['masses/data'][:] # type: ignore
        # read the time dataset
        time_array : FloatArray = f['time/data'][first_item:last_item:step] # type: ignore
    return mass_array, positions_array, velocities_array, time_array

class G_evolution(G_bodies):
    def __init__(self, objects : G_bodies, time_arr : FloatArray = np.empty(0, dtype = np.float64), 
                 directory : str = "../output/__run_0/") -> None:
        self.__evolution_moments : FloatArray = time_arr
        self.mass : FloatArray = objects.mass
        self.__pos : FloatArray = objects.pos
        self.__vel : FloatArray = objects.vel
        self.__directory : str = directory
        for i in range(100):
            try:
                os.makedirs(self.__directory)
                print("Directory created successfully! (path is "+self.__directory+")")
                break
            except OSError as error:
                self.__directory = "../output/__run_"+str(i)+"/"
                if i == 99: print(f"Directory creation failed: {error}")
        self.__file : str = file_naming(n_bodies = self.mass.shape[0], max_kyr = self.__evolution_moments[-1])
        super().__init__(self.mass, self.__pos, self.__vel)
        self.__G, self.__softening = self.get_G(), self.get_softening()
        pass
    
    def debug_print(self) -> None:
        super().debug_print()
        print(f'evolution moments is {self.__evolution_moments}')
        print(f'N_time {self.__evolution_moments.shape[0]}')
        print(f'file name and path is {self.__directory + self.__file}')
        pass

    def __len__(self) -> tuple[int, int]:
        """ Returns (Number of evolution moments, number of bodies) """
        return (self.__evolution_moments.shape[0], self.mass.shape[0])

    def update_file_name(self, number : int = 0, final_time : float = 0, custom_name : str = "") -> None:
        """ update file name """
        if custom_name == "": self.__file = file_naming(special_name = custom_name)
        else :
            if not final_time: final_time = self.__evolution_moments[-1]
            if not number: number = self.mass.shape[0]
            self.__file = file_naming(n_bodies = number, max_kyr = final_time)
        pass

    def get_file(self) -> str:
        """ Returns file name and path """
        return self.__directory + self.__file

    def set_time_range(self, time_arr : FloatArray) -> None:
        """
        Set massive of compiling time. 
        It are moments that will be actually calculated (gives impact on accuracy) 
        """
        self.__evolution_moments = time_arr
        self.update_file_name(final_time = self.__evolution_moments[-1])
        pass

    def solve_nbl(self, method : str = 'dop853', 
                  _rtol: float = float(1e-15), _atol: float = float(1e-15)) -> tuple[FloatArray, FloatArray]:
        """ 
        Predict or simulate positions and velocities at times in 'evolution_moments'. 
        Recommended to use 'solve' method for simulation, as it well integrated at class.
        This method returns only positions and velocities as arrays.
               ...
        """
        return g_solver_nbl(method, self.mass, self.__pos, self.__vel, self.__evolution_moments, self.__G, 
                            self.__softening, _rtol, _atol)
    
    def solve_scipy(self, method : str = '', 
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
        max_dt = np.max(self.__evolution_moments[1:] - self.__evolution_moments[:-1])
        return g_solver_scp(method, self.mass, self.__pos, self.__vel, self.__evolution_moments, max_dt,
                             self.__G, self.__softening, _rtol, _atol)
    
    def solve_rk4(self) -> tuple[FloatArray, FloatArray]:
        """ 
        Predict or simulate positions and velocities at times in 'evolution_moments'. 
        Recommended to use 'solve' method for simulation, as it well integrated at class.
        This method returns only positions and velocities as arrays.
               ...
        """
        return g_solver_nbrk(self.mass, self.__pos, self.__vel, self.__evolution_moments, self.__G, self.__softening)
    
    def solve_euler(self) -> tuple[FloatArray, FloatArray]:
        """ 
        Predict or simulate positions and velocities at times in 'evolution_moments'. 
        Recommended to use 'solve' method for simulation, as it well integrated at class.
        This method returns only positions and velocities as arrays.
               ...
        """
        return g_solver_nbe(self.mass, self.__pos, self.__vel, self.__evolution_moments, self.__G, self.__softening)        

    def solve(self, method : str = 'numbalsoda', sub_method = None,  
              _rtol: float = float(1e-15), _atol: float = float(1e-15)) -> None:
        """
        Solves N-body issue using the specified method, or a default method (numbalsoda dop853) if none is provided.
        
        Args:
        equation (str): The equation to solve.
        method (str, optional): The method to use for solving the equation. If None, a default method will be used.
        
        Returns:
        The solution to the equation.
        """
        # Determine the method to use
        if method == 'numbalsoda':
            if sub_method == 'dop853' or sub_method == None:
                pos_t, vel_t = self.solve_nbl('dop853', _rtol, _atol)
            elif sub_method == 'lsoda':
                pos_t, vel_t = self.solve_nbl('lsoda', _rtol, _atol)
            else:
                raise ValueError('Invalid sub-method specified for numbalsoda.')
        elif method == 'scipy':
            if sub_method == 'RK45':
                sol = self.solve_scipy('RK45', _rtol, _atol)
            elif sub_method == 'RK23':
                sol = self.solve_scipy('RK23', _rtol, _atol)
            elif sub_method == 'DOP853':
                sol = self.solve_scipy('DOP853', _rtol, _atol)
            elif sub_method == 'Radau':
                sol = self.solve_scipy('Radau', _rtol, _atol)
            elif sub_method == 'BDF':
                sol = self.solve_scipy('BDF', _rtol, _atol)
            elif sub_method == 'LSODA':
                sol = self.solve_scipy('LSODA', _rtol, _atol)
            else:
                raise ValueError('Invalid sub-method specified for scipy.')
            self.set_time_range(sol.t)
            pos_t, vel_t = (
                sol.y[3 * self.__len__()[1]:].T.reshape((self.__len__()[0], self.__len__()[1], 3)), 
                sol.y[:3 * self.__len__()[1]].T.reshape((self.__len__()[0], self.__len__()[1], 3)))
        elif method == 'RK4':
            pos_t, vel_t = self.solve_rk4()
        elif method == 'Euler':
            pos_t, vel_t = self.solve_euler()
        else:
            raise ValueError('Invalid method specified.')
        save_data(self.__directory + self.__file, self.mass, pos_t, vel_t, self.__evolution_moments)
        # create a new HDF5 file
        pass