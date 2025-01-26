import os
import sys
import timeit

import numpy as np
from matplotlib import pyplot as plt
from tqdm import trange

#===============================#
# Get the directory where the script is located
PATH = os.path.dirname(os.path.abspath(__file__))
# Get the directory above the current directory
PATH = os.path.abspath(os.path.join(PATH, '..'))
# adding PATH to the system paths
sys.path.insert(0, PATH)
#===============================#

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, PARENT_DIR)

from debug.acc_calc_lib import (
    get_acc_classic,
    get_acc_opt,
    get_acc_numba,
    get_acc_nb_sym,
    get_acc_nb_sym_opt,
    get_acc_torch,
    get_acc_torch2,
    get_acc_numba_gpu
)

import gc, torch

def speed_test_nb(acc_function, n_bodies, n_time, n_attempts, mode):
    """
    Measure the average runtime for an N-body acceleration calculation function.

    Parameters
    ----------
    acc_function : callable
        One of the functions to calculate accelerations:
        {get_acc_classic, get_acc_opt, get_acc_numba, get_acc_nb_sym, get_acc_nb_sym_opt, 
        get_acc_torch}.
    n_bodies : int
        Number of bodies (particles) in the simulation.
    n_time : int
        Number of time steps to run inside the measurement loop.
    n_attempts : int
        Number of repeated attempts to measure time for averaging.
    mode : {'std', 'opt', 'nb'}
        Helper flag that indicates which function signature we are using:
        - "std" uses (pos, mass, G, softening)
        - "opt" or "nb" use (pos, mass.T[0], G, softening)

    Returns
    -------
    np.ndarray
        A 1D array with two elements:
        [0] - The average runtime over `n_attempts`.
        [1] - Half of the range (max - min) of runtimes (useful as an error bar).
    """
    G = np.float64(1.0)
    softening = np.float64(0.1)
    times = np.empty(n_attempts, dtype=np.float128)

    for i in range(n_attempts):
        pos = np.random.rand(n_bodies, 3)
        mass = np.random.rand(n_bodies, 1)

        # Run the function repeatedly for n_time steps
        if mode in ("nb", "opt"):
            start_time = timeit.default_timer()
            for _ in trange(n_time, leave=False):
                ax, ay, az = acc_function(pos, mass.T[0], G, softening)
            end_time = timeit.default_timer()
        elif mode == "torch":
            try :
                pos_t = torch.tensor(pos, dtype=torch.float64, device='cuda')
                mass_t = torch.tensor(mass.T[0], dtype=torch.float64, device='cuda')

                start_time = timeit.default_timer()
                for _ in trange(n_time, leave=False):
                    acc_function(pos_t, mass_t, G, softening)
                end_time = timeit.default_timer()
            except RuntimeError as e:
                print(f'Error in speed test occured: {e}')
                pos_t_detached = pos_t.detach()
                mass_t_detached = mass_t.detach()
                return pos_t_detached, mass_t_detached
            finally:
                gc.collect()
                torch.cuda.empty_cache()
        else:
            start_time = timeit.default_timer()
            for _ in trange(n_time, leave=False):
                acc = acc_function(pos, mass, G, softening)
            end_time = timeit.default_timer()

        times[i] = end_time - start_time

    avg_time = np.sum(times) / n_attempts
    half_range = (np.max(times) - np.min(times)) / 2

    # You can uncommet lines lower if you want to check reuslts correction 
    # but it will affect on speed test time
    # acc = 0
    # if mode == "nb":    acc = np.hstack((ax.reshape(n, 1), ay.reshape(n, 1), az.reshape(n, 1)))
    # elif mode == "opt": acc = np.hstack((ax, ay, az))
    return avg_time, half_range #, acc

if __name__ == "__main__":  
    """
    This script measures and compares runtimes of different N-body 
    acceleration calculation functions. It also generates two plots:

    1) speed_test_time.png  -- average time vs. number of time steps (N fixed).
    2) speed_test_n_bodies.png -- average time vs. number of bodies (time steps fixed).
    """
    # -------------------------
    # Initial quick comparisons
    # -------------------------

    n = 400
    n_time = 100
    G = 1.0
    softening = 0.1
    num_test = 5

    pos = np.random.rand(n, 3)
    mass = np.random.rand(n, 1)

    # Calculate acceleration using get_acc_classic
    start_time = timeit.default_timer()
    for _ in trange(n_time, desc="get_acc_classic"):
        a_std = get_acc_classic(pos, mass, G, softening)
    end_time = timeit.default_timer()
    print("Time for get_acc_classic:", end_time - start_time, "seconds")

    # Calculate acceleration using get_acc_opt
    start_time = timeit.default_timer()
    for _ in trange(n_time, desc="get_acc_opt"):
        ax_opt, ay_opt, az_opt = get_acc_opt(pos, mass.T[0], G, softening)
    end_time = timeit.default_timer()
    print("Time for get_acc_opt:", end_time - start_time, "seconds")
    a_opt = np.hstack((ax_opt, ay_opt, az_opt))

    # Calculate acceleration using get_acc_numba
    start_time = timeit.default_timer()
    for _ in trange(n_time, desc="get_acc_numba"):
        ax_nb, ay_nb, az_nb = get_acc_numba(pos, mass.T[0], G, softening)
    end_time = timeit.default_timer()
    print("Time for get_acc_numba:", end_time - start_time, "seconds")
    a_nb = np.hstack((ax_nb.reshape(n, 1), ay_nb.reshape(n, 1), az_nb.reshape(n, 1)))

    # Calculate acceleration using get_acc_nb_sym
    start_time = timeit.default_timer()
    for _ in trange(n_time, desc="get_acc_nb_sym"):
        ax_nb_sym, ay_nb_sym, az_nb_sym = get_acc_nb_sym(pos, mass.T[0], G, softening)
    end_time = timeit.default_timer()
    print("Time for get_acc_nb_sym:", end_time - start_time, "seconds")
    a_nb_sym = np.hstack((ax_nb_sym.reshape(n, 1),
                          ay_nb_sym.reshape(n, 1),
                          az_nb_sym.reshape(n, 1)))

    # Calculate acceleration using get_acc_nb_sym_opt
    start_time = timeit.default_timer()
    for _ in trange(n_time, desc="get_acc_nb_sym_opt"):
        ax_nb_sym_opt, ay_nb_sym_opt, az_nb_sym_opt = get_acc_nb_sym_opt(pos, mass.T[0], G, softening)
    end_time = timeit.default_timer()
    print("Time for get_acc_nb_sym_opt:", end_time - start_time, "seconds")
    a_nb_sym_opt = np.hstack((ax_nb_sym_opt.reshape(n, 1),
                              ay_nb_sym_opt.reshape(n, 1),
                              az_nb_sym_opt.reshape(n, 1)))

    # GPU TEST
    try :
        pos_t = torch.tensor(pos, dtype=torch.float64, device='cuda')
        mass_t = torch.tensor(mass.T[0], dtype=torch.float64, device='cuda')
        # torch_std
        start_time = timeit.default_timer()
        for _ in trange(n_time, desc="get_acc_torch"):
            ax_t, ay_t, az_t = get_acc_torch(pos_t, mass_t, G, softening)
        end_time = timeit.default_timer()

        ax_cpu = ax_t.cpu().numpy()
        ay_cpu = ay_t.cpu().numpy()
        az_cpu = az_t.cpu().numpy()
        print("Time for get_acc_torch:", end_time - start_time, "seconds")
        a_torch = np.hstack((ax_cpu.reshape(n, 1), ay_cpu.reshape(n, 1), az_cpu.reshape(n, 1)))

        # torch_opt
        start_time = timeit.default_timer()
        for _ in trange(n_time, desc="get_acc_torch2"):
            ax_t, ay_t, az_t = get_acc_torch2(pos_t, mass_t, G, softening)
        end_time = timeit.default_timer()

        ax_cpu = ax_t.cpu().numpy()
        ay_cpu = ay_t.cpu().numpy()
        az_cpu = az_t.cpu().numpy()
        print("Time for get_acc_torch2:", end_time - start_time, "seconds")
        a_torch2 = np.hstack((ax_cpu.reshape(n, 1), ay_cpu.reshape(n, 1), az_cpu.reshape(n, 1)))

    except RuntimeError as e:
        print(f'Error in pre-assert (calculation) test: {e}')
        pos_t_detached = pos_t.detach()
        mass_t_detached = mass_t.detach()
    finally:
        gc.collect()
        torch.cuda.empty_cache()

    # -------------------------------------------------------
    # Check correctness (all methods should match getAcc_std)
    # -------------------------------------------------------
    assert np.allclose(a_std, a_opt), "Mismatch between a_std and a_opt"
    assert np.allclose(a_std, a_nb), "Mismatch between a_std and a_nb"
    assert np.allclose(a_std, a_nb_sym), "Mismatch between a_std and a_nb_sym"
    assert np.allclose(a_std, a_nb_sym_opt), "Mismatch between a_std and a_nb_sym_opt"
    assert np.allclose(a_std, a_torch), "Mismatch between a_std and a_torch"
    assert np.allclose(a_std, a_torch2), "Mismatch between a_std and a_torch2"

    # -------------------------------------------------------
    # Generate plots for speed tests
    # -------------------------------------------------------
    # 1) Time vs. number of time steps, for fixed N=n (400)
    #    (We vary the time steps t_arr and t_arr2, and measure average runtime.)

    t_arr = np.arange(1, 1002, 500)     # smaller range for getAcc_std
    t_arr2 = np.arange(1, 5002, 500)    # extended range for optimized versions

    # These will each return [avg_time, half_range] from speed_test_nb.
    x_arr1 = np.array([speed_test_nb(get_acc_classic,    n, i, num_test, "std") for i in t_arr])
    x_arr2 = np.array([speed_test_nb(get_acc_opt,        n, i, num_test, "opt") for i in t_arr2[:5]])
    x_arr3 = np.array([speed_test_nb(get_acc_numba,      n, i, num_test, "nb")  for i in t_arr2])
    x_arr4 = np.array([speed_test_nb(get_acc_nb_sym,     n, i, num_test, "nb")  for i in t_arr2])
    x_arr5 = np.array([speed_test_nb(get_acc_nb_sym_opt, n, i, num_test, "nb")  for i in t_arr2])
    x_arr6 = np.array([speed_test_nb(get_acc_torch,      n, i, num_test, "torch")  for i in t_arr2])
    x_arr7 = np.array([speed_test_nb(get_acc_torch2,     n, i, num_test, "torch")  for i in t_arr2])
    # x_arr8 = np.array([speed_test_nb(get_acc_numba_gpu,  n, i, num_test, "nb")  for i in t_arr2])

    plt.plot(t_arr,  x_arr1.T[0], label="std")
    plt.plot(t_arr2[:5], x_arr2.T[0], label="opt")
    plt.plot(t_arr2, x_arr3.T[0], label="numba")
    plt.plot(t_arr2, x_arr4.T[0], label="nb_sym")
    plt.plot(t_arr2, x_arr5.T[0], label="nb_sym_opt")
    plt.plot(t_arr2, x_arr6.T[0], label="torch")
    plt.plot(t_arr2, x_arr7.T[0], label="torch_opt")
    # plt.plot(t_arr2, x_arr8.T[0], label="cuda")
    plt.xlabel("Number of time steps")
    plt.ylabel("Average runtime (s)")
    plt.legend(loc='lower right')
    plt.title(f"Speed Test vs. Number of Time Steps (N = {n})")
    plt.savefig('../output/speed_test_time.png')
    # plt.show()

    # 2) Time vs. number of bodies, for 1 time step
    #    (We vary n_arr and measure average runtime for a single step.)

    n_arr = np.append(np.arange(2, 5003, 500), np.array([7500, 10000, 15000]))

    # It will take some time
    x_arr1 = np.array([speed_test_nb(get_acc_classic,    i, 1, num_test, "std") for i in n_arr[:-2]])
    x_arr2 = np.array([speed_test_nb(get_acc_opt,        i, 1, num_test, "opt") for i in n_arr[:-2]])
    x_arr3 = np.array([speed_test_nb(get_acc_numba,      i, 1, num_test, "nb")  for i in n_arr])
    x_arr4 = np.array([speed_test_nb(get_acc_nb_sym,     i, 1, num_test, "nb")  for i in n_arr[:-1]])
    x_arr5 = np.array([speed_test_nb(get_acc_nb_sym_opt, i, 1, num_test, "nb")  for i in n_arr[:-1]])
    x_arr6 = np.array([speed_test_nb(get_acc_torch,      i, 1, num_test, "nb")  for i in n_arr[:-5]])
    x_arr6 = np.array([speed_test_nb(get_acc_torch,      i, 1, num_test, "nb")  for i in n_arr[:-1]])
    # x_arr7 = np.array([speed_test_nb(get_acc_numba_gpu,      i, 1, num_test, "nb")  for i in n_arr])

    # print('\nshape:', x_arr3.shape, '\nmeaning\n', x_arr3, '\n')
    # print('\ntrans:', x_arr3.T[0], '\n')

    plt.plot(n_arr[:-2], x_arr1.T[0], label="std")
    plt.plot(n_arr[:-2], x_arr2.T[0], label="opt")
    plt.plot(n_arr,      x_arr3.T[0], label="numba")
    plt.plot(n_arr[:-1], x_arr4.T[0], label="nb_sym")
    plt.plot(n_arr[:-1], x_arr5.T[0], label="nb_sym_opt")
    plt.plot(n_arr[:-5], x_arr6.T[0], label="torch")
    plt.plot(n_arr[:-1], x_arr7.T[0], label="torch_opt")
    # plt.plot(n_arr, x2_arr8.T[0], label="cuda")
    plt.xlabel("Number of bodies (N)")
    plt.ylabel("Average runtime (s)")
    plt.legend(loc='upper left')
    plt.title("Speed Test vs. Number of Bodies (1 step)")
    plt.savefig('../output/speed_test_n_bodies.png')
    # plt.show()