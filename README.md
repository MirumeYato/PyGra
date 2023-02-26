# PyGra
Python Gravitation N-body simulation  
This is an object oriented software for N-body simulation with Docker supporting on Python. 

## Usage:
Users can run this soft as Python JupyterBook in Docker container using Vscode features or just install python 3 and libraries as usual. More information about how to do it with Docker can be found in article -- https://jessitron.com/2021/09/09/minimum-path-to-a-jupyter-notebook-in-vscode/

## Package structure:
`debug` - directory for debug scripts (where users  can check functionality and make speed tests)
- `acc_calc_lib.py` - is a library for calculation acceleration. There are few versions of this function.Prodactivity of them depends of your hardware. From speed test by acc_lib_test.py you can search with is better for you.  As default code of examples uses getAcc_numba. At the output dir you can find plots with speed test.
- `acc_lib_test.py` - python test for `lib/acc_calc_lib.py`
- `PE_test.py` - python test for potential energy calculations (similar to acc_lib_test.py). 
- `test_math_func.c` - C test for `lib/math_func.c`
- `plots_samples.ipynb` - This file consist of script examples for plots of energy, angular momentum and positions gif animation. There are no data initialization, so they wouldn't work as JupyterBook, but you can copy samples to your scripts.

`lib` - directory for any functionality using in code
- `parallel_calc_lib.py` - library with best optimazed functions for potential energy and acceleration calculations with pakage numba for parallelization.
- `G_lib.py` - main library with classes for gravity structures. The provide N-body simulation and helps to generate initial data.
- `lib_math_func.so` - is a compilled library of `math_func.c`
- `math_func.c` - is a library with a math functions writed on C for using it in code.

`output` - directory for your output data. By deafult here you also can find plots pictures from speed test for time simulation - `speed_test_time.png` (`speed_test_time_hstack.png` is similar, but with hstacking results) and for number of bodies - `speed_test_n_bodies.png`

`scripts` - here stored examples of using this package. This examples are jupyter notebooks with different N-body simulations
- `Common_example.ipynb` - some basic example of usage G_body class and its methods
- `Cluster_sim.ipynb` - example of creation of class G_cluster and some basic uasge of this class for N-body simulations and plots printing.

`.gitirnore`

`.devcontainer` - package installing instructions for vscode. You can ran package in docker conteiner inside vscode (read more https://jessitron.com/2021/09/09/minimum-path-to-a-jupyter-notebook-in-vscode/).

`Dockerfile` - instruction for Docker to create container with compiled package

`README.md`

