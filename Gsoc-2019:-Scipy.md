# Scipy.fftpack
Features such as pre-planned transforms, multi-threading, support for long-double precision and GPU support that are provided by 3rd party fft implementations, such as [pyFFTW](https://github.com/pyFFTW/pyFFTW), [mkl-fft](https://github.com/IntelPython/mkl_fft), and  [CuPy](https://cupy.chainer.org/) do not exist in SciPy's fftpack. Although pyFFTW, mkl-fft and CuPy provide fftpack-compatible functions and it is possible to use pyFFTW to monkeypatch SciPy but it is preferable to have a backend interface that will provide a convenient way for users to have third party libraries perform the FFTs under the scipy.fftpack API. This page presents some short code snippets that will help in developing a new API for these backends. 

## pyFFTW
pyFFTW is a pythonic wrapper around [FFTW 3](https://www.fftw.org/), the speedy FFT library. It presents a unified interface for all the possible transforms that FFTW can perform.

### Features:

1) **Wisdom :**
When a particular transform has been created, distinguished by things like the data type, the shape, the stridings and the flags, FFTW keeps a record of the fastest way to compute such a transform in future. This is referred to as wisdom. When the program is completed, the wisdom that has been accumulated is forgotten.

2) **Multithreading :**
A shared-memory machine is one in which all CPUs can directly access the same main memory, and such machines are now common due to the ubiquity of multi-core CPUs. FFTW’s multi-threading support allows you to utilize these additional CPUs transparently from a single program.

3) **Byte Alignement and Contiguity :**
Correct byte alignment of the input array for optimal usage of vector instructions can lead to a substantial speedup. Along with this if input array is contiguous in memory it can create the fastest possible transform.

4) **long-double Precision :**
Internally, three precisions of FFT are supported in Pyfftw. These correspond to single precision floating point, double precision floating point and long double precision floating point, which correspond to numpy‘s float32, float64 and longdouble dtypes respectively.

## mkl_fft
The Intel Math Kernel Library (MKL) contains a collection of highly optimized numerical functions.  Among others, it provides implementations of Blas functions and Lapack functions for various linear algebra problems. Mkl_fft started as a part of Intel (R) Distribution for Python* optimizations to NumPy, and is now being released as a stand-alone package.

### Features:
Under the hood, NumPy and Scipy rely on highly optimized C and Fortran routines. Common Linux distributions that provide implementations for these routines want their softwares to run on as many hardware systems as possible and so are tuned for the general case. As a result the softwares used by NumPy and SciPy are tuned for the general case and may not be optimum for a specific case. So for a specific case like Intel CPU, Math Kernel Library can provide comparatively more optimized results

## Ideas for New API 
### 1) Creating new classes
New classes inside Scipy's  current fftpack can be created for using these backends. For example to use pyFFTW as backend a new class `pyfftw` will be present whose instance can be created with additional information (like planner_effort, no of threads, etc) and passed along with necessary information (like input array and shape) to any function in `scipy.fftpack`. Under the hood, the instance will be updated with the remaining information about the transform and pyFFTW's transformation builder functions will be called to take over the job. Benefit of such an implementation is that existing code on the user's side won't require much of a change to use these new backends.

Here is a code snippet representing this idea:
```python

from scipy.fftpack import fftn, pyfftw
import numpy as np

a = np.random.randn(2, 128, 64)
x = pyfftw.align(a, shape=(128, 64), dtype='complex128')
pyfftw_object = pyfftw(planner_effort='FFTW_MEASURE', threads=2, avoid_copy=True)
fft_array = fftn(x, shape=(32, 256), axes=(0,1), fft_object=pyfftw_object)
```
Alternatively an instance of `pyfftw` carrying all the required information to perform a transformation can be directly used to call any function defined in `pyfftw` without invoking any function in Scipy's fftpack.

```python           
pyfftw_object = pyfftw(a, shape=(32, 256), axes=(0,1),
                auto_align_input=True, auto_contiguous=True,
                flags='FFTW_MEASURE', threads=2, avoid_copy=False)
fft_array = pyfftw_object.fftn()

```
As can be seen from above example transformation creating functions of such a class won't accept any arguments. To 
get the value of arguments of backend functions, instance variables will be used. There will be instance variables  corresponding to every possible argument of backend function. If needed, user can change the value of these variables and/or set value of some variables which were initialized with default value during creation of instance. 

### 2) `set_backend` function:
A new function can be created in Scipy's fftpack which can accept the name of the backend to be used along with the value of all possible additional arguments that the functions of backbends have. Under the hood, a dictionary containing the backend name and value of additional arguments can be maintained. Every time a function defined in Scipy's fftpack is called this dictionary will be searched for the backend name and additional arguments after which the backend module can take over the job. All the arguments in this function will have default value of `None` with Scipy's fftpack set as default backend.

   This function can not only be used to change a backend but also be used to change/add value of arguments that are necessary to create the transform. 

Here is a code snippet representing this idea:
```python
from scipy import fftpack
import numpy as np
a = np.random.randn(2, 128, 64)
fftpack.set("pyFFTW", auto_align_input=True, auto_contiguous=True,
                flags='FFTW_MEASURE', threads=2, avoid_copy=False)
fft_array = fftpack.fftn(a, shape=(32, 256), axes=(0,1))
```

### 3) Creating a new namespace (`Scipy.afftack`)
Instead of changing Scipy's fftpack we can create an new and independent namespace for using third party fft implementations. An API similar to the one used by Scipy can be set up but with the additional arguments that are needed to use the new backend. Additional functionalities offered by the third party fft module can get their original API (or maybe a new API can be designed for them). The benefit of this idea is that Scipy's fftpack won't require any change.

Here is a code snippet representing this idea:

```python
from scipy.afftpack.pyfftw import *
import numpy as np

a = np.random.randn(2, 128, 64)
x = align(a, shape=(128, 64), dtype='complex128')
fft_array = fftn(a, shape=(32, 256), axes=(0,1),
                flags='FFTW_MEASURE', threads=2, avoid_copy=True)
```

### 4) Using Environment variables and command line arguments:
This can be a lot beneficial for the users using modules that rely on Scipy's fftpack. An Environment variable can be created by user containing the path of a user defined python script. This python script will be used to create an instance of third party FFT class that is defined in Scipy's fftpack (This is in reference to the idea of creating new classes). This instance can be accessed by Scipy's fftpack to get information about the backend to use and the additional information to use that backend (the additional arguments).

Here are some code snippets to better understand the idea:
- code in user created file to use new backend:

```python3
from scipy.fftpack import pyfftw
object = pyfftw(auto_align_input=True, auto_contiguous=True,
               planner_effort='FFTW_MEASURE', threads=2, avoid_copy=False)
```
- code to retrieve this object (A very basic code just to get the idea) :

```python3
import os
import sys

def get_object():

    fft_object = None
    path = os.environ.get("INSTANCE_PATH", None) # Assuming absolute path.
    if path != None:
        dir_name = os.path.dirname(path)
        file_name = os.path.basename(path)
        sys.path.insert(0, dir_name)
        import file_name
        fft_object = file_name.object

    return fft_object
```
- code to create the tranform using this object:

```python
import numpy as np
a = np.random.randn(2, 128, 64)
fft_array = fftn(a, shape=(32, 256), axes=(0,1), fft_object=get_object())
 
``` 
Alternately command line arguments can also be used to change the backend but then it will be difficult to get information about additional arguments from user. So using environment variable seems better here.

## Implementation plan for new API:
It is better to use all the above mentioned ideas because every idea has its own benefits besides it gives user the luxury to choose the method implementation of backend.

   For such an implementation a new namespace can be created that will not only contain new classes for each backend module but also contain the `set_backend` and `get_object` functions that can be called to create/find  the instances of these classes.
(Here creating a new instance using `set_backend` is suggested rather than maintaining a dictionary. This is done so that the ideas can be linked effectively. Although a dictionary can be maintained as a instance attribute to manage the value of arguments cleanly). When required the third party fftpack can imported automatically to change the backend (For example if additional argument like `fft_object` is passed or when a particular Environment variable is created containing path of a python script, then the third party fftpack can be imported which will include the classes and functions to implement the new backend) . Alternately third party fftpack can be used directly without any connections to Scipy's fftpack. One advantage of using a seprate namespace is that Scipy's fftpack won't require much of change. As suggested by Ralf instead of creating this namespace in Scipy it can be created in pyFFTW without much deviation from the current approach. 

   We can also implement the context manager to change the backend in a much more efficient way. At entry `set_backend` function can be called to create the instances for using the third party functions. At exit the cache can be cleared and all other changes can be reverted. As there will be multiple methods to set a backend, there is a scope of conflict. In such a scenario the latest defined method can be used to set the backend. 