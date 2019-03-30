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
Under the hood, NumPy and Scipy rely on highly optimized C and Fortran routines. This includes a set of standardized libraries known as BLAS and LAPACK. BLAS and LAPACK are really just a standardized interface to a number of matrix routines and there are many implementations of BLAS and LAPACK available for free as well as commercially. ATLAS (Automatically Tuned Linear Algebra Software) is the default BLAS implementation used by most Linux distributions. Common Linux distributions want their softwares to run on as many hardware systems as possible and so are tuned for the general case. As a result, the default versions of ATLAS (and therefore NumPy and SciPy) that ship with these distro’s are tuned for the general case and may not be optimum for a specific case. So for a specific case like Intel CPU, Math Kernel Library can provide comparatively more optimized results.

## Ideas for New API 
### 1) Creating new classes
New classes inside Scipy's  current fftpack can be created for using these backends. For example to use pyFFTW as backend a new class `pyfftw` will be present whose instance can be created with additional information (like planner_effort, no of threads, etc) and passed along with necessary information (like input array and shape) to any function in `scipy.fftpack`. Under the hood, the instance will be updated with the remaining information about the transform and pyFFTW's transformation builder functions will be called to take over the job. To create an instance of `pyfftw` additional information like planner effort and number of threads will be needed. Benefit of such an implementation is that existing code on the user's side won't require much of a change to use these new backends.

Here is a code snippet representing this idea:
```python

from scipy.fftpack import fftn, pyfftw
import numpy as np

a = np.random.randn(2, 128, 64)
x = pyfftw.align(a, shape=(128, 64), dtype='complex128')
pyfftw_object = pyfftw(planner_effort='FFTW_MEASURE', threads=2, avoid_copy=True)
fft_array = fftn(x, shape=(32, 256), axes=(0,1), fft_object=pyfftw_object)
```
Alternatively an object of `pyfftw` carrying all the required information to perform a transformation can be directly used to call `function_name()`.

```python           
pyfftw_object = pyfftw(a, shape=(32, 256), axes=(0,1),
                auto_align_input=True, auto_contiguous=True,
                flags='FFTW_MEASURE', threads=2, avoid_copy=False)
fft_array = pyfftw_object.fftn()
```
### 2) `set_backend` function (`def set_backend(name)`)
### 3) context manager(`with pyfftw`)
### 4) creating new namespaces (Scipy.3pfftpack)

Code snippets:

```python
from scipy.fftpack import mkl_fft, fftn
import numpy as np

a = np.random.randn(2, 128, 64)
mkl_object = mkl_fft()
fft_array = fftn(a, shape=(128,64), axes=(0,1), fft_object=mkl_object)
```
If `fft_object` is set as `None` it will use Scipy's fftpack for the transform.