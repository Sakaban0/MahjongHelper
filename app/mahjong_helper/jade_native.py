"""Optional CPU kernels for Windows x64. Keep all allocation in NumPy."""
import ctypes
import os
from pathlib import Path

import numpy as np


def _load():
    if os.name != 'nt' or os.environ.get('MAHJONG_DISABLE_NATIVE') == '1':
        return None
    try:
        dll = ctypes.CDLL(str(Path(__file__).resolve().with_name('jade_cpu.dll')))
        ptr = ctypes.c_void_p
        dll.jade_ink_v1.argtypes = (ptr,ptr,ctypes.c_int)
        dll.jade_faces_v1.argtypes = (ptr,ptr,ptr,ctypes.c_int)
        dll.jade_ink_v1.restype = dll.jade_faces_v1.restype = None
        return dll
    except (OSError,AttributeError):
        return None


lib = _load()


def ink(patch):
    if patch.dtype != np.uint8 or patch.ndim != 3 or patch.shape[2] != 3 or patch.size > 2**31-1:
        raise ValueError('Expected BGR uint8 pixels')
    data = np.ascontiguousarray(patch)
    result = np.empty(data.shape,np.float32)
    lib.jade_ink_v1(data.ctypes.data,result.ctypes.data,data.size//3)
    return result


def analyze(faces, pigment=False):
    if faces.dtype != np.uint8 or faces.ndim != 4 or faces.shape[1:] != (50,40,3) or len(faces)>2**31-1:
        raise ValueError('Expected 50x40 BGR uint8 faces')
    data = np.ascontiguousarray(faces)
    flags = np.empty(len(data),np.bool_)
    inks = np.empty((len(data),40,32,3),np.float32) if pigment else None
    lib.jade_faces_v1(data.ctypes.data,flags.ctypes.data,
                      inks.ctypes.data if pigment else None,len(data))
    return flags,inks
