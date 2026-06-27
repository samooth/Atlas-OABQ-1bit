"""
Setup script for OABQ-1bit CUDA extensions.
Build: python setup.py install
"""

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

setup(
    name='oabq_cuda',
    version='0.10.0',
    author='Tomas Diaz',
    author_email='tomas@bsv.direct',
    description='CUDA kernels for OABQ-1bit quantization + PQ embeddings',
    ext_modules=[
        CUDAExtension(
            'oabq_cuda',
            sources=[
                'oabq/cuda_kernels.cu',
                'oabq/cuda_kernels_optimized.cu',
                'oabq/pq_cuda.cu',
            ],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': [
                    '-O3',
                    '--use_fast_math',
                    '-gencode', 'arch=compute_75,code=sm_75',
                    '-gencode', 'arch=compute_80,code=sm_80',
                    '-gencode', 'arch=compute_86,code=sm_86',
                    '-gencode', 'arch=compute_89,code=sm_89',
                    '-gencode', 'arch=compute_90,code=sm_90',
                    '--maxrregcount=64',
                ],
            },
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    },
    install_requires=['torch>=2.0.0', 'numpy>=1.24.0'],
)
