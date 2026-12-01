"""Build the eFAST kernel without changing the reference algorithm."""

import os

from Cython.Build import cythonize
from setuptools import Extension, setup


# In particular, the SAE's unseen cells are -inf and ties are strict. Keep
# IEEE comparisons even when an external build environment sets fast-math.
strict_fp = ["/fp:strict"] if os.name == "nt" else ["-fno-fast-math", "-ffp-contract=off"]

setup(
    ext_modules=cythonize(
        [Extension(
            "esfo._efast_native",
            sources=["esfo/_efast_native.pyx"],
            extra_compile_args=strict_fp,
        )],
        build_dir="build/cython",
        compiler_directives={"language_level": 3},
    ),
)
