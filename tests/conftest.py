from __future__ import annotations

import os


def _set_default_env(key: str, value: str) -> None:
    if not os.getenv(key):
        os.environ[key] = value


# Keep test runs memory-stable on large-core machines.
_set_default_env("OMP_NUM_THREADS", "1")
_set_default_env("OPENBLAS_NUM_THREADS", "1")
_set_default_env("MKL_NUM_THREADS", "1")
_set_default_env("VECLIB_MAXIMUM_THREADS", "1")
_set_default_env("NUMEXPR_NUM_THREADS", "1")

# Project-specific worker caps.
_set_default_env("NETXAI_MODEL_N_JOBS", "1")
_set_default_env("NETXAI_PERM_N_JOBS", "1")
