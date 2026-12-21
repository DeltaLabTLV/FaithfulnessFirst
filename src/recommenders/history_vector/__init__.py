"""History-vector recommenders — importing this package registers MLP, VAE, NCF."""

from __future__ import annotations

from src.recommenders.history_vector import mlp as _mlp  # noqa: F401
from src.recommenders.history_vector import ncf as _ncf  # noqa: F401
from src.recommenders.history_vector import vae as _vae  # noqa: F401
