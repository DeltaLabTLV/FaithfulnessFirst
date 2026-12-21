"""Sequential recommenders — importing this package registers SASRec, BERT4Rec, GRU4Rec."""

from __future__ import annotations

from src.recommenders.sequential import bert4rec as _bert4rec  # noqa: F401
from src.recommenders.sequential import gru4rec as _gru4rec  # noqa: F401
from src.recommenders.sequential import sasrec as _sasrec  # noqa: F401
