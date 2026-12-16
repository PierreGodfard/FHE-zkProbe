"""Evaluation claims passed between sub-protocols."""
from dataclasses import dataclass

import numpy as np

from .field import to_np


@dataclass
class EvalClaim:
    """Claim that the MLE of the polynomial ``poly_id`` evaluates to ``value``
    at ``point`` (E[k] array, variable 0 = least significant index bit)."""
    poly_id: str
    point: object   # E[k]  (uint64 array of shape [k, 2])
    value: object   # E scalar (uint64 array of shape [2])

    def to_bytes(self):
        pid = self.poly_id.encode()
        pt = np.ascontiguousarray(to_np(self.point)).astype("<u8")
        val = np.ascontiguousarray(to_np(self.value)).astype("<u8")
        return (len(pid).to_bytes(4, "little") + pid
                + int(pt.shape[0]).to_bytes(4, "little") + pt.tobytes() + val.tobytes())
