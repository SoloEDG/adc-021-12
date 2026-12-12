"""Logical training-array payload metering.

The task budgets cross-process numeric payload by the actual numeric type and
element count of every ndarray a sender puts on a connection; repeated sends
count every time.  This walker implements exactly that metric (``itemsize *
size`` per ndarray), independently of pickle framing or control envelopes.
"""
import numpy as np


def array_nbytes(obj):
    """Sum ``dtype.itemsize * size`` over every ndarray nested in ``obj``."""
    if isinstance(obj, np.ndarray):
        return int(obj.dtype.itemsize) * int(obj.size)
    if isinstance(obj, dict):
        total = 0
        for value in obj.values():
            total += array_nbytes(value)
        return total
    if isinstance(obj, (list, tuple, set, frozenset)):
        total = 0
        for value in obj:
            total += array_nbytes(value)
        return total
    # Dataclasses / plain objects may carry array fields (e.g. Pair stores
    # tuples of Python floats, which contribute no ndarray bytes).
    if hasattr(obj, '__dict__'):
        total = 0
        for value in vars(obj).values():
            total += array_nbytes(value)
        return total
    return 0


class PhaseMeter:
    """Accumulates logical array bytes per protocol phase at one sender."""

    def __init__(self):
        self.by_phase = {}
        self.array_count = 0

    def count(self, phase, payload):
        nbytes = array_nbytes(payload)
        self.by_phase[phase] = self.by_phase.get(phase, 0) + nbytes
        if nbytes:
            self.array_count += 1
        return nbytes

    def as_dict(self):
        return dict(self.by_phase)
