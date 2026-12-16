"""Canonicalisation of proof objects at verifier entry points.

Verifiers in this prototype receive proofs and commitments as Python objects, not bytes.  An
object supplied by the prover can misreport itself: an int subclass whose arithmetic value differs
from what ``==`` or ``int()`` report, a list whose ``len()`` differs from what iteration yields, an
attribute that changes between two reads.  Checks written as ``int(com.queries) == 241`` followed
by a later use of ``com.queries`` are then meaningless.

``canon(obj)`` rebuilds ``obj`` as a deep copy made only of exact builtin types, NumPy arrays of a
few plain dtypes, and instances of classes defined in this package, and raises ``CanonError`` for
anything else.  A verifier that starts with ``proof = canon(proof)`` (and the same for every
commitment or message it is handed) gets the guarantee it would get from parsing bytes: every
later read sees one fixed, honest-typed value.

Rules
-----
* ``None``, ``bool``, ``int``, ``float``, ``str``, ``bytes``: exact type only (no subclasses).
* ``bytearray`` (exact) becomes ``bytes``.
* ``list``, ``tuple``, ``dict``: exact type only; rebuilt element by element; dict keys must be
  ``str``, ``int`` or ``bytes``.
* NumPy scalars of type ``uint64``, ``int64``, ``uint8``, ``bool_`` (exact type): kept as that type.
* ``numpy.ndarray`` (exact type, not a subclass, not an object array) of dtype uint64, int64, uint8
  or bool: copied to a fresh C-contiguous array that owns its data.
* An instance of a class C is accepted only if C is the very class object found under
  ``C.__module__`` / ``C.__qualname__`` in an imported module of this package (``zkprobe.*``);
  it is rebuilt with ``object.__new__`` and its fields are
  canonicalised (``__dict__`` and ``__slots__``; named tuples through their fields).
* Anything else (functions, CuPy arrays, generators, subclasses of builtins, foreign classes) is
  refused.  Depth is limited to 64, the total number of visited containers to ``max_nodes``.
"""
import sys

import numpy as np

__all__ = ["canon", "canon_all", "CanonError", "is_canonical_type"]


class CanonError(ValueError):
    """The object is not a plain, honestly typed proof object."""


_ARRAY_DTYPES = (np.dtype(np.uint64), np.dtype(np.int64), np.dtype(np.uint8), np.dtype(np.bool_))
_NP_SCALARS = (np.uint64, np.int64, np.uint8, np.bool_)
_PACKAGES = ("zkprobe",)
_MAX_DEPTH = 64


def _genuine_class(cls):
    """True iff cls is exactly the class registered under its own module and qualified name."""
    mod_name = type.__getattribute__(cls, "__module__")
    qual = type.__getattribute__(cls, "__qualname__")
    if type(mod_name) is not str or type(qual) is not str:
        return False
    if mod_name.split(".")[0] not in _PACKAGES or "<locals>" in qual:
        return False
    obj = sys.modules.get(mod_name)
    if obj is None:
        return False
    for part in qual.split("."):
        try:
            obj = vars(obj)[part]
        except (KeyError, TypeError):
            return False
    return obj is cls


def _slots(cls):
    names = []
    for klass in cls.__mro__:
        s = klass.__dict__.get("__slots__", ())
        if type(s) is str:
            s = (s,)
        for name in s:
            if name not in ("__dict__", "__weakref__"):
                names.append(name)
    return names


class _Budget:
    __slots__ = ("left",)

    def __init__(self, n):
        self.left = n

    def take(self, n=1):
        self.left -= n
        if self.left < 0:
            raise CanonError("object too large to canonicalise")


def _canon(obj, depth, budget):
    t = type(obj)
    if obj is None or t is bool or t is int or t is float or t is str or t is bytes:
        return obj
    if t is bytearray:
        return bytes(obj)
    if t in _NP_SCALARS:
        return t(int(obj))
    if depth > _MAX_DEPTH:
        raise CanonError("object nested too deeply")
    if t is np.ndarray:
        if obj.dtype not in _ARRAY_DTYPES:
            raise CanonError("array dtype %r not allowed in a proof" % (obj.dtype,))
        budget.take(1 + obj.size // 4096)
        return np.array(obj, dtype=obj.dtype, order="C", copy=True)
    if t is list:
        budget.take(1 + len(obj))
        return [_canon(v, depth + 1, budget) for v in obj]
    if t is tuple:
        budget.take(1 + len(obj))
        return tuple(_canon(v, depth + 1, budget) for v in obj)
    if t is dict:
        budget.take(1 + len(obj))
        out = {}
        for k, v in obj.items():
            if type(k) not in (str, int, bytes):
                raise CanonError("dict key of type %s not allowed in a proof" % type(k).__name__)
            out[k] = _canon(v, depth + 1, budget)
        return out
    if isinstance(obj, type) or not _genuine_class(t):
        raise CanonError("object of type %s.%s not allowed in a proof"
                         % (getattr(t, "__module__", "?"), getattr(t, "__qualname__", "?")))
    budget.take(1)
    if issubclass(t, tuple):                       # named tuple defined in this package
        vals = [_canon(tuple.__getitem__(obj, i), depth + 1, budget)
                for i in range(tuple.__len__(obj))]
        return tuple.__new__(t, vals)
    if issubclass(t, (int, float, str, bytes, list, dict, set, frozenset, np.ndarray, np.generic)):
        raise CanonError("subclass of a builtin (%s) not allowed in a proof" % t.__qualname__)
    new = object.__new__(t)
    try:
        d = object.__getattribute__(obj, "__dict__")
    except AttributeError:
        d = None
    if d is not None:
        if type(d) is not dict:
            raise CanonError("instance __dict__ is not a plain dict")
        for k, v in d.items():
            if type(k) is not str:
                raise CanonError("attribute name is not a str")
            object.__setattr__(new, k, _canon(v, depth + 1, budget))
    for name in _slots(t):
        try:
            v = object.__getattribute__(obj, name)
        except AttributeError:
            continue
        object.__setattr__(new, name, _canon(v, depth + 1, budget))
    return new


def canon(obj, max_nodes=50_000_000):
    """Deep copy of ``obj`` built from exact, honest types; raises CanonError otherwise."""
    try:
        return _canon(obj, 0, _Budget(max_nodes))
    except RecursionError:
        raise CanonError("object nested too deeply") from None


def canon_all(*objs, max_nodes=50_000_000):
    """canon() of several objects under one shared size budget; returns a tuple."""
    budget = _Budget(max_nodes)
    try:
        return tuple(_canon(o, 0, budget) for o in objs)
    except RecursionError:
        raise CanonError("object nested too deeply") from None


def is_canonical_type(obj):
    """True iff canon(obj) would succeed (convenience for tests)."""
    try:
        canon(obj)
        return True
    except CanonError:
        return False
