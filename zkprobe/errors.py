"""Shared exception types, and the one helper every verifier entry point uses to turn
"the prover handed me an object that is not a plain proof" into a rejection."""


class VerificationError(Exception):
    """Raised by any verifier when a proof or opening is rejected."""


def vcanon(obj, what="proof"):
    """Verifier entry points: ``zkprobe.canon.canon(obj)``, with CanonError turned into
    VerificationError.  The result is a deep copy made of exact builtin types, plain
    NumPy arrays and genuine classes of this package: every later read of it sees one
    fixed, honestly typed value (see zkprobe/canon.py)."""
    from .canon import canon, CanonError
    try:
        return canon(obj)
    except CanonError as exc:
        raise VerificationError("malformed %s: %s" % (what, exc)) from None


def vcanon_all(*objs, what="proof"):
    """vcanon of several objects at once (one shared size budget); returns a tuple."""
    from .canon import canon_all, CanonError
    try:
        return canon_all(*objs)
    except CanonError as exc:
        raise VerificationError("malformed %s: %s" % (what, exc)) from None
