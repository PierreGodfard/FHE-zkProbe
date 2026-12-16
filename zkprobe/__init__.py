"""zkprobe: proofs that an LWE-encrypted linear probe was evaluated on the
true (virtual) activations of a private model run."""
from .errors import VerificationError  # noqa: F401
from .field import P, xp_of  # noqa: F401
