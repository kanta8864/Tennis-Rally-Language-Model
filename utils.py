import torch


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_sequence(first: str, second: str) -> str:
    """
    Return the rally sequence that represents the completed point.

    If the second serve column is non-empty (not NAN), the first serve was a fault and
    the second serve column holds the actual rally.  Otherwise the first serve
    column is the complete sequence.
    """
    return second.strip() if second.strip() else first.strip()


POINT_ENDINGS = {".", "*", "#"}


def has_point_ending(sequence: str) -> bool:
    """Return True if the sequence ends with a recognised point-ending symbol."""
    return bool(sequence) and sequence[-1] in POINT_ENDINGS
