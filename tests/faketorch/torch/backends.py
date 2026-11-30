"""torch.backends stand-in."""


class _MPS:
    @staticmethod
    def is_available():
        return False

    @staticmethod
    def is_built():
        return False


mps = _MPS()
