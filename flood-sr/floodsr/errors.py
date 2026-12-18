class CompatibilityError(ValueError):
    pass


class ScaleMismatchError(CompatibilityError):
    pass


class DataPrepError(RuntimeError):
    pass
