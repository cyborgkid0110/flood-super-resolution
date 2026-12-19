class CompatibilityError(ValueError):
    pass


class ScaleMismatchError(CompatibilityError):
    pass


class DataPrepError(RuntimeError):
    pass


class UsageError(ValueError):
    pass


class UnknownNameError(KeyError):
    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""
