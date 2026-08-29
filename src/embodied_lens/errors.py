"""Project-specific exceptions."""


class EmbodiedLensError(RuntimeError):
    """Base exception for all runtime failures."""


class SourceError(EmbodiedLensError):
    """A visual source could not be opened or read."""


class SourceExhausted(SourceError):
    """A finite visual source has no frames left."""


class SynchronizationError(EmbodiedLensError):
    """Frames do not satisfy the rig synchronization contract."""


class HealthCheckError(EmbodiedLensError):
    """A strict pipeline rejected an unhealthy observation."""


class AdapterError(EmbodiedLensError):
    """An observation could not be adapted to the requested contract."""
