"""Custom exception types for the BEACON System."""

from __future__ import annotations


class BeaconError(Exception):
    """Base exception for the system."""


class ConfigurationError(BeaconError):
    """Configuration is invalid or missing."""


class CheckpointError(BeaconError):
    """A model checkpoint is unavailable or corrupt."""


class SlideIOError(BeaconError):
    """Failed to read a pathology slide."""


class TissueMaskError(BeaconError):
    """Tissue-mask generation failed or coverage is too low."""


class InferenceRuntimeError(BeaconError):
    """Runtime error during dense inference."""


class VisualizationError(BeaconError):
    """Dense Plot rendering failed."""


class ReportExportError(BeaconError):
    """Report export failed."""


def raise_if(condition: bool, exc: BeaconError) -> None:
    """Raise the exception when the condition is true."""
    if condition:
        raise exc
