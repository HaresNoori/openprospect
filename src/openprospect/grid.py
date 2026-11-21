"""Grid and Layer containers with basic validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EVIDENCE_STATES = ("verified", "reported", "assumed", "unknown")


@dataclass(frozen=True)
class Grid:
    """Regular raster grid geometry."""

    nrows: int
    ncols: int
    cellsize: float = 1.0
    origin: tuple = (0.0, 0.0)

    def __post_init__(self):
        if self.nrows < 2 or self.ncols < 2:
            raise ValueError("grid must be at least 2x2")
        if not self.cellsize > 0:
            raise ValueError("cellsize must be positive")

    @property
    def shape(self):
        return (self.nrows, self.ncols)

    @property
    def ncells(self):
        return self.nrows * self.ncols


@dataclass
class Layer:
    """A named 2D array with units and an evidence state.

    NaN marks cells outside the valid mask.
    """

    name: str
    data: np.ndarray
    units: str = ""
    evidence_state: str = "unknown"

    def __post_init__(self):
        self.data = np.asarray(self.data, dtype=float)
        if self.data.ndim != 2:
            raise ValueError(f"layer {self.name!r}: data must be 2D")
        if self.evidence_state not in EVIDENCE_STATES:
            raise ValueError(
                f"layer {self.name!r}: evidence_state must be one of {EVIDENCE_STATES}"
            )
        if np.isinf(self.data).any():
            raise ValueError(f"layer {self.name!r}: infinite values are not allowed")

    @property
    def shape(self):
        return self.data.shape

    @property
    def mask(self):
        """Boolean array, True where the cell is valid (finite)."""
        return np.isfinite(self.data)

    def check_grid(self, grid: Grid):
        if self.data.shape != grid.shape:
            raise ValueError(
                f"layer {self.name!r} shape {self.data.shape} != grid shape {grid.shape}"
            )
