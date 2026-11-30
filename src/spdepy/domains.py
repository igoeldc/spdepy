import math

import numpy as np

from spdepy._validation import valid_real


class Interval:
    """Represents a 1D interval [left, right] in the real line."""

    def __init__(self, left: float, right: float):
        self._left = valid_real("left", left)
        self._right = valid_real("right", right)

        if (length := self.length) <= 0 or not math.isfinite(length):  # check if length is positive and finite
            raise ValueError(f"Invalid interval: length ({length}) must be positive and finite")

    @property
    def left(self) -> float:
        """Return the left endpoint of the interval."""
        return self._left

    @property
    def right(self) -> float:
        """Return the right endpoint of the interval."""
        return self._right

    @property
    def length(self) -> float:
        """Return the length of the interval."""
        return self.right - self.left

    @property
    def midpoint(self) -> float:
        """Return the midpoint of the interval."""
        return self.left + self.length / 2

    @property
    def dimension(self) -> int:
        """Return the dimension of the interval (always 1)."""
        return 1

    @property
    def bounds(self) -> tuple[float, float]:
        """Return the bounds of the interval as a tuple (left, right)."""
        return (self.left, self.right)

    def contains(self, x: float | np.ndarray) -> bool | np.bool_ | np.ndarray:
        """Check if x is within the interval."""
        return (self.left <= x) & (x <= self.right)

    def to_reference(self, x: float | np.ndarray) -> float | np.ndarray:
        """Map x from the interval [left, right] to the reference interval [0, pi]."""
        return (x - self.left) / self.length * np.pi

    def from_reference(self, x: float | np.ndarray) -> float | np.ndarray:
        """Map x from the reference interval [0, pi] to the interval [left, right]."""
        return self.left + (x / np.pi) * self.length
