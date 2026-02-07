"""
Base class for all geometry validators.

Each validator checks for one specific type of error and returns
a list of finding dictionaries.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any
from parsers.wkt_parser import Geometry


class ValidationFinding:
    """
    Represents a single error/warning found during validation.

    Attributes:
        error_type (str): Category of the error (e.g., 'gap', 'duplicate').
        severity (str): 'HIGH', 'MEDIUM', or 'LOW'.
        geometry_ids (list): IDs of geometries involved.
        location (tuple): Approximate (x, y) location of the error.
        description (str): Human-readable description.
        details (dict): Additional structured data about the finding.
    """

    def __init__(
        self,
        error_type: str,
        severity: str,
        geometry_ids: List[int],
        location: tuple,
        description: str,
        details: Dict[str, Any] = None,
    ):
        self.error_type = error_type
        self.severity = severity
        self.geometry_ids = geometry_ids
        self.location = location
        self.description = description
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_type": self.error_type,
            "severity": self.severity,
            "geometry_ids": self.geometry_ids,
            "location": {"x": self.location[0], "y": self.location[1]},
            "description": self.description,
            "details": self.details,
        }

    def __repr__(self) -> str:
        return (
            f"[{self.severity}] {self.error_type}: {self.description} "
            f"(geom_ids={self.geometry_ids})"
        )


class BaseValidator(ABC):
    """Abstract base class for geometry validators."""

    name: str = "base"
    description: str = "Base validator"

    @abstractmethod
    def validate(self, geometries: List[Geometry]) -> List[ValidationFinding]:
        """
        Run validation on a list of geometries.

        Args:
            geometries: List of Geometry objects to validate.

        Returns:
            List of ValidationFinding objects describing detected errors.
        """
        pass
