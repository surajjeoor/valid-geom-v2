"""
Short / Micro-Segment Detector

Detects linestrings that are suspiciously short — often artifacts from
generalization, digitization errors, or sliver geometries. These tiny
features can cause problems in cartographic rendering and routing.
"""

from typing import List
from parsers.wkt_parser import Geometry
from validators.base_validator import BaseValidator, ValidationFinding
import config


class ShortSegmentDetector(BaseValidator):
    """Detect linestrings below a minimum length threshold."""

    name = "short_segment_detector"
    description = "Detects suspiciously short linestrings (possible artifacts)"

    def __init__(self, min_length: float = None):
        self.min_length = min_length or config.MIN_SEGMENT_LENGTH

    def validate(self, geometries: List[Geometry]) -> List[ValidationFinding]:
        findings = []

        for geom in geometries:
            if geom.length < self.min_length:
                centroid_x = float(geom.coords[:, 0].mean())
                centroid_y = float(geom.coords[:, 1].mean())
                findings.append(
                    ValidationFinding(
                        error_type="short_segment",
                        severity=config.SEVERITY["short_segment"],
                        geometry_ids=[geom.id],
                        location=(centroid_x, centroid_y),
                        description=(
                            f"Geometry {geom.id} is very short "
                            f"(length={geom.length:.4f}, threshold={self.min_length})"
                        ),
                        details={
                            "length": round(geom.length, 6),
                            "num_vertices": geom.num_vertices,
                            "threshold": self.min_length,
                        },
                    )
                )

        return findings
