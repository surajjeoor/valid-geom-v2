"""
WKT (Well-Known Text) parser for LINESTRING geometries.

Parses a .wkt file where each logical record is a LINESTRING(...) that may
span multiple lines due to whitespace/indentation formatting.
"""

import re
import numpy as np
from typing import List, Tuple, Optional


class Geometry:
    """
    Represents a single LINESTRING geometry with computed properties.

    Attributes:
        id (int): Unique identifier for this geometry.
        coords (np.ndarray): Nx2 array of (x, y) coordinates.
        geom_type (str): Always 'LINESTRING' for this dataset.
    """

    def __init__(self, geom_id: int, coords: np.ndarray, geom_type: str = "LINESTRING"):
        self.id = geom_id
        self.coords = coords
        self.geom_type = geom_type

        # Pre-compute commonly used properties
        self._length: Optional[float] = None
        self._segment_lengths: Optional[np.ndarray] = None

    @property
    def num_vertices(self) -> int:
        return len(self.coords)

    @property
    def start_point(self) -> np.ndarray:
        return self.coords[0]

    @property
    def end_point(self) -> np.ndarray:
        return self.coords[-1]

    @property
    def endpoints(self) -> List[np.ndarray]:
        return [self.coords[0], self.coords[-1]]

    @property
    def segment_lengths(self) -> np.ndarray:
        """Length of each individual segment between consecutive vertices."""
        if self._segment_lengths is None:
            diffs = np.diff(self.coords, axis=0)
            self._segment_lengths = np.sqrt(np.sum(diffs ** 2, axis=1))
        return self._segment_lengths

    @property
    def length(self) -> float:
        """Total length of the linestring."""
        if self._length is None:
            self._length = float(np.sum(self.segment_lengths))
        return self._length

    @property
    def sinuosity(self) -> float:
        """
        Ratio of total path length to straight-line distance between endpoints.
        A perfectly straight line has sinuosity = 1.0.
        Higher values indicate more winding paths.
        """
        straight = np.linalg.norm(self.end_point - self.start_point)
        if straight < 1e-10:
            return float("inf")
        return self.length / straight

    @property
    def mean_segment_length(self) -> float:
        segs = self.segment_lengths
        return float(np.mean(segs)) if len(segs) > 0 else 0.0

    @property
    def std_segment_length(self) -> float:
        segs = self.segment_lengths
        return float(np.std(segs)) if len(segs) > 1 else 0.0

    @property
    def mean_angle_change(self) -> float:
        """Average turning angle (in degrees) between consecutive segments."""
        if self.num_vertices < 3:
            return 0.0
        diffs = np.diff(self.coords, axis=0)
        angles = np.arctan2(diffs[:, 1], diffs[:, 0])
        angle_changes = np.abs(np.diff(angles))
        # Normalize to [0, pi]
        angle_changes = np.minimum(angle_changes, 2 * np.pi - angle_changes)
        return float(np.degrees(np.mean(angle_changes)))

    @property
    def bounding_box(self) -> Tuple[float, float, float, float]:
        """Returns (min_x, min_y, max_x, max_y)."""
        mins = self.coords.min(axis=0)
        maxs = self.coords.max(axis=0)
        return (mins[0], mins[1], maxs[0], maxs[1])

    @property
    def bounding_box_area(self) -> float:
        bb = self.bounding_box
        return (bb[2] - bb[0]) * (bb[3] - bb[1])

    def __repr__(self) -> str:
        return (
            f"Geometry(id={self.id}, type={self.geom_type}, "
            f"vertices={self.num_vertices}, length={self.length:.3f})"
        )


def parse_wkt_file(filepath: str) -> List[Geometry]:
    """
    Parse a WKT file containing LINESTRING geometries.

    Handles multi-line formatting where a single LINESTRING may be
    split across several lines with indentation.

    Args:
        filepath: Path to the .wkt file.

    Returns:
        List of Geometry objects.
    """
    with open(filepath, "r") as f:
        raw = f.read()

    # Normalize line endings
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")

    # Strategy: find all LINESTRING(...) blocks using regex
    # The coordinates may span multiple lines with whitespace
    pattern = re.compile(r"LINESTRING\s*\(([^)]+)\)", re.DOTALL)
    matches = pattern.findall(raw)

    geometries = []
    for idx, coord_block in enumerate(matches):
        # Clean up whitespace: collapse all whitespace sequences to single space
        clean = re.sub(r"\s+", " ", coord_block.strip())
        # Split by comma to get individual coordinate pairs
        pairs = clean.split(",")
        coords = []
        for pair in pairs:
            pair = pair.strip()
            if not pair:
                continue
            parts = pair.split()
            if len(parts) >= 2:
                x, y = float(parts[0]), float(parts[1])
                coords.append([x, y])
        if len(coords) >= 2:
            geom = Geometry(
                geom_id=idx,
                coords=np.array(coords, dtype=np.float64),
                geom_type="LINESTRING",
            )
            geometries.append(geom)

    return geometries


def parse_wkt_string(wkt: str, geom_id: int = 0) -> Optional[Geometry]:
    """Parse a single WKT LINESTRING string into a Geometry object."""
    match = re.search(r"LINESTRING\s*\(([^)]+)\)", wkt, re.DOTALL)
    if not match:
        return None
    clean = re.sub(r"\s+", " ", match.group(1).strip())
    pairs = clean.split(",")
    coords = []
    for pair in pairs:
        pair = pair.strip()
        if pair:
            parts = pair.split()
            if len(parts) >= 2:
                coords.append([float(parts[0]), float(parts[1])])
    if len(coords) >= 2:
        return Geometry(geom_id=geom_id, coords=np.array(coords, dtype=np.float64))
    return None
