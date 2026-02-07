"""
Configuration for Geometry QA Validation System.

All thresholds and parameters are centralized here for easy tuning.
Adjust these values based on the coordinate system and data resolution
of your specific cartographic dataset.
"""

# =============================================================================
# GAP / NEAR-MISS DETECTION
# =============================================================================
# Maximum distance (in coordinate units) between two endpoints to be
# considered a "near-miss" gap. If two line endpoints are closer than this
# but not coincident, it's flagged as a potential connectivity error.
GAP_TOLERANCE = 2.0

# Distance below which two endpoints are considered coincident (connected).
SNAP_TOLERANCE = 0.01

# =============================================================================
# SHORT / MICRO-SEGMENT DETECTION
# =============================================================================
# Lines shorter than this total length are flagged as suspiciously short
# (possible digitization artifacts or sliver geometries).
MIN_SEGMENT_LENGTH = 0.5

# =============================================================================
# DUPLICATE GEOMETRY DETECTION
# =============================================================================
# Two geometries whose Hausdorff-like distance is below this value
# are considered potential duplicates.
DUPLICATE_TOLERANCE = 0.1

# =============================================================================
# SELF-INTERSECTION DETECTION
# =============================================================================
# Enabled by default. Checks each linestring for self-crossing segments.
CHECK_SELF_INTERSECTIONS = True

# =============================================================================
# DANGLING NODE DETECTION
# =============================================================================
# An endpoint that only appears once across all geometries is a "dangling node."
# In a well-connected street network, most endpoints should connect to at least
# one other linestring. True dead-ends exist, but clusters of dangling nodes
# often indicate missing connections.
# Minimum valence (number of connections) to NOT be flagged as dangling.
MIN_ENDPOINT_VALENCE = 2

# =============================================================================
# ANOMALY DETECTION (ML)
# =============================================================================
# Contamination parameter for Isolation Forest: expected fraction of anomalies.
ANOMALY_CONTAMINATION = 0.15

# Features used for anomaly scoring
ANOMALY_FEATURES = [
    "length",
    "num_vertices",
    "sinuosity",
    "mean_segment_length",
    "std_segment_length",
    "mean_angle_change",
    "bounding_box_area",
]

# =============================================================================
# REPORTING
# =============================================================================
# Severity levels for different error types
SEVERITY = {
    "gap": "HIGH",
    "duplicate": "MEDIUM",
    "self_intersection": "HIGH",
    "short_segment": "LOW",
    "dangling_node": "LOW",
    "ml_anomaly": "MEDIUM",
}

# Output formats
REPORT_FORMAT = "json"  # "json" or "text"

# =============================================================================
# VISUALIZATION
# =============================================================================
FIGURE_DPI = 150
FIGURE_SIZE = (14, 10)
ERROR_COLORS = {
    "gap": "#FF0000",
    "duplicate": "#FF8C00",
    "self_intersection": "#8B008B",
    "short_segment": "#FFD700",
    "dangling_node": "#00BFFF",
    "ml_anomaly": "#32CD32",
    "normal": "#888888",
}
