"""
ML-Based Anomaly Detector

Uses an Isolation Forest to detect geometries whose statistical properties
are unusual compared to the rest of the dataset. This catches errors that
rule-based checks might miss — for example, a line that has valid topology
but an abnormally high sinuosity or an unusual vertex density.

Feature Vector (per geometry):
  - length: Total path length
  - num_vertices: Number of coordinate points
  - sinuosity: Path length / straight-line distance
  - mean_segment_length: Average length of individual segments
  - std_segment_length: Std deviation of segment lengths
  - mean_angle_change: Average turning angle between segments
  - bounding_box_area: Area of the axis-aligned bounding box

The Isolation Forest is an unsupervised algorithm that identifies anomalies
by measuring how easily a data point can be isolated through random splits.
Anomalies (unusual geometries) require fewer splits and get lower scores.
"""

import numpy as np
from typing import List, Dict, Any
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from parsers.wkt_parser import Geometry
from validators.base_validator import ValidationFinding
import config


def _extract_features(geom: Geometry) -> Dict[str, float]:
    """Extract the feature vector for a single geometry."""
    sinuosity = geom.sinuosity
    if sinuosity == float("inf"):
        sinuosity = 100.0  # Cap for closed/near-closed geometries

    return {
        "length": geom.length,
        "num_vertices": float(geom.num_vertices),
        "sinuosity": sinuosity,
        "mean_segment_length": geom.mean_segment_length,
        "std_segment_length": geom.std_segment_length,
        "mean_angle_change": geom.mean_angle_change,
        "bounding_box_area": geom.bounding_box_area,
    }


class GeometryAnomalyDetector:
    """
    ML-based anomaly detection for geometry properties.

    Uses Isolation Forest trained on the feature vectors of all geometries
    in the dataset. Geometries with unusual property combinations are
    flagged as anomalies.
    """

    def __init__(self, contamination: float = None):
        self.contamination = contamination or config.ANOMALY_CONTAMINATION
        self.model = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_estimators=100,
        )
        self.scaler = StandardScaler()
        self.feature_names = config.ANOMALY_FEATURES
        self.is_fitted = False

    def _build_feature_matrix(self, geometries: List[Geometry]) -> np.ndarray:
        """Build the feature matrix from a list of geometries."""
        features = []
        for geom in geometries:
            feat = _extract_features(geom)
            row = [feat[name] for name in self.feature_names]
            features.append(row)
        return np.array(features, dtype=np.float64)

    def fit_predict(self, geometries: List[Geometry]) -> List[ValidationFinding]:
        """
        Fit the model on the geometries and return findings for anomalies.

        Args:
            geometries: List of Geometry objects.

        Returns:
            List of ValidationFinding for detected anomalies.
        """
        if len(geometries) < 5:
            return []  # Not enough data for meaningful anomaly detection

        X = self._build_feature_matrix(geometries)

        # Scale features to zero mean, unit variance
        X_scaled = self.scaler.fit_transform(X)

        # Fit and predict (-1 = anomaly, 1 = normal)
        labels = self.model.fit_predict(X_scaled)
        scores = self.model.decision_function(X_scaled)
        self.is_fitted = True

        findings = []
        for idx, (label, score) in enumerate(zip(labels, scores)):
            if label == -1:
                geom = geometries[idx]
                feat = _extract_features(geom)
                centroid_x = float(geom.coords[:, 0].mean())
                centroid_y = float(geom.coords[:, 1].mean())

                # Identify which features are most unusual
                unusual = self._identify_unusual_features(X_scaled[idx], X_scaled)

                findings.append(
                    ValidationFinding(
                        error_type="ml_anomaly",
                        severity=config.SEVERITY["ml_anomaly"],
                        geometry_ids=[geom.id],
                        location=(centroid_x, centroid_y),
                        description=(
                            f"Geometry {geom.id} flagged as anomalous by ML "
                            f"(score={score:.4f}). Unusual features: {unusual}"
                        ),
                        details={
                            "anomaly_score": round(float(score), 6),
                            "features": {k: round(v, 4) for k, v in feat.items()},
                            "unusual_features": unusual,
                        },
                    )
                )

        return findings

    def _identify_unusual_features(
        self, sample_scaled: np.ndarray, X_scaled: np.ndarray
    ) -> List[str]:
        """Identify which features of a sample deviate most from the mean."""
        # A feature is "unusual" if the absolute z-score is > 1.5
        unusual = []
        for i, fname in enumerate(self.feature_names):
            if abs(sample_scaled[i]) > 1.5:
                direction = "high" if sample_scaled[i] > 0 else "low"
                unusual.append(f"{fname}({direction})")
        return unusual if unusual else ["combined_pattern"]

    def get_feature_summary(self, geometries: List[Geometry]) -> Dict[str, Any]:
        """Return summary statistics of the feature matrix."""
        X = self._build_feature_matrix(geometries)
        summary = {}
        for i, name in enumerate(self.feature_names):
            col = X[:, i]
            summary[name] = {
                "mean": round(float(np.mean(col)), 4),
                "std": round(float(np.std(col)), 4),
                "min": round(float(np.min(col)), 4),
                "max": round(float(np.max(col)), 4),
                "median": round(float(np.median(col)), 4),
            }
        return summary
