# Geometry QA Validator

**Automated Quality Assurance for Cartographic Vector Data**

An AI-powered system that combines **rule-based geometry validation** with **machine learning anomaly detection** to automatically find errors in street network data (WKT LINESTRING geometries). Built for the Axes Systems Hackathon — Problem 2, Option B.

---

## Problem Statement

Axes Systems processes geometric vector data for cartographic applications through import, generalization, editing, and export. The current QA process is manual — testers visually verify that functions work correctly, data is complete, and no crashes occur.

This project automates **Rule-Based Geometry Validation** (Option B): checking vector geometry properties (coordinates, topology, completeness) using both deterministic rules and ML-based anomaly detection.

---

## Architecture & Approach

The system uses a **two-layer detection strategy**:

### Layer 1: Rule-Based Validators (Deterministic)
Each validator checks for one specific class of topological or geometric error:

| Validator | Error Type | Severity | What It Detects |
|-----------|-----------|----------|-----------------|
| **Gap Detector** | `gap` | HIGH | Endpoints that are close but not coincident — broken connections in the network |
| **Short Segment Detector** | `short_segment` | LOW | Tiny linestrings that are likely digitization artifacts or sliver geometries |
| **Duplicate Detector** | `duplicate` | MEDIUM | Near-identical overlapping geometries (uses Hausdorff distance) |
| **Self-Intersection Detector** | `self_intersection` | HIGH | Linestrings whose segments cross each other |
| **Dangling Node Detector** | `dangling_node` | LOW | Endpoints that only connect to one line (possible missing connections) |

### Layer 2: ML Anomaly Detection (Statistical)
An **Isolation Forest** model is trained on 7 geometric features extracted from every linestring:

- `length` — total path length
- `num_vertices` — number of coordinate points
- `sinuosity` — path length / straight-line distance (how winding)
- `mean_segment_length` — average inter-vertex distance
- `std_segment_length` — variation in segment lengths
- `mean_angle_change` — average turning angle between segments
- `bounding_box_area` — area of the axis-aligned bounding box

The Isolation Forest identifies geometries with **unusual property combinations** that rule-based checks might miss (e.g., a topologically valid line with abnormal sinuosity or vertex density).

### Why This Approach?

1. **Rules catch known error patterns** with 100% precision — if a gap exists, the rule will find it.
2. **ML catches unknown patterns** — anomalies in the statistical distribution of geometric properties that don't match any predefined rule.
3. **Together, they provide defense in depth** — rules handle the expected, ML handles the unexpected.

---

## Project Structure

```
geometry_qa/
├── main.py                         # Entry point (CLI)
├── config.py                       # All thresholds and parameters
├── requirements.txt                # Python dependencies
├── README.md
├── parsers/
│   ├── __init__.py
│   └── wkt_parser.py               # WKT file parser + Geometry class
├── validators/
│   ├── __init__.py
│   ├── base_validator.py            # Abstract base class + ValidationFinding
│   ├── gap_detector.py              # Near-miss gap detection
│   ├── short_segment.py             # Micro-segment detection
│   ├── duplicate_detector.py        # Duplicate geometry detection
│   ├── self_intersection.py         # Self-intersection detection
│   └── dangling_node.py             # Dangling node detection
├── ml/
│   ├── __init__.py
│   └── anomaly_detector.py          # Isolation Forest anomaly detection
├── reporting/
│   ├── __init__.py
│   ├── report_generator.py          # JSON + text report generation
│   └── visualizer.py                # Matplotlib error visualization
├── data/
│   └── streets_xgen.wkt            # Input test data
├── output/                          # Generated reports and plots
│   ├── qa_report.json
│   ├── qa_report.txt
│   ├── qa_overview.png
│   ├── qa_error_details.png
│   └── qa_feature_distributions.png
└── tests/
    ├── __init__.py
    └── test_validators.py           # Unit tests (15 tests)
```

---

## Installation & Usage

### Prerequisites
- Python 3.8+
- pip

### Setup
```bash
git clone <repository-url>
cd geometry_qa
pip install -r requirements.txt
```

### Run Validation
```bash
# Run on the provided test data
python main.py

# Run on a custom WKT file
python main.py --input path/to/your/data.wkt

# Adjust thresholds
python main.py --gap-tolerance 3.0 --min-segment-length 1.0

# Custom output directory
python main.py --output results/
```

### Run Tests
```bash
python main.py --test
```

### CLI Options
| Flag | Default | Description |
|------|---------|-------------|
| `--input`, `-i` | `data/streets_xgen.wkt` | Input WKT file path |
| `--output`, `-o` | `output/` | Output directory |
| `--test`, `-t` | — | Run unit tests |
| `--gap-tolerance` | `2.0` | Max distance for gap detection |
| `--min-segment-length` | `0.5` | Min length threshold |
| `--contamination` | `0.15` | ML anomaly rate |

---

## Results on Provided Data

Running on `streets_xgen.wkt` (54 linestrings, 265 vertices):

| Error Type | Count | Severity | Interpretation |
|-----------|-------|----------|---------------|
| **gap** | 123 | HIGH | Many near-miss connections — endpoints close but not snapped |
| **dangling_node** | 21 | LOW | Dead-end endpoints (some may be legitimate cul-de-sacs) |
| **ml_anomaly** | 8 | MEDIUM | Statistically unusual geometries (length, sinuosity, angles) |
| **short_segment** | 3 | LOW | Micro-segments under 0.5 units (possible artifacts) |
| **duplicate** | 0 | — | No duplicates found |
| **self_intersection** | 0 | — | No self-crossings found |

The high number of gaps (123) indicates that this generalized street network has significant **snapping issues** — many road endpoints are displaced from their intended junction points by 0.1 to 2.0 coordinate units. This is a classic generalization artifact.

---

## How to Add More Training Examples

### Adding New Test Data
1. Place new `.wkt` files in the `data/` directory
2. Run: `python main.py --input data/your_new_file.wkt`

### Adjusting Detection Sensitivity
Edit `config.py` to tune thresholds:

```python
# Make gap detection more sensitive (catch smaller gaps)
GAP_TOLERANCE = 1.0  # default: 2.0

# Flag shorter segments
MIN_SEGMENT_LENGTH = 1.0  # default: 0.5

# Expect more/fewer ML anomalies
ANOMALY_CONTAMINATION = 0.10  # default: 0.15
```

### Adding a New Validator
1. Create a new file in `validators/` (e.g., `angle_validator.py`)
2. Extend `BaseValidator` and implement `validate(geometries)`
3. Register it in `validators/__init__.py`
4. Add it to the `validators` list in `main.py`

```python
from validators.base_validator import BaseValidator, ValidationFinding

class AngleValidator(BaseValidator):
    name = "angle_validator"
    description = "Detects unnaturally sharp angles"

    def validate(self, geometries):
        findings = []
        for geom in geometries:
            if geom.mean_angle_change > 90:
                findings.append(ValidationFinding(
                    error_type="sharp_angle",
                    severity="MEDIUM",
                    geometry_ids=[geom.id],
                    location=(geom.coords[:,0].mean(), geom.coords[:,1].mean()),
                    description=f"Geometry {geom.id} has sharp angles",
                ))
        return findings
```

### Adding New ML Features
Edit `config.py` -> `ANOMALY_FEATURES` and add the corresponding extraction logic in `ml/anomaly_detector.py` -> `_extract_features()`.

---

## Output Files

| File | Description |
|------|-------------|
| `qa_report.json` | Machine-readable report with all findings, metadata, and feature statistics |
| `qa_report.txt` | Human-readable text report with summary and detailed findings |
| `qa_overview.png` | Full network map with all errors color-coded by type |
| `qa_error_details.png` | Zoomed-in views of the highest-severity errors |
| `qa_feature_distributions.png` | Histograms of geometric features with ML anomalies highlighted |

---

## Dependencies

- **numpy** — Coordinate math, feature extraction
- **scikit-learn** — Isolation Forest anomaly detection
- **matplotlib** — Visualization and error plots

No external GIS libraries (like Shapely or GDAL) are required — the WKT parser and geometry operations are implemented from scratch for maximum portability.

---

## License

MIT
