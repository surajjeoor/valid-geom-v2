#!/usr/bin/env python3
"""
Geometry QA Validator — Main Entry Point

Automated quality assurance for cartographic vector data.
Combines rule-based geometry validation with ML anomaly detection
to find errors in street network data.

Usage:
    python main.py                              # Run on default data
    python main.py --input path/to/data.wkt     # Run on custom data
    python main.py --test                        # Run unit tests
    python main.py --help                        # Show usage

Author: Geometry QA Team
Version: 1.0.0
"""

import sys
import os
import argparse
import json
from datetime import datetime

# Fix encoding for Windows terminals that default to cp1252
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass  # Python < 3.7 fallback
if sys.stderr.encoding != "utf-8":
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

# Ensure project root is on Python path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import config
from parsers import parse_wkt_file
from validators import (
    GapDetector,
    ShortSegmentDetector,
    DuplicateDetector,
    SelfIntersectionDetector,
    DanglingNodeDetector,
)
from ml.anomaly_detector import GeometryAnomalyDetector
from reporting.report_generator import generate_report
from reporting.visualizer import (
    plot_network_with_errors,
    plot_error_details,
    plot_feature_distributions,
)


def run_validation(input_path: str, output_dir: str = "output") -> dict:
    """
    Run the full validation pipeline on a WKT file.

    Args:
        input_path: Path to the .wkt input file.
        output_dir: Directory for output reports and visualizations.

    Returns:
        Dictionary with summary results.
    """
    os.makedirs(output_dir, exist_ok=True)

    # ─── Step 1: Parse Input Data ──────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  GEOMETRY QA VALIDATOR v1.0")
    print(f"{'='*60}")
    print(f"\n📂 Loading data from: {input_path}")

    geometries = parse_wkt_file(input_path)
    print(f"   Parsed {len(geometries)} geometries")
    total_vertices = sum(g.num_vertices for g in geometries)
    total_length = sum(g.length for g in geometries)
    print(f"   Total vertices: {total_vertices}")
    print(f"   Total length: {total_length:.2f} coordinate units")

    # ─── Step 2: Run Rule-Based Validators ─────────────────────────────
    print(f"\n🔍 Running rule-based validators...")
    all_findings = []

    validators = [
        ("Gap Detector", GapDetector()),
        ("Short Segment Detector", ShortSegmentDetector()),
        ("Duplicate Detector", DuplicateDetector()),
        ("Self-Intersection Detector", SelfIntersectionDetector()),
        ("Dangling Node Detector", DanglingNodeDetector()),
    ]

    for name, validator in validators:
        findings = validator.validate(geometries)
        all_findings.extend(findings)
        status = f"⚠️  {len(findings)} issues" if findings else "✅ Clean"
        print(f"   {name:35s} → {status}")

    # ─── Step 3: Run ML Anomaly Detection ──────────────────────────────
    print(f"\n🤖 Running ML anomaly detection...")
    anomaly_detector = GeometryAnomalyDetector()
    ml_findings = anomaly_detector.fit_predict(geometries)
    all_findings.extend(ml_findings)
    feature_summary = anomaly_detector.get_feature_summary(geometries)
    print(f"   Isolation Forest detected {len(ml_findings)} anomalies")

    # ─── Step 4: Generate Reports ──────────────────────────────────────
    print(f"\n📝 Generating reports...")

    # JSON report
    json_report = generate_report(
        geometries, all_findings, feature_summary, output_format="json"
    )
    json_path = os.path.join(output_dir, "qa_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(json_report)
    print(f"   JSON report → {json_path}")

    # Text report
    text_report = generate_report(
        geometries, all_findings, feature_summary, output_format="text"
    )
    text_path = os.path.join(output_dir, "qa_report.txt")
    with open(text_path, "w", encoding="utf-8") as f:
        f.write(text_report)
    print(f"   Text report → {text_path}")

    # ─── Step 5: Generate Visualizations ───────────────────────────────
    print(f"\n📊 Generating visualizations...")

    overview_path = plot_network_with_errors(
        geometries,
        all_findings,
        output_path=os.path.join(output_dir, "qa_overview.png"),
    )
    print(f"   Overview map → {overview_path}")

    if all_findings:
        details_path = plot_error_details(
            geometries,
            all_findings,
            output_path=os.path.join(output_dir, "qa_error_details.png"),
        )
        print(f"   Error details → {details_path}")

    features_path = plot_feature_distributions(
        geometries,
        all_findings,
        output_path=os.path.join(output_dir, "qa_feature_distributions.png"),
    )
    print(f"   Feature distributions → {features_path}")

    # ─── Summary ───────────────────────────────────────────────────────
    n_findings = len(all_findings)
    print(f"\n{'='*60}")
    if n_findings == 0:
        print(f"  ✅ VALIDATION PASSED — No issues found")
    else:
        print(f"  ⚠️  VALIDATION COMPLETE — {n_findings} issue(s) found")
        from collections import Counter
        by_type = Counter(f.error_type for f in all_findings)
        for etype, count in sorted(by_type.items()):
            sev = config.SEVERITY.get(etype, "?")
            print(f"     [{sev:6s}] {etype:25s}: {count}")
    print(f"{'='*60}\n")

    # Print the text report
    print(text_report)

    return {
        "total_geometries": len(geometries),
        "total_findings": n_findings,
        "output_dir": output_dir,
    }


def run_tests():
    """Run the unit test suite."""
    from tests.test_validators import run_all_tests
    print("\n🧪 Running unit tests...\n")
    success = run_all_tests()
    return success


def main():
    parser = argparse.ArgumentParser(
        description="Geometry QA Validator — Automated quality assurance for cartographic vector data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                    Run on default data
  python main.py --input mydata.wkt                 Run on custom WKT file
  python main.py --input data.wkt --output results  Custom output directory
  python main.py --test                             Run unit tests
  python main.py --gap-tolerance 3.0                Adjust gap threshold
        """,
    )
    parser.add_argument(
        "--input", "-i",
        default=os.path.join(PROJECT_ROOT, "data", "streets_xgen.wkt"),
        help="Path to input WKT file (default: data/streets_xgen.wkt)",
    )
    parser.add_argument(
        "--output", "-o",
        default=os.path.join(PROJECT_ROOT, "output"),
        help="Output directory for reports and visualizations (default: output/)",
    )
    parser.add_argument(
        "--test", "-t",
        action="store_true",
        help="Run unit tests instead of validation",
    )
    parser.add_argument(
        "--gap-tolerance",
        type=float,
        default=None,
        help=f"Gap detection tolerance (default: {config.GAP_TOLERANCE})",
    )
    parser.add_argument(
        "--min-segment-length",
        type=float,
        default=None,
        help=f"Minimum segment length (default: {config.MIN_SEGMENT_LENGTH})",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=None,
        help=f"ML anomaly contamination rate (default: {config.ANOMALY_CONTAMINATION})",
    )

    args = parser.parse_args()

    # Override config with CLI args if provided
    if args.gap_tolerance is not None:
        config.GAP_TOLERANCE = args.gap_tolerance
    if args.min_segment_length is not None:
        config.MIN_SEGMENT_LENGTH = args.min_segment_length
    if args.contamination is not None:
        config.ANOMALY_CONTAMINATION = args.contamination

    if args.test:
        success = run_tests()
        sys.exit(0 if success else 1)
    else:
        if not os.path.exists(args.input):
            print(f"❌ Error: Input file not found: {args.input}")
            sys.exit(1)
        result = run_validation(args.input, args.output)
        sys.exit(0 if result["total_findings"] == 0 else 1)


if __name__ == "__main__":
    main()
