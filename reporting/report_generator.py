"""
Report Generator

Produces structured JSON and human-readable text reports from validation
findings. Reports include a summary dashboard, per-error-type breakdown,
and detailed individual findings.
"""

import json
from datetime import datetime
from typing import List, Dict, Any
from collections import Counter

from validators.base_validator import ValidationFinding
from parsers.wkt_parser import Geometry


def generate_report(
    geometries: List[Geometry],
    findings: List[ValidationFinding],
    feature_summary: Dict[str, Any] = None,
    output_format: str = "json",
) -> str:
    """
    Generate a validation report.

    Args:
        geometries: All geometries that were validated.
        findings: All findings from all validators.
        feature_summary: Optional ML feature statistics.
        output_format: 'json' or 'text'.

    Returns:
        Report string (JSON or plain text).
    """
    # Build summary
    type_counts = Counter(f.error_type for f in findings)
    severity_counts = Counter(f.severity for f in findings)

    report_data = {
        "report_metadata": {
            "generated_at": datetime.now().isoformat(),
            "tool": "Geometry QA Validator v1.0",
            "description": "Automated quality assurance for cartographic vector data",
        },
        "dataset_summary": {
            "total_geometries": len(geometries),
            "total_vertices": sum(g.num_vertices for g in geometries),
            "total_length": round(sum(g.length for g in geometries), 2),
            "avg_length": round(
                sum(g.length for g in geometries) / max(len(geometries), 1), 2
            ),
            "avg_vertices": round(
                sum(g.num_vertices for g in geometries) / max(len(geometries), 1), 1
            ),
        },
        "validation_summary": {
            "total_findings": len(findings),
            "by_error_type": dict(type_counts),
            "by_severity": dict(severity_counts),
            "pass": len(findings) == 0,
        },
        "findings": [f.to_dict() for f in findings],
    }

    if feature_summary:
        report_data["feature_statistics"] = feature_summary

    if output_format == "json":
        return json.dumps(report_data, indent=2)
    else:
        return _format_text_report(report_data)


def _format_text_report(data: Dict) -> str:
    """Format report data as human-readable text."""
    lines = []
    lines.append("=" * 72)
    lines.append("   GEOMETRY QA VALIDATION REPORT")
    lines.append("=" * 72)
    lines.append(f"Generated: {data['report_metadata']['generated_at']}")
    lines.append("")

    # Dataset summary
    ds = data["dataset_summary"]
    lines.append("--- DATASET SUMMARY ---")
    lines.append(f"  Total geometries : {ds['total_geometries']}")
    lines.append(f"  Total vertices   : {ds['total_vertices']}")
    lines.append(f"  Total length     : {ds['total_length']:.2f} units")
    lines.append(f"  Avg length       : {ds['avg_length']:.2f} units")
    lines.append(f"  Avg vertices     : {ds['avg_vertices']:.1f}")
    lines.append("")

    # Validation summary
    vs = data["validation_summary"]
    status = "✅ PASS" if vs["pass"] else "❌ ISSUES FOUND"
    lines.append(f"--- VALIDATION RESULT: {status} ---")
    lines.append(f"  Total findings: {vs['total_findings']}")
    lines.append("")
    if vs["by_error_type"]:
        lines.append("  Findings by type:")
        for etype, count in sorted(vs["by_error_type"].items()):
            lines.append(f"    {etype:25s} : {count}")
        lines.append("")
    if vs["by_severity"]:
        lines.append("  Findings by severity:")
        for sev, count in sorted(vs["by_severity"].items()):
            lines.append(f"    {sev:10s} : {count}")
        lines.append("")

    # Detailed findings
    lines.append("--- DETAILED FINDINGS ---")
    lines.append("")
    for i, finding in enumerate(data["findings"], 1):
        loc = finding["location"]
        lines.append(
            f"  [{i}] [{finding['severity']}] {finding['error_type']}"
        )
        lines.append(f"      Location: ({loc['x']:.2f}, {loc['y']:.2f})")
        lines.append(f"      Geometries: {finding['geometry_ids']}")
        lines.append(f"      {finding['description']}")
        lines.append("")

    lines.append("=" * 72)
    lines.append("END OF REPORT")
    lines.append("=" * 72)

    return "\n".join(lines)
