"""
Visualization Module

Generates matplotlib plots showing the street network with errors
highlighted. Produces two outputs:
  1. Overview map with all errors color-coded
  2. Individual error detail plots
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from typing import List, Dict

from parsers.wkt_parser import Geometry
from validators.base_validator import ValidationFinding
import config


def plot_network_with_errors(
    geometries: List[Geometry],
    findings: List[ValidationFinding],
    output_path: str = "qa_overview.png",
    title: str = "Geometry QA — Error Overview",
) -> str:
    """
    Plot the full street network with errors highlighted.

    Args:
        geometries: All geometries.
        findings: Validation findings to highlight.
        output_path: Path to save the figure.
        title: Plot title.

    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots(1, 1, figsize=config.FIGURE_SIZE, dpi=config.FIGURE_DPI)

    # Collect geometry IDs involved in findings
    error_geom_ids: Dict[int, str] = {}
    for f in findings:
        for gid in f.geometry_ids:
            # Use the highest-severity error type for coloring
            if gid not in error_geom_ids:
                error_geom_ids[gid] = f.error_type

    # Draw all geometries
    for geom in geometries:
        color = config.ERROR_COLORS.get(
            error_geom_ids.get(geom.id, "normal"), config.ERROR_COLORS["normal"]
        )
        lw = 2.0 if geom.id in error_geom_ids else 0.8
        alpha = 1.0 if geom.id in error_geom_ids else 0.4
        ax.plot(
            geom.coords[:, 0],
            geom.coords[:, 1],
            color=color,
            linewidth=lw,
            alpha=alpha,
        )

    # Mark error locations
    for f in findings:
        color = config.ERROR_COLORS.get(f.error_type, "#FF0000")
        x, y = f.location
        marker = _get_marker(f.error_type)
        ax.plot(x, y, marker=marker, color=color, markersize=10, zorder=5,
                markeredgecolor="black", markeredgewidth=0.5)

    # Legend
    legend_handles = []
    error_types_present = set(f.error_type for f in findings)
    for etype in sorted(error_types_present):
        color = config.ERROR_COLORS.get(etype, "#FF0000")
        marker = _get_marker(etype)
        h = ax.plot([], [], marker=marker, color=color, linestyle="None",
                     markersize=8, label=etype.replace("_", " ").title())[0]
        legend_handles.append(h)
    # Add normal
    h = ax.plot([], [], color=config.ERROR_COLORS["normal"], linewidth=1,
                 label="Normal geometry")[0]
    legend_handles.append(h)

    if legend_handles:
        ax.legend(handles=legend_handles, loc="upper left", fontsize=8,
                  framealpha=0.9)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("X coordinate")
    ax.set_ylabel("Y coordinate")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    return output_path


def plot_error_details(
    geometries: List[Geometry],
    findings: List[ValidationFinding],
    output_path: str = "qa_details.png",
    max_panels: int = 6,
) -> str:
    """
    Plot zoomed-in views of individual errors for detailed inspection.

    Args:
        geometries: All geometries.
        findings: Findings to show (up to max_panels).
        output_path: Path to save the figure.
        max_panels: Maximum number of detail panels.

    Returns:
        Path to the saved figure.
    """
    # Prioritize HIGH severity findings
    sorted_findings = sorted(
        findings,
        key=lambda f: {"HIGH": 0, "MEDIUM": 1, "LOW": 2}.get(f.severity, 3),
    )
    to_show = sorted_findings[:max_panels]

    if not to_show:
        return ""

    n_panels = len(to_show)
    n_cols = min(3, n_panels)
    n_rows = (n_panels + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(5 * n_cols, 4.5 * n_rows), dpi=config.FIGURE_DPI
    )
    if n_panels == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    geom_dict = {g.id: g for g in geometries}

    for idx, (ax, finding) in enumerate(zip(axes, to_show)):
        # Determine view extent
        x_loc, y_loc = finding.location
        # Find all geometries in this area
        margin = 15.0
        relevant_geoms = []
        for gid in finding.geometry_ids:
            if gid in geom_dict:
                relevant_geoms.append(geom_dict[gid])

        # Also draw nearby geometries for context
        for geom in geometries:
            bb = geom.bounding_box
            if (
                bb[0] < x_loc + margin
                and bb[2] > x_loc - margin
                and bb[1] < y_loc + margin
                and bb[3] > y_loc - margin
            ):
                color = config.ERROR_COLORS["normal"]
                lw = 0.6
                if geom.id in finding.geometry_ids:
                    color = config.ERROR_COLORS.get(finding.error_type, "#FF0000")
                    lw = 2.5
                ax.plot(
                    geom.coords[:, 0],
                    geom.coords[:, 1],
                    color=color,
                    linewidth=lw,
                    alpha=0.9 if geom.id in finding.geometry_ids else 0.3,
                )
                # Draw vertices for affected geometries
                if geom.id in finding.geometry_ids:
                    ax.scatter(
                        geom.coords[:, 0],
                        geom.coords[:, 1],
                        color=color,
                        s=12,
                        zorder=4,
                        edgecolors="black",
                        linewidths=0.3,
                    )

        # Mark error location
        marker = _get_marker(finding.error_type)
        color = config.ERROR_COLORS.get(finding.error_type, "#FF0000")
        ax.plot(
            x_loc, y_loc, marker=marker, color=color, markersize=14,
            zorder=5, markeredgecolor="black", markeredgewidth=1.0,
        )

        # Add error circle
        circle = Circle(
            (x_loc, y_loc), margin * 0.4, fill=False,
            edgecolor=color, linewidth=1.5, linestyle="--", alpha=0.5,
        )
        ax.add_patch(circle)

        ax.set_xlim(x_loc - margin, x_loc + margin)
        ax.set_ylim(y_loc - margin, y_loc + margin)
        ax.set_aspect("equal")
        ax.set_title(
            f"[{finding.severity}] {finding.error_type}\nGeom IDs: {finding.geometry_ids}",
            fontsize=8, fontweight="bold",
            color=color,
        )
        ax.grid(True, alpha=0.2)

    # Hide unused panels
    for ax in axes[n_panels:]:
        ax.set_visible(False)

    fig.suptitle("Error Detail Views (Zoomed)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    return output_path


def plot_feature_distributions(
    geometries: List[Geometry],
    findings: List[ValidationFinding],
    output_path: str = "qa_features.png",
) -> str:
    """
    Plot distributions of geometric features, highlighting ML anomalies.
    """
    ml_findings = [f for f in findings if f.error_type == "ml_anomaly"]
    anomaly_ids = set()
    for f in ml_findings:
        anomaly_ids.update(f.geometry_ids)

    features = {
        "length": [g.length for g in geometries],
        "num_vertices": [g.num_vertices for g in geometries],
        "sinuosity": [min(g.sinuosity, 10) for g in geometries],
        "mean_angle_change": [g.mean_angle_change for g in geometries],
    }

    is_anomaly = [g.id in anomaly_ids for g in geometries]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=config.FIGURE_DPI)
    axes = axes.flatten()

    for ax, (fname, values) in zip(axes, features.items()):
        values = np.array(values)
        mask = np.array(is_anomaly)

        ax.hist(values[~mask], bins=20, alpha=0.7, color="#4A90D9", label="Normal")
        if mask.any():
            ax.hist(values[mask], bins=10, alpha=0.8, color="#FF4444", label="Anomaly")

        ax.set_title(fname.replace("_", " ").title(), fontsize=10, fontweight="bold")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    fig.suptitle(
        "Geometry Feature Distributions (ML Anomalies Highlighted)",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    return output_path


def _get_marker(error_type: str) -> str:
    """Return a distinct marker shape for each error type."""
    markers = {
        "gap": "X",
        "duplicate": "D",
        "self_intersection": "*",
        "short_segment": "s",
        "dangling_node": "^",
        "ml_anomaly": "o",
    }
    return markers.get(error_type, "o")
