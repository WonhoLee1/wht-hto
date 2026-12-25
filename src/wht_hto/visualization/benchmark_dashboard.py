"""Reusable solid 3D topology & key-metrics engineering dashboard PNG builder."""
from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.gridspec import GridSpec

from wht_hto.geometry.mesh_model import StructuredHexMesh3D
from wht_hto.visualization.solid_voxel_plot import (
    DEFAULT_CMAP_NAME,
    register_pasteljet_colormap,
    render_voxel_blocks_3d,
)

DEFAULT_FONT_SIZE: int = 9
DEFAULT_FIGSIZE_DASHBOARD: tuple[float, float] = (14.4, 7.6)
DEFAULT_FIGSIZE_MULTI_GRID: tuple[float, float] = (15.6, 8.6)
DEFAULT_FIGSIZE_PAIRED: tuple[float, float] = (16.4, 11.4)
_PREFERRED_KOREAN_FONTS: tuple[str, ...] = (
    "Malgun Gothic",
    "NanumGothic",
    "Gulim",
    "Batang",
    "DejaVu Sans",
)


def configure_matplotlib_korean(font_size: int = DEFAULT_FONT_SIZE) -> str:
    """Configure Matplotlib headless backend, Korean font fallback, and global font size.

    Attempts to import ``koreanize_matplotlib`` first; if unavailable, selects the first
    installed font from Windows/cross-platform Korean candidates so Korean glyphs render cleanly.

    Args:
        font_size: Global Matplotlib base font size in points (default: ``9``).

    Returns:
        Active font family name selected for Matplotlib.
    """
    if matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg", force=False)

    active_font = "DejaVu Sans"
    try:
        import koreanize_matplotlib  # noqa: F401  # type: ignore[import-not-found]

        active_font = str(plt.rcParams.get("font.family", ["NanumGothic"])[0])
    except ImportError:
        installed = {f.name for f in fm.fontManager.ttflist}
        for candidate in _PREFERRED_KOREAN_FONTS:
            if candidate in installed:
                active_font = candidate
                break
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [active_font, "DejaVu Sans"]

    plt.rcParams["font.size"] = font_size
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False
    register_pasteljet_colormap()
    return active_font


@dataclass
class TopologyPanelSpec:
    """Specification for a single exposed-face solid 3D voxel topology panel.

    Attributes:
        title: Primary heading displayed above the 3D panel.
        subtitle: Secondary line displaying key metrics (e.g., ``C``, ``f1``, ``Conn``).
        mesh: Structured 3D hexahedral mesh defining physical coordinates and aspect ratio.
        rho_3d: Element density array of shape ``(nx, ny, nz)`` in FP64.
        field_3d: Scalar element field ``(nx, ny, nz)`` used to color solid voxel faces.
        void_mask: Optional boolean array ``(nx, ny, nz)`` excluding permanent void voxels.
        solid_threshold: Minimum density threshold for displaying solid hexahedral blocks.
        elev: 3D camera elevation angle in degrees.
        azim: 3D camera azimuth angle in degrees.
    """

    title: str
    subtitle: str
    mesh: StructuredHexMesh3D
    rho_3d: np.ndarray
    field_3d: np.ndarray
    void_mask: np.ndarray | None = None
    solid_threshold: float = 0.45
    elev: float = 22.0
    azim: float = -55.0


class BenchmarkDashboardBuilder:
    """OOP builder for publication-quality 3D topology & metrics engineering dashboard PNGs."""

    def __init__(self, font_size: int = DEFAULT_FONT_SIZE, dpi: int = 150) -> None:
        """Initialize the dashboard builder and apply global Matplotlib Korean font settings.

        Args:
            font_size: Base Matplotlib font size in points (default: ``9``).
            dpi: Output PNG resolution in dots per inch (default: ``150``).
        """
        self.font_size = int(font_size)
        self.dpi = int(dpi)
        self.active_font = configure_matplotlib_korean(self.font_size)

    @staticmethod
    def _compute_solid_mask(panel: TopologyPanelSpec) -> np.ndarray:
        solid = np.asarray(panel.rho_3d, dtype=np.float64) >= float(panel.solid_threshold)
        if panel.void_mask is not None:
            solid = solid & (~np.asarray(panel.void_mask, dtype=bool))
        return solid

    @classmethod
    def _compute_global_vmax(cls, panels: list[TopologyPanelSpec]) -> float:
        vmax = 0.0
        for panel in panels:
            solid = cls._compute_solid_mask(panel)
            if np.any(solid):
                vals = np.asarray(panel.field_3d, dtype=np.float64)[solid]
                vals_fin = vals[np.isfinite(vals)]
                if vals_fin.size:
                    vmax = max(vmax, float(np.max(vals_fin)))
        return max(vmax, 1e-12)

    def render_topology_panel(
        self,
        ax: Axes,
        panel: TopologyPanelSpec,
        vmax: float,
        cmap_name: str = DEFAULT_CMAP_NAME,
    ):
        """Render an exposed-face solid 3D voxel block panel with true physical aspect ratio.

        Args:
            ax: Matplotlib 3D axes instance (``projection="3d"``).
            panel: Panel geometry, density, field, and camera specification.
            vmax: Global color-scale upper bound shared across all panels in the figure.
            cmap_name: Matplotlib colormap name.

        Returns:
            Matplotlib ``ScalarMappable`` bound to the shared color scale.
        """
        mesh = panel.mesh
        solid = self._compute_solid_mask(panel)
        mappable = render_voxel_blocks_3d(
            ax,
            solid,
            np.asarray(panel.field_3d, dtype=np.float64),
            mesh.xs,
            mesh.ys,
            mesh.zs,
            vmax=vmax,
            cmap_name=cmap_name,
        )
        ax.set_box_aspect((mesh.Lx, mesh.Ly, mesh.Lz))  # type: ignore[attr-defined]
        ax.view_init(elev=panel.elev, azim=panel.azim)  # type: ignore[attr-defined]
        ax.set_xlabel("X (mm)", labelpad=8)
        ax.set_ylabel("Y (mm)", labelpad=7)
        ax.set_zlabel("Z (mm)", labelpad=7)  # type: ignore[attr-defined]
        ax.tick_params(labelsize=max(self.font_size - 2, 6), pad=2)
        ax.locator_params(axis="x", nbins=4)
        ax.locator_params(axis="y", nbins=3)
        ax.locator_params(axis="z", nbins=3)
        if panel.subtitle:
            ax.set_title(f"{panel.title}\n{panel.subtitle}", fontsize=self.font_size, pad=4)
        else:
            ax.set_title(panel.title, fontsize=self.font_size, pad=4)
        return mappable

    def render_metrics_table(
        self,
        ax: Axes,
        title: str,
        headers: list[str],
        rows: list[list[str]],
        col_widths: list[float] | None = None,
        table_fontsize: float = 7.8,
    ) -> None:
        """Render a clean styled quantitative metrics summary table on a 2D axes.

        Args:
            ax: Target Matplotlib 2D axes (axis frame is turned off automatically).
            title: Heading placed above the table.
            headers: List of column header strings.
            rows: Table body rows matching ``len(headers)`` columns.
            col_widths: Optional normalized column widths summing near ``1.0``.
            table_fontsize: Table cell font size in points.
        """
        ax.axis("off")
        if title:
            ax.set_title(title, fontsize=self.font_size, fontweight="bold", pad=6)
        if not headers or not rows:
            return

        n_cols = len(headers)
        widths = col_widths if (col_widths is not None and len(col_widths) == n_cols) else [1.0 / n_cols] * n_cols
        tbl = ax.table(
            cellText=rows,
            colLabels=headers,
            colWidths=widths,
            loc="center",
            cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(table_fontsize)

        n_rows_total = len(rows) + 1
        row_height = min(1.55, max(1.08, 12.0 / max(n_rows_total, 1)))
        tbl.scale(1.0, row_height)

        for (r_idx, c_idx), cell in tbl.get_celld().items():
            cell.set_edgecolor("#CBD5E1")
            cell.set_linewidth(0.6)
            if r_idx == 0:
                cell.set_facecolor("#1E293B")
                cell.set_text_props(color="white", fontweight="bold")
            else:
                cell.set_facecolor("#F8FAFC" if r_idx % 2 == 1 else "#FFFFFF")
                cell.set_text_props(color="#0F172A")
                if c_idx == 0:
                    cell.set_text_props(color="#0F172A", fontweight="bold")

    def render_dashboard(
        self,
        out_path: str | Path,
        suptitle: str,
        subtitle: str,
        panels: list[TopologyPanelSpec],
        cbar_label: str,
        table_title: str,
        table_headers: list[str],
        table_rows: list[list[str]],
        plot_callback: Callable[[Axes], None] | None = None,
        figsize: tuple[float, float] | None = None,
        cmap_name: str = DEFAULT_CMAP_NAME,
        col_widths: list[float] | None = None,
        table_fontsize: float = 7.8,
    ) -> Path:
        """Render a 2-row engineering dashboard with 1–3 solid 3D topology panels, 1 colorbar, chart, and table.

        Args:
            out_path: Destination PNG file path.
            suptitle: Main dashboard title.
            subtitle: Secondary summary subtitle (mesh, material, BC, optimizer settings).
            panels: List of 1 to 3 ``TopologyPanelSpec`` objects for the top row.
            cbar_label: Label for the single shared colorbar.
            table_title: Title for the quantitative summary table.
            table_headers: Column header labels.
            table_rows: Table rows.
            plot_callback: Optional callback ``fn(ax)`` drawing a 2D diagnostic plot in bottom-left.
            figsize: Optional ``(width, height)`` override in inches.
            cmap_name: Matplotlib colormap name.
            col_widths: Optional table column widths.
            table_fontsize: Table cell font size in points.

        Returns:
            Resolved output ``Path`` of the saved PNG file.
        """
        if not panels:
            raise ValueError("panels must contain at least one TopologyPanelSpec.")

        configure_matplotlib_korean(self.font_size)
        n_panels = len(panels)
        fig = plt.figure(figsize=figsize or DEFAULT_FIGSIZE_DASHBOARD, dpi=self.dpi)
        try:
            gs = GridSpec(2, n_panels, figure=fig, height_ratios=[1.22, 1.0], hspace=0.34, wspace=0.18)

            vmax = self._compute_global_vmax(panels)
            mappable = None
            for idx, panel in enumerate(panels):
                ax_3d = fig.add_subplot(gs[0, idx], projection="3d")
                mappable = self.render_topology_panel(ax_3d, panel, vmax=vmax, cmap_name=cmap_name)

            if plot_callback is not None and n_panels >= 2:
                ax_plot = fig.add_subplot(gs[1, 0])
                plot_callback(ax_plot)
                ax_tbl = fig.add_subplot(gs[1, 1:])
            elif plot_callback is not None and n_panels == 1:
                gs_bot = gs[1, 0].subgridspec(1, 2, wspace=0.22)
                ax_plot = fig.add_subplot(gs_bot[0, 0])
                plot_callback(ax_plot)
                ax_tbl = fig.add_subplot(gs_bot[0, 1])
            else:
                ax_tbl = fig.add_subplot(gs[1, :])

            self.render_metrics_table(
                ax_tbl,
                title=table_title,
                headers=table_headers,
                rows=table_rows,
                col_widths=col_widths,
                table_fontsize=table_fontsize,
            )

            fig.suptitle(suptitle, fontsize=self.font_size + 3, fontweight="bold", y=0.972)
            if subtitle:
                fig.text(0.45, 0.930, subtitle, ha="center", va="center", fontsize=self.font_size, color="#334155")

            right_rect = 0.835 if n_panels >= 3 else 0.885
            cax_left = 0.912
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                fig.tight_layout(rect=(0.01, 0.095, right_rect, 0.895))
            if n_panels >= 3:
                fig.subplots_adjust(left=0.06, right=0.84, bottom=0.13, top=0.875, hspace=0.38, wspace=0.20)
            if mappable is not None:
                cax = fig.add_axes((cax_left, 0.49 if n_panels >= 3 else 0.50, 0.015, 0.37 if n_panels >= 3 else 0.36))
                cbar = fig.colorbar(mappable, cax=cax)
                cbar.set_label(cbar_label, fontsize=self.font_size)
                cbar.ax.tick_params(labelsize=max(self.font_size - 1, 7))

            out = Path(out_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=self.dpi, facecolor="white")
            return out
        finally:
            plt.close(fig)

    def render_multi_topology_dashboard(
        self,
        out_path: str | Path,
        suptitle: str,
        subtitle: str,
        panels: list[TopologyPanelSpec],
        cbar_label: str,
        table_title: str,
        table_headers: list[str],
        table_rows: list[list[str]],
        plot_callback: Callable[[Axes], None] | None = None,
        figsize: tuple[float, float] | None = None,
        cmap_name: str = DEFAULT_CMAP_NAME,
        col_widths: list[float] | None = None,
        table_fontsize: float = 7.4,
    ) -> Path:
        """Render a 2×3 multi-topology dashboard (4 or 5 solid 3D panels, 1 colorbar, table & optional chart).

        Layout:
            - 5 panels: ``(0,0),(0,1),(0,2),(1,0),(1,1)`` hold 3D topologies; ``(1,2)`` holds table.
            - 4 panels + ``plot_callback``: ``(0,0),(0,1),(0,2),(1,0)`` hold 3D topologies;
              ``(1,1)`` holds chart; ``(1,2)`` holds table.
            - 4 panels without ``plot_callback``: ``(1,1:)`` spans the table cleanly.

        Args:
            out_path: Destination PNG file path.
            suptitle: Main dashboard title.
            subtitle: Secondary summary subtitle.
            panels: List of 4 or 5 ``TopologyPanelSpec`` objects.
            cbar_label: Label for the single shared colorbar.
            table_title: Title for the summary table.
            table_headers: Column header labels.
            table_rows: Table rows.
            plot_callback: Optional 2D chart callback for cell ``(1,1)`` when ``len(panels) == 4``.
            figsize: Optional ``(width, height)`` override in inches.
            cmap_name: Matplotlib colormap name.
            col_widths: Optional table column widths.
            table_fontsize: Table cell font size in points.

        Returns:
            Resolved output ``Path`` of the saved PNG file.
        """
        if len(panels) not in (4, 5):
            raise ValueError(f"render_multi_topology_dashboard expects 4 or 5 panels, got {len(panels)}.")

        configure_matplotlib_korean(self.font_size)
        fig = plt.figure(figsize=figsize or DEFAULT_FIGSIZE_MULTI_GRID, dpi=self.dpi)
        try:
            gs = GridSpec(2, 3, figure=fig, height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.28)

            coords_3d = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
            vmax = self._compute_global_vmax(panels)
            mappable = None
            for idx, panel in enumerate(panels):
                r_i, c_i = coords_3d[idx]
                ax_3d = fig.add_subplot(gs[r_i, c_i], projection="3d")
                mappable = self.render_topology_panel(ax_3d, panel, vmax=vmax, cmap_name=cmap_name)

            if len(panels) == 5:
                ax_tbl = fig.add_subplot(gs[1, 2])
            elif plot_callback is not None:
                ax_plot = fig.add_subplot(gs[1, 1])
                plot_callback(ax_plot)
                ax_tbl = fig.add_subplot(gs[1, 2])
            else:
                ax_tbl = fig.add_subplot(gs[1, 1:])

            self.render_metrics_table(
                ax_tbl,
                title=table_title,
                headers=table_headers,
                rows=table_rows,
                col_widths=col_widths,
                table_fontsize=table_fontsize,
            )

            fig.suptitle(suptitle, fontsize=self.font_size + 3, fontweight="bold", y=0.972)
            if subtitle:
                fig.text(0.45, 0.930, subtitle, ha="center", va="center", fontsize=self.font_size, color="#334155")

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                fig.tight_layout(rect=(0.01, 0.04, 0.875, 0.895))
            fig.subplots_adjust(left=0.02, right=0.855, bottom=0.08, top=0.865, hspace=0.42, wspace=0.26)
            if mappable is not None:
                cax = fig.add_axes((0.918, 0.22, 0.015, 0.56))
                cbar = fig.colorbar(mappable, cax=cax)
                cbar.set_label(cbar_label, fontsize=self.font_size)
                cbar.ax.tick_params(labelsize=max(self.font_size - 1, 7))

            out = Path(out_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=self.dpi, facecolor="white")
            return out
        finally:
            plt.close(fig)

    def render_paired_comparison_dashboard(
        self,
        out_path: str | Path,
        suptitle: str,
        subtitle: str,
        panels_top: list[TopologyPanelSpec],
        panels_bottom: list[TopologyPanelSpec],
        row_labels: tuple[str, str],
        cbar_label: str,
        table_title: str,
        table_headers: list[str],
        table_rows: list[list[str]],
        plot_callback: Callable[[Axes], None] | None = None,
        figsize: tuple[float, float] | None = None,
        cmap_name: str = DEFAULT_CMAP_NAME,
        col_widths: list[float] | None = None,
        table_fontsize: float = 7.4,
        per_column_colorbar: bool = False,
        cbar_labels: list[str] | None = None,
    ) -> Path:
        """Render a 3×2 or 3×3 paired comparison dashboard (top row vs bottom row, shared or per-column colorbars).

        Args:
            out_path: Destination PNG file path.
            suptitle: Main dashboard title.
            subtitle: Secondary summary subtitle.
            panels_top: Two or three ``TopologyPanelSpec`` objects for Row 0.
            panels_bottom: Matching ``TopologyPanelSpec`` objects for Row 1.
            row_labels: Vertical row banners ``(top_label, bottom_label)``.
            cbar_label: Default label for colorbar(s).
            table_title: Title for the quantitative summary table.
            table_headers: Column header labels.
            table_rows: Table rows.
            plot_callback: Optional 2D chart callback for bottom-left.
            figsize: Optional ``(width, height)`` override in inches.
            cmap_name: Matplotlib colormap name.
            col_widths: Optional table column widths.
            table_fontsize: Table cell font size in points.
            per_column_colorbar: When True, each column gets its own independent ``vmax`` and slim colorbar.
            cbar_labels: Optional per-column colorbar labels when ``per_column_colorbar=True``.

        Returns:
            Resolved output ``Path`` of the saved PNG file.
        """
        n_cols = len(panels_top)
        if n_cols != len(panels_bottom) or n_cols not in (2, 3):
            raise ValueError(
                f"render_paired_comparison_dashboard expects matching 2 or 3 top/bottom panels, "
                f"got {len(panels_top)} and {len(panels_bottom)}."
            )

        configure_matplotlib_korean(self.font_size)
        default_size = (14.4, 11.4) if n_cols == 2 else DEFAULT_FIGSIZE_PAIRED
        fig = plt.figure(figsize=figsize or default_size, dpi=self.dpi)
        try:
            gs = GridSpec(3, n_cols, figure=fig, height_ratios=[1.12, 1.12, 1.02 if len(table_rows) >= 10 else 0.92])

            all_panels = [*panels_top, *panels_bottom]
            global_vmax = self._compute_global_vmax(all_panels)
            mappable = None
            col_mappables: list[Any] = []
            top_axes: list[Any] = []
            bot_axes: list[Any] = []
            for col_idx in range(n_cols):
                col_vmax = (
                    self._compute_global_vmax([panels_top[col_idx], panels_bottom[col_idx]])
                    if per_column_colorbar
                    else global_vmax
                )
                ax_top = fig.add_subplot(gs[0, col_idx], projection="3d")
                m_top = self.render_topology_panel(ax_top, panels_top[col_idx], vmax=col_vmax, cmap_name=cmap_name)
                ax_bot = fig.add_subplot(gs[1, col_idx], projection="3d")
                mappable = self.render_topology_panel(ax_bot, panels_bottom[col_idx], vmax=col_vmax, cmap_name=cmap_name)
                col_mappables.append(mappable if mappable is not None else m_top)
                top_axes.append(ax_top)
                bot_axes.append(ax_bot)

            if plot_callback is not None:
                if n_cols == 2:
                    sub_gs = gs[2, :].subgridspec(1, 2, width_ratios=[1.0, 1.72], wspace=0.18)
                    ax_plot = fig.add_subplot(sub_gs[0, 0])
                    ax_tbl = fig.add_subplot(sub_gs[0, 1])
                else:
                    ax_plot = fig.add_subplot(gs[2, 0])
                    ax_tbl = fig.add_subplot(gs[2, 1:])
                plot_callback(ax_plot)
            else:
                ax_tbl = fig.add_subplot(gs[2, :])

            self.render_metrics_table(
                ax_tbl,
                title=table_title,
                headers=table_headers,
                rows=table_rows,
                col_widths=col_widths,
                table_fontsize=table_fontsize,
            )

            fig.suptitle(suptitle, fontsize=self.font_size + 3.5, fontweight="bold", y=0.972)
            if subtitle:
                fig.text(0.47, 0.938, subtitle, ha="center", va="center", fontsize=self.font_size, color="#334155")

            if per_column_colorbar:
                fig.subplots_adjust(left=0.045, right=0.845, bottom=0.065, top=0.892, hspace=0.38, wspace=0.52)
            else:
                fig.subplots_adjust(left=0.055, right=0.865, bottom=0.065, top=0.892, hspace=0.38, wspace=0.18)

            fig.text(
                0.018,
                0.755,
                row_labels[0],
                ha="center",
                va="center",
                rotation=90,
                fontsize=self.font_size + 0.5,
                fontweight="bold",
                color="#0F766E",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#CCFBF1", "edgecolor": "#0F766E", "lw": 0.9},
            )
            fig.text(
                0.018,
                0.445,
                row_labels[1],
                ha="center",
                va="center",
                rotation=90,
                fontsize=self.font_size + 0.5,
                fontweight="bold",
                color="#1E3A8A",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#DBEAFE", "edgecolor": "#1E3A8A", "lw": 0.9},
            )

            if per_column_colorbar:
                for col_idx in range(n_cols):
                    p_top = top_axes[col_idx].get_position()
                    p_bot = bot_axes[col_idx].get_position()
                    cax = fig.add_axes((p_top.x1 + 0.068, p_bot.y0 + 0.01, 0.013, (p_top.y1 - p_bot.y0) - 0.02))
                    cbar = fig.colorbar(col_mappables[col_idx], cax=cax)
                    lbl = cbar_labels[col_idx] if (cbar_labels is not None and col_idx < len(cbar_labels)) else cbar_label
                    cbar.set_label(lbl, fontsize=self.font_size)
                    cbar.ax.tick_params(labelsize=max(self.font_size - 1, 7))
            elif mappable is not None:
                cax = fig.add_axes((0.908, 0.355, 0.015, 0.505))
                cbar = fig.colorbar(mappable, cax=cax)
                cbar.set_label(cbar_label, fontsize=self.font_size)
                cbar.ax.tick_params(labelsize=max(self.font_size - 1, 7))

            out = Path(out_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=self.dpi, facecolor="white")
            return out
        finally:
            plt.close(fig)
