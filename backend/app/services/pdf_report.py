"""Publication-grade PDF report generator (ReportLab + Matplotlib Agg)."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _render_map_figure(npz_path: Path, stats: dict[str, Any]) -> bytes:
    """Render a 5-panel figure: RGB A, RGB B, Class A, Class B, Change + Uncertain."""
    data = np.load(npz_path, allow_pickle=False)
    inside = data["inside"].astype(bool)
    rgb_a = np.transpose(data["rgb_a"], (1, 2, 0))
    rgb_b = np.transpose(data["rgb_b"], (1, 2, 0))
    cls_a = data["cls_a"]
    cls_b = data["cls_b"]
    status = data["status"]

    def _prep_rgb(arr: np.ndarray) -> np.ndarray:
        if arr.dtype == np.uint8:
            out = arr.astype(np.float32) / 255.0
        else:
            out = np.clip(np.nan_to_num(arr, nan=0.0) / 0.30, 0.0, 1.0) ** (1.0 / 1.15)
        dimmed = np.where(inside[..., None], out, out * 0.25)
        return dimmed

    cls_cmap = ListedColormap(["#2B83BA", "#2CA02C", "#D7191C", "#B89B74", "#E5E7EB"])
    ca_plot = np.where(inside & (cls_a < 4), cls_a, 4)
    cb_plot = np.where(inside & (cls_b < 4), cls_b, 4)

    # Change panel: 0=bg, 1=->water, 2=->veg, 3=->built, 4=->bare, 5=uncertain, 6=below_mmu
    chg_plot = np.zeros_like(status, dtype=np.uint8)
    chg_plot[inside & (status == 1) & (cls_b == 0)] = 1
    chg_plot[inside & (status == 1) & (cls_b == 1)] = 2
    chg_plot[inside & (status == 1) & (cls_b == 2)] = 3
    chg_plot[inside & (status == 1) & (cls_b == 3)] = 4
    chg_plot[inside & (status == 3)] = 5
    chg_plot[inside & (status == 2)] = 6
    chg_cmap = ListedColormap(["#F3F4F6", "#38BDF8", "#4ADE80", "#EF4444", "#F59E0B", "#D946EF", "#94A3B8"])

    ya, yb = stats["year_a"], stats["year_b"]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), dpi=160)
    axes[0, 0].imshow(_prep_rgb(rgb_a)); axes[0, 0].set_title(f"{ya} Sentinel-2 RGB", fontsize=9)
    axes[0, 1].imshow(_prep_rgb(rgb_b)); axes[0, 1].set_title(f"{yb} Sentinel-2 RGB", fontsize=9)
    axes[0, 2].axis("off")
    axes[0, 2].legend(
        handles=[
            Patch(color="#2B83BA", label="Water"),
            Patch(color="#2CA02C", label="Vegetation"),
            Patch(color="#D7191C", label="Built-up"),
            Patch(color="#B89B74", label="Bare land"),
            Patch(color="#D946EF", label="Uncertain (conf < tau)"),
            Patch(color="#94A3B8", label=f"Filtered (< {stats['min_change_patch_ha']} ha)"),
        ],
        loc="center",
        fontsize=8,
        frameon=True,
        title="Map Legend",
        title_fontsize=9,
    )

    axes[1, 0].imshow(ca_plot, cmap=cls_cmap, vmin=0, vmax=4); axes[1, 0].set_title(f"{ya} Land Cover (4-class)", fontsize=9)
    axes[1, 1].imshow(cb_plot, cmap=cls_cmap, vmin=0, vmax=4); axes[1, 1].set_title(f"{yb} Land Cover (4-class)", fontsize=9)
    axes[1, 2].imshow(chg_plot, cmap=chg_cmap, vmin=0, vmax=6); axes[1, 2].set_title(f"Change {ya} → {yb} (post-MMU)", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def generate_pdf_report(cache_dir: Path, stats: dict[str, Any]) -> Path:
    """Generate and cache the PDF report for a completed job."""
    pdf_path = cache_dir / "report.pdf"
    if pdf_path.exists():
        return pdf_path

    npz_path = cache_dir / "layers.npz"
    map_png = _render_map_figure(npz_path, stats)

    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("TitleLS", parent=styles["Title"], fontSize=18, spaceAfter=6, textColor=colors.HexColor("#0F172A"))
    h2_s = ParagraphStyle("H2LS", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#1E293B"))
    body_s = ParagraphStyle("BodyLS", parent=styles["BodyText"], fontSize=8.5, leading=12)
    warn_s = ParagraphStyle(
        "WarnLS", parent=styles["BodyText"], fontSize=8.5, leading=11.5,
        textColor=colors.HexColor("#92400E"), backColor=colors.HexColor("#FEF3C7"),
        borderPadding=6, spaceBefore=6, spaceAfter=8,
    )

    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=A4,
        leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.4 * cm, bottomMargin=1.4 * cm,
        title=f"LandShift Report ({stats['year_a']} to {stats['year_b']})",
    )
    story: list[Any] = []

    # Header & Disclaimer
    story.append(Paragraph("LandShift — Visible Land Cover Change Report", title_s))
    story.append(Paragraph(
        f"Greater Noida, India &nbsp;|&nbsp; <b>{stats['year_a']} → {stats['year_b']}</b> "
        f"&nbsp;|&nbsp; Season: <b>{stats['season']} (Feb 15 – Mar 31)</b> &nbsp;|&nbsp; "
        f"Area: <b>{stats['area_ha']:.2f} ha</b>",
        body_s,
    ))
    story.append(Paragraph(
        f"<b>IMPORTANT DISCLAIMER:</b> {stats['disclaimer']}",
        warn_s,
    ))

    # Metadata Table
    im = stats["imagery_meta"]
    meta_rows = [
        ["Parameter", "Value", "Parameter", "Value"],
        ["Year A Window", f"{im['year_a']['date_start']} to {im['year_a']['date_end']}", "Year B Window", f"{im['year_b']['date_start']} to {im['year_b']['date_end']}"],
        ["Year A S2 / DW Scenes", f"{im['year_a']['s2_scene_count']} / {im['year_a']['dw_scene_count']} (med n_obs={im['year_a']['n_obs_median']})", "Year B S2 / DW Scenes", f"{im['year_b']['s2_scene_count']} / {im['year_b']['dw_scene_count']} (med n_obs={im['year_b']['n_obs_median']})"],
        ["Model Version", stats["model_version"], "Confidence Threshold (τ)", f"{stats['confidence_threshold']:.2f}"],
        ["Min Change Patch (MMU)", f"{stats['min_change_patch_ha']:.2f} ha ({stats['mmu_connectivity']}-conn)", "Generated (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")],
        ["Cache Key", stats["cache_key"][:16] + "…", "Resolution / CRS", f"{stats['pixel_size_m']} m / EPSG:32643"],
    ]
    t_meta = Table(meta_rows, colWidths=[3.7 * cm, 5.2 * cm, 3.8 * cm, 5.2 * cm])
    t_meta.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_meta)
    story.append(Spacer(1, 0.3 * cm))

    # Map figure
    story.append(Paragraph("Satellite Composites, Land Cover & Change Maps", h2_s))
    img_rl = RLImage(io.BytesIO(map_png), width=17.8 * cm, height=10.5 * cm)
    story.append(img_rl)
    story.append(Spacer(1, 0.25 * cm))

    # Per-class hectare table
    story.append(Paragraph("Area Change Summary (Hectares, EPSG:32643)", h2_s))
    cls_rows = [["Class", f"{stats['year_a']} (ha)", f"{stats['year_b']} (ha)", "Gained (ha)*", "Lost (ha)*", "Net (ha)*"]]
    for c in stats["per_class"]:
        cls_rows.append([
            c["label"], f"{c['year_a_ha']:.2f}", f"{c['year_b_ha']:.2f}",
            f"+{c['gained_ha']:.2f}", f"-{c['lost_ha']:.2f}", f"{c['net_ha']:+.2f}",
        ])
    t_cls = Table(cls_rows, colWidths=[4.5 * cm, 2.7 * cm, 2.7 * cm, 2.7 * cm, 2.7 * cm, 2.6 * cm])
    t_cls.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
    ]))
    story.append(t_cls)
    story.append(Paragraph("*Confident transitions only (conf ≥ τ and connected patch ≥ MMU).", ParagraphStyle("Foot", parent=body_s, fontSize=7, textColor=colors.HexColor("#64748B"))))

    # Page 2: Accounting, Transition Matrix, Validation Metrics, Limitations, Attributions
    story.append(PageBreak())
    rec = stats["reconciliation"]
    story.append(Paragraph("Area Accounting Reconciliation", h2_s))
    rec_rows = [
        ["Bucket", "Hectares", "Share of AOI"],
        ["Stable (no change, confident)", f"{rec['no_change_ha']:.2f}", f"{100.0 * rec['no_change_ha'] / max(0.01, rec['total_ha']):.2f}%"],
        ["Changed (confident, ≥ MMU)", f"{rec['changed_confident_ha']:.2f}", f"{rec['changed_confident_pct']:.2f}%"],
        [f"Filtered below MMU (< {stats['min_change_patch_ha']:.2f} ha)", f"{rec['below_mmu_ha']:.2f}", f"{rec['below_mmu_pct']:.2f}%"],
        [f"Uncertain (conf < {stats['confidence_threshold']:.2f})", f"{rec['uncertain_ha']:.2f}", f"{rec['uncertain_pct']:.2f}%"],
        ["No data (low clear obs)", f"{rec['nodata_ha']:.2f}", f"{rec['nodata_pct']:.2f}%"],
        ["Total AOI", f"{rec['total_ha']:.2f}", "100.00%"],
    ]
    t_rec = Table(rec_rows, colWidths=[8.5 * cm, 4.7 * cm, 4.7 * cm])
    t_rec.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
    ]))
    story.append(t_rec)

    # 4x4 Transition matrix
    story.append(Paragraph(f"Confident Transition Matrix (ha): rows = {stats['year_a']}, cols = {stats['year_b']}", h2_s))
    labels = [c["label"] for c in stats["per_class"]]
    tm_rows = [["From \\ To"] + labels]
    for lbl, row_vals in zip(labels, stats["transition_matrix_ha"]):
        tm_rows.append([lbl] + [f"{v:.2f}" for v in row_vals])
    t_tm = Table(tm_rows, colWidths=[3.9 * cm] + [3.5 * cm] * len(labels))
    t_tm.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
    ]))
    story.append(t_tm)

    # Validation metrics
    vs = stats["validation_summary"]
    story.append(Paragraph(f"Model Quality Metrics ({stats['metrics_label']})", h2_s))
    story.append(Paragraph(
        f"<b>Note:</b> These metrics come from the 200-site paired validation split — "
        f"<i>{stats['metrics_label']}</i>. The 200-site locked test set remains unopened and unevaluated.",
        warn_s,
    ))
    chg = vs["change_at_frozen_tau"]
    mv_rows = [
        ["Metric", "Value"],
        ["Mean Macro-F1 (weighted / unweighted)", f"{vs['mean_macro_f1_weighted']:.3f} / {vs['mean_macro_f1_unweighted']:.3f}"],
        ["Mean mIoU (weighted / unweighted)", f"{vs['mean_miou_weighted']:.3f} / {vs['mean_miou_unweighted']:.3f}"],
        ["Overall Accuracy 2020 / 2025 (unweighted)", f"{vs['oa_2020_unweighted']:.3f} / {vs['oa_2025_unweighted']:.3f}"],
        [f"Binary Change P / R / F1 (post-MMU, τ={chg['tau']:.2f}, weighted)", f"{chg['all_w']['precision']:.3f} / {chg['all_w']['recall']:.3f} / {chg['all_w']['f1']:.3f}"],
        [f"Binary Change P / R / F1 (post-MMU, τ={chg['tau']:.2f}, unweighted)", f"{chg['all_u']['precision']:.3f} / {chg['all_u']['recall']:.3f} / {chg['all_u']['f1']:.3f}"],
        ["Uncertain share at frozen τ (val)", f"{chg['unc_pct']:.1f}% ({chg['conf_n']}/188 confident)"],
    ]
    t_mv = Table(mv_rows, colWidths=[10.5 * cm, 7.4 * cm])
    t_mv.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
    ]))
    story.append(t_mv)

    # Known Limitations
    story.append(Paragraph("Known Limitations", h2_s))
    for lim in stats["known_limitations"]:
        story.append(Paragraph(f"• {lim}", body_s))

    # Attributions
    story.append(Paragraph("Data Sources & Required Attributions", h2_s))
    for att in stats["attributions"]:
        story.append(Paragraph(f"• {att}", body_s))

    doc.build(story)
    return pdf_path
