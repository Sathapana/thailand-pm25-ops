"""Build a zero-dependency Static HTML Observability Dashboard for GitHub Pages and Hugging Face Static Spaces.

Reads persisted Parquet/JSON ledgers via ``app.dashboard`` helpers and produces:
- ``site/index.html``: Self-contained responsive HTML + inline SVG charts (no Streamlit/Plotly runtime required)
- ``site/evidently_report.html``: Copied drift/regression HTML report when available
- ``site/README.md``: Hugging Face Spaces ``sdk: static`` frontmatter
"""

from __future__ import annotations

import argparse
import html
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.content import CITY_NAMES, city_name, order_cities
from app.dashboard import (
    DEFAULT_LEDGER_DIR,
    DEFAULT_REPORT_DIR,
    THAI_PCD_ORANGE,
    THAI_PCD_RED,
    compute_dashboard_kpis,
    extract_quota_pct,
    get_dual_gate_badge,
    load_drift_artifacts,
    load_ledger_data,
)

STATIC_SPACE_README = """---
title: Bangkok & Multi-City PM2.5 MLOps Dashboard
emoji: 🌫️
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
---

# Bangkok & Multi-City Hourly PM2.5 MLOps Dashboard (Static Build)

Auto-generated hourly by GitHub Actions from Open-Meteo Air Quality & Weather Forecast APIs (`CC BY 4.0`).
"""


def _fmt_num(val: float | None, suffix: str = "", digits: int = 2) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):.{digits}f}{suffix}"


def _build_svg_chart(df: pd.DataFrame, title: str, *, max_gap_hours: float = 3.0) -> str:
    """Render a lightweight inline SVG line chart comparing Actual, Prediction, and CAMS."""
    if df is None or df.empty or "target_time_utc" not in df.columns:
        return f'<div class="empty-chart">No reconciled series available for {html.escape(title)}</div>'

    plot_df = df.copy()
    plot_df["target_time_utc"] = pd.to_datetime(plot_df["target_time_utc"], utc=True, errors="coerce")
    plot_df = plot_df.dropna(subset=["target_time_utc"]).sort_values("target_time_utc").tail(72).reset_index(drop=True)
    if plot_df.empty:
        return f'<div class="empty-chart">No reconciled series available for {html.escape(title)}</div>'

    width, height = 640, 220
    pad_l, pad_r, pad_t, pad_b = 44, 16, 20, 28
    inner_w = width - pad_l - pad_r
    inner_h = height - pad_t - pad_b

    series_cols = [c for c in ("y_actual", "y_pred", "cams_pm2_5_forecast") if c in plot_df.columns]
    vals: list[float] = [THAI_PCD_ORANGE]
    for col in series_cols:
        vals.extend(pd.to_numeric(plot_df[col], errors="coerce").dropna().tolist())
    max_y = max(vals + [45.0]) * 1.1
    min_y = 0.0

    t_min = plot_df["target_time_utc"].iloc[0]
    offsets = (plot_df["target_time_utc"] - t_min).dt.total_seconds().to_numpy(dtype=float)
    span_sec = float(offsets[-1]) if len(offsets) > 1 else 0.0
    gap_sec = max_gap_hours * 3600.0

    def x_px(sec: float) -> float:
        if span_sec <= 0.0:
            return pad_l + inner_w / 2.0
        return pad_l + (sec / span_sec) * inner_w

    def y_px(v: float) -> float:
        frac = (v - min_y) / max(1e-6, (max_y - min_y))
        return pad_t + inner_h - frac * inner_h

    def polyline(col: str, color: str, dash: str = "") -> str:
        if col not in plot_df.columns:
            return ""
        segments: list[list[tuple[float, float]]] = []
        current: list[tuple[float, float]] = []
        prev_sec: float | None = None
        for sec, raw_v in zip(offsets, pd.to_numeric(plot_df[col], errors="coerce"), strict=True):
            if pd.isna(raw_v):
                if current:
                    segments.append(current)
                    current = []
                prev_sec = None
                continue
            if prev_sec is not None and (sec - prev_sec) > gap_sec and current:
                segments.append(current)
                current = []
            current.append((x_px(float(sec)), y_px(float(raw_v))))
            prev_sec = float(sec)
        if current:
            segments.append(current)
        if not segments:
            return ""
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts: list[str] = []
        for seg in segments:
            if len(seg) >= 2:
                pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in seg)
                parts.append(
                    f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{dash_attr} points="{pts}" />'
                )
            else:
                x, y = seg[0]
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="{color}" />')
        return "\n".join(parts)

    orange_y = y_px(THAI_PCD_ORANGE)
    lines = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="{html.escape(title)}">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{inner_w}" height="{inner_h}" fill="#f8fafc" stroke="#e2e8f0" />',
        f'<line x1="{pad_l}" y1="{orange_y:.1f}" x2="{width - pad_r}" y2="{orange_y:.1f}" '
        f'stroke="#f97316" stroke-width="1.2" stroke-dasharray="4,4" />',
        f'<text x="{pad_l + 4}" y="{max(pad_t + 12, orange_y - 4):.1f}" font-size="10" fill="#c2410c">'
        f'Thai PCD {THAI_PCD_ORANGE} µg/m³</text>',
    ]
    if max_y >= THAI_PCD_RED:
        red_y = y_px(THAI_PCD_RED)
        lines.append(
            f'<line x1="{pad_l}" y1="{red_y:.1f}" x2="{width - pad_r}" y2="{red_y:.1f}" '
            f'stroke="#dc2626" stroke-width="1.2" stroke-dasharray="4,4" />'
        )

    for svg_part in (
        polyline("cams_pm2_5_forecast", "#94a3b8", "5,4"),
        polyline("y_pred", "#2563eb"),
        polyline("y_actual", "#0f172a"),
    ):
        if svg_part:
            lines.append(svg_part)

    start_lbl = plot_df["target_time_utc"].iloc[0].strftime("%Y-%m-%d %H:%M")
    end_lbl = plot_df["target_time_utc"].iloc[-1].strftime("%Y-%m-%d %H:%M")
    lines.extend(
        [
            f'<text x="{pad_l}" y="{pad_t + 10}" font-size="10" fill="#475569">{max_y:.0f}</text>',
            f'<text x="{pad_l}" y="{height - 8}" font-size="10" fill="#64748b">{html.escape(start_lbl)}</text>',
            f'<text x="{width - pad_r}" y="{height - 8}" text-anchor="end" font-size="10" fill="#64748b">{html.escape(end_lbl)}</text>',
            "</svg>",
        ]
    )
    return "\n".join(lines)


def build_static_site(
    ledger_dir: str | Path = DEFAULT_LEDGER_DIR,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    output_dir: str | Path = "site",
) -> dict[str, Any]:
    """Build static HTML dashboard artifacts in ``output_dir`` and return build metadata."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ledgers = load_ledger_data(ledger_dir)
    drift_data = load_drift_artifacts(report_dir)
    badge_label, badge_level = get_dual_gate_badge(drift_data)
    quota_pct = extract_quota_pct(ledgers.get("quota_status", {}))

    reconciled_df: pd.DataFrame = ledgers["reconciled"]
    predictions_df: pd.DataFrame = ledgers["predictions"]
    alerts_df: pd.DataFrame = ledgers["alerts"]

    has_evidently = False
    evidently_src = Path(report_dir) / "evidently_report.html"
    if evidently_src.exists():
        shutil.copy2(evidently_src, out_path / "evidently_report.html")
        has_evidently = True
    elif drift_data.get("html"):
        (out_path / "evidently_report.html").write_text(drift_data["html"], encoding="utf-8")
        has_evidently = True

    cards_html: list[str] = []
    charts_html: list[str] = []
    available_cities: set[str] = set()
    if not reconciled_df.empty and "city_id" in reconciled_df.columns:
        available_cities.update(reconciled_df["city_id"].dropna().astype(str).unique().tolist())
    if not predictions_df.empty and "city_id" in predictions_df.columns:
        available_cities.update(predictions_df["city_id"].dropna().astype(str).unique().tolist())
    cities = order_cities(available_cities) if available_cities else list(CITY_NAMES.keys())

    for city_id in cities:
        display_name = city_name(city_id, "en")
        for horizon_h in (6, 24):
            if not reconciled_df.empty and {"city_id", "horizon_h"}.issubset(reconciled_df.columns):
                sub = reconciled_df[
                    (reconciled_df["city_id"] == city_id)
                    & (reconciled_df["horizon_h"] == horizon_h)
                ]
            else:
                sub = pd.DataFrame()
            kpis = compute_dashboard_kpis(sub)
            latest_pred = None
            if (
                not predictions_df.empty
                and {"city_id", "horizon_h", "target_time_utc", "y_pred"}.issubset(predictions_df.columns)
            ):
                psub = predictions_df[
                    (predictions_df["city_id"] == city_id)
                    & (predictions_df["horizon_h"] == horizon_h)
                ].copy()
                if not psub.empty:
                    psub["target_time_utc"] = pd.to_datetime(psub["target_time_utc"], utc=True, errors="coerce")
                    psub = psub.dropna(subset=["target_time_utc", "y_pred"])
                    if "forecast_issue_time_utc" in psub.columns:
                        psub["forecast_issue_time_utc"] = pd.to_datetime(
                            psub["forecast_issue_time_utc"], utc=True, errors="coerce"
                        )
                        psub = psub.sort_values(["target_time_utc", "forecast_issue_time_utc"]).drop_duplicates(
                            subset=["target_time_utc"], keep="last"
                        )
                    else:
                        psub = psub.sort_values("target_time_utc").drop_duplicates(
                            subset=["target_time_utc"], keep="last"
                        )
                    if not psub.empty:
                        latest_pred = float(psub["y_pred"].iloc[-1])

            cards_html.append(
                f"""
                <div class="card">
                  <div class="card-title">{html.escape(display_name)} (+{horizon_h}h)</div>
                  <div class="metric-row"><span>Latest Pred:</span><strong>{_fmt_num(latest_pred, " µg/m³")}</strong></div>
                  <div class="metric-row"><span>MAE:</span><strong>{_fmt_num(kpis.get("mae"), " µg/m³")}</strong></div>
                  <div class="metric-row"><span>RMSE:</span><strong>{_fmt_num(kpis.get("rmse"), " µg/m³")}</strong></div>
                  <div class="metric-row"><span>Peak MAE (&gt;37.5):</span><strong>{_fmt_num(kpis.get("peak_mae_37_5"), " µg/m³")}</strong></div>
                  <div class="metric-row"><span>SS_CAMS:</span><strong>{_fmt_num(kpis.get("ss_cams"), "", 3)}</strong></div>
                </div>
                """
            )
            charts_html.append(
                f"""
                <div class="chart-box">
                  <h3>{html.escape(display_name)} — +{horizon_h}h Horizon</h3>
                  {_build_svg_chart(sub, f"{display_name} +{horizon_h}h")}
                </div>
                """
            )

    alerts_rows = ""
    if not alerts_df.empty:
        for _, row in alerts_df.head(15).iterrows():
            alerts_rows += (
                "<tr>"
                f"<td>{html.escape(str(row.get('city_id', '')))}</td>"
                f"<td>{html.escape(str(row.get('severity', '')))}</td>"
                f"<td>{html.escape(str(row.get('start_utc', '')))}</td>"
                f"<td>{html.escape(str(row.get('end_utc', '')))}</td>"
                f"<td>{_fmt_num(row.get('peak_pm2_5'), ' µg/m³', 1)}</td>"
                f"<td>{html.escape(str(row.get('status', '')))}</td>"
                "</tr>"
            )
    else:
        alerts_rows = '<tr><td colspan="6">No active or recent alert episodes.</td></tr>'

    demo_banner = (
        '<div class="banner warn">Demo Mode: showing synthetic 7-day baseline ledgers.</div>'
        if ledgers["is_demo"]
        else '<div class="banner ok">Live Open-Meteo Ledgers Active (CC BY 4.0, Keyless).</div>'
    )
    evidently_link = (
        '<a class="btn" href="evidently_report.html" target="_blank" rel="noopener noreferrer">'
        "Open Drift &amp; Evidently HTML Report</a>"
        if has_evidently
        else ""
    )
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Bangkok &amp; Multi-City PM2.5 MLOps Dashboard</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 0; background: #f1f5f9; color: #0f172a; }}
    .container {{ max-width: 1200px; margin: 0 auto; padding: 24px 16px; }}
    header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; }}
    h1 {{ margin: 0; font-size: 1.5rem; }}
    .meta {{ color: #475569; font-size: 0.9rem; }}
    .banner {{ padding: 10px 14px; border-radius: 8px; margin-bottom: 16px; font-weight: 500; }}
    .banner.ok {{ background: #dcfce7; color: #166534; }}
    .banner.warn {{ background: #fef9c3; color: #854d0e; }}
    .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.85rem; font-weight: 600; }}
    .badge.success {{ background: #dcfce7; color: #166534; }}
    .badge.warning {{ background: #fef3c7; color: #92400e; }}
    .badge.error {{ background: #fee2e2; color: #991b1b; }}
    .badge.info {{ background: #e0f2fe; color: #075985; }}
    .grid-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin-bottom: 20px; }}
    .card, .chart-box, .panel {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; }}
    .card-title {{ font-weight: 700; margin-bottom: 10px; color: #1e293b; }}
    .metric-row {{ display: flex; justify-content: space-between; font-size: 0.9rem; padding: 3px 0; border-bottom: 1px dashed #f1f5f9; }}
    .grid-charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; margin-bottom: 20px; }}
    .chart-box h3 {{ margin: 0 0 8px 0; font-size: 1rem; }}
    .chart-svg {{ width: 100%; height: auto; display: block; }}
    .legend {{ font-size: 0.85rem; color: #475569; margin-bottom: 12px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ text-align: left; padding: 8px; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f8fafc; }}
    .btn {{ display: inline-block; padding: 8px 12px; background: #2563eb; color: #fff; text-decoration: none; border-radius: 6px; font-size: 0.9rem; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Bangkok &amp; Multi-City PM2.5 MLOps Observability</h1>
        <div class="meta">Built: {html.escape(generated_at)} &bull; Open-Meteo Quota: {_fmt_num(quota_pct, "%")} &bull; Dual-Gate: <span class="badge {html.escape(badge_level)}">{html.escape(badge_label)}</span></div>
      </div>
      <div>{evidently_link}</div>
    </header>
    {demo_banner}
    <div class="grid-cards">
      {"".join(cards_html)}
    </div>
    <div class="legend">Legend: <strong>Black</strong> = Actual PM2.5 (Thai PCD station median) &bull; <strong style="color:#2563eb">Blue</strong> = Model Prediction &bull; <strong style="color:#64748b">Dashed Gray</strong> = Raw CAMS Global</div>
    <div class="grid-charts">
      {"".join(charts_html)}
    </div>
    <div class="panel">
      <h3>Alert Episodes (2h Persistence / 6h Cooldown)</h3>
      <table>
        <thead>
          <tr><th>City</th><th>Severity</th><th>Start (UTC)</th><th>End (UTC)</th><th>Peak PM2.5</th><th>Status</th></tr>
        </thead>
        <tbody>{alerts_rows}</tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""
    (out_path / "index.html").write_text(index_html, encoding="utf-8")
    (out_path / "README.md").write_text(STATIC_SPACE_README, encoding="utf-8")

    return {
        "output_dir": str(out_path),
        "is_demo": bool(ledgers["is_demo"]),
        "has_evidently": has_evidently,
        "reconciled_rows": len(reconciled_df),
        "alert_episodes": len(alerts_df),
        "dual_gate_badge": badge_label,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build static HTML observability dashboard.")
    parser.add_argument("--ledger-dir", default=str(DEFAULT_LEDGER_DIR))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--output-dir", default="site")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = build_static_site(
        ledger_dir=args.ledger_dir,
        report_dir=args.report_dir,
        output_dir=args.output_dir,
    )
    print(f"Static dashboard built: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
