"""Main Streamlit application for the AI Business Report Generation Agent."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
import streamlit as st

from config.prompts import DEFAULT_PROMPTS
from config.settings import (
    APP_SUBTITLE,
    APP_TITLE,
    CACHE_DIR,
    COLOR_PALETTE_PRESETS,
    CSS_PATH,
    DEFAULT_CHART_PALETTE,
    LOGO_PATH,
    MAX_FILE_SIZE_MB,
    OPENAI_MODEL,
    OUTPUT_REPORTS_DIR,
    SAMPLE_DATA_DIR,
    ensure_directories,
    get_openai_api_key,
)
from modules.ai_report_generator import AIReportGenerator
from modules.audit_logger import log_audit_event, read_audit_logs, read_genai_logs
from modules.auth import DEMO_ACCOUNTS_INFO, AuthManager, AuthenticatedUser
from modules.chart_engine import (
    export_chart_to_png,
    generate_auto_charts,
    generate_custom_chart,
)
from modules.data_loader import (
    DataIngestionError,
    LoadedDataset,
    get_cleaned_csv_bytes,
    load_dataset,
)
from modules.data_profiler import profile_dataset
from modules.database import DatabaseManager
from modules.metrics_engine import compute_metrics, extract_dashboard_kpis
from modules.pdf_exporter import export_report_to_pdf
from modules.report_layout import (
    ReportDocumentData,
    build_conclusion_text,
    split_risks_and_opportunities,
)
from modules.simulator import build_simulation_comparison_chart, run_what_if_simulation

# ---------------------------------------------------------------------------
# App Initialization & Styling
# ---------------------------------------------------------------------------
ensure_directories()
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


_load_css()


@st.cache_resource
def get_db() -> DatabaseManager:
    return DatabaseManager()


db = get_db()
auth_manager = AuthManager(db)


def _init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "current_user": None,
        "loaded_dataset": None,
        "data_profile": None,
        "computed_metrics": None,
        "auto_charts": None,
        "generated_report": None,
        "generated_pdf_path": None,
        "active_nav": "Dashboard",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()


def _switch_nav(target: str) -> None:
    st.session_state["active_nav"] = target


def _get_active_palette() -> List[str]:
    pal = db.get_setting("chart_palette", DEFAULT_CHART_PALETTE)
    return pal if isinstance(pal, list) and pal else DEFAULT_CHART_PALETTE


def _get_active_model() -> str:
    return str(db.get_setting("openai_model", OPENAI_MODEL) or OPENAI_MODEL)


def _get_active_prompts() -> Dict[str, str]:
    stored = db.get_setting("prompt_templates", DEFAULT_PROMPTS)
    return stored if isinstance(stored, dict) else DEFAULT_PROMPTS


def _analyze_and_store_dataset(loaded: LoadedDataset) -> None:
    """Compute profile, metrics, and charts for a newly loaded dataset and cache via joblib."""
    profile = profile_dataset(
        loaded.cleaned_df,
        date_cols=loaded.date_columns,
        num_cols=loaded.numerical_columns,
        cat_cols=loaded.categorical_columns,
        raw_df=loaded.raw_df,
    )
    metrics = compute_metrics(
        loaded.cleaned_df,
        date_cols=loaded.date_columns,
        num_cols=loaded.numerical_columns,
        cat_cols=loaded.categorical_columns,
    )
    charts = generate_auto_charts(
        loaded.cleaned_df,
        date_cols=loaded.date_columns,
        num_cols=loaded.numerical_columns,
        cat_cols=loaded.categorical_columns,
        palette=_get_active_palette(),
    )

    st.session_state["loaded_dataset"] = loaded
    st.session_state["data_profile"] = profile
    st.session_state["computed_metrics"] = metrics
    st.session_state["auto_charts"] = charts
    # Reset previous report when dataset changes
    st.session_state["generated_report"] = None
    st.session_state["generated_pdf_path"] = None

    # Persist lightweight reusable analysis snapshot using joblib
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"filename": loaded.filename, "profile": profile, "metrics": metrics},
            CACHE_DIR / "latest_analysis.joblib",
        )
    except Exception:
        pass


def _ensure_default_sample_loaded() -> None:
    """Load default sample dataset if none is loaded yet so dashboard works immediately."""
    if st.session_state["loaded_dataset"] is None:
        default_sample = SAMPLE_DATA_DIR / "sales_data.csv"
        if default_sample.exists():
            try:
                loaded = load_dataset(default_sample, filename="sales_data.csv")
                _analyze_and_store_dataset(loaded)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------
def _fmt_number(val: Optional[float], is_percent: bool = False) -> str:
    if val is None:
        return "N/A"
    if is_percent:
        return f"{val:+.2f}%"
    if abs(val) >= 1_000_000:
        return f"{val:,.0f}"
    if abs(val) >= 100:
        return f"{val:,.2f}"
    return f"{val:,.2f}"


def _render_kpi_card(
    label: str,
    value_str: str,
    delta: Optional[float] = None,
    trend: str = "",
    variant: str = "blue",
) -> None:
    card_cls = f"kpi-card {variant}" if variant in {"teal", "navy"} else "kpi-card"
    delta_html = ""
    if delta is not None:
        arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "■")
        d_cls = "up" if delta > 0 else ("down" if delta < 0 else "neutral")
        delta_html = f'<div class="kpi-delta {d_cls}">{arrow} {delta:+.2f}% ({trend})</div>'
    elif trend:
        delta_html = f'<div class="kpi-delta neutral">{trend}</div>'

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value_str}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_hero_banner() -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{APP_TITLE}</h1>
            <p>{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Authentication Gate
# ---------------------------------------------------------------------------
def _render_login_page() -> None:
    _render_hero_banner()
    col_left, col_right = st.columns([1.15, 1], gap="large")

    with col_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Sign In to Workspace")
        st.caption(
            "Role-Based Access Control (RBAC) protects dataset uploads, report generation, "
            "report history visibility, and system administration."
        )
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="e.g., analyst, manager, or admin")
            password = st.text_input("Password", type="password", placeholder="Enter password")
            submitted = st.form_submit_button("Sign In", type="primary", width="stretch")

            if submitted:
                user = auth_manager.authenticate(username, password)
                if user:
                    st.session_state["current_user"] = user
                    _ensure_default_sample_loaded()
                    st.rerun()
                else:
                    st.error("Invalid username or password, or account is inactive.")

        st.markdown("##### Quick Demo Account Sign-In")
        demo_cols = st.columns(3)
        for idx, acc in enumerate(DEMO_ACCOUNTS_INFO):
            with demo_cols[idx]:
                if st.button(
                    f"Login as {acc['role']}",
                    key=f"quick_login_{acc['username']}",
                    width="stretch",
                ):
                    user = auth_manager.authenticate(acc["username"], acc["password_hint"])
                    if user:
                        st.session_state["current_user"] = user
                        _ensure_default_sample_loaded()
                        st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Demo Accounts & RBAC Matrix")
        st.table(
            pd.DataFrame(
                [
                    {
                        "Username": "analyst",
                        "Password": "Analyst@123",
                        "Role": "Analyst",
                        "Key Capabilities": "Upload CSV/Excel, Analyze, Generate & Download Own Reports",
                    },
                    {
                        "Username": "manager",
                        "Password": "Manager@123",
                        "Role": "Manager",
                        "Key Capabilities": "View Dashboard, All Reports, Insights & Simulator (No Uploads/Config)",
                    },
                    {
                        "Username": "admin",
                        "Password": "Admin@123",
                        "Role": "Admin",
                        "Key Capabilities": "Full Access + User Roles, Audit Logs, Prompts, Colors & Cleanup",
                    },
                ]
            )
        )
        st.info(
            "Prototype Security Notice: Local SQLite + PBKDF2 authentication is provided for "
            "demonstration and requires production hardening (SSO/OAuth2, MFA, HTTPS) before enterprise deployment."
        )
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar Navigation & Dataset Selector
# ---------------------------------------------------------------------------
def _render_sidebar(user: AuthenticatedUser) -> str:
    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=76)
        st.markdown(f"### {user.full_name}")
        st.markdown(f'<span class="role-badge">{user.role}</span>', unsafe_allow_html=True)
        st.markdown("---")

        nav_options = [
            "Dashboard",
            "Report Generator",
            "Report Preview",
            "Report History",
            "What-If Simulator",
            "Admin Panel",
        ]
        selected_nav = st.radio(
            "Workspace Navigation",
            nav_options,
            key="active_nav",
        )

        st.markdown("---")
        st.markdown("#### Live Demo Dataset")
        sample_files = sorted([p.name for p in SAMPLE_DATA_DIR.glob("*.csv")])
        if sample_files:
            chosen_sample = st.selectbox(
                "Select Sample Dataset",
                sample_files,
                key="sidebar_sample_select",
            )
            if st.button("Load Sample Dataset", width="stretch"):
                try:
                    loaded = load_dataset(SAMPLE_DATA_DIR / chosen_sample, filename=chosen_sample)
                    _analyze_and_store_dataset(loaded)
                    st.success(f"Loaded {chosen_sample}")
                    st.rerun()
                except DataIngestionError as exc:
                    st.error(str(exc))

        active_ds: Optional[LoadedDataset] = st.session_state.get("loaded_dataset")
        if active_ds:
            st.caption(
                f"Active: **{active_ds.filename}** ({active_ds.dimensions[0]:,} rows × {active_ds.dimensions[1]} cols)"
            )

        ai_key_present = bool(get_openai_api_key() and get_openai_api_key() != "your_openai_api_key_here")
        st.caption(
            f"AI Engine: **{'OpenAI (' + _get_active_model() + ')' if ai_key_present else 'Rule-Based Fallback'}**"
        )

        st.markdown("---")
        if st.button("Logout", width="stretch"):
            st.session_state["current_user"] = None
            st.session_state["generated_report"] = None
            st.session_state["generated_pdf_path"] = None
            st.rerun()

    return selected_nav


# ---------------------------------------------------------------------------
# 1. Dashboard Section
# ---------------------------------------------------------------------------
def _render_dashboard(user: AuthenticatedUser) -> None:
    AuthManager.require_permission(user, "view_dashboard")
    _ensure_default_sample_loaded()

    st.header("Business Analytics Dashboard")
    loaded: Optional[LoadedDataset] = st.session_state.get("loaded_dataset")
    if loaded is None:
        st.warning("No dataset loaded yet. Select a sample dataset from the sidebar or upload one in Report Generator.")
        return

    df = loaded.cleaned_df.copy()

    # Dynamic Dataset Filters (date + categorical columns when present)
    with st.expander("Filter Active Dataset", expanded=False):
        filter_cols = st.columns(min(4, max(1, len(loaded.date_columns) + len(loaded.categorical_columns))))
        col_idx = 0
        for dcol in loaded.date_columns[:1]:
            periods = df[dcol].astype(str).unique().tolist()
            with filter_cols[col_idx % len(filter_cols)]:
                sel_periods = st.multiselect(f"Filter {dcol}", periods, default=periods, key=f"dash_f_{dcol}")
                if sel_periods:
                    df = df[df[dcol].astype(str).isin(sel_periods)]
            col_idx += 1

        for ccol in loaded.categorical_columns[:3]:
            cats = sorted(df[ccol].astype(str).unique().tolist())
            with filter_cols[col_idx % len(filter_cols)]:
                sel_cats = st.multiselect(f"Filter {ccol}", cats, default=cats, key=f"dash_f_{ccol}")
                if sel_cats:
                    df = df[df[ccol].astype(str).isin(sel_cats)]
            col_idx += 1

    if df.empty:
        st.warning("All rows were filtered out. Adjust your filter selections above.")
        return

    # Recompute filtered metrics dynamically so dashboard never shows stale/hardcoded numbers
    filtered_metrics = compute_metrics(
        df,
        date_cols=loaded.date_columns,
        num_cols=loaded.numerical_columns,
        cat_cols=loaded.categorical_columns,
    )
    owner_scope = None if AuthManager.has_permission(user, "view_all_reports") else user.username
    report_stats = db.get_report_stats(created_by_only=owner_scope)
    kpis = extract_dashboard_kpis(filtered_metrics, report_stats=report_stats)

    st.caption(
        f"Showing live analytics for **{loaded.filename}** — {len(df):,} filtered rows × {len(df.columns)} columns"
    )

    # Row 1: 4 Primary KPI Cards
    r1 = st.columns(4)
    with r1[0]:
        k = kpis["total_revenue"]
        _render_kpi_card(k["label"], _fmt_number(k["value"]), k["growth_rate"], k["trend"], variant="navy")
    with r1[1]:
        k = kpis["total_profit"]
        _render_kpi_card(k["label"], _fmt_number(k["value"]), k["growth_rate"], k["trend"], variant="teal")
    with r1[2]:
        k = kpis["total_expenses"]
        _render_kpi_card(k["label"], _fmt_number(k["value"]), k["growth_rate"], k["trend"], variant="blue")
    with r1[3]:
        k = kpis["total_units"]
        _render_kpi_card(k["label"], _fmt_number(k["value"]), k["growth_rate"], k["trend"], variant="navy")

    # Row 2: 4 Secondary KPI Cards
    r2 = st.columns(4)
    with r2[0]:
        k = kpis["average_revenue"]
        _render_kpi_card(k["label"], _fmt_number(k["value"]), trend=k["trend"], variant="blue")
    with r2[1]:
        k = kpis["growth_rate"]
        _render_kpi_card(k["label"], _fmt_number(k["value"], is_percent=True), trend=k["trend"], variant="teal")
    with r2[2]:
        k = kpis["reports_generated"]
        _render_kpi_card(k["label"], str(k["value"]), trend="Saved in SQLite", variant="navy")
    with r2[3]:
        k = kpis["latest_report_status"]
        _render_kpi_card(k["label"], str(k["value"]), trend=report_stats.get("latest_date", "")[:16], variant="blue")

    st.markdown("### Interactive Performance Visualizations")
    palette = _get_active_palette()
    charts = generate_auto_charts(
        df,
        date_cols=loaded.date_columns,
        num_cols=loaded.numerical_columns,
        cat_cols=loaded.categorical_columns,
        palette=palette,
        max_charts=6,
    )

    if charts:
        for i in range(0, len(charts), 2):
            c_pair = st.columns(2)
            for j in range(2):
                if i + j < len(charts):
                    ch = charts[i + j]
                    with c_pair[j]:
                        st.markdown('<div class="section-card">', unsafe_allow_html=True)
                        st.plotly_chart(ch["figure"], width="stretch", key=f"dash_chart_{ch['id']}_{i}_{j}")
                        st.caption(ch["description"])
                        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("Not enough columns to render automatic charts.")

    # Custom Chart Builder
    with st.expander("Customize Interactive Chart", expanded=False):
        cc1, cc2, cc3, cc4 = st.columns(4)
        with cc1:
            chart_choice = st.selectbox(
                "Chart Type",
                ["Line Chart", "Bar Chart", "Comparative Bar Chart", "Donut Chart", "Histogram"],
            )
        with cc2:
            x_options = loaded.date_columns + loaded.categorical_columns
            x_choice = st.selectbox("X / Category Column", x_options if x_options else df.columns.tolist())
        with cc3:
            y_choices = st.multiselect(
                "Y Numerical Column(s)",
                loaded.numerical_columns,
                default=loaded.numerical_columns[:1],
            )
        with cc4:
            agg_choice = st.selectbox("Aggregation", ["sum", "mean", "median", "max"])

        if st.button("Render Custom Chart"):
            try:
                custom_fig = generate_custom_chart(
                    df,
                    chart_type=chart_choice,
                    x_col=x_choice,
                    y_cols=y_choices,
                    agg_func=agg_choice,
                    palette=palette,
                )
                st.plotly_chart(custom_fig, width="stretch", key="dash_custom_chart")
            except ValueError as exc:
                st.warning(str(exc))


# ---------------------------------------------------------------------------
# 2. Report Generator Section
# ---------------------------------------------------------------------------
def _render_report_generator(user: AuthenticatedUser) -> None:
    st.header("Automated AI Business Report Generator")
    if not AuthManager.has_permission(user, "generate_report"):
        st.error(
            f"Access Restricted: Users with the '{user.role}' role cannot upload datasets or generate new reports. "
            "Please navigate to Report Preview or Report History."
        )
        return

    # Step 1: Upload CSV/Excel or pick sample dataset
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Step 1: Dataset Ingestion & Validation")
    up_col, demo_col = st.columns([1.4, 1])

    with up_col:
        uploaded_file = st.file_uploader(
            f"Upload Business Dataset (CSV or Excel, max {MAX_FILE_SIZE_MB} MB)",
            type=["csv", "xlsx", "xls"],
            key="report_gen_uploader",
        )
        if uploaded_file is not None:
            current_loaded: Optional[LoadedDataset] = st.session_state.get("loaded_dataset")
            if (
                current_loaded is None
                or current_loaded.filename != uploaded_file.name
                or current_loaded.file_size_bytes != uploaded_file.size
            ):
                try:
                    AuthManager.require_permission(user, "upload_data")
                    loaded = load_dataset(uploaded_file, filename=uploaded_file.name)
                    _analyze_and_store_dataset(loaded)
                    st.success(f"Successfully validated and ingested '{uploaded_file.name}'.")
                except PermissionError as exc:
                    st.error(str(exc))
                except DataIngestionError as exc:
                    st.error(f"Dataset Validation Error: {exc}")
                except Exception:
                    st.error("An unexpected error occurred while reading the uploaded file.")

    with demo_col:
        sample_files = sorted([p.name for p in SAMPLE_DATA_DIR.glob("*.csv")])
        sel_sample = st.selectbox("Or Run Live Demo Mode with Sample Dataset", sample_files, key="gen_sample_sel")
        if st.button("Use Selected Sample Dataset", width="stretch"):
            try:
                loaded = load_dataset(SAMPLE_DATA_DIR / sel_sample, filename=sel_sample)
                _analyze_and_store_dataset(loaded)
                st.success(f"Loaded sample dataset '{sel_sample}'.")
                st.rerun()
            except DataIngestionError as exc:
                st.error(str(exc))
    st.markdown("</div>", unsafe_allow_html=True)

    loaded: Optional[LoadedDataset] = st.session_state.get("loaded_dataset")
    if loaded is None:
        st.info("Upload a CSV/Excel dataset or select a sample dataset above to continue.")
        return

    profile: Dict[str, Any] = st.session_state["data_profile"]
    metrics: Dict[str, Any] = st.session_state["computed_metrics"]
    charts: List[Dict[str, Any]] = st.session_state["auto_charts"] or []

    # Step 2: Preview & Cleaning Info
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Step 2: Data Preview & Cleaning Summary")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Rows", f"{loaded.dimensions[0]:,}")
    d2.metric("Columns", f"{loaded.dimensions[1]}")
    d3.metric("Raw Missing %", f"{profile['missing_percentage']:.2f}%")
    d4.metric("Duplicate Rows", f"{profile['duplicate_rows']:,}")

    for w in loaded.warnings:
        st.info(w)

    tab_clean, tab_raw, tab_schema = st.tabs(["Cleaned Data Preview", "Original Raw Data Preview", "Column Types & Missing %"])
    with tab_clean:
        st.dataframe(loaded.cleaned_df.head(50), width="stretch")
        st.download_button(
            "Download Cleaned Dataset (CSV)",
            data=get_cleaned_csv_bytes(loaded.cleaned_df),
            file_name=f"cleaned_{Path(loaded.filename).stem}.csv",
            mime="text/csv",
        )
    with tab_raw:
        st.dataframe(loaded.raw_df.head(50), width="stretch")
    with tab_schema:
        st.dataframe(pd.DataFrame(loaded.column_info), width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    # Step 3 & 4: Data Profile & Metrics Engine
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Step 3 & 4: Automated Data Profile & Calculated Metrics")
    p_tab1, p_tab2, p_tab3 = st.tabs(["Numerical Metrics & Growth", "Column Quality Profile", "Anomalies & Date Ranges"])
    with p_tab1:
        num_rows = []
        for col, m in metrics.get("numerical_metrics", {}).items():
            num_rows.append(
                {
                    "Column": col,
                    "Total": m["total"],
                    "Average": m["average"],
                    "Median": m["median"],
                    "Min": m["min"],
                    "Max": m["max"],
                    "Std Dev": m["std"],
                    "Growth Rate %": m["growth_rate"] if m["growth_rate"] is not None else "N/A",
                    "Trend": m["trend_direction"],
                }
            )
        st.dataframe(pd.DataFrame(num_rows), width="stretch")
    with p_tab2:
        st.dataframe(pd.DataFrame(profile.get("column_profiles", [])), width="stretch")
    with p_tab3:
        if profile.get("date_ranges"):
            st.write("**Date / Period Ranges:**")
            st.json(profile["date_ranges"])
        if metrics.get("anomalies"):
            st.write("**Detected Anomalies & Significant Swings:**")
            for a in metrics["anomalies"]:
                st.warning(f"**{a['type']} ({a['column']})**: {a['description']}")
        else:
            st.success("No extreme statistical anomalies detected.")
    st.markdown("</div>", unsafe_allow_html=True)

    # Step 5: Interactive Charts
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Step 5: Generated Analytical Visualizations")
    if charts:
        cols = st.columns(2)
        for idx, ch in enumerate(charts[:4]):
            with cols[idx % 2]:
                st.plotly_chart(ch["figure"], width="stretch", key=f"gen_chart_{ch['id']}_{idx}")
    st.markdown("</div>", unsafe_allow_html=True)

    # Steps 6 - 11: AI Narrative Generation & PDF Compilation
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Steps 6–11: Generate AI Narrative, Preview & Executive PDF")
    st.caption(
        "Runs Executive Summary, Key Insights, Recommendations, Report Title/Subtitle, "
        "PNG chart rendering (Kaleido), ReportLab PDF export, SQLite history persistence, and audit logging."
    )

    if st.button("Generate Complete Executive Report & PDF", type="primary", width="stretch"):
        try:
            AuthManager.require_permission(user, "generate_report")
            start_time = time.perf_counter()
            report_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6].upper()
            generated_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

            progress = st.progress(0, text="Initializing AI Business Report pipeline...")
            ai_gen = AIReportGenerator(
                model_name=_get_active_model(),
                prompt_overrides=_get_active_prompts(),
            )

            # Step 6: Executive Summary
            progress.progress(20, text="Step 6/11: Generating Executive Summary...")
            summary_res = ai_gen.generate_executive_summary(metrics, profile, loaded.filename, report_id=report_id)

            # Step 7: Key Insights
            progress.progress(40, text="Step 7/11: Generating Verified Key Insights...")
            insights_res = ai_gen.generate_key_insights(metrics, profile, loaded.filename, report_id=report_id)

            # Step 8: Business Recommendations
            progress.progress(60, text="Step 8/11: Generating Actionable Recommendations...")
            recs_res = ai_gen.generate_recommendations(
                insights_res.content, metrics, profile, loaded.filename, report_id=report_id
            )

            # Step 9: Report Title & Subtitle
            progress.progress(72, text="Step 9/11: Generating Report Title & Subtitle...")
            title_res = ai_gen.generate_report_title_subtitle(metrics, profile, loaded.filename, report_id=report_id)

            # Step 10: Export Charts to PNG via Kaleido
            progress.progress(84, text="Step 10/11: Exporting Plotly Charts for PDF...")
            chart_images: List[Dict[str, str]] = []
            chart_warnings: List[str] = []
            img_dir = OUTPUT_REPORTS_DIR / "chart_cache" / report_id
            for idx, ch in enumerate(charts[:4]):
                ok, img_path, err_msg = export_chart_to_png(
                    ch["figure"], img_dir / f"chart_{idx + 1}.png"
                )
                if ok and img_path:
                    chart_images.append(
                        {
                            "title": ch["title"],
                            "description": ch["description"],
                            "path": str(img_path),
                        }
                    )
                else:
                    chart_warnings.append(err_msg)

            overall_mode = (
                "openai"
                if all(r.mode == "openai" for r in (summary_res, insights_res, recs_res, title_res))
                else "fallback"
            )
            conclusion = build_conclusion_text(
                loaded.filename, metrics, recs_res.content, overall_mode
            )

            report_doc = ReportDocumentData(
                report_id=report_id,
                dataset_name=loaded.filename,
                generated_date=generated_date,
                generated_by=user.full_name,
                user_role=user.role,
                title=title_res.content["title"],
                subtitle=title_res.content["subtitle"],
                executive_summary=summary_res.content,
                narrative_mode=overall_mode,
                model_name=summary_res.model_name,
                profile=profile,
                metrics=metrics,
                insights=insights_res.content,
                recommendations=recs_res.content,
                chart_specs=charts,
                chart_image_paths=chart_images,
                conclusion=conclusion,
            )

            # Step 11: Export PDF via ReportLab
            progress.progress(94, text="Step 11/11: Building Executive A4 PDF...")
            pdf_path = export_report_to_pdf(report_doc, output_dir=OUTPUT_REPORTS_DIR, logo_path=LOGO_PATH)
            duration = round(time.perf_counter() - start_time, 3)

            report_status = (
                "Completed (OpenAI)"
                if overall_mode == "openai"
                else "Completed (Statistical Fallback)"
            )

            db.save_report(
                report_id=report_id,
                dataset_filename=loaded.filename,
                report_title=report_doc.title,
                report_subtitle=report_doc.subtitle,
                generation_date=generated_date,
                created_by=user.username,
                user_role=user.role,
                report_status=report_status,
                pdf_file_path=str(pdf_path),
                summary=report_doc.executive_summary,
                generation_duration=duration,
                metadata={
                    "narrative_mode": overall_mode,
                    "model_name": report_doc.model_name,
                    "rows": profile["total_rows"],
                    "columns": profile["total_columns"],
                    "charts_embedded": len(chart_images),
                },
            )

            log_audit_event(
                report_id=report_id,
                user=user.username,
                role=user.role,
                dataset_filename=loaded.filename,
                action="GENERATE_REPORT",
                report_status=report_status,
                generation_duration=duration,
                error_message="; ".join(chart_warnings[:2]) if chart_warnings else "",
            )

            st.session_state["generated_report"] = report_doc
            st.session_state["generated_pdf_path"] = str(pdf_path)
            progress.progress(100, text="Report generation complete!")

            if overall_mode == "openai":
                st.success(f"Executive Report '{report_id}' generated with OpenAI in {duration:.2f}s.")
            else:
                st.warning(
                    f"Report '{report_id}' completed in Statistical Fallback Mode ({duration:.2f}s): "
                    f"{summary_res.error_message or 'OpenAI API unavailable.'}"
                )
            if chart_warnings:
                st.info("Some chart images could not be rendered via Kaleido; PDF tables remain intact.")

        except PermissionError as exc:
            st.error(str(exc))
        except Exception as exc:
            log_audit_event(
                report_id="FAILED",
                user=user.username,
                role=user.role,
                dataset_filename=loaded.filename,
                action="GENERATE_REPORT",
                report_status="FAILED",
                generation_duration=0.0,
                error_message=str(exc),
            )
            st.error("Report generation encountered an error. Please verify your dataset and output directory permissions.")

    # Download button if a report has been generated in session
    pdf_path_str = st.session_state.get("generated_pdf_path")
    report_doc: Optional[ReportDocumentData] = st.session_state.get("generated_report")
    if pdf_path_str and Path(pdf_path_str).exists() and report_doc:
        pdf_bytes = Path(pdf_path_str).read_bytes()
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label=f"Download Executive PDF ({report_doc.report_id}.pdf)",
                data=pdf_bytes,
                file_name=f"Business_Report_{report_doc.report_id}.pdf",
                mime="application/pdf",
                type="primary",
                width="stretch",
            )
        with dl2:
            st.button(
                "Open Full 5-Page Report Preview",
                width="stretch",
                on_click=_switch_nav,
                args=("Report Preview",),
            )
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 3. Report Preview Section (5-Page Structured Preview)
# ---------------------------------------------------------------------------
def _render_report_preview(user: AuthenticatedUser) -> None:
    st.header("Executive Report Preview (5-Page Layout)")
    report: Optional[ReportDocumentData] = st.session_state.get("generated_report")

    if report is None:
        st.info(
            "No generated report is currently loaded in preview. "
            "Generate a new report in **Report Generator** or load one from **Report History**."
        )
        return

    pdf_path_str = st.session_state.get("generated_pdf_path")
    if pdf_path_str and Path(pdf_path_str).exists():
        st.download_button(
            label="Export / Download Final PDF",
            data=Path(pdf_path_str).read_bytes(),
            file_name=f"Business_Report_{report.report_id}.pdf",
            mime="application/pdf",
            type="primary",
        )

    # PAGE 1
    st.markdown('<div class="report-page-card">', unsafe_allow_html=True)
    st.markdown('<span class="page-badge">Page 1 — Cover & Executive Summary</span>', unsafe_allow_html=True)
    p1_top = st.columns([0.18, 0.82])
    with p1_top[0]:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=90)
    with p1_top[1]:
        pill_cls = "status-openai" if report.narrative_mode == "openai" else "status-fallback"
        pill_txt = (
            f"OpenAI Generated ({report.model_name})"
            if report.narrative_mode == "openai"
            else "Rule-Based Statistical Fallback"
        )
        st.markdown(f'<span class="status-pill {pill_cls}">{pill_txt}</span>', unsafe_allow_html=True)
        st.markdown(f"## {report.title}")
        st.markdown(f"*{report.subtitle}*")
        st.caption(
            f"**Report ID:** {report.report_id} | **Generated:** {report.generated_date} | "
            f"**Dataset:** {report.dataset_name} | **Prepared By:** {report.generated_by}"
        )
    st.markdown("---")
    st.markdown("### Executive Summary")
    st.write(report.executive_summary)
    st.markdown("</div>", unsafe_allow_html=True)

    # PAGE 2
    st.markdown('<div class="report-page-card">', unsafe_allow_html=True)
    st.markdown('<span class="page-badge">Page 2 — Dataset Overview, Metrics & Data Quality</span>', unsafe_allow_html=True)
    prof = report.profile
    ov1, ov2, ov3, ov4 = st.columns(4)
    ov1.metric("Total Rows", f"{prof.get('total_rows', 0):,}")
    ov2.metric("Total Columns", f"{prof.get('total_columns', 0)}")
    ov3.metric("Duplicate Rows", f"{prof.get('duplicate_rows', 0):,}")
    ov4.metric("Raw Missing %", f"{prof.get('missing_percentage', 0.0):.2f}%")

    st.markdown("#### Key Business Metrics")
    m_rows = [
        {
            "Metric": col,
            "Total": m["total"],
            "Average": m["average"],
            "Median": m["median"],
            "Min": m["min"],
            "Max": m["max"],
            "Std Dev": m["std"],
            "Growth %": f"{m['growth_rate']:+.2f}%" if m["growth_rate"] is not None else "N/A",
            "Trend": m["trend_direction"],
        }
        for col, m in report.metrics.get("numerical_metrics", {}).items()
    ]
    st.dataframe(pd.DataFrame(m_rows), width="stretch")

    st.markdown("#### Data Quality Profile")
    st.dataframe(pd.DataFrame(prof.get("column_profiles", [])), width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    # PAGE 3
    st.markdown('<div class="report-page-card">', unsafe_allow_html=True)
    st.markdown('<span class="page-badge">Page 3 — Interactive Charts & Category Comparisons</span>', unsafe_allow_html=True)
    if report.chart_specs:
        cols = st.columns(2)
        for idx, ch in enumerate(report.chart_specs[:4]):
            with cols[idx % 2]:
                st.plotly_chart(ch["figure"], width="stretch", key=f"prev_chart_{idx}")
                st.caption(ch.get("description", ""))
    else:
        st.info("No interactive charts attached to this report.")
    st.markdown("</div>", unsafe_allow_html=True)

    # PAGE 4
    st.markdown('<div class="report-page-card">', unsafe_allow_html=True)
    st.markdown('<span class="page-badge">Page 4 — Key Insights, Trends, Risks & Opportunities</span>', unsafe_allow_html=True)
    st.markdown("### Key Business Insights")
    for idx, ins in enumerate(report.insights, start=1):
        st.markdown(f"{idx}. {ins}")

    ro = split_risks_and_opportunities(report.metrics, report.insights)
    ro_c1, ro_c2 = st.columns(2)
    with ro_c1:
        st.markdown("#### Business Risks")
        for r in ro["risks"]:
            st.warning(r)
    with ro_c2:
        st.markdown("#### Business Opportunities")
        for o in ro["opportunities"]:
            st.success(o)
    st.markdown("</div>", unsafe_allow_html=True)

    # PAGE 5
    st.markdown('<div class="report-page-card">', unsafe_allow_html=True)
    st.markdown('<span class="page-badge">Page 5 — Strategic Recommendations & Conclusion</span>', unsafe_allow_html=True)
    st.markdown("### Strategic Recommendations")
    for idx, rec in enumerate(report.recommendations, start=1):
        with st.container():
            st.markdown(f"**{idx}. {rec.get('title', 'Recommendation')}**")
            st.write(f"- **Business Objective:** {rec.get('objective', '')}")
            st.write(f"- **Recommended Action:** {rec.get('action', '')}")
            st.write(f"- **Expected Benefit:** {rec.get('expected_benefit', '')}")
    st.markdown("---")
    st.markdown("### Conclusion")
    st.write(report.conclusion)
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 4. Report History Section
# ---------------------------------------------------------------------------
def _render_report_history(user: AuthenticatedUser) -> None:
    st.header("Report History & Archive")
    can_view_all = AuthManager.has_permission(user, "view_all_reports")
    owner_filter = None if can_view_all else user.username

    all_records = db.get_reports(created_by_only=owner_filter)
    filenames = ["All"] + sorted({r["dataset_filename"] for r in all_records})

    f1, f2, f3, f4 = st.columns([1.4, 1, 0.8, 0.8])
    with f1:
        search_q = st.text_input("Search by Report ID, Title, or Summary", placeholder="Search reports...")
    with f2:
        fname_filter = st.selectbox("Filter by Dataset", filenames)
    with f3:
        start_d = st.text_input("From Date (YYYY-MM-DD)", placeholder="2026-01-01")
    with f4:
        end_d = st.text_input("To Date (YYYY-MM-DD)", placeholder="2026-12-31")

    filtered = db.get_reports(
        search_query=search_q,
        filename_filter=fname_filter,
        start_date=start_d.strip(),
        end_date=end_d.strip(),
        created_by_only=owner_filter,
    )

    if not filtered:
        st.info("No matching reports found in history.")
        return

    history_df = pd.DataFrame(
        [
            {
                "Report ID": r["report_id"],
                "Dataset": r["dataset_filename"],
                "Title": r["report_title"],
                "Generated Date": r["generation_date"],
                "Author": r["created_by"],
                "Role": r["user_role"],
                "Status": r["report_status"],
                "Duration (s)": round(float(r["generation_duration"]), 2),
            }
            for r in filtered
        ]
    )
    st.dataframe(history_df, width="stretch")

    st.markdown("### Inspect & Download Stored Report")
    selected_id = st.selectbox("Select Report ID", [r["report_id"] for r in filtered])
    record = db.get_report_by_id(selected_id)
    if record:
        if not AuthManager.can_view_report(user, record["created_by"]):
            st.error("Access denied: you are not authorized to view this report.")
            return

        with st.container():
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown(f"#### {record['report_title']}")
            st.caption(
                f"{record.get('report_subtitle', '')} | ID: {record['report_id']} | "
                f"Status: {record['report_status']} | Duration: {record['generation_duration']:.2f}s"
            )
            st.write("**Executive Summary:**")
            st.write(record.get("summary", ""))
            if record.get("metadata_json"):
                try:
                    st.json(json.loads(record["metadata_json"]))
                except Exception:
                    pass

            pdf_p = Path(record.get("pdf_file_path") or "")
            if pdf_p.exists():
                st.download_button(
                    label=f"Download PDF ({record['report_id']}.pdf)",
                    data=pdf_p.read_bytes(),
                    file_name=f"Business_Report_{record['report_id']}.pdf",
                    mime="application/pdf",
                    type="primary",
                )
            else:
                st.warning("PDF file is no longer present on disk (it may have been cleared by an Administrator).")
            st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 5. What-If Simulator Section
# ---------------------------------------------------------------------------
def _render_simulator(user: AuthenticatedUser) -> None:
    AuthManager.require_permission(user, "use_simulator")
    _ensure_default_sample_loaded()

    st.header("What-If Business Scenario Simulator")
    st.markdown(
        '<div class="simulated-banner">'
        "<strong>Projection Notice:</strong> All values calculated here are hypothetical "
        "<strong>simulated projections</strong> based on your slider adjustments, not actual business results."
        "</div>",
        unsafe_allow_html=True,
    )

    metrics = st.session_state.get("computed_metrics") or {}
    kpis = extract_dashboard_kpis(metrics)

    default_rev = float(kpis["total_revenue"]["value"] or 1_000_000.0)
    default_exp = float(kpis["total_expenses"]["value"] or 450_000.0)
    default_profit = kpis["total_profit"]["value"]
    rev_label = kpis["total_revenue"]["column"] or "Revenue"
    exp_label = kpis["total_expenses"]["column"] or "Expenses"

    col_inputs, col_results = st.columns([1, 1.35], gap="large")

    with col_inputs:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Baseline & Scenario Assumptions")
        base_rev = st.number_input(f"Current {rev_label}", min_value=0.0, value=default_rev, step=10000.0)
        base_exp = st.number_input(f"Current {exp_label}", min_value=0.0, value=default_exp, step=5000.0)
        base_budget = st.number_input("Current Allocated Budget", min_value=0.0, value=max(default_exp * 1.05, 100000.0), step=5000.0)

        rev_growth_pct = st.slider(f"{rev_label} Growth Rate (%)", -50.0, 100.0, 10.0, 0.5)
        exp_reduction_pct = st.slider(f"{exp_label} Reduction (%)", 0.0, 50.0, 5.0, 0.5)
        budget_change_pct = st.slider("Budget Adjustment (%)", -40.0, 60.0, 0.0, 0.5)
        st.markdown("</div>", unsafe_allow_html=True)

    sim_out = run_what_if_simulation(
        current_primary=base_rev,
        current_expense=base_exp,
        current_budget=base_budget,
        primary_growth_pct=rev_growth_pct,
        expense_reduction_pct=exp_reduction_pct,
        budget_change_pct=budget_change_pct,
        primary_label=f"{rev_label}",
        expense_label=f"{exp_label}",
        budget_label="Allocated Budget",
        current_profit=float(default_profit) if default_profit is not None else None,
    )

    with col_results:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Projected Comparison (Simulated)")
        comp_df: pd.DataFrame = sim_out["comparison_table"]
        m_cols = st.columns(min(3, len(sim_out["rows"])))
        for idx, row in enumerate(sim_out["rows"][:3]):
            with m_cols[idx]:
                st.metric(
                    label=f"Projected {row['Metric']}",
                    value=f"{row['Projected (Simulated)']:,.2f}",
                    delta=f"{row['Percentage Change (%)']:+.2f}%",
                )

        st.dataframe(comp_df, width="stretch")
        fig = build_simulation_comparison_chart(comp_df, palette=_get_active_palette())
        st.plotly_chart(fig, width="stretch", key="simulator_chart")
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 6. Admin Panel Section
# ---------------------------------------------------------------------------
def _render_admin_panel(user: AuthenticatedUser) -> None:
    st.header("System Administration Panel")
    if user.role != "Admin":
        st.error(
            f"Access Denied: Role '{user.role}' does not have Administrator privileges. "
            "Admin Panel controls are enforced server-side."
        )
        return

    tab_users, tab_logs, tab_prompts, tab_settings, tab_cleanup = st.tabs(
        [
            "User Role Management",
            "Audit & GenAI Logs",
            "Prompt Templates",
            "Chart Colors & AI Settings",
            "Report Cleanup",
        ]
    )

    with tab_users:
        AuthManager.require_permission(user, "manage_roles")
        st.subheader("Manage User Roles & Account Status")
        users = db.get_all_users()
        st.dataframe(pd.DataFrame(users), width="stretch")

        u_col1, u_col2, u_col3 = st.columns(3)
        with u_col1:
            target_user = st.selectbox("Select User", [u["username"] for u in users])
        with u_col2:
            current_role = next((u["role"] for u in users if u["username"] == target_user), "Analyst")
            new_role = st.selectbox(
                "Assign Role",
                ["Analyst", "Manager", "Admin"],
                index=["Analyst", "Manager", "Admin"].index(current_role),
            )
        with u_col3:
            st.write("")
            st.write("")
            if st.button("Update User Role", type="primary"):
                AuthManager.require_permission(user, "manage_roles")
                if target_user == user.username and new_role != "Admin":
                    st.warning("Cannot demote your own currently signed-in Admin session.")
                else:
                    db.update_user_role(target_user, new_role)
                    log_audit_event(
                        report_id="ADMIN",
                        user=user.username,
                        role=user.role,
                        dataset_filename="N/A",
                        action=f"UPDATE_ROLE:{target_user}->{new_role}",
                        report_status="SUCCESS",
                    )
                    st.success(f"Updated '{target_user}' role to '{new_role}'.")
                    st.rerun()

    with tab_logs:
        AuthManager.require_permission(user, "view_audit_logs")
        st.subheader("Audit Trail (logs/audit_log.csv)")
        audit_df = read_audit_logs()
        st.dataframe(audit_df, width="stretch")

        st.subheader("Generative AI Execution Log (logs/genai_log.csv)")
        genai_df = read_genai_logs()
        st.dataframe(genai_df, width="stretch")

    with tab_prompts:
        AuthManager.require_permission(user, "manage_prompts")
        st.subheader("Manage Generative AI Prompt Templates")
        prompts = _get_active_prompts()
        updated_prompts = {}
        for key, label in [
            ("executive_summary", "Executive Summary Prompt"),
            ("key_insights", "Key Insights Prompt"),
            ("recommendations", "Recommendations Prompt"),
            ("report_title", "Report Title & Subtitle Prompt"),
        ]:
            updated_prompts[key] = st.text_area(label, value=prompts.get(key, DEFAULT_PROMPTS[key]), height=150)

        pc1, pc2 = st.columns(2)
        with pc1:
            if st.button("Save Prompt Templates", type="primary", width="stretch"):
                AuthManager.require_permission(user, "manage_prompts")
                db.set_setting("prompt_templates", updated_prompts, updated_by=user.username)
                st.success("Prompt templates updated in database.")
        with pc2:
            if st.button("Reset to Default Prompts", width="stretch"):
                AuthManager.require_permission(user, "manage_prompts")
                db.set_setting("prompt_templates", DEFAULT_PROMPTS, updated_by=user.username)
                st.success("Prompt templates reset to defaults.")
                st.rerun()

    with tab_settings:
        AuthManager.require_permission(user, "configure_colors")
        AuthManager.require_permission(user, "manage_settings")
        st.subheader("Chart Color Palette & Model Configuration")
        preset_names = list(COLOR_PALETTE_PRESETS.keys())
        chosen_preset = st.selectbox("Chart Color Palette Preset", preset_names)
        st.write("Preview Swatches:", COLOR_PALETTE_PRESETS[chosen_preset])

        model_options = ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"]
        curr_model = _get_active_model()
        if curr_model not in model_options:
            model_options.insert(0, curr_model)
        chosen_model = st.selectbox("OpenAI Model Name", model_options, index=model_options.index(curr_model))

        api_configured = bool(get_openai_api_key() and get_openai_api_key() != "your_openai_api_key_here")
        st.info(
            f"OPENAI_API_KEY status: **{'Configured via environment' if api_configured else 'Not configured (Fallback mode active)'}**"
        )

        if st.button("Save System Settings", type="primary"):
            AuthManager.require_permission(user, "manage_settings")
            db.set_setting("chart_palette", COLOR_PALETTE_PRESETS[chosen_preset], updated_by=user.username)
            db.set_setting("openai_model", chosen_model, updated_by=user.username)
            # Re-render charts in current session if dataset is loaded
            loaded = st.session_state.get("loaded_dataset")
            if loaded is not None:
                st.session_state["auto_charts"] = generate_auto_charts(
                    loaded.cleaned_df,
                    date_cols=loaded.date_columns,
                    num_cols=loaded.numerical_columns,
                    cat_cols=loaded.categorical_columns,
                    palette=COLOR_PALETTE_PRESETS[chosen_preset],
                )
            st.success("System settings saved.")

    with tab_cleanup:
        AuthManager.require_permission(user, "clear_old_reports")
        st.subheader("Clear Generated PDF Reports & Archive")
        pdf_files = list(OUTPUT_REPORTS_DIR.glob("*.pdf"))
        st.write(f"Stored PDF files in `output/reports/`: **{len(pdf_files)}**")
        if st.button("Clear All Generated PDFs & Report History", type="secondary"):
            AuthManager.require_permission(user, "clear_old_reports")
            removed = 0
            for f in pdf_files:
                try:
                    f.unlink()
                    removed += 1
                except OSError:
                    pass
            db_removed = db.delete_all_reports()
            log_audit_event(
                report_id="CLEANUP",
                user=user.username,
                role=user.role,
                dataset_filename="N/A",
                action=f"CLEAR_REPORTS:{removed}_files_{db_removed}_records",
                report_status="SUCCESS",
            )
            st.session_state["generated_report"] = None
            st.session_state["generated_pdf_path"] = None
            st.success(f"Removed {removed} PDF file(s) and {db_removed} database record(s).")


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    user: Optional[AuthenticatedUser] = st.session_state.get("current_user")
    if user is None:
        _render_login_page()
        return

    _render_hero_banner()
    active_nav = _render_sidebar(user)

    try:
        if active_nav == "Dashboard":
            _render_dashboard(user)
        elif active_nav == "Report Generator":
            _render_report_generator(user)
        elif active_nav == "Report Preview":
            _render_report_preview(user)
        elif active_nav == "Report History":
            _render_report_history(user)
        elif active_nav == "What-If Simulator":
            _render_simulator(user)
        elif active_nav == "Admin Panel":
            _render_admin_panel(user)
    except PermissionError as exc:
        st.error(str(exc))
    except Exception:
        st.error("An unexpected workspace error occurred. Please check your inputs or contact an administrator.")


if __name__ == "__main__":
    main()
