# AI Business Report Generation Agent

**Transform Raw Business Data into Intelligent Reports**

An end-to-end, AI-powered Business Intelligence and Executive Reporting platform built with **Python, Streamlit, Pandas, NumPy, Plotly, LangChain, OpenAI API, ReportLab, and SQLite**.

---

## 1. Project Overview & Problem Statement

### Problem Statement
Business analysts and leadership teams spend hours manually cleaning CSV/Excel exports, computing KPIs, formatting charts, summarizing trends, and assembling executive PDF decks. This manual workflow is slow, repetitive, and prone to copy-paste errors.

### Solution
The **AI Business Report Generation Agent** automates the entire reporting pipeline—from raw dataset ingestion and statistical profiling to interactive visualization, grounded Generative AI narrative synthesis, and multi-page executive PDF export—reducing manual report preparation time significantly while keeping all numerical calculations 100% deterministic in Python.

---

## 2. Key Features

- **Data Ingestion & Cleaning (`modules/data_loader.py`)**: Upload CSV or Excel files up to 50 MB, auto-detect date/numerical/categorical columns, preserve raw data, impute missing values (median for numerical, mode/`Unknown` for categorical), and export cleaned CSVs.
- **Automated Data Profiling (`modules/data_profiler.py`)**: Row/column counts, duplicate detection, missing-value audits, numerical descriptive statistics, categorical distributions, and chronological date spans.
- **Metrics Computation Engine (`modules/metrics_engine.py`)**: Dynamic calculations across any numeric column (total, average, median, min, max, standard deviation, growth rate, trend direction), category aggregations, period-over-period comparisons, and statistical anomaly detection.
- **Dynamic Plotly Chart Engine (`modules/chart_engine.py`)**: Rule-based automatic chart selection (Line, Bar, Comparative Bar, Donut, Histogram), custom chart builder, and Kaleido PNG export for PDF embedding.
- **Generative AI Report Engine (`modules/ai_report_generator.py` & `modules/recommendation_engine.py`)**: LangChain + `ChatOpenAI` generation for Report Title/Subtitle (structured JSON), Executive Summary, Key Insights, and Strategic Recommendations—with transparent rule-based statistical fallback when OpenAI API is unavailable.
- **5-Page Executive Report Preview & ReportLab PDF Export (`modules/report_layout.py`, `modules/pdf_exporter.py`)**: A4 formatted PDF with cover page, logo, metadata table, KPI tables, embedded chart images, risks/opportunities matrix, recommendations, headers/footers, and page numbers.
- **Interactive Dashboard & What-If Simulator (`app.py`, `modules/simulator.py`)**: Live filtered KPI cards, dynamic charts, and projection modeling (`Projected = Current * (1 + Rate / 100)`).
- **SQLite Report History & Role-Based Access Control (`modules/database.py`, `modules/auth.py`)**: PBKDF2-HMAC-SHA256 hashed demo authentication and server-side RBAC enforcement for **Analyst**, **Manager**, and **Admin** roles.
- **Audit & GenAI Logging (`modules/audit_logger.py`)**: Structured CSV logs (`logs/audit_log.csv` and `logs/genai_log.csv`) tracking every report generation and LLM invocation without logging credentials.

---

## 3. Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend / Workspace** | Streamlit, Custom Enterprise CSS |
| **Data Processing** | Pandas, NumPy, OpenPyXL, Joblib |
| **Visualization** | Plotly, Kaleido (PNG Export), Matplotlib / Seaborn |
| **Generative AI** | OpenAI API, LangChain, `langchain-openai`, Pydantic |
| **PDF Generation** | ReportLab Platypus, Pillow |
| **Persistence & Security** | SQLite (WAL mode), PBKDF2-HMAC-SHA256 (`hashlib` + `hmac`) |
| **Configuration & Testing** | `python-dotenv`, `pytest` |

---

## 4. Architecture & Folder Structure

```text
ai_business_report_agent/
│
├── app.py                      # Main Streamlit application & RBAC workspace
├── requirements.txt            # Python dependencies
├── README.md                   # Documentation & evaluation guide
├── .env                        # Local runtime configuration (gitignored)
├── .env.example                # Environment variable template
├── .gitignore
│
├── config/
│   ├── settings.py             # Paths, limits, palettes, env accessors
│   └── prompts.py              # Default LLM prompt templates
│
├── modules/
│   ├── data_loader.py          # CSV/Excel upload, validation, cleaning
│   ├── data_profiler.py        # Statistical & data quality profiling
│   ├── metrics_engine.py       # Dynamic KPI, growth, period-over-period & anomaly engine
│   ├── chart_engine.py         # Plotly selection rules, builders, Kaleido PNG export
│   ├── ai_report_generator.py  # LangChain ChatOpenAI narrative generator + fallback
│   ├── recommendation_engine.py# Grounded facts digest & rule-based fallback synthesis
│   ├── report_layout.py        # 5-page report structure & risk/opportunity split
│   ├── pdf_exporter.py         # ReportLab Platypus A4 PDF exporter
│   ├── database.py             # SQLite persistence (users, reports, settings)
│   ├── auth.py                 # RBAC permission matrix & password verification
│   ├── audit_logger.py         # Audit & GenAI CSV loggers
│   └── simulator.py            # What-If projection engine & comparison chart
│
├── sample_data/
│   ├── sales_data.csv          # 12-month multi-region/product sales with Q4 spike
│   ├── finance_data.csv        # 8-quarter departmental budget vs. actuals & variance
│   └── marketing_data.csv      # 12-week multi-channel spend, leads, conversions & rising CAC
│
├── assets/
│   ├── logo.png                # Corporate emblem for UI & PDF cover page
│   └── styles.css              # Enterprise navy/blue/teal Streamlit theme
│
├── output/
│   └── reports/                # Generated PDF files & cached chart PNGs
│
├── logs/
│   ├── audit_log.csv           # Report generation & admin action audit trail
│   └── genai_log.csv           # LLM call status, tokens & fallback tracking
│
└── tests/
    ├── test_data_loader.py
    ├── test_metrics_engine.py
    ├── test_chart_engine.py
    ├── test_pdf_exporter.py
    └── test_rbac_and_simulator.py
```

---

## 5. Installation & Setup Instructions

### 1. Create and Activate Virtual Environment
```bash
cd ai_business_report_agent
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

### 2. Install Requirements
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your OpenAI API key:
```ini
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-4o-mini
OPENAI_TEMPERATURE=0.2
OPENAI_TIMEOUT_SECONDS=30
```
> **Note:** If `OPENAI_API_KEY` is blank or unreachable, the application continues to operate seamlessly in **Rule-Based Statistical Fallback Mode** and clearly labels outputs as fallback rather than AI-generated.

### 4. Run the Application
```bash
streamlit run app.py
```

---

## 6. Sample Datasets & Expected Schema

The agent adapts dynamically to **any** valid CSV/Excel file with at least one numerical column. Three realistic sample datasets are included in `sample_data/`:

1. **`sales_data.csv`** (`month, region, product, revenue, units_sold, profit`) — 96 rows across 12 months, 4 regions, 4 products, demonstrating seasonal growth and a Q4 sales surge.
2. **`finance_data.csv`** (`quarter, department, budget, actual_spend, variance, profit`) — 40 rows across 8 quarters and 5 departments, including budget overruns and positive/negative variances.
3. **`marketing_data.csv`** (`week, channel, spend, leads, conversions, CAC`) — 60 rows across 12 weeks and 5 channels, highlighting rising Customer Acquisition Cost (CAC) in LinkedIn Ads vs. improving efficiency in Organic/Email.

---

## 7. AI Prompt Templates

Prompt templates reside in `config/prompts.py` and can be customized by Administrators in the **Admin Panel**:
- **Executive Summary**: ~200-word synthesis of overall performance, positive/negative trends, risks, and opportunities grounded strictly in computed metrics.
- **Key Insights**: 3–5 verified insights referencing calculated metrics and anomalies without inventing numbers.
- **Recommendations**: 3 structured, practical recommendations (`title`, `objective`, `action`, `expected_benefit`).
- **Report Title & Subtitle**: Strict JSON response (`{"title": "...", "subtitle": "..."}`).

---

## 8. RBAC Permission Matrix

| Capability | Analyst | Manager | Admin |
|---|:---:|:---:|:---:|
| View Dashboard & Simulator | Yes | Yes | Yes |
| Upload CSV / Excel Datasets | Yes | No | Yes |
| Generate Reports & Export PDF | Yes | No | Yes |
| View & Download Own Reports | Yes | Yes | Yes |
| View & Download All Reports | No | Yes | Yes |
| Manage User Roles | No | No | Yes |
| View Audit & GenAI Logs | No | No | Yes |
| Edit Prompt Templates & Chart Colors | No | No | Yes |
| Clear Old Report Files | No | No | Yes |

Demo accounts (prototype local authentication):
- `analyst` / `Analyst@123`
- `manager` / `Manager@123`
- `admin` / `Admin@123`

> **Security Notice:** Local SQLite + PBKDF2-HMAC-SHA256 authentication is designed for prototype demonstrations and requires production hardening (SSO/OAuth2, MFA, TLS, rate limiting) prior to enterprise deployment.

---

## 9. Metric Calculation Formulas & Chart Selection Rules

### Metric Formulas (`modules/metrics_engine.py`)
- **Growth Rate**:
  $$\text{Growth Rate (\%)} = \frac{\text{Current Value} - \text{Previous Value}}{|\text{Previous Value}|} \times 100$$
  Returns `None` (`N/A`) safely when `Previous Value == 0` or fewer than 2 periods exist.
- **Trend Direction**: `Upward` (> +2%), `Downward` (< -2%), `Stable` (within ±2%), or `Insufficient Data`.
- **What-If Projection**:
  $$\text{Projected Value} = \text{Current Value} \times \left(1 + \frac{\text{Rate}}{100}\right)$$

### Chart Selection Rules (`modules/chart_engine.py`)
- Date + Numerical column → **Line Chart** (Trend Line)
- Categorical + Numerical column → **Bar Chart**
- Single Numerical column only → **Histogram**
- Category Distribution → **Donut Chart**
- Multiple Numerical columns → **Comparative Grouped Bar Chart**

---

## 10. PDF Layout & Database Structure

### 5-Page PDF Layout (`modules/pdf_exporter.py`)
1. **Page 1**: Corporate Logo, Narrative Mode Badge, Title, Subtitle, Metadata Table, Executive Summary.
2. **Page 2**: Dataset Overview Table, Key Business Metrics Table, Column Quality Profile Table.
3. **Page 3**: Embedded High-Resolution Chart Images (rendered via Kaleido).
4. **Page 4**: Key Business Insights + Risks & Opportunities Matrix.
5. **Page 5**: 3 Structured Strategic Recommendations + Grounded Conclusion.

### SQLite Database Schema (`output/app_data.db`)
- `users`: `id, username, full_name, password_hash, role, is_active, created_at`
- `reports`: `report_id, dataset_filename, report_title, report_subtitle, generation_date, created_by, user_role, report_status, pdf_file_path, summary, generation_duration, metadata_json`
- `app_settings`: `key, value, updated_at, updated_by`

---

## 11. Logging System

- **`logs/audit_log.csv`**: `report_id, timestamp, user, role, dataset_filename, action, report_status, generation_duration, error_message`
- **`logs/genai_log.csv`**: `report_id, timestamp, prompt_category, model_name, generation_status, token_usage, ai_output, error_details`
- API keys and sensitive secrets are never written to logs.

---

## 12. Testing & Evaluation

Run the automated test suite with:
```bash
pytest -v
```

### Evaluation Methodology
- **Metric Accuracy**: Verified against direct Pandas/NumPy reference sums, means, medians, and exact `((Current - Previous) / Previous) * 100` assertions on `sales_data.csv` and synthetic fixtures (`tests/test_metrics_engine.py`).
- **Chart Selection Accuracy**: Verified across all 5 rule combinations (`line`, `bar`, `histogram`, `donut`, `comparative_bar`) (`tests/test_chart_engine.py`).
- **PDF Export Reliability**: End-to-end A4 PDF generation tested on `finance_data.csv`, asserting valid `%PDF` header and non-empty file output even in fallback mode (`tests/test_pdf_exporter.py`).
- **RBAC & Simulator Verification**: Role permissions, unauthorized action blocking (`PermissionError`), report ownership isolation, and projection math verified in `tests/test_rbac_and_simulator.py`.
- **AI Narrative Grounding**: Prompts explicitly forbid inventing figures and pass only verified Python-calculated metrics JSON; fallback mode is transparently labeled.

---

## 13. Error Handling & Known Limitations

- Handles empty files, malformed CSVs, unsupported formats, missing numerical columns, duplicate/missing values, oversized uploads (>50 MB), invalid LLM JSON, API timeouts/rate limits, missing API keys, Kaleido export errors, and SQLite lock retries without exposing raw stack traces in the UI.
- **Limitations**: Local SQLite database and PBKDF2 auth are suited for single-node prototypes; chart export via Kaleido requires Chromium/Kaleido binary support on the host OS (gracefully skipped if unavailable without blocking PDF generation).

---

## 14. Future Enhancements

- **Google Sheets Integration**: Live OAuth-backed sync from Google Sheets workbooks.
- **Excel Online Integration**: Microsoft Graph API connector for SharePoint/OneDrive spreadsheets.
- **Scheduled Email Reports**: Automated cron/Celery delivery of executive PDFs to stakeholders.
- **Advanced Forecasting**: Prophet / ARIMA / XGBoost time-series confidence-interval forecasting.
- **Multiple Company Workspaces**: Multi-tenant database isolation with organization-level branding.
