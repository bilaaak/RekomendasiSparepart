from pathlib import Path
from collections import Counter
import os
from urllib.parse import quote
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from data_processing import (
    read_monthly_excel,
    read_stock_excel,
    clean_data,
    clean_data_with_audit,
    normalize_columns,
    normalize_part_number,
    make_catalog_summary,
    summarize_data_sources,
    validate_part_number_coverage,
    audit_data_quality,
    audit_missing_values_detail,
    audit_catalog_missing_rows,
    audit_duplicate_data,
    audit_part_number_variations,
)
from modeling import (
    run_all_models,
    run_kmeans_experiments,
    recommend_by_part,
    recommend_by_symptom,
)

# 1. APPLICATION CONFIGURATION

st.set_page_config(
    page_title="TBS Sparepart Intelligence",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

MIN_SUPPORT = 0.05
MIN_CONFIDENCE = 0.60

K_CANDIDATES = list(range(2, 9))
RANDOM_STATE = 42
N_INIT = 20

# 2. DARK MODE DESIGN

st.markdown(
    """
    <style>

    /* =========================================
       1. MAIN APPLICATION
    ========================================= */

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background-color: var(--background-color) !important;
        color: var(--text-color) !important;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1550px;
    }

    [data-testid="stHeader"] {
        background-color: var(--background-color) !important;
    }

    /* =========================================
       2. SIDEBAR
    ========================================= */

    [data-testid="stSidebar"] {
        background-color: var(--secondary-background-color) !important;
        border-right: 1px solid var(--border-color);
    }

    [data-testid="stSidebar"] * {
        color: var(--text-color);
    }

    /* =========================================
       3. METRIC CARDS
    ========================================= */

    [data-testid="stMetric"] {
        background-color: var(--secondary-background-color) !important;
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 15px;
    }

    [data-testid="stMetricLabel"] {
        color: var(--text-color) !important;
        opacity: 0.75;
        font-size: 13px !important;
    }

    [data-testid="stMetricValue"] {
        color: var(--text-color) !important;
        font-size: 25px !important;
        line-height: 1.3 !important;
    }

    [data-testid="stMetricValue"] div {
        font-size: 25px !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere !important;
    }

    [data-testid="stMetricDelta"] {
        color: var(--primary-color) !important;
    }

    /* =========================================
       4. HEADINGS AND TEXT
    ========================================= */

    h1, h2, h3, h4, h5, h6 {
        color: var(--text-color) !important;
    }

    p, label, li {
        color: var(--text-color);
    }

    .page-subtitle {
        color: var(--text-color) !important;
        opacity: 0.7;
        font-size: 14px;
        margin-top: -10px;
        margin-bottom: 25px;
    }

    .section-caption {
        color: var(--text-color) !important;
        opacity: 0.7;
        font-size: 13px;
    }

    /* =========================================
       5. TABS
    ========================================= */

    div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
        background-color: var(--secondary-background-color) !important;
        border: 1px solid var(--border-color);
        border-radius: 10px;
        gap: 12px !important;
        padding: 8px 10px !important;
        overflow-x: auto !important;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        color: var(--text-color) !important;
        font-size: 15px !important;
        font-weight: 500 !important;
        padding: 12px 18px !important;
        min-height: 48px !important;
        white-space: nowrap !important;
        flex-shrink: 0 !important;
        border-radius: 7px !important;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--primary-color) !important;
        font-weight: 700 !important;
        border-bottom: 2px solid var(--primary-color) !important;
    }

    /* =========================================
       6. DATAFRAME
    ========================================= */

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border-color);
        border-radius: 9px;
        overflow: hidden;
    }

    /* =========================================
       7. ALERTS
    ========================================= */

    div[data-testid="stAlert"] {
        border-radius: 9px;
    }

    /* =========================================
       8. EXPANDERS
    ========================================= */

    div[data-testid="stExpander"] {
        background-color: var(--secondary-background-color) !important;
        border: 1px solid var(--border-color);
        border-radius: 9px;
    }

    /* =========================================
       9. FORMS
    ========================================= */

    div[data-testid="stForm"] {
        background-color: var(--secondary-background-color) !important;
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 18px;
    }

    /* =========================================
       10. INPUTS
    ========================================= */

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] {
        background-color: var(--secondary-background-color) !important;
        border-color: var(--border-color) !important;
    }

    input, textarea {
        color: var(--text-color) !important;
    }

    /* =========================================
       11. BUTTONS
    ========================================= */

    .stButton button,
    .stDownloadButton button {
        border-radius: 8px;
    }

    /* =========================================
       12. DIVIDERS
    ========================================= */

    hr {
        border-color: var(--border-color);
    }

    </style>
    """,
    unsafe_allow_html=True
)

# 3. GENERAL HELPER FUNCTIONS

def safe_float(value, default=0.0):

    try:
        result = float(value)

        if np.isfinite(result):
            return result

        return default

    except (TypeError, ValueError):
        return default


def safe_int(value, default=0):

    try:
        return int(float(value))

    except (TypeError, ValueError):
        return default


def source_name(source, fallback):

    if hasattr(source, "name"):
        return source.name

    if isinstance(source, (str, Path)):
        return Path(source).name

    return fallback


def format_part_label(part_number, desc_map):

    description = desc_map.get(
        str(part_number),
        ""
    )

    if description:
        return f"{part_number} — {description}"

    return str(part_number)


def format_rule_item(item, desc_map):

    item = str(item)

    if item.startswith("PART::"):

        part_number = item.replace(
            "PART::",
            "",
            1
        )

        return format_part_label(
            part_number,
            desc_map
        )

    if item.startswith("SYMPTOM::"):

        return item.replace(
            "SYMPTOM::",
            "",
            1
        )

    return item


def format_itemset(items, desc_map):

    if not isinstance(items, (set, frozenset, list, tuple)):
        items = [items]

    return ", ".join(
        format_rule_item(item, desc_map)
        for item in sorted(items)
    )


def style_figure(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#111722",
        font=dict(
            color="#e5eaf2"
        ),
        margin=dict(
            l=20,
            r=20,
            t=40,
            b=20
        )
    )

    fig.update_xaxes(
        gridcolor="#303846"
    )

    fig.update_yaxes(
        gridcolor="#303846"
    )

    return fig

def render_csv_download(df, label, file_name, key):
    """Menampilkan tombol unduh CSV (UTF-8 BOM) untuk setiap tabel data."""
    if df is None or df.empty:
        return
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label=f"⬇️ {label}",
        data=csv_bytes,
        file_name=file_name,
        mime="text/csv",
        key=key,
    )

def make_rules_display(
    rules,
    desc_map
):

    if rules.empty:
        return pd.DataFrame()

    rows = []

    for _, rule in rules.iterrows():

        row = {

            "Antecedent": format_itemset(
                rule["antecedents"],
                desc_map
            ),

            "Consequent": format_itemset(
                rule["consequents"],
                desc_map
            ),

            "Support (%)": round(
                safe_float(rule["support"]) * 100,
                2
            ),

            "Confidence (%)": round(
                safe_float(rule["confidence"]) * 100,
                2
            ),

            "Lift": round(
                safe_float(rule["lift"]),
                3
            )

        }

        if "PO_ALIGNMENT" in rule.index:

            row["Kemunculan pada PO"] = (
                rule["PO_ALIGNMENT"]
            )

            row["Jumlah Pasangan PO"] = safe_int(
                rule.get("PO_PAIR_COUNT", 0)
            )

        rows.append(row)

    return pd.DataFrame(rows)


def make_itemsets_display(
    itemsets,
    desc_map
):

    if itemsets.empty:
        return pd.DataFrame()

    view = itemsets.copy()

    view["Itemset"] = view["itemsets"].apply(
        lambda values: format_itemset(
            values,
            desc_map
        )
    )

    view["Support (%)"] = (
        view["support"] * 100
    ).round(2)

    return view[
        ["Itemset", "Support (%)"]
    ].sort_values(
        "Support (%)",
        ascending=False
    )


# 4. K-MEANS K EXPERIMENT

@st.cache_data(show_spinner=False)
def run_kmeans_experiments_for_app(catalog):
    """Menguji kandidat K=2 sampai K=10 dan mengembalikan hasil evaluasi."""

    return run_kmeans_experiments(
        catalog,
        k_candidates=K_CANDIDATES,
        random_state=RANDOM_STATE,
        n_init=N_INIT
    )



# 5. REQUEST SERVICE RECOMMENDATION HELPERS

UNKNOWN_LABELS = {
    "", "nan", "none", "null", "tidak diketahui", "n/a", "na"
}


def _valid_text(value):
    if pd.isna(value):
        return ""
    value = str(value).strip()
    return "" if value.lower() in UNKNOWN_LABELS else value


def _build_wo_transactions(wo):
    """Meringkas setiap Work Order menjadi himpunan sparepart dan gejala."""
    required = {"WORK_ORDER_ID", "PART_NUMBER", "SYMPTOM"}
    if wo is None or wo.empty or not required.issubset(wo.columns):
        return []

    work = wo.copy()
    for column in required:
        work[column] = work[column].apply(_valid_text)
    work = work[work["WORK_ORDER_ID"].ne("")]

    transactions = []
    for work_order_id, group in work.groupby("WORK_ORDER_ID", sort=False):
        parts = {
            value for value in group["PART_NUMBER"] if value
        }
        symptoms = {
            value for value in group["SYMPTOM"] if value
        }
        if parts or symptoms:
            transactions.append({
                "work_order_id": work_order_id,
                "parts": parts,
                "symptoms": symptoms,
            })
    return transactions


def _wo_fallback_recommendations(main_part=None, symptom=None, wo=None):
    """Kandidat cadangan dari ko-kemunculan Work Order, bukan rule Apriori."""
    transactions = _build_wo_transactions(wo)
    if not transactions:
        return pd.DataFrame(), pd.DataFrame()

    total_wo = len(transactions)
    part_prevalence = Counter()
    for transaction in transactions:
        part_prevalence.update(transaction["parts"])

    part_rows = []
    if main_part:
        relevant = [t for t in transactions if main_part in t["parts"]]
        counts = Counter(
            part
            for transaction in relevant
            for part in transaction["parts"]
            if part != main_part
        )
        for candidate, count in counts.items():
            prevalence = part_prevalence[candidate] / total_wo
            confidence = count / len(relevant) if relevant else 0.0
            part_rows.append({
                "RECOMMENDED_PART": candidate,
                "support": count / total_wo,
                "confidence": confidence,
                "lift": confidence / prevalence if prevalence else 0.0,
                "PO_ALIGNMENT": "Tidak dievaluasi",
                "PO_PAIR_COUNT": 0,
                "_EVIDENCE_METHOD": "Ko-kemunculan Work Order (fallback)",
            })

    symptom_rows = []
    if symptom:
        relevant = [t for t in transactions if symptom in t["symptoms"]]
        counts = Counter(
            part
            for transaction in relevant
            for part in transaction["parts"]
        )
        for candidate, count in counts.items():
            prevalence = part_prevalence[candidate] / total_wo
            confidence = count / len(relevant) if relevant else 0.0
            symptom_rows.append({
                "RECOMMENDED_PART": candidate,
                "support": count / total_wo,
                "confidence": confidence,
                "lift": confidence / prevalence if prevalence else 0.0,
                "PO_ALIGNMENT": "Tidak dievaluasi",
                "PO_PAIR_COUNT": 0,
                "_EVIDENCE_METHOD": "Frekuensi Work Order berdasarkan gejala (fallback)",
            })

    return pd.DataFrame(part_rows), pd.DataFrame(symptom_rows)


def _format_date(value):
    if value is None or pd.isna(value):
        return "-"
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d")
    return str(value)


MIN_LIFT = 1.0
REQUIRED_STOCK_STATUS = "READY"


def _is_ready_stock(info):
    """Sparepart boleh direkomendasikan hanya jika status stok READY."""
    status = str(info.get("REMARK", "")).strip().upper()
    return status == REQUIRED_STOCK_STATUS


def _prepare_candidate_table(recommendations, catalog, default_method):
    """
    Menyeragamkan hasil rekomendasi untuk tampilan.

    Batasan:
    1. Hanya aturan dengan Lift > MIN_LIFT (asosiasi positif).
    2. Hanya sparepart dengan status stok READY.
    """
    if recommendations is None or recommendations.empty:
        return pd.DataFrame()

    catalog_lookup = (
        catalog.copy()
        .assign(PART_NUMBER=lambda frame: frame["PART_NUMBER"].astype(str).str.strip())
        .drop_duplicates(subset=["PART_NUMBER"])
        .set_index("PART_NUMBER")
    )

    rows = []
    for _, recommendation in recommendations.iterrows():
        part_number = _valid_text(recommendation.get("RECOMMENDED_PART"))
        if not part_number or part_number not in catalog_lookup.index:
            continue

        lift = safe_float(recommendation.get("lift"))
        if lift <= MIN_LIFT:
            continue

        info = catalog_lookup.loc[part_number]
        if not _is_ready_stock(info):
            continue

        method = _valid_text(recommendation.get("_EVIDENCE_METHOD")) or default_method
        rows.append({
            "Part Number": part_number,
            "Deskripsi": info.get("DESCRIPTION", "-"),
            "Brand": info.get("BRAND", "-"),
            "Support (%)": round(safe_float(recommendation.get("support")) * 100, 2),
            "Confidence (%)": round(safe_float(recommendation.get("confidence")) * 100, 2),
            "Lift": round(lift, 3),
            "Jumlah Pasangan PO": safe_int(recommendation.get("PO_PAIR_COUNT", 0)),
            "Kemunculan pada PO": recommendation.get("PO_ALIGNMENT", "Tidak dievaluasi"),
            "Stok Terakhir": safe_int(info.get("LAST_STOCK", 0)),
            "Status Stok": info.get("REMARK", "Tidak diketahui"),
            "Status PO Terakhir": info.get("LATEST_PO_STATUS", "Belum ada riwayat PO"),
            "Tanggal PO Terakhir": _format_date(info.get("LATEST_PO_DATE")),
            "Supplier Terakhir": info.get("LATEST_SUPPLIER", "-"),
            "Metode Analisis": method,
        })

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values(
        ["Confidence (%)", "Lift", "Support (%)"],
        ascending=False,
    ).reset_index(drop=True)


def _part_symptom_history(main_part, wo, part_symptom_rules=None):
    """Gejala yang tercatat pada WO yang juga memuat sparepart terpilih."""
    transactions = _build_wo_transactions(wo)
    if not transactions or not main_part:
        return pd.DataFrame()

    total_wo = len(transactions)
    relevant = [t for t in transactions if main_part in t["parts"]]
    if not relevant:
        return pd.DataFrame()

    symptom_counts = Counter(
        symptom
        for transaction in relevant
        for symptom in transaction["symptoms"]
    )
    all_symptom_counts = Counter(
        symptom
        for transaction in transactions
        for symptom in transaction["symptoms"]
    )

    apriori_symptoms = set()
    if (
        part_symptom_rules is not None
        and not part_symptom_rules.empty
        and {"PART_NUMBER", "SYMPTOM"}.issubset(part_symptom_rules.columns)
    ):
        apriori_symptoms = set(
            part_symptom_rules.loc[
                part_symptom_rules["PART_NUMBER"].astype(str).eq(str(main_part)),
                "SYMPTOM",
            ].astype(str)
        )

    rows = []
    for symptom_value, count in symptom_counts.items():
        confidence = count / len(relevant)
        support = count / total_wo
        symptom_prevalence = all_symptom_counts[symptom_value] / total_wo
        lift = confidence / symptom_prevalence if symptom_prevalence else 0.0
        rows.append({
            "Gejala Kerusakan": symptom_value,
            "Jumlah Work Order": int(count),
            "Confidence (%)": round(confidence * 100, 2),
            "Support (%)": round(support * 100, 2),
            "Lift": round(lift, 3),
            "Metode Analisis": (
                "Apriori (PART → SYMPTOM)"
                if symptom_value in apriori_symptoms
                else "Frekuensi historis Work Order (di bawah ambang rule Apriori)"
            ),
        })

    return pd.DataFrame(rows).sort_values(
        ["Jumlah Work Order", "Confidence (%)", "Lift"],
        ascending=False,
    ).reset_index(drop=True)
def _work_order_pair_check(main_part, symptom, wo):
    """Memeriksa ko-kemunculan input pada level Work Order, bukan kompatibilitas."""
    transactions = _build_wo_transactions(wo)
    if not transactions or not main_part or not symptom:
        return None

    part_wo_count = sum(main_part in t["parts"] for t in transactions)
    symptom_wo_count = sum(symptom in t["symptoms"] for t in transactions)
    both_count = sum(
        main_part in t["parts"] and symptom in t["symptoms"]
        for t in transactions
    )
    return {
        "total_work_orders": len(transactions),
        "part_work_orders": int(part_wo_count),
        "symptom_work_orders": int(symptom_wo_count),
        "both_work_orders": int(both_count),
        "share_of_part_work_orders_pct": round(
            both_count / part_wo_count * 100, 2
        ) if part_wo_count else 0.0,
        "share_of_symptom_work_orders_pct": round(
            both_count / symptom_wo_count * 100, 2
        ) if symptom_wo_count else 0.0,
    }


def build_request_recommendations(
    main_part,
    symptom,
    model_results,
    catalog,
    wo,
):
    """Membuat dua jalur analisis independen untuk Request Service."""
    main_part = _valid_text(main_part) or None
    symptom = _valid_text(symptom) or None

    if main_part is None and symptom is None:
        return {
            "symptom_analysis": None,
            "part_analysis": None,
            "relationship": None,
        }

    part_rules = model_results.get("part_rules", pd.DataFrame())
    symptom_rules = model_results.get("symptom_rules", pd.DataFrame())
    part_symptom_rules = model_results.get("part_symptom_rules", pd.DataFrame())
    procurement = model_results.get("procurement", pd.DataFrame())

    part_fallback, symptom_fallback = _wo_fallback_recommendations(
        main_part=main_part,
        symptom=symptom,
        wo=wo,
    )

    symptom_analysis = None
    if symptom is not None:
        raw_symptom_candidates = recommend_by_symptom(
            symptom, symptom_rules, catalog, procurement
        )
        symptom_candidates = _prepare_candidate_table(
            raw_symptom_candidates, catalog, "Apriori (SYMPTOM → PART)"
        )
        if symptom_candidates.empty:
            symptom_candidates = _prepare_candidate_table(
                symptom_fallback, catalog, "Frekuensi Work Order berdasarkan gejala (fallback)"
            )

        primary_record = (
            symptom_candidates.iloc[0].to_dict()
            if not symptom_candidates.empty
            else None
        )

        symptom_supporting = pd.DataFrame()
        if primary_record is not None:
            primary_part_number = str(primary_record["Part Number"])
            raw_supporting = recommend_by_part(
                primary_part_number, part_rules, catalog, procurement
            )
            symptom_supporting = _prepare_candidate_table(
                raw_supporting, catalog, "Apriori (PART → PART)"
            )
            if symptom_supporting.empty:
                primary_fallback, _ = _wo_fallback_recommendations(
                    main_part=primary_part_number,
                    wo=wo,
                )
                symptom_supporting = _prepare_candidate_table(
                    primary_fallback, catalog,
                    "Ko-kemunculan Work Order (fallback)",
                )

        symptom_analysis = {
            "symptom": symptom,
            "primary_part": primary_record,
            "candidate_parts": symptom_candidates.to_dict("records"),
            "supporting_parts": symptom_supporting.to_dict("records"),
        }

    part_analysis = None
    if main_part is not None:
        raw_part_supporting = recommend_by_part(
            main_part, part_rules, catalog, procurement
        )
        part_supporting = _prepare_candidate_table(
            raw_part_supporting, catalog, "Apriori (PART → PART)"
        )
        if part_supporting.empty:
            part_supporting = _prepare_candidate_table(
                part_fallback, catalog, "Ko-kemunculan Work Order (fallback)"
            )

        main_rows = catalog[
            catalog["PART_NUMBER"].astype(str).str.strip().eq(str(main_part))
        ]
        main_info = main_rows.iloc[0].to_dict() if not main_rows.empty else {}
        associated_symptoms = _part_symptom_history(
            main_part, wo, part_symptom_rules
        )

        part_analysis = {
            "main_part": main_part,
            "main_part_info": {
                "Part Number": main_part,
                "Deskripsi": main_info.get("DESCRIPTION", "-"),
                "Brand": main_info.get("BRAND", "-"),
                "Shelf": main_info.get("SHELF", "-"),
                "Stok Terakhir": safe_int(main_info.get("LAST_STOCK", 0)),
                "Status Stok": main_info.get("REMARK", "Tidak diketahui"),
                "Status PO Terakhir": main_info.get("LATEST_PO_STATUS", "Belum ada riwayat PO"),
                "Tanggal PO Terakhir": _format_date(main_info.get("LATEST_PO_DATE")),
                "Supplier Terakhir": main_info.get("LATEST_SUPPLIER", "-"),
            },
            "supporting_parts": part_supporting.to_dict("records"),
            "associated_symptoms": associated_symptoms.to_dict("records"),
        }

    relationship = (
        _work_order_pair_check(main_part, symptom, wo)
        if main_part is not None and symptom is not None
        else None
    )

    return {
        "symptom_analysis": symptom_analysis,
        "part_analysis": part_analysis,
        "relationship": relationship,
    }


def _get_admin_whatsapp_number():
    """Nomor admin dibaca dari secrets/environment, bukan dari form customer."""
    raw_number = os.getenv("TBS_ADMIN_WA_NUMBER", "")
    try:
        raw_number = st.secrets.get("TBS_ADMIN_WA_NUMBER", raw_number)
    except Exception:
        pass

    digits = "".join(character for character in str(raw_number) if character.isdigit())
    if digits.startswith("0"):
        digits = "62" + digits[1:]
    elif digits.startswith("8"):
        digits = "62" + digits

    return digits if 10 <= len(digits) <= 15 else ""


def _build_whatsapp_message(request_data):
    """Menyusun pesan WhatsApp dari dua hasil analisis yang terpisah."""
    lines = [
        "Halo Admin TBS, saya ingin berkonsultasi mengenai kebutuhan servis/sparepart.",
        "",
    ]

    symptom_analysis = request_data.get("symptom_analysis")
    part_analysis = request_data.get("part_analysis")

    if symptom_analysis:
        lines.extend([
            "ANALISIS BERDASARKAN GEJALA",
            f"Gejala: {symptom_analysis.get('symptom', '-')}",
        ])
        primary = symptom_analysis.get("primary_part")
        if primary:
            lines.append(
                f"Kandidat sparepart utama: {primary.get('Part Number')} - {primary.get('Deskripsi')}"
            )
        else:
            lines.append("Kandidat sparepart utama: belum ditemukan dari data historis.")
        support = symptom_analysis.get("supporting_parts", [])
        if support:
            lines.append("Sparepart pendukung kandidat utama:")
            for row in support[:5]:
                lines.append(f"- {row.get('Part Number')} - {row.get('Deskripsi')}")
        else:
            lines.append("Sparepart pendukung kandidat utama: belum ditemukan.")
        lines.append("")

    if part_analysis:
        info = part_analysis.get("main_part_info", {})
        lines.extend([
            "ANALISIS BERDASARKAN SPAREPART TERPILIH",
            f"Sparepart: {info.get('Part Number', '-') } - {info.get('Deskripsi', '-')}",
        ])
        support = part_analysis.get("supporting_parts", [])
        if support:
            lines.append("Sparepart pendukung:")
            for row in support[:5]:
                lines.append(f"- {row.get('Part Number')} - {row.get('Deskripsi')}")
        else:
            lines.append("Sparepart pendukung: belum ditemukan.")

        symptoms = part_analysis.get("associated_symptoms", [])
        if symptoms:
            lines.append("Gejala yang pernah tercatat pada Work Order:")
            for row in symptoms[:5]:
                lines.append(
                    f"- {row.get('Gejala Kerusakan')} ({row.get('Jumlah Work Order')} WO)"
                )
        else:
            lines.append("Gejala historis: belum ditemukan pada Work Order.")
        lines.append("")

    relationship = request_data.get("relationship")
    if relationship is not None:
        lines.append(
            "Pemeriksaan ko-kemunculan: "
            f"{relationship.get('both_work_orders', 0)} Work Order mencatat "
            "gejala dan sparepart tersebut pada WO yang sama. Ini bukan konfirmasi kompatibilitas teknis."
        )
        lines.append("")

    lines.extend([
        "Mohon bantuan untuk memverifikasi kebutuhan, kompatibilitas teknis, dan ketersediaan sparepart.",
        "Terima kasih.",
    ])
    return "\n".join(lines)


# 6. EXPLORATORY DATA ANALYSIS HELPER
# ============================================================

def render_eda(
    wo,
    po,
    stock,
    catalog,
    key_prefix="eda"
):

    tab_parts_symptoms, tab_wo_activity, tab_procurement_stock = st.tabs([
        "Sparepart & Gejala",
        "Aktivitas Work Order",
        "Pengadaan & Stok",
    ])

    # --------------------------------------------------------
    # TAB 1: SPAREPART & GEJALA (UAT-1.4.1 & UAT-1.4.2)
    # --------------------------------------------------------

    with tab_parts_symptoms:

        left, right = st.columns(2)

        with left:

            st.subheader("10 Sparepart Paling Sering Digunakan")

            top_parts = (
                wo.groupby("PART_NUMBER")
                .agg(
                    FREKUENSI_WO=("WORK_ORDER_ID", "nunique"),
                    TOTAL_QTY=("QTY", "sum")
                )
                .reset_index()
                .merge(
                    catalog[["PART_NUMBER", "DESCRIPTION"]],
                    on="PART_NUMBER",
                    how="left"
                )
                .sort_values(
                    ["FREKUENSI_WO", "TOTAL_QTY"],
                    ascending=False
                )
                .head(10)
                .reset_index(drop=True)
            )

            if not top_parts.empty:

                top_parts["LABEL"] = (
                    top_parts["PART_NUMBER"].astype(str)
                    + " — "
                    + top_parts["DESCRIPTION"].fillna("-")
                )

                fig = px.bar(
                    top_parts.sort_values("FREKUENSI_WO"),
                    x="FREKUENSI_WO",
                    y="LABEL",
                    orientation="h",
                    text="FREKUENSI_WO",
                    color="FREKUENSI_WO",
                    color_continuous_scale="Blues"
                )

                fig.update_layout(
                    showlegend=False,
                    xaxis_title="Frekuensi Work Order",
                    yaxis_title="Sparepart"
                )

                st.plotly_chart(
                    style_figure(fig),
                    use_container_width=True,
                    key=f"{key_prefix}_top_parts"
                )

                top_parts_export = top_parts[[
                    "PART_NUMBER", "DESCRIPTION", "FREKUENSI_WO", "TOTAL_QTY"
                ]].rename(columns={
                    "PART_NUMBER": "Part Number",
                    "DESCRIPTION": "Deskripsi",
                    "FREKUENSI_WO": "Frekuensi WO",
                    "TOTAL_QTY": "Total Qty"
                })

                with st.expander("Lihat Tabel Data Top 10 Sparepart"):
                    st.dataframe(
                        top_parts_export,
                        use_container_width=True,
                        hide_index=True
                    )

                render_csv_download(
                    top_parts_export,
                    "Unduh Data Top 10 Sparepart (CSV)",
                    "eda_top_10_sparepart.csv",
                    f"{key_prefix}_dl_top_parts"
                )

            else:
                st.info("Data sparepart belum tersedia.")

        with right:

            st.subheader("Distribusi Gejala Kerusakan")

            symptoms = (
                wo[wo["SYMPTOM"].astype(str).str.strip().ne("")]
                .groupby("SYMPTOM")["WORK_ORDER_ID"]
                .nunique()
                .sort_values(ascending=False)
                .head(10)
                .reset_index(name="Jumlah WO")
            )

            if not symptoms.empty:

                fig = px.bar(
                    symptoms.sort_values("Jumlah WO"),
                    x="Jumlah WO",
                    y="SYMPTOM",
                    orientation="h",
                    text="Jumlah WO",
                    color="Jumlah WO",
                    color_continuous_scale="Blues"
                )

                fig.update_layout(
                    showlegend=False,
                    xaxis_title="Jumlah Work Order",
                    yaxis_title="Gejala Kerusakan"
                )

                st.plotly_chart(
                    style_figure(fig),
                    use_container_width=True,
                    key=f"{key_prefix}_symptoms"
                )

                symptoms_export = symptoms.rename(columns={
                    "SYMPTOM": "Gejala Kerusakan"
                })

                with st.expander("Lihat Tabel Data Gejala Kerusakan"):
                    st.dataframe(
                        symptoms_export,
                        use_container_width=True,
                        hide_index=True
                    )

                render_csv_download(
                    symptoms_export,
                    "Unduh Data Gejala Kerusakan (CSV)",
                    "eda_distribusi_gejala.csv",
                    f"{key_prefix}_dl_symptoms"
                )

            else:
                st.info("Belum tersedia informasi gejala kerusakan.")

    # --------------------------------------------------------
    # TAB 2: AKTIVITAS WORK ORDER (UAT-1.4.3 & UAT-1.4.5)
    # --------------------------------------------------------

    with tab_wo_activity:

        left, right = st.columns(2)

        with left:

            st.subheader("Work Order per Bulan")

            if "SOURCE_SHEET" in wo.columns:

                monthly = (
                    wo.groupby("SOURCE_SHEET")["WORK_ORDER_ID"]
                    .nunique()
                    .reset_index(name="Jumlah WO")
                )

                month_order = [
                    "Januari", "Februari", "Maret", "April",
                    "Mei", "Juni", "Juli", "Agustus",
                    "September", "Oktober", "November", "Desember"
                ]

                monthly["_ORDER"] = monthly["SOURCE_SHEET"].apply(
                    lambda value: (
                        month_order.index(value)
                        if value in month_order
                        else 99
                    )
                )

                monthly = (
                    monthly.sort_values("_ORDER")
                    .drop(columns=["_ORDER"])
                    .reset_index(drop=True)
                )

                fig = px.bar(
                    monthly,
                    x="SOURCE_SHEET",
                    y="Jumlah WO",
                    text="Jumlah WO"
                )

                fig.update_layout(
                    xaxis_title="Bulan",
                    yaxis_title="Jumlah Work Order"
                )

                st.plotly_chart(
                    style_figure(fig),
                    use_container_width=True,
                    key=f"{key_prefix}_monthly_wo"
                )

                monthly_export = monthly.rename(columns={
                    "SOURCE_SHEET": "Bulan"
                })

                with st.expander("Lihat Tabel Data Work Order per Bulan"):
                    st.dataframe(
                        monthly_export,
                        use_container_width=True,
                        hide_index=True
                    )

                render_csv_download(
                    monthly_export,
                    "Unduh Data Work Order per Bulan (CSV)",
                    "eda_wo_per_bulan.csv",
                    f"{key_prefix}_dl_monthly_wo"
                )

            else:
                st.info("Informasi periode tidak tersedia.")

        with right:

            st.subheader("Distribusi Work Order Berdasarkan Brand Unit")

            brand_col = (
                "UNIT_BRAND" if "UNIT_BRAND" in wo.columns
                else ("BRAND_UNIT" if "BRAND_UNIT" in wo.columns else None)
            )

            if brand_col is not None:

                brand_data = (
                    wo.groupby(brand_col)["WORK_ORDER_ID"]
                    .nunique()
                    .sort_values(ascending=False)
                    .reset_index(name="Jumlah WO")
                )

                if not brand_data.empty:

                    fig = px.bar(
                        brand_data,
                        x=brand_col,
                        y="Jumlah WO",
                        text="Jumlah WO"
                    )

                    fig.update_layout(
                        xaxis_title="Brand Unit",
                        yaxis_title="Jumlah Work Order"
                    )

                    st.plotly_chart(
                        style_figure(fig),
                        use_container_width=True,
                        key=f"{key_prefix}_brand_unit"
                    )

                    brand_export = brand_data.rename(columns={
                        brand_col: "Brand Unit"
                    })

                    with st.expander("Lihat Tabel Data Brand Unit"):
                        st.dataframe(
                            brand_export,
                            use_container_width=True,
                            hide_index=True
                        )

                    render_csv_download(
                        brand_export,
                        "Unduh Data Brand Unit (CSV)",
                        "eda_wo_brand_unit.csv",
                        f"{key_prefix}_dl_brand_unit"
                    )

                else:
                    st.info("Data brand unit belum tersedia.")

            else:
                st.info("Kolom brand unit tidak ditemukan pada data Work Order.")

    # --------------------------------------------------------
    # TAB 3: PENGADAAN & STOK (UAT-1.4.4 & UAT-1.4.6)
    # --------------------------------------------------------

    with tab_procurement_stock:

        left, right = st.columns(2)

        with left:

            st.subheader("Status Purchase Order")

            status = (
                po["STATUS"]
                .value_counts()
                .reset_index()
            )
            status.columns = ["Status", "Jumlah"]

            if not status.empty:

                fig = px.pie(
                    status,
                    names="Status",
                    values="Jumlah",
                    hole=0.55
                )

                st.plotly_chart(
                    style_figure(fig),
                    use_container_width=True,
                    key=f"{key_prefix}_po_status"
                )

                with st.expander("Lihat Tabel Data Status Purchase Order"):
                    st.dataframe(
                        status,
                        use_container_width=True,
                        hide_index=True
                    )

                render_csv_download(
                    status,
                    "Unduh Data Status Purchase Order (CSV)",
                    "eda_status_po.csv",
                    f"{key_prefix}_dl_po_status"
                )

            else:
                st.info("Belum tersedia status Purchase Order.")

        with right:

            st.subheader("Distribusi Kondisi Stok Katalog")

            if "REMARK" in catalog.columns and not catalog.empty:

                stock_status = (
                    catalog["REMARK"]
                    .fillna("Tidak diketahui")
                    .value_counts()
                    .reset_index()
                )
                stock_status.columns = ["Status Stok", "Jumlah Part Number"]

                fig = px.bar(
                    stock_status,
                    x="Status Stok",
                    y="Jumlah Part Number",
                    text="Jumlah Part Number",
                    color="Status Stok"
                )

                fig.update_layout(
                    showlegend=False,
                    xaxis_title="Status Stok",
                    yaxis_title="Jumlah Part Number"
                )

                st.plotly_chart(
                    style_figure(fig),
                    use_container_width=True,
                    key=f"{key_prefix}_stock_status"
                )

                with st.expander("Lihat Tabel Data Kondisi Stok"):
                    st.dataframe(
                        stock_status,
                        use_container_width=True,
                        hide_index=True
                    )

                render_csv_download(
                    stock_status,
                    "Unduh Data Kondisi Stok (CSV)",
                    "eda_kondisi_stok.csv",
                    f"{key_prefix}_dl_stock_status"
                )

            else:
                st.info("Informasi kondisi stok katalog belum tersedia.")

# 6B. FEATURE ENGINEERING HELPER
# ============================================================

def _normalize_description_text(text):
    import re
    cleaned = str(text).lower().strip()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _build_fe_outputs(
    catalog,
    wo,
    selected_components,
    ngram_range=(3, 5),
    min_df=1
):
    from sklearn.feature_extraction.text import TfidfVectorizer

    outputs = {
        "selected_components": list(selected_components),
        "ngram_range": ngram_range,
        "min_df": int(min_df),
        "tfidf_summary": pd.DataFrame(),
        "tfidf_matrix_preview": pd.DataFrame(),
        "tfidf_vocab_size": 0,
        "tx_part": pd.DataFrame(),
        "tx_symptom_part": pd.DataFrame(),
        "avg_items_part": 0.0,
        "avg_items_symptom_part": 0.0,
        "warning": None,
    }

    # 1. Character TF-IDF (Deskripsi Katalog -> K-Means)
    if "Character TF-IDF (Deskripsi Katalog — K-Means)" in selected_components:
        cat_cols = [
            col for col in ["PART_NUMBER", "DESCRIPTION"]
            if col in catalog.columns
        ]
        if {"PART_NUMBER", "DESCRIPTION"}.issubset(set(cat_cols)) and not catalog.empty:
            cat_fe = (
                catalog[["PART_NUMBER", "DESCRIPTION"]]
                .dropna(subset=["PART_NUMBER"])
                .drop_duplicates(subset=["PART_NUMBER"])
                .copy()
            )
            cat_fe["DESCRIPTION"] = cat_fe["DESCRIPTION"].fillna("").astype(str)
            cat_fe["DESCRIPTION_NORM"] = cat_fe["DESCRIPTION"].apply(
                _normalize_description_text
            )

            try:
                vectorizer = TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=ngram_range,
                    min_df=int(min_df)
                )
                tfidf_mat = vectorizer.fit_transform(cat_fe["DESCRIPTION_NORM"])
                feature_names = vectorizer.get_feature_names_out()
                outputs["tfidf_vocab_size"] = len(feature_names)

                active_counts = []
                top_terms_list = []

                for idx in range(tfidf_mat.shape[0]):
                    row = tfidf_mat.getrow(idx)
                    active_counts.append(int(row.nnz))
                    if row.nnz > 0:
                        order = row.data.argsort()[::-1][:5]
                        top_pairs = [
                            f"'{feature_names[row.indices[pos]]}' ({row.data[pos]:.3f})"
                            for pos in order
                        ]
                        top_terms_list.append(", ".join(top_pairs))
                    else:
                        top_terms_list.append("-")

                outputs["tfidf_summary"] = pd.DataFrame({
                    "Part Number": cat_fe["PART_NUMBER"].astype(str).values,
                    "Deskripsi Asli": cat_fe["DESCRIPTION"].values,
                    "Deskripsi Ternormalisasi": cat_fe["DESCRIPTION_NORM"].values,
                    "Jumlah Fitur N-Gram Aktif": active_counts,
                    "Top 5 Fitur Character TF-IDF": top_terms_list,
                })

                # Pratinjau matriks numerik (20 fitur n-gram paling dominan)
                col_scores = tfidf_mat.sum(axis=0).A1
                top_col_idx = col_scores.argsort()[::-1][:20]
                top_col_names = [feature_names[i] for i in top_col_idx]
                dense_preview = pd.DataFrame(
                    tfidf_mat[:, top_col_idx].toarray().round(4),
                    columns=[f"ngram:{name}" for name in top_col_names]
                )
                dense_preview.insert(
                    0,
                    "Part Number",
                    cat_fe["PART_NUMBER"].astype(str).values
                )
                outputs["tfidf_matrix_preview"] = dense_preview

            except ValueError as err:
                outputs["warning"] = (
                    f"Gagal membentuk Character TF-IDF dengan konfigurasi saat ini: {err}"
                )

    # 2. Transaction Encoding: WO - Sparepart (Apriori)
    if "Transaction Encoding (WO – Sparepart — Apriori)" in selected_components:
        if {"WORK_ORDER_ID", "PART_NUMBER"}.issubset(set(wo.columns)) and not wo.empty:
            wo_clean = wo[["WORK_ORDER_ID", "PART_NUMBER"]].dropna().copy()
            wo_clean["WORK_ORDER_ID"] = wo_clean["WORK_ORDER_ID"].astype(str).str.strip()
            wo_clean["PART_NUMBER"] = wo_clean["PART_NUMBER"].astype(str).str.strip()
            wo_clean = wo_clean[
                wo_clean["WORK_ORDER_ID"].ne("") & wo_clean["PART_NUMBER"].ne("")
            ]

            if not wo_clean.empty:
                tx_part = (
                    wo_clean.assign(_FLAG=True)
                    .pivot_table(
                        index="WORK_ORDER_ID",
                        columns="PART_NUMBER",
                        values="_FLAG",
                        aggfunc="any",
                        fill_value=False
                    )
                    .astype(bool)
                    .reset_index()
                )
                outputs["tx_part"] = tx_part
                outputs["avg_items_part"] = float(
                    wo_clean.groupby("WORK_ORDER_ID")["PART_NUMBER"].nunique().mean()
                )

    # 3. Transaction Encoding: WO - Gejala & Sparepart (Apriori)
    if "Transaction Encoding (WO – Gejala & Sparepart — Apriori)" in selected_components:
        if (
            {"WORK_ORDER_ID", "PART_NUMBER", "SYMPTOM"}.issubset(set(wo.columns))
            and not wo.empty
        ):
            wo_sym = wo[["WORK_ORDER_ID", "PART_NUMBER", "SYMPTOM"]].copy()
            wo_sym["WORK_ORDER_ID"] = wo_sym["WORK_ORDER_ID"].fillna("").astype(str).str.strip()
            wo_sym["PART_NUMBER"] = wo_sym["PART_NUMBER"].fillna("").astype(str).str.strip()
            wo_sym["SYMPTOM"] = wo_sym["SYMPTOM"].fillna("").astype(str).str.strip()
            wo_sym = wo_sym[wo_sym["WORK_ORDER_ID"].ne("")]

            part_items = wo_sym[wo_sym["PART_NUMBER"].ne("")][
                ["WORK_ORDER_ID", "PART_NUMBER"]
            ].copy()
            part_items["ITEM"] = "PART: " + part_items["PART_NUMBER"]

            symptom_items = wo_sym[wo_sym["SYMPTOM"].ne("")][
                ["WORK_ORDER_ID", "SYMPTOM"]
            ].copy()
            symptom_items["ITEM"] = "GEJALA: " + symptom_items["SYMPTOM"]

            combined_items = pd.concat(
                [
                    part_items[["WORK_ORDER_ID", "ITEM"]],
                    symptom_items[["WORK_ORDER_ID", "ITEM"]],
                ],
                ignore_index=True
            ).drop_duplicates()

            if not combined_items.empty:
                tx_sym_part = (
                    combined_items.assign(_FLAG=True)
                    .pivot_table(
                        index="WORK_ORDER_ID",
                        columns="ITEM",
                        values="_FLAG",
                        aggfunc="any",
                        fill_value=False
                    )
                    .astype(bool)
                    .reset_index()
                )
                outputs["tx_symptom_part"] = tx_sym_part
                outputs["avg_items_symptom_part"] = float(
                    combined_items.groupby("WORK_ORDER_ID")["ITEM"].nunique().mean()
                )

    return outputs


def render_feature_engineering(
    wo,
    po,
    catalog,
    key_prefix="fe"
):
    component_options = [
        "Character TF-IDF (Deskripsi Katalog — K-Means)",
        "Transaction Encoding (WO – Sparepart — Apriori)",
        "Transaction Encoding (WO – Gejala & Sparepart — Apriori)",
    ]

    state_key_results = f"{key_prefix}_results"
    state_key_executed = f"{key_prefix}_executed"

    tab_before, tab_process, tab_after = st.tabs([
        "Data Sebelum Feature Engineering",
        "Proses Feature Engineering",
        "Data Setelah Feature Engineering",
    ])

    # --------------------------------------------------------
    # TAB 1: DATA SEBELUM FEATURE ENGINEERING (UAT-1.5.1)
    # --------------------------------------------------------

    with tab_before:

        st.subheader("Ringkasan Data Bersih Sebelum Feature Engineering")

        total_parts = (
            int(catalog["PART_NUMBER"].nunique())
            if "PART_NUMBER" in catalog.columns
            else len(catalog)
        )
        total_desc = (
            int(catalog["DESCRIPTION"].dropna().astype(str).str.strip().nunique())
            if "DESCRIPTION" in catalog.columns
            else 0
        )
        total_wo_rows = len(wo)
        total_wo_unique = (
            int(wo["WORK_ORDER_ID"].nunique())
            if "WORK_ORDER_ID" in wo.columns
            else 0
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Part Number Katalog", f"{total_parts:,}")
        m2.metric("Deskripsi Unik", f"{total_desc:,}")
        m3.metric("Total Baris WO", f"{total_wo_rows:,}")
        m4.metric("Work Order Unik", f"{total_wo_unique:,}")

        st.markdown("---")
        st.subheader("Data Bersih Master Katalog (Input K-Means)")

        cat_display_cols = [
            col for col in [
                "PART_NUMBER", "DESCRIPTION", "FIRST_STOCK",
                "WORK_IN", "DROP_OUT", "LAST_STOCK", "REMARK"
            ]
            if col in catalog.columns
        ]
        catalog_before = (
            catalog[cat_display_cols].copy()
            if cat_display_cols
            else catalog.copy()
        )

        st.dataframe(
            catalog_before,
            use_container_width=True,
            hide_index=True
        )
        render_csv_download(
            catalog_before,
            "Unduh Data Katalog Sebelum Feature Engineering (CSV)",
            "fe_sebelum_katalog.csv",
            f"{key_prefix}_dl_before_catalog"
        )

        st.markdown("---")
        st.subheader("Data Bersih Work Order (Input Apriori)")

        wo_display_cols = [
            col for col in [
                "WORK_ORDER_ID", "PART_NUMBER", "SYMPTOM",
                "QTY", "UNIT_BRAND", "BRAND_UNIT", "SOURCE_SHEET"
            ]
            if col in wo.columns
        ]
        wo_before = (
            wo[wo_display_cols].copy()
            if wo_display_cols
            else wo.copy()
        )

        st.dataframe(
            wo_before,
            use_container_width=True,
            hide_index=True
        )
        render_csv_download(
            wo_before,
            "Unduh Data Work Order Sebelum Feature Engineering (CSV)",
            "fe_sebelum_work_order.csv",
            f"{key_prefix}_dl_before_wo"
        )

    # --------------------------------------------------------
    # TAB 2: PROSES FEATURE ENGINEERING (UAT-1.5.2)
    # --------------------------------------------------------

    with tab_process:

        st.subheader("Tabel Pemilihan Atribut")

        attr_selection_df = pd.DataFrame([
            {
                "Dataset": "Master Katalog",
                "Atribut": "DESCRIPTION",
                "Status": "Dipakai — K-Means",
                "Keterangan / Alasan": (
                    "Dinormalisasi dan diekstrak menjadi fitur Character TF-IDF "
                    "untuk mengelompokkan sparepart berdasarkan kemiripan nama/deskripsi."
                ),
            },
            {
                "Dataset": "Master Katalog & WO",
                "Atribut": "PART_NUMBER",
                "Status": "Dipakai — Kunci Relasi & Apriori",
                "Keterangan / Alasan": (
                    "Identitas unik sparepart untuk integrasi tabel serta item "
                    "pembentuk matriks transaksi biner pada Association Rule Apriori."
                ),
            },
            {
                "Dataset": "Work Order (WO)",
                "Atribut": "WORK_ORDER_ID",
                "Status": "Dipakai — Apriori",
                "Keterangan / Alasan": (
                    "Penanda transaksi untuk mengelompokkan sparepart dan gejala "
                    "yang muncul bersamaan dalam satu pengerjaan servis."
                ),
            },
            {
                "Dataset": "Work Order (WO)",
                "Atribut": "SYMPTOM",
                "Status": "Dipakai — Apriori",
                "Keterangan / Alasan": (
                    "Dikodekan bersama PART_NUMBER untuk menemukan aturan asosiasi "
                    "antara gejala kerusakan dan kebutuhan sparepart."
                ),
            },
            {
                "Dataset": "Master Katalog",
                "Atribut": "FIRST_STOCK, WORK_IN, DROP_OUT, LAST_STOCK, REMARK",
                "Status": "Konteks Operasional (Tidak Dimodelkan)",
                "Keterangan / Alasan": (
                    "Digunakan untuk pemantauan stok gudang (READY/REORDER REQUIRED). "
                    "Nilai numerik dipertahankan asli tanpa outlier capping agar "
                    "integritas data persediaan tetap akurat."
                ),
            },
            {
                "Dataset": "Work Order (WO)",
                "Atribut": "QTY, UNIT_BRAND, SOURCE_SHEET",
                "Status": "Konteks Operasional (Tidak Dimodelkan)",
                "Keterangan / Alasan": (
                    "Digunakan pada analisis EDA (tren bulanan, merek unit, dan "
                    "total pemakaian). Apriori memakai keberadaan item biner, bukan kuantitas."
                ),
            },
            {
                "Dataset": "Purchase Order (PO)",
                "Atribut": "STATUS, QTY_ORDERED",
                "Status": "Konteks Operasional (Tidak Dimodelkan)",
                "Keterangan / Alasan": (
                    "Digunakan untuk pemantauan status pengadaan pada tahap EDA."
                ),
            },
            {
                "Dataset": "Katalog / PO",
                "Atribut": "UNIT_PRICE, AMOUNT",
                "Status": "Dikeluarkan (Excluded)",
                "Keterangan / Alasan": (
                    "Data harga dan nilai transaksi bersifat rahasia (confidential) "
                    "milik mitra sehingga tidak disertakan dalam pemrosesan."
                ),
            },
        ])

        st.dataframe(
            attr_selection_df,
            use_container_width=True,
            hide_index=True
        )
        render_csv_download(
            attr_selection_df,
            "Unduh Tabel Pemilihan Atribut (CSV)",
            "fe_pemilihan_atribut.csv",
            f"{key_prefix}_dl_attr_selection"
        )

        st.markdown("---")
        st.subheader("Konfigurasi & Jalankan Feature Engineering")

        selected_components = st.multiselect(
            "Pilih Variabel / Komponen Fitur yang Akan Dibentuk:",
            options=component_options,
            default=component_options,
            key=f"{key_prefix}_selected_components"
        )

        cfg_left, cfg_right = st.columns(2)
        with cfg_left:
            ngram_label = st.selectbox(
                "Rentang N-Gram Karakter (Character TF-IDF):",
                options=["(3, 5) — Default", "(2, 4)", "(3, 4)"],
                index=0,
                key=f"{key_prefix}_ngram_select"
            )
        with cfg_right:
            min_df_val = st.number_input(
                "Minimum Document Frequency (min_df):",
                min_value=1,
                max_value=5,
                value=1,
                step=1,
                key=f"{key_prefix}_min_df"
            )

        ngram_map = {
            "(3, 5) — Default": (3, 5),
            "(2, 4)": (2, 4),
            "(3, 4)": (3, 4),
        }
        chosen_ngram = ngram_map[ngram_label]

        if st.button(
            "Jalankan Feature Engineering",
            type="primary",
            key=f"{key_prefix}_run_button"
        ):
            if not selected_components:
                st.warning("Pilih minimal satu komponen fitur sebelum menjalankan proses.")
            else:
                results = _build_fe_outputs(
                    catalog=catalog,
                    wo=wo,
                    selected_components=selected_components,
                    ngram_range=chosen_ngram,
                    min_df=int(min_df_val)
                )
                st.session_state[state_key_results] = results
                st.session_state[state_key_executed] = True

                if results["warning"]:
                    st.warning(results["warning"])
                else:
                    st.success(
                        "Proses Feature Engineering berhasil dijalankan. "
                        "Buka tab 'Data Setelah Feature Engineering' untuk meninjau "
                        "dan mengunduh hasil fitur."
                    )

        if st.session_state.get(state_key_executed, False):
            last_res = st.session_state[state_key_results]
            st.info(
                f"Eksekusi terakhir: {len(last_res['selected_components'])} komponen fitur "
                f"| N-Gram {last_res['ngram_range']} | min_df={last_res['min_df']} "
                f"| Total Fitur TF-IDF: {last_res['tfidf_vocab_size']:,}."
            )

    # --------------------------------------------------------
    # TAB 3: DATA SETELAH FEATURE ENGINEERING (UAT-1.5.3)
    # --------------------------------------------------------

    with tab_after:

        st.subheader("Ringkasan Hasil Feature Engineering")

        if state_key_results not in st.session_state:
            st.session_state[state_key_results] = _build_fe_outputs(
                catalog=catalog,
                wo=wo,
                selected_components=component_options,
                ngram_range=(3, 5),
                min_df=1
            )
            st.caption(
                "Menampilkan hasil konfigurasi bawaan. Untuk mengubah variabel/parameter, "
                "jalankan ulang melalui tab Proses Feature Engineering."
            )
        else:
            if st.session_state.get(state_key_executed, False):
                st.caption(
                    "Menampilkan hasil dari eksekusi terakhir pada tab Proses Feature Engineering."
                )

        res = st.session_state[state_key_results]

        if res["warning"]:
            st.warning(res["warning"])

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Dokumen Katalog (TF-IDF)", f"{len(res['tfidf_summary']):,}")
        r2.metric("Dimensi Fitur Character TF-IDF", f"{res['tfidf_vocab_size']:,}")
        r3.metric("Transaksi WO Terenkode", f"{len(res['tx_part']):,}")
        r4.metric("Rata-rata Part / WO", f"{res['avg_items_part']:.2f}")

        # Output 1: Character TF-IDF
        if "Character TF-IDF (Deskripsi Katalog — K-Means)" in res["selected_components"]:
            st.markdown("---")
            st.subheader("1. Hasil Normalisasi Deskripsi & Fitur Character TF-IDF")

            if not res["tfidf_summary"].empty:
                st.dataframe(
                    res["tfidf_summary"],
                    use_container_width=True,
                    hide_index=True
                )
                render_csv_download(
                    res["tfidf_summary"],
                    "Unduh Ringkasan Fitur Character TF-IDF (CSV)",
                    "fe_setelah_tfidf_ringkasan.csv",
                    f"{key_prefix}_dl_after_tfidf_summary"
                )

                with st.expander("Lihat Matriks Bobot Character TF-IDF (Top 20 Fitur N-Gram)"):
                    st.dataframe(
                        res["tfidf_matrix_preview"],
                        use_container_width=True,
                        hide_index=True
                    )
                    render_csv_download(
                        res["tfidf_matrix_preview"],
                        "Unduh Matriks Bobot Character TF-IDF (CSV)",
                        "fe_setelah_tfidf_matriks.csv",
                        f"{key_prefix}_dl_after_tfidf_matrix"
                    )
            else:
                st.info("Data Character TF-IDF belum tersedia.")

        # Output 2: Transaction Encoding WO - Sparepart
        if "Transaction Encoding (WO – Sparepart — Apriori)" in res["selected_components"]:
            st.markdown("---")
            st.subheader("2. Hasil Transaction Encoding (Work Order — Sparepart)")

            if not res["tx_part"].empty:
                st.caption(
                    f"Dimensi matriks biner: {res['tx_part'].shape[0]} transaksi WO × "
                    f"{res['tx_part'].shape[1] - 1} item sparepart unik."
                )
                st.dataframe(
                    res["tx_part"],
                    use_container_width=True,
                    hide_index=True
                )
                render_csv_download(
                    res["tx_part"],
                    "Unduh Transaction Encoding WO - Sparepart (CSV)",
                    "fe_setelah_tx_sparepart.csv",
                    f"{key_prefix}_dl_after_tx_part"
                )
            else:
                st.info("Data transaksi WO – Sparepart belum tersedia.")

        # Output 3: Transaction Encoding WO - Gejala & Sparepart
        if "Transaction Encoding (WO – Gejala & Sparepart — Apriori)" in res["selected_components"]:
            st.markdown("---")
            st.subheader("3. Hasil Transaction Encoding (Work Order — Gejala & Sparepart)")

            if not res["tx_symptom_part"].empty:
                st.caption(
                    f"Dimensi matriks biner: {res['tx_symptom_part'].shape[0]} transaksi WO × "
                    f"{res['tx_symptom_part'].shape[1] - 1} item gejala & sparepart unik "
                    f"(rata-rata {res['avg_items_symptom_part']:.2f} item/WO)."
                )
                st.dataframe(
                    res["tx_symptom_part"],
                    use_container_width=True,
                    hide_index=True
                )
                render_csv_download(
                    res["tx_symptom_part"],
                    "Unduh Transaction Encoding WO - Gejala & Sparepart (CSV)",
                    "fe_setelah_tx_gejala_sparepart.csv",
                    f"{key_prefix}_dl_after_tx_symptom_part"
                )
            else:
                st.info("Data transaksi WO – Gejala & Sparepart belum tersedia.")               

# 6C. CLUSTERING K-MEANS HELPER
# ============================================================

def _detect_elbow_k(k_vals, wcss_vals):
    """Mendeteksi titik siku (elbow) menggunakan jarak tegak lurus maksimum."""
    k_arr = np.asarray(k_vals, dtype=float)
    y_arr = np.asarray(wcss_vals, dtype=float)

    if len(k_arr) < 3:
        return int(k_arr[0])

    x_norm = (k_arr - k_arr.min()) / (k_arr.max() - k_arr.min() + 1e-12)
    y_norm = (y_arr - y_arr.min()) / (y_arr.max() - y_arr.min() + 1e-12)

    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)

    if line_len == 0:
        return int(k_arr[0])

    distances = [
        abs(line_vec[0] * (p1[1] - y) - line_vec[1] * (p1[0] - x)) / line_len
        for x, y in zip(x_norm, y_norm)
    ]
    return int(k_arr[int(np.argmax(distances))])


def _build_elbow_wcss_figure(valid_elbow_df, inertia_col, highlight_k=None):
    """Membuat grafik Kurva Elbow WCSS yang bersih dengan siku koordinat dan penanda titik siku."""
    k_vals = valid_elbow_df["Jumlah Cluster (K)"].to_numpy(dtype=int)
    wcss_vals = valid_elbow_df[inertia_col].to_numpy(dtype=float)

    elbow_k = (
        int(highlight_k)
        if highlight_k is not None
        else _detect_elbow_k(k_vals, wcss_vals)
    )

    elbow_idx = int(np.where(k_vals == elbow_k)[0][0]) if elbow_k in k_vals else 0
    elbow_wcss = float(wcss_vals[elbow_idx])

    fig = go.Figure()

    # 1. Kurva utama WCSS + angka skor di atas tiap titik
    fig.add_trace(
        go.Scatter(
            x=k_vals,
            y=wcss_vals,
            mode="lines+markers+text",
            text=[f"{v:.2f}" for v in wcss_vals],
            textposition="top center",
            textfont=dict(size=11, color="#e2e8f0"),
            line=dict(color="#3b82f6", width=3),
            marker=dict(color="#3b82f6", size=9),
            name="Kurva WCSS",
            hovertemplate="Jumlah cluster (k): %{x}<br>WCSS: %{y:,.4f}<extra></extra>"
        )
    )

    # 2. Lingkaran sorotan tepat di titik siku
    fig.add_trace(
        go.Scatter(
            x=[elbow_k],
            y=[elbow_wcss],
            mode="markers",
            marker=dict(
                size=22,
                color="rgba(16, 185, 129, 0.22)",
                line=dict(color="#10b981", width=3)
            ),
            name=f"Titik Siku (k = {elbow_k})",
            hovertemplate=(
                f"<b>Titik Siku (Elbow)</b><br>"
                f"k = {elbow_k}<br>"
                f"WCSS: {elbow_wcss:,.4f}<extra></extra>"
            )
        )
    )

    y_min = float(np.min(wcss_vals))
    y_max = float(np.max(wcss_vals))
    y_pad = max((y_max - y_min) * 0.22, 0.6)
    y_floor = y_min - y_pad * 0.55
    x_left = float(np.min(k_vals)) - 0.35

    # 3. Garis siku tegak lurus ke sumbu X dan sumbu Y
    fig.add_shape(
        type="line",
        x0=elbow_k,
        y0=y_floor,
        x1=elbow_k,
        y1=elbow_wcss,
        line=dict(color="#10b981", width=2, dash="dash")
    )
    fig.add_shape(
        type="line",
        x0=x_left,
        y0=elbow_wcss,
        x1=elbow_k,
        y1=elbow_wcss,
        line=dict(color="#10b981", width=2, dash="dash")
    )

    # 4. Kotak label + panah menunjuk ke titik siku
    fig.add_annotation(
        x=elbow_k,
        y=elbow_wcss,
        ax=-55,
        ay=45,
        text=f"<b>Titik Siku (Elbow)<br>k = {elbow_k} (WCSS: {elbow_wcss:,.2f})</b>",
        showarrow=True,
        arrowhead=2,
        arrowsize=1.2,
        arrowwidth=2,
        arrowcolor="#10b981",
        bgcolor="rgba(16, 185, 129, 0.16)",
        bordercolor="#10b981",
        borderwidth=1.5,
        borderpad=6,
        font=dict(color="#6ee7b7", size=12)
    )

    styled = style_figure(fig)
    styled.update_layout(
        title=dict(text="Kurva Elbow WCSS", x=0.5, xanchor="center"),
        xaxis_title="Jumlah cluster (k)",
        yaxis_title="WCSS",
        xaxis=dict(
            dtick=1,
            range=[x_left, float(np.max(k_vals)) + 0.45]
        ),
        yaxis=dict(
            range=[y_floor, y_max + y_pad]
        ),
        margin=dict(l=20, r=20, t=45, b=45),
        showlegend=False
    )

    return styled, elbow_k

def _build_silhouette_cluster_figure(
    labels,
    sample_values,
    avg_score,
    k_val,
    metric_label="Cosine"
):
    """Membentuk Silhouette Plot per klaster lengkap dengan garis rata-rata."""
    fig = go.Figure()

    palette = [
        "#3b82f6", "#f59e0b", "#10b981", "#ec4899", "#8b5cf6",
        "#06b6d4", "#ef4444", "#84cc16", "#f97316", "#6366f1"
    ]

    labels_arr = np.asarray(labels)
    vals_arr = np.asarray(sample_values, dtype=float)
    gap = max(2, int(len(labels_arr) * 0.04))

    y_lower = gap
    y_ticks = []
    y_tick_labels = []

    for cluster_idx in range(int(k_val)):
        cluster_vals = np.sort(vals_arr[labels_arr == cluster_idx])
        size_c = len(cluster_vals)
        if size_c == 0:
            continue

        color = palette[cluster_idx % len(palette)]

        if size_c == 1:
            y_upper = y_lower + 1
            x_plot = [cluster_vals[0], cluster_vals[0]]
            y_plot = [y_lower, y_upper]
        else:
            y_upper = y_lower + size_c
            x_plot = cluster_vals
            y_plot = np.arange(y_lower, y_upper)

        fig.add_trace(
            go.Scatter(
                x=x_plot,
                y=y_plot,
                mode="lines",
                line=dict(width=1, color=color),
                fill="tozerox",
                fillcolor=color,
                name=f"Cluster {cluster_idx + 1} ({size_c})",
                hovertemplate=(
                    f"Cluster {cluster_idx + 1}<br>"
                    "Silhouette: %{x:.4f}<extra></extra>"
                )
            )
        )

        y_ticks.append(y_lower + 0.5 * (y_upper - y_lower))
        y_tick_labels.append(f"Cluster {cluster_idx + 1}")
        y_lower = y_upper + gap

    if avg_score is not None and np.isfinite(avg_score):
        fig.add_vline(
            x=float(avg_score),
            line_dash="dash",
            line_color="#ef4444",
            line_width=2
        )
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(color="#ef4444", width=2, dash="dash"),
                name=f"Average silhouette ({float(avg_score):.4f})"
            )
        )

    x_min = min(-0.08, float(np.min(vals_arr)) - 0.05) if len(vals_arr) else -0.1
    x_max = max(0.50, float(np.max(vals_arr)) + 0.08) if len(vals_arr) else 1.0

    fig.update_layout(
        title=f"Silhouette Plot — K = {k_val}",
        xaxis_title="Silhouette Coefficient Values",
        yaxis_title="Cluster Label",
        xaxis=dict(
            range=[x_min, x_max],
            zeroline=True,
            zerolinecolor="#64748b",
            zerolinewidth=1
        ),
        yaxis=dict(
            tickmode="array",
            tickvals=y_ticks,
            ticktext=y_tick_labels,
            showgrid=False
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=11)
        ),
        height=400
    )

    return style_figure(fig)


def render_clustering_kmeans(
    clustered,
    cluster_groups,
    cluster_metrics,
    k_experiment_results,
    k_table,
    selected_k,
    selection_reason,
    selected_silhouette_cosine,
    selected_silhouette_euclidean,
    selected_ari_mean,
    selected_singleton_count,
    k_min,
    k_max,
    key_prefix="km"
):
    tab_model, tab_exp = st.tabs([
        "Model K-Means",
        f"Eksperimen K={k_min}–{k_max}",
    ])

    # --------------------------------------------------------
    # TAB 1: MODEL K-MEANS (UAT-1.6.1 & UAT-1.6.2)
    # --------------------------------------------------------

    with tab_model:

        st.subheader("Ringkasan Hasil Clustering K-Means")

        st.write(
            "K-Means mengelompokkan deskripsi unik sparepart berdasarkan "
            "fitur Character TF-IDF. Keanggotaan klaster menunjukkan kemiripan "
            "pola deskripsi teks dan tetap memerlukan validasi teknis."
        )

        dbi_selected = cluster_metrics.get("davies_bouldin_index")
        inertia_value = cluster_metrics.get("inertia")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Part Number Dianalisis",
            f"{cluster_metrics.get('total_part_numbers', 0):,}"
        )
        c2.metric(
            "Deskripsi Unik",
            f"{cluster_metrics.get('unique_descriptions', 0):,}"
        )
        c3.metric(
            "Jumlah Cluster (K)",
            f"{cluster_metrics.get('n_clusters_found', cluster_metrics.get('cluster_count', 0)):,}"
        )
        c4.metric(
            "Cluster Singleton",
            f"{selected_singleton_count:,}"
        )

        e1, e2, e3 = st.columns(3)
        e1.metric(
            "Silhouette Score",
            f"{selected_silhouette_cosine:.4f}"
            if selected_silhouette_cosine is not None
            else "Tidak tersedia"
        )
        e2.metric(
            "Davies-Bouldin Index (DBI)",
            f"{dbi_selected:.4f}"
            if dbi_selected is not None
            else "Tidak tersedia"
        )
        e3.metric(
            "Inertia (WCSS)",
            f"{inertia_value:,.2f}"
            if inertia_value is not None
            else "Tidak tersedia"
        )

        st.info(selection_reason)

        # --- UAT-1.6.1: Profil Tiap Klaster & Unduh CSV ---
        st.markdown("---")
        st.subheader("1. Ringkasan Profil Tiap Klaster")

        st.caption(
            "Klaster yang berisi lebih dari satu deskripsi unik ditandai sebagai "
            "K-Means cluster, sedangkan klaster dengan satu deskripsi ditandai "
            "sebagai Singleton cluster - review."
        )

        if not cluster_groups.empty:
            cluster_profile_display = cluster_groups.rename(columns={
                "RAW_CLUSTER": "Indeks Klaster",
                "GROUP_ID": "ID Klaster",
                "GROUP_TYPE": "Kategori Klaster",
                "PART_NUMBER_COUNT": "Jumlah Part Number",
                "DESCRIPTION_COUNT": "Jumlah Deskripsi Unik",
                "DESCRIPTIONS": "Daftar Deskripsi",
                "PART_NUMBERS": "Daftar Part Number"
            })

            st.dataframe(
                cluster_profile_display,
                use_container_width=True,
                hide_index=True
            )
            render_csv_download(
                cluster_profile_display,
                "Unduh Profil Klaster K-Means (CSV)",
                "kmeans_profil_klaster.csv",
                f"{key_prefix}_dl_cluster_profile"
            )
        else:
            st.info("Ringkasan profil klaster belum tersedia.")

        # --- UAT-1.6.2: Daftar Anggota Klaster + Filter + Unduh CSV ---
        st.markdown("---")
        st.subheader("2. Daftar Anggota Sparepart per Klaster")

        if clustered is not None and not clustered.empty:
            member_cols = [
                col for col in [
                    "GROUP_ID", "GROUP_TYPE", "PART_NUMBER",
                    "DESCRIPTION", "BRAND", "SHELF", "LAST_STOCK", "REMARK"
                ]
                if col in clustered.columns
            ]
            members_df = clustered[member_cols].copy()

            if "GROUP_ID" in members_df.columns:
                cluster_options = ["Semua Klaster"] + sorted(
                    members_df["GROUP_ID"].dropna().astype(str).unique().tolist()
                )
                selected_filter = st.selectbox(
                    "Filter Berdasarkan ID Klaster:",
                    options=cluster_options,
                    index=0,
                    key=f"{key_prefix}_member_filter"
                )
                if selected_filter != "Semua Klaster":
                    members_df = members_df[
                        members_df["GROUP_ID"].astype(str).eq(selected_filter)
                    ]

            members_display = members_df.rename(columns={
                "GROUP_ID": "ID Klaster",
                "GROUP_TYPE": "Kategori Klaster",
                "PART_NUMBER": "Part Number",
                "DESCRIPTION": "Deskripsi Sparepart",
                "BRAND": "Brand",
                "SHELF": "Shelf",
                "LAST_STOCK": "Stok Terakhir",
                "REMARK": "Status Stok"
            })

            st.caption(
                f"Menampilkan {len(members_display):,} sparepart."
            )
            st.dataframe(
                members_display,
                use_container_width=True,
                hide_index=True
            )
            render_csv_download(
                members_display,
                "Unduh Daftar Anggota Klaster (CSV)",
                "kmeans_anggota_klaster.csv",
                f"{key_prefix}_dl_cluster_members"
            )
        else:
            st.info("Data pemetaan anggota klaster belum tersedia.")

    # --------------------------------------------------------
    # TAB 2: EKSPERIMEN PEMILIHAN K (UAT-1.6.3 & UAT-1.6.4)
    # --------------------------------------------------------

    with tab_exp:

        st.subheader(f"Evaluasi Pemilihan Nilai K (K = {k_min} sampai K = {k_max})")

        st.write(
            "Penentuan jumlah klaster (K) dievaluasi menggunakan tiga metrik utama: "
            "**Metode Elbow (Inertia)** untuk melihat titik tekukan siku, "
            "**Silhouette Score** untuk menilai pemisahan antar-klaster (semakin tinggi semakin baik), "
            "serta **Davies-Bouldin Index (DBI)** untuk menilai rasio kerapatan dan pemisahan klaster "
            "(semakin rendah mendekati 0 semakin baik)."
        )

        st.info(selection_reason)

        # --- UAT-1.6.3 (Bagian 1): Tiga Grafik Evaluasi Semua Kandidat K ---
        st.markdown("---")
        st.subheader("1. Grafik Tren Evaluasi Seluruh Kandidat K")

        inertia_col = (
            "Inertia"
            if "Inertia" in k_table.columns
            else "Rata-rata Inertia (5 seed)"
        )
        sil_col = (
            "Silhouette Cosine"
            if "Silhouette Cosine" in k_table.columns
            else "Rata-rata Silhouette Cosine (5 seed)"
        )
        dbi_col = (
            "Davies-Bouldin Index"
            if "Davies-Bouldin Index" in k_table.columns
            else "Rata-rata DBI (5 seed)"
        )

        # 1A. Kurva Elbow WCSS
        valid_elbow = k_table.dropna(subset=[inertia_col])
        if not valid_elbow.empty:
            fig_elbow, detected_elbow_k = _build_elbow_wcss_figure(
                valid_elbow,
                inertia_col
            )
            fig_elbow.update_layout(height=360)
            st.plotly_chart(
                fig_elbow,
                use_container_width=True,
                theme=None,
                key=f"{key_prefix}_chart_elbow"
            )
            st.caption(
                f"Titik siku terdeteksi pada k = {detected_elbow_k}."
            )

        st.markdown("---")

        # 1B. Silhouette Score
        valid_sil = k_table.dropna(subset=[sil_col]).copy()
        if not valid_sil.empty:
            valid_sil["_sil_label"] = valid_sil[sil_col].map(lambda v: f"{v:.4f}")
            fig_sil = px.line(
                valid_sil,
                x="Jumlah Cluster (K)",
                y=sil_col,
                text="_sil_label",
                markers=True,
                title="Silhouette Score"
            )
            fig_sil.update_traces(
                mode="lines+markers+text",
                textposition="top center",
                textfont=dict(size=11, color="#a7f3d0"),
                line=dict(color="#10b981", width=2.5),
                marker=dict(size=8, color="#10b981")
            )
            fig_sil.add_vline(
                x=int(selected_k),
                line_dash="dash",
                line_color="#38bdf8",
                line_width=2
            )
            y_min_sil = float(valid_sil[sil_col].min())
            y_max_sil = float(valid_sil[sil_col].max())
            y_pad_sil = max((y_max_sil - y_min_sil) * 0.22, 0.005)
            fig_sil.add_annotation(
                x=int(selected_k) - 0.15,
                y=y_min_sil + 0.82 * (y_max_sil - y_min_sil),
                text=f"<b>K = {int(selected_k)} (Terpilih)</b>",
                showarrow=False,
                xanchor="right",
                font=dict(color="#38bdf8", size=13)
            )
            fig_sil.update_layout(
                xaxis=dict(dtick=1),
                yaxis=dict(range=[y_min_sil - y_pad_sil * 0.5, y_max_sil + y_pad_sil]),
                xaxis_title="Jumlah Cluster (K)",
                yaxis_title="Silhouette Score",
                height=360
            )
            st.plotly_chart(
                style_figure(fig_sil),
                use_container_width=True,
                theme=None,
                key=f"{key_prefix}_chart_silhouette"
            )
            st.caption("Semakin tinggi mendekati 1, semakin terpisah antar-klasternya.")

        st.markdown("---")

        # 1C. Davies-Bouldin Index (DBI)
        if dbi_col in k_table.columns:
            valid_dbi = k_table.dropna(subset=[dbi_col]).copy()
            if not valid_dbi.empty:
                valid_dbi["_dbi_label"] = valid_dbi[dbi_col].map(lambda v: f"{v:.4f}")
                fig_dbi = px.line(
                    valid_dbi,
                    x="Jumlah Cluster (K)",
                    y=dbi_col,
                    text="_dbi_label",
                    markers=True,
                    title="Davies-Bouldin Index (DBI)"
                )
                fig_dbi.update_traces(
                    mode="lines+markers+text",
                    textposition="top center",
                    textfont=dict(size=11, color="#fde68a"),
                    line=dict(color="#f59e0b", width=2.5),
                    marker=dict(size=8, color="#f59e0b")
                )
                fig_dbi.add_vline(
                    x=int(selected_k),
                    line_dash="dash",
                    line_color="#10b981",
                    line_width=2
                )
                y_min_dbi = float(valid_dbi[dbi_col].min())
                y_max_dbi = float(valid_dbi[dbi_col].max())
                y_pad_dbi = max((y_max_dbi - y_min_dbi) * 0.18, 0.15)
                fig_dbi.add_annotation(
                    x=int(selected_k) + 0.15,
                    y=y_min_dbi + 0.75 * (y_max_dbi - y_min_dbi),
                    text=f"<b>K = {int(selected_k)} (Terpilih)</b>",
                    showarrow=False,
                    xanchor="left",
                    font=dict(color="#10b981", size=13)
                )
                fig_dbi.update_layout(
                    xaxis=dict(dtick=1),
                    yaxis=dict(range=[y_min_dbi - y_pad_dbi * 0.6, y_max_dbi + y_pad_dbi]),
                    xaxis_title="Jumlah Cluster (K)",
                    yaxis_title="Davies-Bouldin Index",
                    height=360
                )
                st.plotly_chart(
                    style_figure(fig_dbi),
                    use_container_width=True,
                    theme=None,
                    key=f"{key_prefix}_chart_dbi"
                )
                st.caption("Semakin rendah mendekati 0, semakin kompak dan terpisah klasternya.")

        # --- UAT-1.6.3 (Bagian 2): Silhouette Plot per Klaster untuk Rentang Kandidat K ---
        st.markdown("---")
        st.subheader("2. Perbandingan Silhouette Plot per Klaster (Rentang Kandidat K)")

        st.write(
            "Visualisasi distribusi koefisien Silhouette tiap klaster beserta garis "
            "putus-putus merah rata-rata (**Average silhouette**) untuk membandingkan "
            "keseimbangan klaster pada beberapa kandidat K sekaligus."
        )

        available_ks = sorted(
            int(k) for k, v in k_experiment_results.items()
            if v.get("sample_silhouette_cosine") is not None
        )

        if available_ks:
            elbow_ref_k = (
                int(detected_elbow_k)
                if not valid_elbow.empty
                else int(selected_k)
            )
            default_start = max(int(available_ks[0]), elbow_ref_k - 1)
            default_end = min(int(available_ks[-1]), elbow_ref_k + 1)

            k_range_selected = st.slider(
                "Pilih Rentang Kandidat K untuk Ditampilkan:",
                min_value=int(available_ks[0]),
                max_value=int(available_ks[-1]),
                value=(int(default_start), int(default_end)),
                step=1,
                key=f"{key_prefix}_sil_plot_range"
            )

            chosen_ks = [
                k for k in available_ks
                if k_range_selected[0] <= k <= k_range_selected[1]
            ]

            for row_start in range(0, len(chosen_ks), 3):
                row_ks = chosen_ks[row_start:row_start + 3]
                cols = st.columns(len(row_ks))

                for col_obj, k_val in zip(cols, row_ks):
                    exp_item = k_experiment_results.get(k_val, {})
                    labels_k = exp_item.get("labels")
                    sample_vals_k = exp_item.get("sample_silhouette_cosine")
                    avg_val_k = exp_item.get("silhouette_cosine")
                    dbi_val_k = exp_item.get("davies_bouldin_index")
                    inertia_val_k = exp_item.get("inertia")

                    with col_obj:
                        if labels_k is not None and sample_vals_k is not None:
                            fig_sil_detail = _build_silhouette_cluster_figure(
                                labels=labels_k,
                                sample_values=sample_vals_k,
                                avg_score=avg_val_k,
                                k_val=k_val,
                                metric_label="Cosine"
                            )
                            st.plotly_chart(
                                fig_sil_detail,
                                use_container_width=True,
                                theme=None,
                                key=f"{key_prefix}_sil_detail_Cosine_{k_val}"
                            )
                            st.caption(
                                f"K={k_val} | Avg Silhouette: "
                                f"{avg_val_k:.4f}" if avg_val_k is not None else f"K={k_val}"
                            )
                            if dbi_val_k is not None and inertia_val_k is not None:
                                st.caption(
                                    f"DBI: {dbi_val_k:.4f} | Inertia: {inertia_val_k:,.2f}"
                                )
                        else:
                            st.info(f"Data Silhouette Plot untuk K={k_val} belum tersedia.")

        # --- Perbandingan Persebaran Anggota Klaster (K=5, K=6, K=7) ---
        st.markdown("---")
        elbow_ref_k = (
            int(detected_elbow_k)
            if not valid_elbow.empty
            else int(selected_k)
        )
        focus_ks = [
            k for k in [elbow_ref_k - 1, elbow_ref_k, elbow_ref_k + 1]
            if k in k_experiment_results
        ]
        st.subheader(
            "3. Perbandingan Persebaran Anggota Klaster "
            f"({', '.join(f'K={k}' for k in focus_ks)})"
        )
        st.write(
            f"Perbandingan distribusi jumlah anggota tiap klaster pada titik siku "
            f"(**K={elbow_ref_k}**) beserta kandidat sebelum dan sesudahnya untuk "
            "menilai pemerataan pengelompokan dan jumlah klaster singleton."
        )

        def _format_k_badge(k_num):
            tags = []
            if k_num == elbow_ref_k:
                tags.append("Titik Siku")
            if k_num == int(selected_k):
                tags.append("K Terpilih")
            return f"K = {k_num} ({', '.join(tags)})" if tags else f"K = {k_num}"

        if focus_ks:
            dist_summary_rows = []
            for k_val in focus_ks:
                exp_item = k_experiment_results.get(k_val, {})
                labels_k = exp_item.get("labels")
                if labels_k is None:
                    continue
                counts = np.bincount(np.asarray(labels_k, dtype=int), minlength=k_val)
                sil_k = exp_item.get("silhouette_cosine")
                dbi_k = exp_item.get("davies_bouldin_index")
                wcss_k = exp_item.get("inertia")
                dist_summary_rows.append({
                    "Kandidat K": _format_k_badge(k_val),
                    "Total Data": int(counts.sum()),
                    "Klaster Singleton (1 item)": int((counts == 1).sum()),
                    "Anggota Terbesar": int(counts.max()),
                    "Anggota Terkecil": int(counts.min()),
                    "Silhouette Score": round(float(sil_k), 4) if sil_k is not None else None,
                    "Davies-Bouldin Index": round(float(dbi_k), 4) if dbi_k is not None else None,
                    "WCSS": round(float(wcss_k), 2) if wcss_k is not None else None,
                })

            if dist_summary_rows:
                dist_summary_df = pd.DataFrame(dist_summary_rows)
                st.dataframe(
                    dist_summary_df,
                    use_container_width=True,
                    hide_index=True
                )
                render_csv_download(
                    dist_summary_df,
                    "Unduh Ringkasan Perbandingan Persebaran K (CSV)",
                    "kmeans_perbandingan_persebaran_k.csv",
                    f"{key_prefix}_dl_dist_summary"
                )

            dist_cols = st.columns(len(focus_ks))
            for col_obj, k_val in zip(dist_cols, focus_ks):
                exp_item = k_experiment_results.get(k_val, {})
                labels_k = exp_item.get("labels")
                with col_obj:
                    label_title = _format_k_badge(k_val)
                    st.markdown(f"**{label_title}**")
                    if labels_k is not None:
                        counts = np.bincount(
                            np.asarray(labels_k, dtype=int),
                            minlength=k_val
                        )
                        total_items = max(int(counts.sum()), 1)
                        dist_df = pd.DataFrame({
                            "Klaster": [f"Cluster {i + 1}" for i in range(k_val)],
                            "Jumlah Anggota": counts.astype(int),
                            "Persentase (%)": np.round(counts / total_items * 100, 2),
                            "Kategori": [
                                "Singleton (1 item)" if c == 1 else "Multi-item"
                                for c in counts
                            ],
                        })
                        fig_dist = px.bar(
                            dist_df,
                            x="Klaster",
                            y="Jumlah Anggota",
                            text="Jumlah Anggota",
                            color="Kategori",
                            color_discrete_map={
                                "Multi-item": "#3b82f6",
                                "Singleton (1 item)": "#f59e0b",
                            },
                            title=f"Persebaran Anggota — {label_title}"
                        )
                        fig_dist.update_layout(
                            xaxis_title="Klaster",
                            yaxis_title="Jumlah Anggota",
                            height=320,
                            legend=dict(
                                orientation="h",
                                yanchor="top",
                                y=-0.25,
                                xanchor="center",
                                x=0.5
                            )
                        )
                        st.plotly_chart(
                            style_figure(fig_dist),
                            use_container_width=True,
                            theme=None,
                            key=f"{key_prefix}_dist_bar_{k_val}"
                        )
                        st.dataframe(
                            dist_df,
                            use_container_width=True,
                            hide_index=True
                        )

        # --- UAT-1.6.4: Tabel Perbandingan Eksperimen K & Unduh CSV ---
        st.markdown("---")
        st.subheader("4. Tabel Perbandingan Metrik Eksperimen K")

        k_table_display = k_table.drop(
            columns=[
                col for col in [
                    "Silhouette Euclidean",
                    "Rata-rata Silhouette Euclidean (5 seed)"
                ]
                if col in k_table.columns
            ]
        ).rename(columns={
            "Silhouette Cosine": "Silhouette Score",
            "Rata-rata Silhouette Cosine (5 seed)": "Rata-rata Silhouette (5 seed)"
        })

        st.dataframe(
            k_table_display,
            use_container_width=True,
            hide_index=True
        )
        render_csv_download(
            k_table_display,
            "Unduh Tabel Perbandingan Eksperimen K (CSV)",
            "kmeans_eksperimen_k.csv",
            f"{key_prefix}_dl_k_table"
        )

# 6D. ASSOCIATION RULE APRIORI HELPER
# ============================================================

@st.cache_data(show_spinner=False)
def run_apriori_for_app(
    wo,
    po,
    catalog,
    min_support,
    min_confidence,
    n_clusters,
    random_state=RANDOM_STATE,
    n_init=N_INIT,
):
    """Menjalankan ulang pemodelan Apriori ketika ambang batas Support/Confidence diubah."""
    return run_all_models(
        {
            "wo": wo,
            "po": po,
            "stock_summary": catalog,
        },
        min_support=float(min_support),
        min_confidence=float(min_confidence),
        n_clusters=int(n_clusters),
        random_state=int(random_state),
        n_init=int(n_init),
    )


def _format_po_patterns_display(po_patterns, desc_map):
    """Menyeragamkan tampilan pola kemunculan bersama pada Purchase Order (PO)."""
    if po_patterns is None or not isinstance(po_patterns, pd.DataFrame) or po_patterns.empty:
        return pd.DataFrame()

    df = po_patterns.copy()

    if "itemsets" in df.columns:
        df["Kombinasi Sparepart PO"] = df["itemsets"].apply(
            lambda values: format_itemset(values, desc_map)
        )
        cols = ["Kombinasi Sparepart PO"]
        if "support" in df.columns:
            df["Support PO (%)"] = (df["support"].astype(float) * 100).round(2)
            cols.append("Support PO (%)")
        if "count" in df.columns:
            df["Jumlah Transaksi PO"] = df["count"].astype(int)
            cols.append("Jumlah Transaksi PO")
        sort_col = "Support PO (%)" if "Support PO (%)" in cols else cols[-1]
        return df[cols].sort_values(sort_col, ascending=False).reset_index(drop=True)

    if {"PART_A", "PART_B"}.issubset(df.columns):
        df["Pasangan Sparepart PO"] = df.apply(
            lambda row: (
                f"{format_part_label(row['PART_A'], desc_map)} + "
                f"{format_part_label(row['PART_B'], desc_map)}"
            ),
            axis=1,
        )
        rename_map = {
            "count": "Jumlah Transaksi PO",
            "pair_count": "Jumlah Transaksi PO",
            "support": "Support PO (%)",
        }
        out = df.rename(columns=rename_map)
        if "Support PO (%)" in out.columns and not out["Support PO (%)"].empty:
            if float(out["Support PO (%)"].max()) <= 1.0:
                out["Support PO (%)"] = (out["Support PO (%)"].astype(float) * 100).round(2)
        keep_cols = [
            col for col in ["Pasangan Sparepart PO", "Jumlah Transaksi PO", "Support PO (%)"]
            if col in out.columns
        ]
        return out[keep_cols].reset_index(drop=True)

    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(
                lambda val: format_itemset(val, desc_map)
                if isinstance(val, (set, frozenset, list, tuple))
                else (
                    format_rule_item(val, desc_map)
                    if str(val).startswith(("PART::", "SYMPTOM::"))
                    else val
                )
            )
    return df.reset_index(drop=True)


def _filter_rules_by_lift(rules_df, min_lift):
    """Menyaring aturan asosiasi dengan syarat Lift > 1 (atau >= ambang kustom)."""
    if rules_df is None or rules_df.empty or "lift" not in rules_df.columns:
        return pd.DataFrame()
    lift_series = pd.to_numeric(rules_df["lift"], errors="coerce").fillna(0.0)
    if float(min_lift) <= 1.0:
        return rules_df[lift_series > 1.0].copy().reset_index(drop=True)
    return rules_df[lift_series >= float(min_lift)].copy().reset_index(drop=True)


def render_apriori(
    wo,
    po,
    catalog,
    model_results,
    desc_map,
    selected_k,
    key_prefix="apriori",
):
    """Merender halaman lengkap Association Rule Apriori (UAT-1.7.1 s.d. UAT-1.7.4)."""

    st.subheader("Konfigurasi Parameter Apriori")

    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
        support_pct = st.slider(
            "Minimum Support (%)",
            min_value=1.0,
            max_value=25.0,
            value=float(round(MIN_SUPPORT * 100, 1)),
            step=1.0,
            key=f"{key_prefix}_min_support",
        )
    with p_col2:
        confidence_pct = st.slider(
            "Minimum Confidence (%)",
            min_value=10.0,
            max_value=100.0,
            value=float(round(MIN_CONFIDENCE * 100, 1)),
            step=5.0,
            key=f"{key_prefix}_min_confidence",
        )
    with p_col3:
        min_lift_val = st.number_input(
            "Minimum Lift (Syarat > 1.0)",
            min_value=1.0,
            max_value=10.0,
            value=float(MIN_LIFT),
            step=0.1,
            key=f"{key_prefix}_min_lift",
        )

    sup_decimal = round(support_pct / 100.0, 4)
    conf_decimal = round(confidence_pct / 100.0, 4)

    if (
        abs(sup_decimal - MIN_SUPPORT) < 1e-6
        and abs(conf_decimal - MIN_CONFIDENCE) < 1e-6
    ):
        active_results = model_results
    else:
        active_results = run_apriori_for_app(
            wo=wo,
            po=po,
            catalog=catalog,
            min_support=sup_decimal,
            min_confidence=conf_decimal,
            n_clusters=selected_k,
            random_state=RANDOM_STATE,
            n_init=N_INIT,
        )

    active_part_tx = active_results.get("part_transactions", pd.DataFrame())
    active_part_itemsets = active_results.get("part_itemsets", pd.DataFrame())
    active_symptom_itemsets = active_results.get("symptom_itemsets", pd.DataFrame())
    active_part_rules = _filter_rules_by_lift(
        active_results.get("part_rules", pd.DataFrame()),
        min_lift_val,
    )
    active_symptom_rules = _filter_rules_by_lift(
        active_results.get("symptom_rules", pd.DataFrame()),
        min_lift_val,
    )
    active_po_patterns = active_results.get("po_patterns", pd.DataFrame())

    total_wo_tx = (
        len(active_part_tx)
        if isinstance(active_part_tx, pd.DataFrame) and not active_part_tx.empty
        else int(wo["WORK_ORDER_ID"].nunique())
    )
    total_itemsets = len(active_part_itemsets) + len(active_symptom_itemsets)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Transaksi WO Dianalisis", f"{total_wo_tx:,}")
    m2.metric("Total Frequent Itemsets", f"{total_itemsets:,}")
    m3.metric("Rule Antarsparepart (Lift > 1)", f"{len(active_part_rules):,}")
    m4.metric("Rule Gejala → Sparepart", f"{len(active_symptom_rules):,}")

    st.info(
        f"Parameter aktif: **Minimum Support = {support_pct:.1f}%**, "
        f"**Minimum Confidence = {confidence_pct:.1f}%**, dan syarat asosiasi positif "
        f"**Lift > {min_lift_val:.1f}**. Setiap Work Order (WO) diperlakukan sebagai "
        "satu unit transaksi."
    )

    tab_itemsets, tab_rules, tab_visual, tab_wo_po = st.tabs([
        "Frequent Itemsets",
        "Association Rules",
        "Visualisasi Aturan Asosiasi",
        "Perbandingan Pola WO & PO",
    ])

    # ========================================================
    # TAB 1: FREQUENT ITEMSETS (UAT-1.7.1)
    # ========================================================
    with tab_itemsets:
        st.subheader("1. Frequent Itemsets Antarsparepart (WORK_ORDER_ID)")
        st.caption(
            "Kombinasi sparepart yang muncul bersama dalam transaksi Work Order "
            "dan memenuhi ambang batas Minimum Support."
        )

        if not active_part_itemsets.empty:
            part_is_display = make_itemsets_display(active_part_itemsets, desc_map)
            if "itemsets" in active_part_itemsets.columns:
                size_map = {
                    format_itemset(row["itemsets"], desc_map): (
                        f"{len(row['itemsets'])}-Itemset"
                        if isinstance(row["itemsets"], (set, frozenset, list, tuple))
                        else "1-Itemset"
                    )
                    for _, row in active_part_itemsets.iterrows()
                }
                part_is_display.insert(
                    0,
                    "Ukuran Itemset",
                    part_is_display["Itemset"].map(size_map).fillna("1-Itemset"),
                )

            st.dataframe(
                part_is_display,
                use_container_width=True,
                hide_index=True,
            )
            render_csv_download(
                part_is_display,
                "Unduh Frequent Itemsets Sparepart (CSV)",
                "apriori_frequent_itemsets_sparepart.csv",
                f"{key_prefix}_dl_part_itemsets",
            )
        else:
            st.warning(
                "Belum ditemukan frequent itemsets sparepart pada nilai "
                "Minimum Support saat ini."
            )

        st.divider()
        st.subheader("2. Frequent Itemsets Gejala Kerusakan & Sparepart")
        st.caption(
            "Kemunculan bersama antara gejala kerusakan (SYMPTOM) dan suku cadang "
            "pada transaksi Work Order yang memenuhi Minimum Support."
        )

        if not active_symptom_itemsets.empty:
            sym_is_display = make_itemsets_display(active_symptom_itemsets, desc_map)
            if "itemsets" in active_symptom_itemsets.columns:
                sym_size_map = {
                    format_itemset(row["itemsets"], desc_map): (
                        f"{len(row['itemsets'])}-Itemset"
                        if isinstance(row["itemsets"], (set, frozenset, list, tuple))
                        else "1-Itemset"
                    )
                    for _, row in active_symptom_itemsets.iterrows()
                }
                sym_is_display.insert(
                    0,
                    "Ukuran Itemset",
                    sym_is_display["Itemset"].map(sym_size_map).fillna("1-Itemset"),
                )

            st.dataframe(
                sym_is_display,
                use_container_width=True,
                hide_index=True,
            )
            render_csv_download(
                sym_is_display,
                "Unduh Frequent Itemsets Gejala & Sparepart (CSV)",
                "apriori_frequent_itemsets_gejala.csv",
                f"{key_prefix}_dl_sym_itemsets",
            )
        else:
            st.warning(
                "Belum ditemukan frequent itemsets gejala & sparepart pada nilai "
                "Minimum Support saat ini."
            )

    # ========================================================
    # TAB 2: ASSOCIATION RULES (UAT-1.7.2)
    # ========================================================
    with tab_rules:
        st.subheader("Filter & Pengurutan Aturan Asosiasi")

        f_col1, f_col2 = st.columns([2, 1])
        with f_col1:
            rule_keyword = st.text_input(
                "Cari Part Number, Nama Sparepart, atau Gejala:",
                placeholder="Contoh: FILTER, SEAL, OLI, atau kode Part Number...",
                key=f"{key_prefix}_rule_search",
            )
        with f_col2:
            sort_choice = st.selectbox(
                "Urutkan Berdasarkan:",
                ["Lift (Tertinggi)", "Confidence (%) (Tertinggi)", "Support (%) (Tertinggi)"],
                index=0,
                key=f"{key_prefix}_rule_sort",
            )

        sort_col_map = {
            "Lift (Tertinggi)": "Lift",
            "Confidence (%) (Tertinggi)": "Confidence (%)",
            "Support (%) (Tertinggi)": "Support (%)",
        }
        chosen_sort_col = sort_col_map[sort_choice]

        def _prepare_rule_table(raw_rules):
            disp = make_rules_display(raw_rules, desc_map)
            if disp.empty:
                return disp
            if rule_keyword.strip():
                kw = rule_keyword.strip()
                mask = (
                    disp["Antecedent"].astype(str).str.contains(kw, case=False, na=False)
                    | disp["Consequent"].astype(str).str.contains(kw, case=False, na=False)
                )
                disp = disp[mask]
            return disp.sort_values(
                [chosen_sort_col, "Confidence (%)", "Support (%)"],
                ascending=False,
            ).reset_index(drop=True)

        st.divider()
        st.subheader("1. Association Rule Antarsparepart (PART → PART)")

        part_rules_disp = _prepare_rule_table(active_part_rules)
        if not part_rules_disp.empty:
            st.caption(f"Menampilkan {len(part_rules_disp):,} aturan asosiasi antarsparepart.")
            st.dataframe(
                part_rules_disp,
                use_container_width=True,
                hide_index=True,
            )
            render_csv_download(
                part_rules_disp,
                "Unduh Association Rules Antarsparepart (CSV)",
                "apriori_rules_antarsparepart.csv",
                f"{key_prefix}_dl_part_rules",
            )
        else:
            st.warning(
                "Belum ditemukan rule antarsparepart yang sesuai dengan "
                "parameter atau kata kunci pencarian."
            )

        st.divider()
        st.subheader("2. Association Rule Gejala → Sparepart (SYMPTOM → PART)")

        sym_rules_disp = _prepare_rule_table(active_symptom_rules)
        if not sym_rules_disp.empty:
            st.caption(f"Menampilkan {len(sym_rules_disp):,} aturan asosiasi gejala ke sparepart.")
            st.dataframe(
                sym_rules_disp,
                use_container_width=True,
                hide_index=True,
            )
            render_csv_download(
                sym_rules_disp,
                "Unduh Association Rules Gejala → Sparepart (CSV)",
                "apriori_rules_gejala_sparepart.csv",
                f"{key_prefix}_dl_sym_rules",
            )
        else:
            st.warning(
                "Belum ditemukan rule gejala ke sparepart yang sesuai dengan "
                "parameter atau kata kunci pencarian."
            )

    # ========================================================
    # TAB 3: VISUALISASI ATURAN ASOSIASI (UAT-1.7.3)
    # ========================================================
    with tab_visual:
        st.subheader("Visualisasi Evaluasi Pola Asosiasi")
        st.write(
            "Memetakan kekuatan setiap aturan asosiasi berdasarkan nilai "
            "**Support (%)**, **Confidence (%)**, dan **Lift** untuk mengidentifikasi "
            "kombinasi rekomendasi suku cadang yang paling kuat."
        )

        combined_frames = []
        p_disp_vis = make_rules_display(active_part_rules, desc_map)
        if not p_disp_vis.empty:
            p_disp_vis["Jenis Rule"] = "Antarsparepart (PART → PART)"
            combined_frames.append(p_disp_vis)

        s_disp_vis = make_rules_display(active_symptom_rules, desc_map)
        if not s_disp_vis.empty:
            s_disp_vis["Jenis Rule"] = "Gejala → Sparepart (SYMPTOM → PART)"
            combined_frames.append(s_disp_vis)

        if combined_frames:
            vis_df = pd.concat(combined_frames, ignore_index=True)
            vis_df["Aturan"] = (
                vis_df["Antecedent"].astype(str)
                + "  →  "
                + vis_df["Consequent"].astype(str)
            )
            vis_df["Label Ringkas"] = vis_df["Aturan"].apply(
                lambda txt: txt if len(txt) <= 52 else txt[:49] + "..."
            )

            fig_scatter = px.scatter(
                vis_df,
                x="Support (%)",
                y="Confidence (%)",
                size="Lift",
                color="Jenis Rule",
                hover_name="Aturan",
                hover_data={
                    "Support (%)": ":.2f",
                    "Confidence (%)": ":.2f",
                    "Lift": ":.3f",
                    "Label Ringkas": False,
                },
                color_discrete_map={
                    "Antarsparepart (PART → PART)": "#3b82f6",
                    "Gejala → Sparepart (SYMPTOM → PART)": "#10b981",
                },
                title="Sebaran Support (%), Confidence (%), dan Lift Aturan Asosiasi",
            )
            fig_scatter.add_hline(
                y=float(confidence_pct),
                line_dash="dash",
                line_color="#f59e0b",
                annotation_text=f"Min Confidence ({confidence_pct:.0f}%)",
                annotation_position="bottom right",
            )
            fig_scatter.update_layout(
                xaxis_title="Support (%)",
                yaxis_title="Confidence (%)",
                height=420,
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.18,
                    xanchor="center",
                    x=0.5,
                ),
            )
            st.plotly_chart(
                style_figure(fig_scatter),
                use_container_width=True,
                theme=None,
                key=f"{key_prefix}_vis_scatter",
            )

            st.divider()

            top_lift_df = (
                vis_df.sort_values(["Lift", "Confidence (%)"], ascending=False)
                .head(10)
                .sort_values("Lift", ascending=True)
            )
            fig_bar = px.bar(
                top_lift_df,
                x="Lift",
                y="Label Ringkas",
                color="Jenis Rule",
                orientation="h",
                text="Lift",
                hover_name="Aturan",
                color_discrete_map={
                    "Antarsparepart (PART → PART)": "#3b82f6",
                    "Gejala → Sparepart (SYMPTOM → PART)": "#10b981",
                },
                title="Top 10 Aturan Asosiasi Berdasarkan Nilai Lift Tertinggi",
            )
            fig_bar.add_vline(
                x=1.0,
                line_dash="dash",
                line_color="#ef4444",
                annotation_text="Batas Lift = 1.0",
                annotation_position="top right",
            )
            fig_bar.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig_bar.update_layout(
                xaxis_title="Nilai Lift",
                yaxis_title="Aturan Asosiasi",
                height=430,
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.18,
                    xanchor="center",
                    x=0.5,
                ),
            )
            st.plotly_chart(
                style_figure(fig_bar),
                use_container_width=True,
                theme=None,
                key=f"{key_prefix}_vis_top_lift",
            )
        else:
            st.warning(
                "Belum tersedia aturan asosiasi yang memenuhi parameter untuk "
                "divisualisasikan."
            )

    # ========================================================
    # TAB 4: PERBANDINGAN POLA WO & PO (UAT-1.7.4)
    # ========================================================
    with tab_wo_po:
        st.subheader("Perbandingan Pola Kebutuhan Servis (WO) & Pengadaan (PO)")
        st.write(
            "Membandingkan pasangan sparepart yang sering muncul bersama pada transaksi "
            "perbaikan **Work Order (WO)** dengan pola pemesanan bersama pada transaksi "
            "**Purchase Order (PO)** untuk menilai keselarasan kebutuhan teknis dan pengadaan."
        )

        wo_po_disp = make_rules_display(active_part_rules, desc_map)
        po_pat_disp = _format_po_patterns_display(active_po_patterns, desc_map)

        aligned_count = 0
        if not wo_po_disp.empty and "Jumlah Pasangan PO" in wo_po_disp.columns:
            aligned_count = int((wo_po_disp["Jumlah Pasangan PO"] > 0).sum())

        c_wp1, c_wp2, c_wp3 = st.columns(3)
        c_wp1.metric("Rule Antarsparepart (WO)", f"{len(wo_po_disp):,}")
        c_wp2.metric("Rule WO Ditemukan di PO", f"{aligned_count:,}")
        c_wp3.metric("Pola Pasangan pada PO", f"{len(po_pat_disp):,}")

        st.divider()
        st.subheader("1. Keselarasan Rule Work Order (WO) terhadap Purchase Order (PO)")

        if not wo_po_disp.empty:
            st.dataframe(
                wo_po_disp,
                use_container_width=True,
                hide_index=True,
            )
            render_csv_download(
                wo_po_disp,
                "Unduh Perbandingan Pola WO & PO (CSV)",
                "apriori_perbandingan_wo_po.csv",
                f"{key_prefix}_dl_wo_po_alignment",
            )
        else:
            st.info(
                "Belum tersedia aturan antarsparepart pada WO untuk dibandingkan "
                "dengan data PO."
            )

        st.divider()
        st.subheader("2. Pola Kemunculan Bersama pada Transaksi Purchase Order (PO)")

        if not po_pat_disp.empty:
            st.dataframe(
                po_pat_disp,
                use_container_width=True,
                hide_index=True,
            )
            render_csv_download(
                po_pat_disp,
                "Unduh Pola Kemunculan Bersama PO (CSV)",
                "apriori_pola_transaksi_po.csv",
                f"{key_prefix}_dl_po_patterns",
            )
        else:
            st.info(
                "Tidak ditemukan pasangan sparepart yang muncul berulang secara "
                "bersamaan pada transaksi Purchase Order."
            )

# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================

# Navigasi datar (tanpa submenu). Sub-bagian ada di dalam masing-masing halaman.
PIPELINE_STAGES = [
    "Business Understanding",
    "Data Acquisition",
    "Data Preparation & Cleaning",
    "EDA",
    "Feature Engineering",
    "Clustering K-Means",
    "Association Rule Apriori",
    "Request Service",
    "Laporan & Evaluasi Model",
]

st.sidebar.title("TBS Sparepart Intelligence")

st.sidebar.divider()

st.sidebar.subheader("📌 Navigasi Tahapan")

page = st.sidebar.radio(
    "Pilih Tahapan Pipeline:",
    PIPELINE_STAGES,
    key="pipeline_stage"
)

st.sidebar.divider()

with st.sidebar.expander("Sumber Data"):

    wo_upload = st.file_uploader(
        "Data Work Order",
        type=["xlsx"],
        key="wo_upload"
    )

    po_upload = st.file_uploader(
        "Data Purchase Order",
        type=["xlsx"],
        key="po_upload"
    )

    stock_upload = st.file_uploader(
        "Katalog Sparepart",
        type=["xlsx"],
        key="stock_upload"
    )

    st.caption(
        "Jika tidak mengunggah file baru, sistem membaca "
        "dataset default dari folder data."
    )

wo_source = (
    wo_upload
    if wo_upload is not None
    else DATA_DIR / "Data_WO.xlsx"
)

po_source = (
    po_upload
    if po_upload is not None
    else DATA_DIR / "Data_PO.xlsx"
)

stock_source = (
    stock_upload
    if stock_upload is not None
    else DATA_DIR / "STOCK SEPT-2026.xlsx"
)

data_mode = (
    "Upload"
    if any(
        upload is not None
        for upload in (wo_upload, po_upload, stock_upload)
    )
    else "Local"
)

st.sidebar.caption(
    "Metode: Character TF-IDF + K-Means "
    "(inisialisasi K-Means++) dan Apriori."
)

st.sidebar.caption(
    "Catatan data: dataset WO dan PO merupakan data simulasi "
    "yang penggunaannya telah dikonfirmasi oleh pihak mitra."
)

# ============================================================
# 8. LOAD AND PROCESS DATA
# ============================================================

try:

    for source, filename in [

        (wo_source, "Data_WO.xlsx"),

        (po_source, "Data_PO.xlsx"),

        (stock_source, "STOCK SEPT-2026.xlsx")

    ]:

        if (
            isinstance(source, Path)
            and not source.exists()
        ):

            st.error(
                f"{filename} tidak ditemukan di folder "
                f"{DATA_DIR}."
            )

            st.stop()

    with st.spinner(
        "Membaca, membersihkan, dan menganalisis data..."
    ):

        # ----------------------------------------------------
        # RAW DATA
        # ----------------------------------------------------

        wo_raw = read_monthly_excel(
            wo_source
        )

        po_raw = read_monthly_excel(
            po_source
        )

        stock_raw = read_stock_excel(
            stock_source
        )

# ============================================================
# CLEAN DATA & AUDIT ARTEFAK
# ============================================================

        raw_stock_rows = len(stock_raw)

        wo, po, stock, cleaning_artifacts = clean_data_with_audit(
            wo_raw,
            po_raw,
            stock_raw
        )

        clean_stock_rows = len(stock)
        removed_stock_rows = raw_stock_rows - clean_stock_rows

        valid_part_numbers = (
            stock["PART_NUMBER"]
            .dropna()
            .astype(str)
            .str.strip()
        )
        valid_part_numbers = valid_part_numbers[valid_part_numbers != ""]

        unique_catalog_parts = int(valid_part_numbers.nunique())
        duplicate_groups = int(
            valid_part_numbers.value_counts().gt(1).sum()
        )

        # ----------------------------------------------------
        # CATALOG SUMMARY
        # ----------------------------------------------------

        catalog = make_catalog_summary(
            stock,
            po
        )

        # ----------------------------------------------------
        # DATA QUALITY (KONSISTEN TANPA KOLOM CONFIDENTIAL)
        # ----------------------------------------------------

        raw_frames = cleaning_artifacts["raw_safe"]

        clean_frames = {
            "Work Order": wo,
            "Purchase Order": po,
            "Katalog Sparepart": stock
        }

        quality_report = audit_data_quality(
            raw_frames,
            clean_frames
        )

        missing_detail_report = audit_missing_values_detail(
            raw_frames,
            clean_frames
        )

        catalog_missing_rows = audit_catalog_missing_rows(
            raw_frames["Katalog Sparepart"]
        )

        duplicate_summary, duplicate_details = audit_duplicate_data(
            raw_frames
        )

        variations = audit_part_number_variations(
            stock
        )

        # ----------------------------------------------------
        # DATA SOURCE SUMMARY
        # ----------------------------------------------------

        source_summary = summarize_data_sources(
            wo,
            po,
            stock
        )

        coverage_validation = (
            validate_part_number_coverage(
                wo,
                po,
                stock
            )
        )

        # ----------------------------------------------------
        # K-MEANS K EXPERIMENT
        # ----------------------------------------------------

        (
            k_experiment_results,
            k_table,
            selected_k,
            selection_reason

        ) = run_kmeans_experiments_for_app(
            catalog
        )

        inertia_col_app = (
            "Inertia"
            if "Inertia" in k_table.columns
            else "Rata-rata Inertia (5 seed)"
        )
        sil_col_app = (
            "Silhouette Cosine"
            if "Silhouette Cosine" in k_table.columns
            else "Rata-rata Silhouette Cosine (5 seed)"
        )
        dbi_col_app = (
            "Davies-Bouldin Index"
            if "Davies-Bouldin Index" in k_table.columns
            else "Rata-rata DBI (5 seed)"
        )

        valid_elbow_app = k_table.dropna(subset=[inertia_col_app])
        if not valid_elbow_app.empty:
            elbow_k = _detect_elbow_k(
                valid_elbow_app["Jumlah Cluster (K)"].to_numpy(dtype=int),
                valid_elbow_app[inertia_col_app].to_numpy(dtype=float),
            )
            available_k_vals = valid_elbow_app["Jumlah Cluster (K)"].to_numpy(dtype=int)
            selected_k = 7 if 7 in available_k_vals else int(elbow_k)
            row_k = k_table[k_table["Jumlah Cluster (K)"] == selected_k].iloc[0]
            sil_val = row_k.get(sil_col_app)
            dbi_val = row_k.get(dbi_col_app)
            wcss_val = row_k.get(inertia_col_app)
            neighbor_ks = [
                k for k in [elbow_k - 1, elbow_k, elbow_k + 1]
                if k in available_k_vals
            ]
            neighbor_text = ", ".join(f"K={k}" for k in neighbor_ks)
            selection_reason = (
                f"K={selected_k} dipilih sebagai jumlah klaster operasional setelah "
                f"membandingkan persebaran anggota klaster pada titik siku Kurva Elbow "
                f"(K={elbow_k}) beserta kandidat sebelum dan sesudahnya ({neighbor_text}), "
                f"karena K={selected_k} menghasilkan distribusi anggota klaster paling "
                f"merata (WCSS {wcss_val:,.2f}, Silhouette Score {sil_val:.4f}, "
                f"Davies-Bouldin Index {dbi_val:.4f})."
            )

        # ----------------------------------------------------
        # RUN FINAL MODEL
        # ----------------------------------------------------

        model_results = run_all_models(

            {

                "wo": wo,

                "po": po,

                "stock_summary": catalog

            },

            min_support=MIN_SUPPORT,

            min_confidence=MIN_CONFIDENCE,

            n_clusters=selected_k,

            random_state=RANDOM_STATE,

            n_init=N_INIT

        )

    # --------------------------------------------------------
    # EXTRACT MODEL RESULTS
    # --------------------------------------------------------

    clustered = model_results["clustered"]

    cluster_groups = model_results["cluster_groups"]

    cluster_metrics = model_results["cluster_metrics"]

    part_transactions = model_results["part_transactions"]

    symptom_transactions = model_results["symptom_transactions"]

    part_itemsets = model_results["part_itemsets"]

    symptom_itemsets = model_results["symptom_itemsets"]

    part_rules = model_results["part_rules"]

    symptom_rules = model_results["symptom_rules"]

    po_patterns = model_results["po_patterns"]

    procurement = model_results["procurement"]

    desc_map = (
        catalog
        .set_index("PART_NUMBER")["DESCRIPTION"]
        .to_dict()
    )


    # HASIL EVALUASI K TERPILIH

    selected_experiment = k_experiment_results.get(
        selected_k,
        {}
    )

    selected_stability = selected_experiment.get(
        "stability",
        {}
    )

    selected_ari_mean = selected_stability.get("ari_mean")
    selected_ari_std = selected_stability.get("ari_std")

    selected_silhouette_cosine = cluster_metrics.get(
        "silhouette_score_cosine",
        cluster_metrics.get("silhouette_score")
    )

    selected_silhouette_euclidean = cluster_metrics.get(
        "silhouette_score_euclidean"
    )

    if (
        isinstance(cluster_groups, pd.DataFrame)
        and not cluster_groups.empty
        and "DESCRIPTION_COUNT" in cluster_groups.columns
    ):
        selected_singleton_count = int(
            cluster_groups["DESCRIPTION_COUNT"].astype(int).eq(1).sum()
        )
    else:
        selected_singleton_count = 0


    # RENTANG K YANG BENAR-BENAR DIEVALUASI

    k_min = int(k_table["Jumlah Cluster (K)"].min())

    k_max = int(k_table["Jumlah Cluster (K)"].max())


except Exception as error:

    st.error(
        "Data gagal diproses. Periksa file Excel, nama sheet, "
        "struktur kolom, serta kesesuaian modul "
        "data_processing.py dan modeling.py."
    )

    st.exception(error)

    st.stop()




# ============================================================
# 9. HALAMAN APLIKASI
# ============================================================


if page == "Business Understanding":

    st.header("Business Understanding")
    st.caption("Konteks bisnis, permasalahan mitra, tujuan penelitian, data, serta pendekatan analitik PT Tama Buana Service.")

    tab_background, tab_questions, tab_scope, tab_method, tab_summary = st.tabs([
        "Latar Belakang",
        "Rumusan Masalah & Tujuan",
        "Data & Ruang Lingkup",
        "Pendekatan & Kriteria Keberhasilan",
        "Ringkasan Dashboard",
    ])

    # ========================================================
    # UAT-1.1.1 — LATAR BELAKANG
    # ========================================================
    with tab_background:

        st.subheader("Profil PT Tama Buana Service")
        st.write("PT Tama Buana Service (TBS) merupakan perusahaan nasional yang bergerak di bidang penyediaan suku cadang alat berat, "
            "jasa perbaikan, remanufacturing komponen, serta inspeksi teknis alat berat dan marine. TBS berdiri secara resmi pada September 2023 "
            "dan melayani sektor pertambangan, perkebunan, perkapalan, serta infrastruktur, dengan fokus layanan di wilayah Kalimantan."
        )

        profile_1, profile_2, profile_3 = st.columns(3)

        profile_1.metric("Berdiri Resmi", "September 2023")
        profile_2.metric("Pengalaman Tenaga Profesional", ">15 tahun")
        profile_3.metric("Lokasi", "Samarinda, Kalimantan Timur")

        st.caption(
            "Sumber: Company Profile PT Tama Buana Service. Pengalaman lebih dari 15 tahun merujuk pada pengalaman "
            "tenaga profesional, bukan usia perusahaan."
        )

        st.divider()

        st.subheader("Layanan PT Tama Buana Service")

 
        services = [
            {
                "title": "Supplier Spare Parts & Sales Component",
                "description": (
                    "Penyediaan suku cadang asli maupun OEM serta layanan "
                    "tukar tambah komponen dengan kualitas terjamin."
                )
            },
            {
                "title": "Remanufacturing & Rebuild Component",
                "description": (
                    "Perbaikan dan rekondisi komponen alat berat dengan "
                    "standar profesional sehingga siap digunakan kembali "
                    "dengan performa optimal."
                )
            },
            {
                "title": "Rebuild Unit & Service Equipment",
                "description": (
                    "Perbaikan menyeluruh unit alat berat dengan dukungan "
                    "peralatan modern agar unit kembali andal."
                )
            },
            {
                "title": "Field Mechanic Contract (FMC) & Backup Services",
                "description": (
                    "Penyediaan tenaga mekanik profesional langsung di "
                    "lapangan untuk mendukung operasional pelanggan."
                )
            },
            {
                "title": "Technical Inspection",
                "description": (
                    "Pemeriksaan teknis yang detail untuk memastikan alat "
                    "berat selalu sesuai standar performa dan keselamatan."
                )
            },
            {
                "title": "Body Repair & Painting",
                "description": (
                    "Perbaikan bodi serta pengecatan agar unit tidak hanya "
                    "berfungsi baik tetapi juga tampil prima seperti baru."
                )
            }
        ]

        # Layout 3 kolom x 2 baris
        for row_index in range(2):

            cols = st.columns(3)

            for col_index, col in enumerate(cols):

                service_index = row_index * 3 + col_index
                service = services[service_index]
                title = service["title"]
                description = service["description"]
                number = f"{service_index + 1:02d}"

                with col:

                    with st.container(border=True, height=170):

                        # Lingkaran nomor dan judul layanan
                        st.markdown(
                            f'<div style="display:flex; align-items:flex-start; gap:12px; margin-bottom:14px;"><span style="display:inline-flex; align-items:center; justify-content:center; width:30px; height:30px; min-width:30px; border:1.5px solid var(--primary-color); border-radius:50%; color:var(--primary-color); font-size:13px; font-weight:700;">{number}</span><span style="font-size:15px; font-weight:650; line-height:1.45; color:var(--text-color);">{title}</span></div>',
                            unsafe_allow_html=True
                        )

                        # Deskripsi layanan
                        st.markdown(description)

        st.caption(
            "Sumber: Company Profile PT Tama Buana Service."
        )

        st.divider()

        st.subheader("Relevansi Layanan dengan Penelitian")

        st.info(
            "Penelitian ini berfokus pada layanan Supplier Spare Parts & Sales Component, Remanufacturing & Rebuild Component, "
            "Rebuild Unit & Service Equipment, serta Field Mechanic Contract (FMC) & Backup Services, "
            "karena keempatnya berkaitan langsung dengan pekerjaan perbaikan dan kebutuhan sparepart pendukung."
        )

        st.info(
            "**Sasaran bisnis:** mengoptimalkan proses identifikasi "
            "kebutuhan sparepart pendukung berdasarkan pola riwayat "
            "pekerjaan perbaikan untuk membantu teknisi dan pelanggan "
            "memperoleh referensi awal dalam menentukan kebutuhan servis."
        )

        st.divider()

        st.divider()
        st.subheader("Kondisi Operasional dan Permasalahan Mitra")

        st.write(
            "Berdasarkan wawancara dengan Manajer Teknik, kebutuhan sparepart pada pekerjaan perbaikan "
            "ditentukan berdasarkan kondisi unit dan hasil pemeriksaan teknisi. Kebutuhan untuk setiap "
            "pekerjaan telah dicatat melalui invoice atau quotation. Namun, data pekerjaan tersebut belum "
            "dianalisis secara khusus untuk mengetahui sparepart yang sering digunakan secara bersamaan."
        )

        issues = [
            {
                "title": "Identifikasi barang",
                "description": (
                    "Nama sparepart memiliki variasi. Pihak nonteknis terkadang kesulitan mengenali nama "
                    "barang yang tepat, sehingga Part Number menjadi informasi penting untuk memastikan "
                    "barang yang dicari."
                )
            },
            {
                "title": "Pemanfaatan data pekerjaan",
                "description": (
                    "Data kebutuhan sparepart telah tersedia, tetapi belum diolah untuk melihat pola atau "
                    "keterkaitan sparepart yang sering digunakan bersama."
                )
            },
            {
                "title": "Ketersediaan stok",
                "description": (
                    "Tidak semua sparepart tersedia sebagai ready stock. Jika barang yang dibutuhkan tidak "
                    "tersedia, perusahaan perlu melakukan pengadaan atau pemesanan terlebih dahulu."
                )
            },
            {
                "title": "Kebutuhan mitra",
                "description": (
                    "Mitra menyampaikan bahwa sistem yang memberikan gambaran sparepart yang biasanya "
                    "dibutuhkan berdasarkan pekerjaan sebelumnya dapat membantu persiapan sparepart."
                )
            }
        ]

        for row_index in range(2):

            cols = st.columns(2)

            for col_index, col in enumerate(cols):

                issue_index = row_index * 2 + col_index
                issue = issues[issue_index]
                title = issue["title"]
                description = issue["description"]
                number = f"{issue_index + 1:02d}"

                with col:
                    with st.container(border=True, height=175):

                        st.markdown(
                            f'<div style="display:flex; align-items:flex-start; gap:12px; margin-bottom:14px;">'
                            f'<span style="display:inline-flex; align-items:center; justify-content:center; width:30px; height:30px; min-width:30px; border:1.5px solid var(--primary-color); border-radius:50%; color:var(--primary-color); font-size:13px; font-weight:700;">{number}</span>'
                            f'<span style="font-size:15px; font-weight:650; line-height:1.45; color:var(--text-color);">{title}</span>'
                            f'</div>',
                            unsafe_allow_html=True
                        )

                        st.markdown(description)

        st.info(
            "**Inti permasalahan:** bukan ketiadaan pencatatan kebutuhan sparepart, melainkan belum adanya "
            "analisis khusus untuk mengidentifikasi pola penggunaan bersama dan menyajikannya sebagai "
            "referensi rekomendasi."
        )

        st.caption(
            "Sumber: Resume Capstone Project, wawancara dengan Armansyach (Manajer Teknik PT Tama Buana Service)."
        )

        st.divider()

        st.subheader("Urgensi Penelitian")

        st.write(
            "Analisis berbasis data diusulkan untuk mengelompokkan deskripsi sparepart ke dalam kategori teknis berdasarkan kemiripan teks, "
            "menemukan pola asosiasi sparepart pada data Work Order (WO), membandingkannya dengan pola pengadaan pada Purchase Order (PO), "
            "serta menyajikan informasi ketersediaan stok (READY / REORDER REQUIRED) dan integrasi WhatsApp Admin sebagai konteks bagi admin dan pelanggan. "
            "Hasil sistem merupakan rekomendasi awal yang tetap perlu diverifikasi secara teknis oleh pihak TBS."
        )

    # ========================================================
    # UAT-1.1.2 — RUMUSAN MASALAH & TUJUAN
    # ========================================================
    with tab_questions:

        st.subheader("Rumusan Masalah")

        research_questions = [
            "Bagaimana mengelompokkan deskripsi sparepart berdasarkan kemiripan teks "
            "menggunakan metode K-Means Clustering agar struktur katalog lebih terorganisasi sebelum analisis pola asosiasi?",

            "Bagaimana menemukan pola asosiasi antarsparepart yang "
            "muncul bersama dalam satu transaksi Work Order menggunakan "
            "Algoritma Apriori?",

            "Bagaimana pola asosiasi dari data Work Order dapat disajikan "
            "sebagai rekomendasi kandidat sparepart pendukung berdasarkan "
            "sparepart utama atau gejala kerusakan?",

            "Bagaimana pola penggunaan sparepart pada data simulasi "
            "Work Order dapat dibandingkan dengan pola kemunculan "
            "bersama pada data simulasi Purchase Order?",

            "Bagaimana informasi ketersediaan stok katalog (READY / REORDER REQUIRED) serta integrasi WhatsApp Admin "
            "dapat ditampilkan pada hasil rekomendasi untuk memudahkan pelanggan dan teknisi?"
        ]

        for i, question in enumerate(research_questions, start=1):
            st.markdown(f"**{i}.** {question}")

        st.divider()

        st.subheader("Tujuan Penelitian")

        research_objectives = [
            "Mengelompokkan deskripsi sparepart berdasarkan kemiripan "
            "teks menggunakan Character TF-IDF dan K-Means dengan "
            "inisialisasi K-Means++.",

            "Mengidentifikasi pola asosiasi antarsparepart pada transaksi "
            "Work Order menggunakan Algoritma Apriori.",

            "Menyusun kandidat rekomendasi sparepart pendukung berdasarkan "
            "pola asosiasi sparepart dan gejala kerusakan.",

            "Membandingkan pola kemunculan sparepart pada data simulasi Work Order dan data simulasi "
            "Purchase Order untuk mengetahui tingkat keselarasan antara kebutuhan servis dan pengadaan.",

            "Menyajikan informasi ketersediaan stok katalog (READY / REORDER REQUIRED) "
            "serta integrasi WhatsApp Admin sebagai konteks pendukung pemesanan, bukan sebagai jaminan stok real-time."
        ]

        for i, objective in enumerate(research_objectives, start=1):
            st.markdown(f"**{i}.** {objective}")

        st.divider()


        st.subheader("Manfaat Penelitian")

        benefits = [
            {
                "title": "Bagi PT Tama Buana Service",
                "description": (
                    "Memberikan gambaran pola penggunaan sparepart dan "
                    "bahan pertimbangan awal dalam persiapan kebutuhan "
                    "servis serta evaluasi pengadaan."
                )
            },
            {
                "title": "Bagi Admin dan Pelanggan",
                "description": (
                    "Menyediakan referensi awal untuk mengenali kandidat "
                    "sparepart pendukung dan melihat informasi ketersediaan "
                    "sebelum melakukan konfirmasi lebih lanjut melalui WhatsApp Admin."
                )
            },
            {
                "title": "Bagi Peneliti",
                "description": (
                    "Menjadi sarana penerapan metode clustering teks dan "
                    "association rule mining pada konteks katalog serta "
                    "transaksi sparepart."
                )
            }
        ]

        cols = st.columns(3)

        for i, col in enumerate(cols):

            benefit = benefits[i]

            with col:

                with st.container(border=True, height=190):

                    st.markdown(
                        f'<div style="display:flex; align-items:center; gap:12px; margin-bottom:14px;">'
                        f'<span style="display:inline-flex; align-items:center; justify-content:center; '
                        f'width:30px; height:30px; min-width:30px; border:1.5px solid var(--primary-color); '
                        f'border-radius:50%; color:var(--primary-color); font-size:13px; font-weight:700;">'
                        f'{i+1:02d}</span>'
                        f'<span style="font-size:15px; font-weight:650; color:var(--text-color);">'
                        f'{benefit["title"]}</span></div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(benefit["description"])

        st.info(
            "**Catatan metodologis:** K-Means mengelompokkan kemiripan "
            "deskripsi teks, bukan menetapkan kompatibilitas teknis sparepart. "
            "Hasil rekomendasi tetap memerlukan pemeriksaan teknisi."
        )

    # ========================================================
    # UAT-1.1.3 — DATA & RUANG LINGKUP
    # ========================================================
    with tab_scope:


        st.subheader("Sumber Data dan Cakupan Dataset")

        # Catatan penggunaan data simulasi
        st.info(
            "**Catatan penggunaan data:** Data Work Order (WO) dan "
            "Purchase Order (PO) yang digunakan dalam eksperimen merupakan "
            "data simulasi. Penggunaan data simulasi tersebut telah "
            "dikonfirmasi oleh pihak PT Tama Buana Service. Hasil analisis "
            "merepresentasikan dataset simulasi yang digunakan, bukan "
            "seluruh transaksi aktual TBS."
        )

        # Informasi dataset
        # Menghitung Part Number unik pada dataset Work Order
        wo_part_numbers = (
            wo_raw["PART_NUMBER"]
            .dropna()
            .astype(str)
            .str.strip()
        )

        wo_part_numbers = wo_part_numbers[
            wo_part_numbers != ""
        ]

        wo_unique_parts_count = int(
            wo_part_numbers.nunique()
        )

        wo_clean_unique_parts = int(
            wo["PART_NUMBER"]
            .dropna()
            .astype(str)
            .str.strip()
            .replace("", pd.NA)
            .dropna()
            .nunique()
        )

        datasets = [
            {
                "number": "01",
                "category": "MASTER DATA",
                "title": "Katalog Sparepart",
                "metric_1_label": "Baris awal",
                "metric_1": 260,
                "metric_2_label": "Part Number unik",
                "metric_2": 247,
                "metric_3_label": None,
                "metric_3": None,
                "filename": "STOCK SEPT-2026.xlsx",
                "file_note": "Bersumber dari file stok mitra.",
                "role": (
                    "Data master untuk clustering K-Means dan acuan "
                    "status ketersediaan stok (READY / REORDER REQUIRED)."
                )
            },
            {
                "number": "02",
                "category": "DATA SIMULASI",
                "title": "Work Order (WO)",
                "metric_1_label": "Baris transaksi",
                "metric_1": 232,
                "metric_2_label": "WO unik",
                "metric_2": 82,
                "metric_3_label": "Part Number unik",
                "metric_3": wo_clean_unique_parts,
                "filename": "Data_WO.xlsx",
                "file_note": f"Mencakup {wo_unique_parts_count} Part Number unik.",
                "role": (
                    "Dasar analisis Association Rule (Apriori) dan "
                    "rekomendasi sparepart pendukung."
                )
            },
            {
                "number": "03",
                "category": "DATA SIMULASI",
                "title": "Purchase Order (PO)",
                "metric_1_label": "Baris transaksi",
                "metric_1": 234,
                "metric_2_label": "PO unik",
                "metric_2": 97,
                "metric_3_label": "Part Number unik",
                "metric_3": 61,
                "filename": "Data_PO.xlsx",
                "file_note": "Mencakup 61 Part Number unik.",
                "role": (
                    "Data pembanding keselarasan pola pengadaan "
                    "terhadap pola kebutuhan servis (WO)."
                )
            }
        ]

        # Layout tiga kartu dataset
        cols = st.columns(3)

        for i, col in enumerate(cols):

            data = datasets[i]

            with col:

                with st.container(border=True):

                    # Nomor dan kategori dataset
                    st.markdown(
                        f'<div style="display:flex; align-items:center; '
                        f'gap:9px; margin-bottom:12px;">'
                        f'<span style="display:inline-flex; align-items:center; '
                        f'justify-content:center; width:29px; height:29px; '
                        f'min-width:29px; border:1.5px solid var(--primary-color); '
                        f'border-radius:50%; color:var(--primary-color); '
                        f'font-size:12px; font-weight:700;">{data["number"]}</span>'
                        f'<span style="font-size:11px; font-weight:700; '
                        f'letter-spacing:0.6px; color:var(--primary-color);">'
                        f'{data["category"]}</span></div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(f"### {data['title']}")

# Statistik dataset
                    has_metric_3 = (
                        data.get("metric_3_label") is not None
                        and data.get("metric_3") is not None
                    )

                    if has_metric_3:
                        metric_a, metric_b, metric_c = st.columns(3)
                    else:
                        metric_a, metric_b = st.columns(2)

                    with metric_a:
                        st.metric(
                            data["metric_1_label"],
                            data["metric_1"]
                        )

                    with metric_b:
                        st.metric(
                            data["metric_2_label"],
                            data["metric_2"]
                        )

                    if has_metric_3:
                        with metric_c:
                            st.metric(
                                data["metric_3_label"],
                                data["metric_3"]
                            )

                    st.divider()

                    # Informasi file
                    st.markdown("**File sumber**")
                    st.markdown(f"`{data['filename']}`")
                    st.caption(data["file_note"])

                    # Peran dataset
                    st.markdown("**Peran dalam penelitian**")
                    st.info(data["role"])

        st.divider()

        st.subheader("Periode Data")

        wo_sheets = (
            wo["SOURCE_SHEET"]
            .dropna()
            .astype(str)
            .drop_duplicates()
            .tolist()
            if "SOURCE_SHEET" in wo.columns else []
        )

        wo_period = (
            ", ".join(wo_sheets)
            if wo_sheets
            else "Tidak tersedia"
        )

        if "PO_DATE" in po.columns and po["PO_DATE"].notna().any():

            po_start = pd.to_datetime(
                po["PO_DATE"].min()
            ).strftime("%d-%m-%Y")

            po_end = pd.to_datetime(
                po["PO_DATE"].max()
            ).strftime("%d-%m-%Y")

            po_period = f"{po_start} sampai {po_end}"

        else:
            po_period = "Tidak tersedia"

        period_1, period_2 = st.columns(2)

        period_1.markdown("**Periode data WO simulasi**")

        period_1.write(
            f"Maret–Agustus 2026 (sheet: {wo_period})"
        )

        period_2.markdown("**Rentang tanggal PO simulasi**")

        period_2.write(po_period)

        st.divider()

        st.subheader("Hasil Cleaning dan Agregasi Katalog")


        # Menghitung statistik katalog yang digunakan
        stock_rows_analyzed = len(stock)

        audit_1, audit_2, audit_3 = st.columns(3)

        audit_1.metric(
            "Baris dikeluarkan saat cleaning",
            f"{removed_stock_rows:,}"
        )

        audit_2.metric(
            "Kelompok Part Number berulang",
            f"{duplicate_groups:,}"
        )

        audit_3.metric(
            "Part Number unik",
            f"{unique_catalog_parts:,}"
        )

        st.caption(
            f"Dari {raw_stock_rows:,} baris awal, "
            f"{removed_stock_rows:,} baris dikeluarkan selama proses cleaning. "
            f"Tersisa {clean_stock_rows:,} baris yang kemudian "
            f"diagregasi menjadi {unique_catalog_parts:,} Part Number unik."
        )


        st.divider()

        st.subheader("Ruang Lingkup Analisis")

        scope_rows = [
            {
                "Bagian": "Clustering katalog",
                "Cakupan": (
                    "Deskripsi sparepart dinormalisasi dan dikelompokkan "
                    "berdasarkan kemiripan pola teks."
                ),
                "Batasan": (
                    "Cluster bukan kategori teknis terverifikasi "
                    "dan bukan bukti kompatibilitas."
                )
            },
            {
                "Bagian": "Pola penggunaan WO",
                "Cakupan": (
                    "Part Number yang muncul dalam satu WORK_ORDER_ID "
                    "pada dataset WO simulasi."
                ),
                "Batasan": (
                    "Pola hanya merepresentasikan dataset simulasi "
                    "yang digunakan."
                )
            },
            {
                "Bagian": "Pola pengadaan PO",
                "Cakupan": (
                    "Kemunculan Part Number dalam satu PO_ID dan "
                    "status pengadaan pada dataset PO simulasi."
                ),
                "Batasan": (
                    "PO digunakan untuk perbandingan pola dan konteks "
                    "status, bukan bukti stok fisik real-time."
                )
            },
            {
                "Bagian": "Informasi stok",
                "Cakupan": (
                    "Stok dan remark pada katalog serta status PO "
                    "yang tersedia."
                ),
                "Batasan": (
                    "Status pada file merupakan snapshot data "
                    "dan perlu dikonfirmasi kembali."
                )
            },
        ]

        st.dataframe(
            pd.DataFrame(scope_rows),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Kolom harga dan margin tidak digunakan dalam analisis "
            "karena mitra menyampaikan bahwa informasi tersebut "
            "bersifat confidential."
        )

    # ========================================================
    # UAT-1.1.4 — PENDEKATAN & KRITERIA KEBERHASILAN
    # ========================================================
    with tab_method:

        st.subheader("Pendekatan Analitik")

        method_1, method_2 = st.columns(2)

        with method_1:

            st.markdown("**1. Character TF-IDF**")

            st.write(
                "Mengubah deskripsi sparepart menjadi vektor numerik "
                "berdasarkan pola karakter. Konfigurasi utama menggunakan "
                "analyzer char_wb dengan n-gram 2–5; konfigurasi fallback "
                "mengikuti implementasi pada modul modeling.py."
            )

            st.markdown(
                "**2. K-Means dengan inisialisasi K-Means++**"
            )

            st.write(
                "K-Means mengelompokkan vektor deskripsi. K-Means++ "
                "digunakan untuk memilih centroid awal. Hasil cluster "
                "menunjukkan kemiripan teks, bukan kesamaan fungsi "
                "atau kompatibilitas teknis."
            )

        with method_2:

            st.markdown("**3. Apriori Association Rule Mining**")

            st.write(
                "Apriori mencari pola kemunculan bersama antarsparepart "
                "serta hubungan gejala dengan sparepart pada transaksi WO. "
                "Setiap Work Order diperlakukan sebagai satu transaksi."
            )

            st.markdown(
                "**4. Perbandingan pola dan informasi pengadaan**"
            )

            st.write(
                "Pola pada dataset WO simulasi dibandingkan dengan "
                "kemunculan bersama pada dataset PO simulasi. Informasi "
                "stok dan status PO ditampilkan sebagai konteks tambahan "
                "bagi rekomendasi."
            )

        st.divider()

        st.subheader("Evaluasi K-Means")

        k1, k2, k3, k4 = st.columns(4)

        k1.metric(
            "K terpilih",
            str(selected_k)
        )

        k2.metric(
            "Silhouette Cosine",
            f"{selected_silhouette_cosine:.4f}"
            if selected_silhouette_cosine is not None
            else "Tidak tersedia"
        )

        k3.metric(
            "Rata-rata ARI",
            f"{selected_ari_mean:.4f}"
            if selected_ari_mean is not None
            else "Tidak tersedia"
        )

        k4.metric(
            "Inisialisasi",
            "K-Means++"
        )

        st.markdown(
            f"- Kandidat jumlah cluster yang diuji: "
            f"**K = {k_min} sampai K = {k_max}**.\n"
            f"- Setiap model menggunakan **n_init = {N_INIT}** "
            f"dan random state **{RANDOM_STATE}**.\n"
            "- Silhouette digunakan untuk menilai kualitas pemisahan cluster.\n"
            "- ARI digunakan untuk membandingkan konsistensi hasil antar-seed.\n"
            "- Inertia ditinjau sebagai informasi tambahan dalam metode Elbow."
        )

        st.info(selection_reason)

        if (
            selected_silhouette_cosine is not None
            and selected_silhouette_cosine < 0.1
        ):

            st.warning(
                "Nilai Silhouette Cosine berada dekat dengan 0. Hal ini "
                "menunjukkan pemisahan antarkluster masih lemah. ARI yang "
                "tinggi menunjukkan kestabilan hasil antar-seed, bukan "
                "kualitas pemisahan cluster."
            )

        st.divider()

        st.subheader("Evaluasi Apriori")

        a1, a2, a3 = st.columns(3)

        a1.metric(
            "Minimum Support",
            f"{MIN_SUPPORT:.0%}"
        )

        a2.metric(
            "Minimum Confidence",
            f"{MIN_CONFIDENCE:.0%}"
        )

        a3.metric(
            "Minimum Lift",
            f"> {MIN_LIFT:.1f}"
        )

        st.markdown(
            "- **Support:** mengukur proporsi transaksi yang memuat "
            "item atau kombinasi item.\n"
            "- **Confidence:** mengukur kekuatan aturan berdasarkan "
            "transaksi yang memuat antecedent.\n"
            "- **Lift > 1:** menunjukkan asosiasi positif dibandingkan "
            "kemunculan independen.\n"
            "- Itemset dibatasi maksimal dua item sehingga aturan yang "
            "ditampilkan berbentuk satu item menuju satu item."
        )

        st.divider()

        st.subheader("Kriteria Hasil Sistem")

        criteria = pd.DataFrame([
            {
                "Komponen": "K-Means",
                "Kriteria pemeriksaan": (
                    "Cluster terbentuk dan metrik Silhouette, Inertia, "
                    "distribusi cluster, serta ARI dapat ditinjau."
                ),
                "Batas interpretasi": (
                    "Cluster menunjukkan kemiripan teks, "
                    "bukan validasi teknis."
                )
            },
            {
                "Komponen": "Apriori",
                "Kriteria pemeriksaan": (
                    "Rule memenuhi minimum Support, Confidence, "
                    "dan Lift sesuai konfigurasi."
                ),
                "Batas interpretasi": (
                    "Rule menunjukkan asosiasi pada dataset simulasi, "
                    "bukan sebab-akibat."
                )
            },
            {
                "Komponen": "Rekomendasi",
                "Kriteria pemeriksaan": (
                    "Kandidat rekomendasi ditampilkan berdasarkan rule "
                    "dan informasi stok yang tersedia."
                ),
                "Batas interpretasi": (
                    "Kandidat tetap perlu dikonfirmasi teknisi "
                    "dan dicek ketersediaan aktual."
                )
            },
            {
                "Komponen": "Informasi pengadaan",
                "Kriteria pemeriksaan": (
                    "Status PO dan pola kemunculan pada dataset PO "
                    "ditampilkan jika tersedia."
                ),
                "Batas interpretasi": (
                    "Status PO bukan konfirmasi stok fisik secara real-time."
                )
            },
        ])

        st.dataframe(
            criteria,
            use_container_width=True,
            hide_index=True
        )

    # ========================================================
    # RINGKASAN DASHBOARD
    # ========================================================
    with tab_summary:

        st.warning(
            "Ringkasan dihitung dari katalog stok mitra serta dataset "
            "WO dan PO simulasi yang penggunaannya telah dikonfirmasi "
            "oleh mitra."
        )

        total_wo = int(
            wo["WORK_ORDER_ID"].nunique()
        )

        total_po = int(
            po["PO_ID"].nunique()
        )

        total_parts = int(
            catalog["PART_NUMBER"].nunique()
        )

        total_qty = safe_float(
            wo["QTY"].sum()
        )

        st.subheader("Ringkasan Dataset")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("WO Simulasi", f"{total_wo:,}")
        c2.metric("PO Simulasi", f"{total_po:,}")
        c3.metric("Part Number Katalog", f"{total_parts:,}")
        c4.metric("Total Qty WO Simulasi", f"{total_qty:,.0f}")

        st.divider()

        st.subheader("Ringkasan Hasil Pemodelan")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Cluster K-Means",
            f"{cluster_metrics.get('cluster_count', cluster_metrics.get('n_clusters_found', 0)):,}"
        )

        c2.metric(
            "Rule Antarsparepart",
            f"{len(part_rules):,}"
        )

        c3.metric(
            "Rule Gejala",
            f"{len(symptom_rules):,}"
        )

        c4.metric(
            "Silhouette Cosine",
            f"{selected_silhouette_cosine:.4f}"
            if selected_silhouette_cosine is not None
            else "Tidak tersedia"
        )

        st.info(
            "K-Means menggunakan Character TF-IDF dan inisialisasi "
            "K-Means++. Apriori menemukan pola asosiasi pada dataset "
            "WO simulasi. Hasil menunjukkan kemiripan teks dan pola "
            "kemunculan bersama, bukan kompatibilitas teknis atau "
            "hubungan sebab-akibat."
        )

        st.divider()

        st.subheader("Prioritas Operasional dari Data Stok")

        reorder_catalog = catalog[
            catalog["REMARK"].fillna("").astype(str).str.upper().eq(
                "REORDER REQUIRED"
            )
        ].copy()

        latest_pending = catalog[
            catalog["LATEST_PO_STATUS"].fillna("").astype(str).str.upper().isin(
                ["PENDING", "PARTIAL"]
            )
        ].copy()

        missing_description = int(
            stock["DESCRIPTION"].fillna("").astype(str).str.strip().eq("").sum()
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Sparepart Perlu Reorder",
            f"{len(reorder_catalog):,}"
        )

        c2.metric(
            "Part dengan PO Pending / Partial",
            f"{len(latest_pending):,}"
        )

        c3.metric(
            "Deskripsi Kosong",
            f"{missing_description:,}"
        )

        if not reorder_catalog.empty:

            st.caption(
                "Daftar berikut menunjukkan status pada file stok yang "
                "digunakan. Konfirmasi stok aktual tetap diperlukan "
                "sebelum keputusan pengadaan."
            )

            reorder_columns = [
                col for col in [
                    "PART_NUMBER",
                    "DESCRIPTION",
                    "BRAND",
                    "SHELF",
                    "LAST_STOCK",
                    "REMARK",
                    "LATEST_PO_STATUS",
                    "LATEST_PO_DATE",
                    "LATEST_SUPPLIER"
                ]
                if col in reorder_catalog.columns
            ]

            st.dataframe(
                reorder_catalog.sort_values(
                    "LAST_STOCK",
                    ascending=True
                )[reorder_columns].head(15),
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.subheader(
            "Ringkasan Association Rules pada Dataset WO Simulasi"
        )

        rule_tab_1, rule_tab_2 = st.tabs([
            "Antarsparepart",
            "Gejala ke Sparepart"
        ])

        with rule_tab_1:

            if not part_rules.empty:

                st.dataframe(
                    make_rules_display(
                        part_rules,
                        desc_map
                    ).head(10),
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "Belum ditemukan association rule antarsparepart "
                    "yang memenuhi parameter."
                )

        with rule_tab_2:

            if not symptom_rules.empty:

                st.dataframe(
                    make_rules_display(
                        symptom_rules,
                        desc_map
                    ).head(10),
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "Belum ditemukan association rule gejala menuju "
                    "sparepart yang memenuhi parameter."
                )


elif page == "Data Acquisition":

    st.header("Data Acquisition")
    st.caption(
        "Pengumpulan, peninjauan, dan penyediaan dataset "
        "yang digunakan dalam penelitian."
    )

    # =====================================================
    # DATASET SOURCE
    # =====================================================

    # Normalisasi Part Number untuk perhitungan identitas unik
    wo_part_number_unique = (
        wo_raw["PART_NUMBER"]
        .apply(normalize_part_number)
        .replace("", pd.NA)
        .nunique()
    )

    da_datasets = {
        "Katalog Sparepart": {
            "df": stock_raw,
            "source": "STOCK SEPT-2026.xlsx",
            "filename": "STOCK_SEPT-2026.csv",
            "type": "Data Aktual",
            "transaction": []
        },
        "Work Order (WO)": {
            "df": wo_raw,
            "source": "Data_WO.xlsx",
            "filename": "Data_WO.csv",
            "type": "Data Simulasi",
            "transaction": [
                "WO_NUMBER", "WO_NO", "NO_WO",
                "WORK_ORDER_ID", "WO_ID", "ID_WO",
                "WORK_ORDER", "TRANSACTION_ID"
            ]
        },
        "Purchase Order (PO)": {
            "df": po_raw,
            "source": "Data_PO.xlsx",
            "filename": "Data_PO.csv",
            "type": "Data Simulasi",
            "transaction": [
                "PO_NUMBER", "PO_NO", "NO_PO",
                "PURCHASE_ORDER_ID", "PO_ID", "ID_PO",
                "PURCHASE_ORDER", "TRANSACTION_ID"
            ]
        }
    }

    def da_find_column(df, candidates):
        lookup = {
            str(col).strip().upper().replace(" ", "_").replace("-", "_"): col
            for col in df.columns
        }

        for candidate in candidates:
            key = candidate.upper().replace(" ", "_").replace("-", "_")
            if key in lookup:
                return lookup[key]

        return None

    def da_unique_count(df, candidates):
        col = da_find_column(df, candidates)

        if col is None:
            return "—"

        normalized = (
            df[col]
            .apply(normalize_part_number)
            .replace("", pd.NA)
            .dropna()
        )
        return f"{normalized.nunique():,}"

    part_candidates = [
        "PART_NUMBER",
        "PART NO",
        "PART_NO",
        "PARTNUMBER"
    ]

    # =====================================================
    # NAVIGATION TABS
    # =====================================================

    tab_summary, tab_preview, tab_structure = st.tabs([
        "Ringkasan Dataset",
        "Pratinjau Dataset",
        "Struktur Atribut & Sumber Data"    
    ])

    # =====================================================
    # UAT-1.2.1 — RINGKASAN DATASET
    # =====================================================

    with tab_summary:

        st.subheader("Ringkasan Dataset")
        
        st.caption(
            "Gambaran umum jumlah data, transaksi, dan "
            "Part Number dari masing-masing sumber dataset."
        )
        
        for i, (name, info) in enumerate(da_datasets.items()):
            
            df = info["df"]
            
            with st.container(border=True):
            
                st.markdown(f"### {name}")
            
                st.caption(info["type"])
            
                col1, col2, col3 = st.columns(3)
            
                col1.metric(
                    "Jumlah Baris",
                    f"{len(df):,}"
                )
            
                col2.metric(
                    "Transaksi Unik",
                    da_unique_count(df, info["transaction"])
                )
            
                col3.metric(
                    "Part Number Unik",
                    da_unique_count(df, part_candidates)
                )
            
                st.caption(
                    f"Sumber file: {info['source']}"
                )

    # =====================================================
    # UAT-1.2.2 — PRATINJAU DATASET
    # =====================================================

    with tab_preview:

        st.subheader("Pratinjau Dataset")

        st.caption(
            "Menampilkan sebagian isi dataset berdasarkan "
            "sumber data yang dipilih."
        )

        selected_preview = st.selectbox(
            "Pilih dataset yang ingin ditinjau",
            list(da_datasets.keys()),
            key="da_selected_preview"
        )

        preview_info = da_datasets[selected_preview]
        raw_preview_df = preview_info["df"]
        hidden_cols = [
            col for col in raw_preview_df.columns
            if str(col).strip().upper().replace(" ", "_").replace("-", "_") in {
                "UNIT_PRICE", "AMOUNT", "PRICE", "TOTAL_PRICE",
                "TOTAL_AMOUNT", "HARGA", "TOTAL_HARGA", "SUBTOTAL", "MARGIN"
            }
        ]
        preview_df = raw_preview_df.drop(columns=hidden_cols, errors="ignore")

        st.caption(
            f"Sumber: {preview_info['source']} | "
            f"Jenis: {preview_info['type']}"
        )

        if preview_df.empty:

            st.warning("Dataset tidak memiliki baris data.")

        else:

            row_limit = st.slider(
                "Jumlah baris yang ditampilkan",
                min_value=1,
                max_value=len(preview_df),
                value=min(10, len(preview_df)),
                key="da_preview_limit"
            )

            st.caption(
                "Tabel ini menampilkan kondisi data mentah sebelum tahap cleaning. "
                "Format angka pada Part Number maupun nilai kosong akan dinormalisasi "
                "pada menu Data Preparation & Cleaning."
            )

            if hidden_cols:
                st.caption(
                    f"Catatan kerahasiaan: kolom harga ({', '.join(hidden_cols)}) "
                    "tidak ditampilkan maupun disertakan dalam file unduhan untuk "
                    "menjaga kerahasiaan data mitra."
                )

            st.dataframe(
                preview_df.head(row_limit),
                use_container_width=True
            )

            st.divider()

            with st.container(border=True):

                st.markdown("### Unduh Dataset Mentah")

                st.caption(
                    "Unduh seluruh dataset yang dipilih dalam format CSV "
                    "untuk kebutuhan pengolahan lebih lanjut."
                )

                csv_data = preview_df.to_csv(
                    index=False
                ).encode("utf-8-sig")

                st.download_button(
                    label=f"⬇️ Unduh {selected_preview} (CSV)",
                    data=csv_data,
                    file_name=preview_info["filename"],
                    mime="text/csv",
                    key="da_download_csv",
                    use_container_width=True
                )

                st.caption(
                    "File yang diunduh mencakup seluruh baris dan kolom "
                    "dataset, bukan hanya baris yang sedang ditampilkan."
                )

            st.caption(
                f"Menampilkan {min(row_limit, len(preview_df)):,} "
                f"dari {len(preview_df):,} baris."
            )

    # =====================================================
    # UAT-1.2.3 — STRUKTUR ATRIBUT & SUMBER DATA
    # =====================================================

    with tab_structure:

        st.subheader("Struktur Atribut & Sumber Data")

        st.caption(
            "Menampilkan asal-usul dataset, daftar atribut, tipe data, "
            "deskripsi singkat, serta kelengkapan data."
        )

        da_source_notes = {
            "Katalog Sparepart": (
                "Data aktual master stok sparepart dari PT Tama Buana Service "
                "(file `STOCK SEPT-2026.xlsx`). Digunakan sebagai acuan identitas "
                "Part Number, deskripsi untuk clustering K-Means, serta status "
                "ketersediaan stok (READY / REORDER REQUIRED)."
            ),
            "Work Order (WO)": (
                "Data simulasi riwayat pekerjaan perbaikan periode Maret–Agustus 2026 "
                "(6 sheet bulanan pada `Data_WO.xlsx`). Disusun mengacu pada katalog "
                "sparepart aktual serta alur pencatatan kerja mitra, dan penggunaannya "
                "telah dikonfirmasi oleh pihak PT Tama Buana Service."
            ),
            "Purchase Order (PO)": (
                "Data simulasi riwayat pengadaan sparepart (`Data_PO.xlsx`) yang "
                "disusun mengacu pada katalog aktual sebagai pembanding keselarasan "
                "pola pengadaan terhadap pola kebutuhan servis (WO), dengan penggunaan "
                "yang telah dikonfirmasi oleh pihak PT Tama Buana Service."
            ),
        }

        da_attribute_descriptions = {
            "NO": "Nomor urut pencatatan pada dokumen sumber.",
            "PART_NUMBER": "Kode identitas unik sparepart.",
            "PART_NO": "Kode identitas unik sparepart.",
            "DESCRIPTION": "Nama atau deskripsi teknis sparepart.",
            "BRAND": "Merek sparepart atau pabrikan komponen.",
            "BRAND_PART": "Merek sparepart atau pabrikan komponen.",
            "BRAND_UNIT": "Merek unit alat berat yang diperbaiki.",
            "SHELF": "Lokasi rak penyimpanan sparepart di gudang.",
            "FIRST_STOCK": "Jumlah stok awal pada periode pencatatan.",
            "WORK_IN": "Jumlah barang masuk pada periode pencatatan.",
            "DROP_OUT": "Jumlah barang keluar pada periode pencatatan.",
            "LAST_STOCK": "Jumlah stok akhir pada katalog.",
            "REMARK": "Status ketersediaan stok (READY / REORDER REQUIRED).",
            "UNIT_PRICE": "Harga satuan — disembunyikan & tidak digunakan (bersifat confidential).",
            "AMOUNT": "Total nominal — disembunyikan & tidak digunakan (bersifat confidential).",
            "WORK_ORDER_ID": "Nomor identitas transaksi Work Order (WO).",
            "WO_ID": "Nomor identitas transaksi Work Order (WO).",
            "WO_NUMBER": "Nomor identitas transaksi Work Order (WO).",
            "WO_DATE": "Tanggal pencatatan Work Order.",
            "DATE": "Tanggal transaksi pencatatan.",
            "TANGGAL": "Tanggal transaksi pencatatan.",
            "SYMPTOM": "Gejala kerusakan atau keluhan unit yang dicatat.",
            "QTY": "Jumlah kuantitas sparepart yang digunakan pada WO.",
            "PO_ID": "Nomor identitas transaksi Purchase Order (PO).",
            "PO_NUMBER": "Nomor identitas transaksi Purchase Order (PO).",
            "PO_DATE": "Tanggal penerbitan Purchase Order.",
            "SUPPLIER": "Nama pemasok (supplier) pada transaksi pengadaan.",
            "QTY_ORDERED": "Jumlah kuantitas sparepart yang dipesan pada PO.",
            "STATUS": "Status pengadaan Purchase Order (mis. RECEIVED, PENDING, PARTIAL).",
            "SOURCE_SHEET": "Nama sheet bulanan sumber data pada file Excel.",
        }

        selected_structure = st.selectbox(
            "Pilih dataset",
            list(da_datasets.keys()),
            key="da_selected_structure"
        )

        structure_info = da_datasets[selected_structure]
        structure_df = structure_info["df"]

        st.markdown(
            f"**Sumber dataset:** `{structure_info['source']}` ({structure_info['type']})"
        )

        st.info(
            da_source_notes.get(selected_structure, "")
        )

        attribute_summary = pd.DataFrame({
            "Nama Atribut": [
                str(col) for col in structure_df.columns
            ],
            "Tipe Data": [
                str(dtype) for dtype in structure_df.dtypes
            ],
            "Data Terisi": [
                f"{structure_df[col].notna().sum():,}"
                for col in structure_df.columns
            ],
            "Data Kosong": [
                f"{structure_df[col].isna().sum():,}"
                for col in structure_df.columns
            ],
            "Deskripsi Atribut": [
                da_attribute_descriptions.get(
                    str(col).strip().upper().replace(" ", "_").replace("-", "_"),
                    "Atribut pendukung pada dataset sumber."
                )
                for col in structure_df.columns
            ]
        })

        st.dataframe(
            attribute_summary,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Total atribut: {len(structure_df.columns):,} kolom. "
            "Kolom harga/nominal (jika ada pada file sumber) tidak digunakan "
            "dalam pratinjau, unduhan, maupun pemodelan karena bersifat confidential."
        )

elif page == "Data Preparation & Cleaning":

    st.header("Data Preparation & Cleaning")

    st.caption(
        "Pemeriksaan kualitas data (missing value & data ganda), standardisasi, "
        "langkah pembersihan bertahap, serta validasi dataset bersih sebelum analisis."
    )

    tab_quality, tab_unit, tab_before, tab_after, tab_visual = st.tabs([
        "Pemeriksaan Kualitas Data",
        "Satuan & Nama Sparepart",
        "Data Sebelum Cleaning",
        "Cleaning & Dataset Bersih",
        "Perbandingan Visual"
    ])

    # --------------------------------------------------------
    # TAB 1: PEMERIKSAAN KUALITAS DATA (UAT-1.3.1, 1.3.2, 1.3.3)
    # --------------------------------------------------------

    with tab_quality:

        st.subheader("Ringkasan Audit Kualitas Data")

        c1, c2, c3, c4 = st.columns(4)

        total_missing_after = int(quality_report["Missing Setelah Cleaning"].sum())
        total_dup_after = int(quality_report["Duplikat Identik Setelah"].sum())

        c1.metric("Work Order Bersih", f"{len(wo):,}")
        c2.metric("Purchase Order Bersih", f"{len(po):,}")
        c3.metric("Katalog Bersih (Baris / Unik)", f"{len(stock):,} / {unique_catalog_parts:,}")
        c4.metric(
            "Missing & Duplikat Akhir",
            f"{total_missing_after} / {total_dup_after}"
        )

        st.caption(
            "Audit dilakukan pada kolom operasional/analisis. Kolom harga "
            "(UNIT_PRICE, AMOUNT) dikecualikan sejak awal karena bersifat confidential."
        )

        st.dataframe(
            quality_report,
            use_container_width=True,
            hide_index=True
        )
        render_csv_download(
            quality_report,
            "Unduh Ringkasan Audit Kualitas Data (CSV)",
            "audit_kualitas_data.csv",
            "dl_audit_quality"
        )

        st.divider()

        # --- UAT-1.3.1: Rincian Missing Value per Kolom ---
        st.subheader("1. Rincian Missing Value per Kolom")

        selected_missing_ds = st.selectbox(
            "Filter dataset untuk rincian missing value per kolom",
            ["Semua Dataset", "Katalog Sparepart", "Work Order", "Purchase Order"],
            key="prep_missing_col_filter"
        )

        missing_col_view = (
            missing_detail_report
            if selected_missing_ds == "Semua Dataset"
            else missing_detail_report[
                missing_detail_report["Dataset"].eq(selected_missing_ds)
            ]
        )

        st.dataframe(
            missing_col_view,
            use_container_width=True,
            hide_index=True
        )
        render_csv_download(
            missing_col_view,
            "Unduh Rincian Missing Value per Kolom (CSV)",
            "rincian_missing_value_per_kolom.csv",
            "dl_missing_per_col"
        )

        st.divider()

        # --- UAT-1.3.2: Data Kosong Katalog & Keterangannya ---
        st.subheader("2. Pemeriksaan Data Kosong pada Katalog")

        if not catalog_missing_rows.empty:
            total_cells_missing = int(catalog_missing_rows["JUMLAH_SEL_KOSONG"].sum())
            st.warning(
                f"Ditemukan **{len(catalog_missing_rows)} baris** katalog mentah yang "
                f"mengandung total **{total_cells_missing} sel kosong (missing value)**. "
                "Seluruh baris tersebut berasal dari sel yang memang kosong pada file sumber "
                "(bukan karena duplikasi) dan dihapus saat tahap cleaning agar dataset akhir "
                "memiliki **0 missing value**."
            )

            st.dataframe(
                catalog_missing_rows,
                use_container_width=True,
                hide_index=True
            )
            render_csv_download(
                catalog_missing_rows,
                "Unduh Daftar Data Kosong Katalog (CSV)",
                "data_kosong_katalog.csv",
                "dl_catalog_missing_rows"
            )
        else:
            st.success("Tidak ditemukan baris dengan nilai kosong pada katalog mentah.")

        st.divider()

        # --- UAT-1.3.3: Audit Data Ganda (Double) ---
        st.subheader("3. Pemeriksaan Data Ganda (Double)")

        st.write(
            "Pemeriksaan ini membedakan penyebab data ganda secara jelas: "
            "**duplikat identik** (dihapus), **Part Number sama dengan variasi Brand/Shelf/Stok** "
            "(diagregasi agar stok tidak hilang), serta **baris kosong/missing value** (dihapus)."
        )

        st.dataframe(
            duplicate_summary,
            use_container_width=True,
            hide_index=True
        )
        render_csv_download(
            duplicate_summary,
            "Unduh Ringkasan Audit Data Ganda (CSV)",
            "ringkasan_data_ganda.csv",
            "dl_dup_summary"
        )

        dup_tab_cat, dup_tab_wo, dup_tab_po = st.tabs([
            "Detail Data Ganda Katalog",
            "Detail Duplikat Work Order",
            "Detail Duplikat Purchase Order"
        ])

        with dup_tab_cat:
            cat_dup_df = duplicate_details.get("Katalog Sparepart", pd.DataFrame())
            if not cat_dup_df.empty:
                st.dataframe(
                    cat_dup_df,
                    use_container_width=True,
                    hide_index=True
                )
                render_csv_download(
                    cat_dup_df,
                    "Unduh Detail Data Ganda Katalog (CSV)",
                    "detail_data_ganda_katalog.csv",
                    "dl_dup_detail_cat"
                )
            else:
                st.success("Tidak ditemukan data ganda maupun baris kosong pada Katalog.")

        with dup_tab_wo:
            wo_dup_df = duplicate_details.get("Work Order", pd.DataFrame())
            if not wo_dup_df.empty:
                st.dataframe(
                    wo_dup_df,
                    use_container_width=True,
                    hide_index=True
                )
                render_csv_download(
                    wo_dup_df,
                    "Unduh Detail Duplikat Work Order (CSV)",
                    "detail_duplikat_wo.csv",
                    "dl_dup_detail_wo"
                )
            else:
                st.success("Tidak ditemukan baris duplikat identik pada Work Order.")

        with dup_tab_po:
            po_dup_df = duplicate_details.get("Purchase Order", pd.DataFrame())
            if not po_dup_df.empty:
                st.dataframe(
                    po_dup_df,
                    use_container_width=True,
                    hide_index=True
                )
                render_csv_download(
                    po_dup_df,
                    "Unduh Detail Duplikat Purchase Order (CSV)",
                    "detail_duplikat_po.csv",
                    "dl_dup_detail_po"
                )
            else:
                st.success("Tidak ditemukan baris duplikat identik pada Purchase Order.")

        st.divider()

        st.subheader("4. Validasi Cakupan Part Number (WO & PO terhadap Katalog)")

        st.dataframe(
            coverage_validation,
            use_container_width=True,
            hide_index=True
        )
        render_csv_download(
            coverage_validation,
            "Unduh Validasi Part Number (CSV)",
            "validasi_cakupan_part_number.csv",
            "dl_coverage_validation"
        )

    # --------------------------------------------------------
    # TAB 2: SATUAN & NAMA SPAREPART (UAT-1.3.4)
    # --------------------------------------------------------

    with tab_unit:

        st.subheader("Pemeriksaan Nama Sparepart dan Satuan Barang")

        st.write(
            "Pemeriksaan dilakukan untuk memvalidasi ketersediaan atribut satuan barang "
            "serta meninjau konsistensi penulisan nama/deskripsi sparepart antar merek."
        )

        unit_candidates = [
            "UNIT",
            "UOM",
            "UNIT_OF_MEASURE",
            "SATUAN",
            "UNIT_MEASURE"
        ]

        unit_found = {
            "Work Order": [col for col in unit_candidates if col in wo.columns],
            "Purchase Order": [col for col in unit_candidates if col in po.columns],
            "Katalog": [col for col in unit_candidates if col in stock.columns]
        }

        if any(unit_found.values()):
            st.success("Kolom satuan ditemukan pada sebagian dataset.")
            st.json(unit_found)
        else:
            st.warning(
                "Kolom satuan barang (UNIT/UOM/SATUAN) tidak ditemukan pada sumber data yang digunakan."
            )
            st.caption(
                "Kolom QTY dan QTY_ORDERED menunjukkan jumlah barang tanpa informasi satuan. "
                "Sistem tidak mengasumsikan satuan PCS, UNIT, SET, atau satuan lainnya."
            )

        st.divider()

        st.subheader("Variasi Penulisan Nama, Brand, dan Shelf per Part Number")

        if not variations.empty:
            st.caption(
                f"Ditemukan {len(variations)} Part Number yang memiliki lebih dari satu "
                "catatan pada katalog bersih karena variasi merek/rak/stok (diagregasi pada Master Katalog)."
            )
            st.dataframe(
                variations,
                use_container_width=True,
                hide_index=True
            )
            render_csv_download(
                variations,
                "Unduh Variasi Part Number (CSV)",
                "variasi_part_number_katalog.csv",
                "dl_variations_tab2"
            )
        else:
            st.success("Tidak ditemukan variasi catatan ganda per Part Number.")

        st.divider()

        st.subheader("Master Nama Sparepart (Setelah Cleaning & Agregasi)")

        part_names = catalog[[
            "PART_NUMBER",
            "DESCRIPTION",
            "BRAND",
            "SHELF"
        ]].copy().rename(columns={
            "PART_NUMBER": "Part Number",
            "DESCRIPTION": "Nama Sparepart",
            "BRAND": "Brand",
            "SHELF": "Shelf"
        })

        st.dataframe(
            part_names,
            use_container_width=True,
            hide_index=True,
            height=420
        )
        render_csv_download(
            part_names,
            "Unduh Master Nama Sparepart (CSV)",
            "master_nama_sparepart.csv",
            "dl_master_part_names"
        )

        remaining_empty_desc = int(
            stock["DESCRIPTION"].astype(str).str.strip().eq("").sum()
        )
        if remaining_empty_desc == 0:
            st.success(
                "Status deskripsi setelah cleaning: 0 deskripsi kosong "
                "(baris katalog tanpa deskripsi telah dihapus dan dicatat pada tab Cleaning & Dataset Bersih)."
            )
        else:
            st.warning(f"Masih ditemukan {remaining_empty_desc} baris tanpa deskripsi.")

    # --------------------------------------------------------
    # TAB 3: DATA SEBELUM CLEANING (UAT-1.3.5)
    # --------------------------------------------------------

    with tab_before:

        st.subheader("Data Sebelum Cleaning")

        st.caption(
            "Menampilkan data mentah sebelum dibersihkan. Kolom harga/nominal "
            "(confidential) disembunyikan dari tampilan maupun file unduhan."
        )

        raw_tab1, raw_tab2, raw_tab3 = st.tabs([
            "Katalog Raw",
            "Work Order Raw",
            "Purchase Order Raw"
        ])

        with raw_tab1:
            stock_raw_view = raw_frames["Katalog Sparepart"]
            conf_stock = cleaning_artifacts["confidential_dropped"]["Katalog Sparepart"]
            st.caption(
                f"Jumlah baris awal: {len(stock_raw_view):,}"
                + (
                    f" | Kolom confidential disembunyikan: {', '.join(conf_stock)}"
                    if conf_stock else ""
                )
            )
            st.dataframe(
                stock_raw_view,
                use_container_width=True,
                hide_index=True,
                height=420
            )
            render_csv_download(
                stock_raw_view,
                "Unduh Katalog Sebelum Cleaning (CSV)",
                "katalog_sebelum_cleaning.csv",
                "dl_raw_stock"
            )

        with raw_tab2:
            wo_raw_view = raw_frames["Work Order"]
            st.caption(f"Jumlah baris awal: {len(wo_raw_view):,}")
            st.dataframe(
                wo_raw_view,
                use_container_width=True,
                hide_index=True,
                height=420
            )
            render_csv_download(
                wo_raw_view,
                "Unduh Work Order Sebelum Cleaning (CSV)",
                "wo_sebelum_cleaning.csv",
                "dl_raw_wo"
            )

        with raw_tab3:
            po_raw_view = raw_frames["Purchase Order"]
            st.caption(f"Jumlah baris awal: {len(po_raw_view):,}")
            st.dataframe(
                po_raw_view,
                use_container_width=True,
                hide_index=True,
                height=420
            )
            render_csv_download(
                po_raw_view,
                "Unduh Purchase Order Sebelum Cleaning (CSV)",
                "po_sebelum_cleaning.csv",
                "dl_raw_po"
            )

    # --------------------------------------------------------
    # TAB 4: CLEANING & DATASET BERSIH (UAT-1.3.6, 1.3.7, 1.3.8)
    # --------------------------------------------------------

    with tab_after:

        # --- UAT-1.3.6: Langkah Cleaning Nyata (Step-by-Step) ---
        st.subheader("1. Tahapan Proses Data Cleaning (Step-by-Step)")

        st.write(
            "Setiap langkah pembersihan dijalankan langsung pada data dengan "
            "pencatatan jumlah baris sebelum dan sesudah tahap secara transparan."
        )

        step_tab_cat, step_tab_wo, step_tab_po = st.tabs([
            "Langkah Cleaning Katalog",
            "Langkah Cleaning Work Order",
            "Langkah Cleaning Purchase Order"
        ])

        for tab_obj, ds_name, slug in [
            (step_tab_cat, "Katalog Sparepart", "katalog"),
            (step_tab_wo, "Work Order", "wo"),
            (step_tab_po, "Purchase Order", "po"),
        ]:
            with tab_obj:
                steps_df = cleaning_artifacts["steps"][ds_name]
                st.dataframe(
                    steps_df,
                    use_container_width=True,
                    hide_index=True
                )
                render_csv_download(
                    steps_df,
                    f"Unduh Log Langkah Cleaning {ds_name} (CSV)",
                    f"log_cleaning_{slug}.csv",
                    f"dl_steps_{slug}"
                )

                pn_ex_df = cleaning_artifacts["pn_examples"][ds_name]
                if not pn_ex_df.empty:
                    st.markdown("**Contoh Nyata Normalisasi Part Number**")
                    st.dataframe(
                        pn_ex_df,
                        use_container_width=True,
                        hide_index=True
                    )
                    render_csv_download(
                        pn_ex_df,
                        f"Unduh Contoh Normalisasi Part Number {ds_name} (CSV)",
                        f"contoh_normalisasi_pn_{slug}.csv",
                        f"dl_pn_ex_{slug}"
                    )

        st.divider()

        # --- UAT-1.3.7: Seluruh Baris yang Dihapus & Alasannya ---
        st.subheader("2. Daftar Seluruh Baris yang Dihapus Beserta Alasannya")

        st.caption(
            "Menampilkan seluruh kolom (bukan hanya kolom deskripsi) dari setiap baris "
            "yang dikeluarkan selama proses cleaning beserta kategori dan alasan penghapusannya."
        )

        rem_tab_cat, rem_tab_wo, rem_tab_po = st.tabs([
            f"Dihapus dari Katalog ({len(cleaning_artifacts['removed_rows']['Katalog Sparepart'])})",
            f"Dihapus dari WO ({len(cleaning_artifacts['removed_rows']['Work Order'])})",
            f"Dihapus dari PO ({len(cleaning_artifacts['removed_rows']['Purchase Order'])})"
        ])

        for tab_obj, ds_name, slug in [
            (rem_tab_cat, "Katalog Sparepart", "katalog"),
            (rem_tab_wo, "Work Order", "wo"),
            (rem_tab_po, "Purchase Order", "po"),
        ]:
            with tab_obj:
                rem_df = cleaning_artifacts["removed_rows"][ds_name]
                if not rem_df.empty:
                    st.dataframe(
                        rem_df,
                        use_container_width=True,
                        hide_index=True
                    )
                    render_csv_download(
                        rem_df,
                        f"Unduh Data Dihapus — {ds_name} (CSV)",
                        f"data_dihapus_{slug}.csv",
                        f"dl_removed_{slug}"
                    )
                else:
                    st.success(f"Tidak ada baris yang dihapus pada {ds_name}.")

        st.divider()

        # --- UAT-1.3.8: Dataset Bersih & Unduh Berkas ---
        st.subheader("3. Dataset Setelah Cleaning (0 Missing Value & 0 Duplikat Identik)")

        clean_tab1, clean_tab2, clean_tab3, clean_tab4 = st.tabs([
            "Katalog Bersih",
            "Master Katalog (Unik Part Number)",
            "Work Order Bersih",
            "Purchase Order Bersih"
        ])

        with clean_tab1:
            st.caption(
                f"Jumlah baris: {len(stock):,} | Missing value: 0 | Duplikat identik: 0"
            )
            st.dataframe(
                stock,
                use_container_width=True,
                hide_index=True,
                height=420
            )
            render_csv_download(
                stock,
                "Unduh Katalog Bersih (CSV)",
                "katalog_bersih.csv",
                "dl_clean_stock"
            )

        with clean_tab2:
            st.caption(
                f"Jumlah Part Number unik: {len(catalog):,} (hasil agregasi variasi Brand/Shelf/Stok)"
            )
            st.dataframe(
                catalog,
                use_container_width=True,
                hide_index=True,
                height=420
            )
            render_csv_download(
                catalog,
                "Unduh Master Katalog Teragregasi (CSV)",
                "master_katalog_bersih.csv",
                "dl_clean_catalog_master"
            )

        with clean_tab3:
            st.caption(
                f"Jumlah baris: {len(wo):,} | WO unik: {wo['WORK_ORDER_ID'].nunique():,} | "
                "Missing value: 0 | Duplikat identik: 0"
            )
            st.dataframe(
                wo,
                use_container_width=True,
                hide_index=True,
                height=420
            )
            render_csv_download(
                wo,
                "Unduh Work Order Bersih (CSV)",
                "wo_bersih.csv",
                "dl_clean_wo"
            )

        with clean_tab4:
            st.caption(
                f"Jumlah baris: {len(po):,} | PO unik: {po['PO_ID'].nunique():,} | "
                "Missing value: 0 | Duplikat identik: 0"
            )
            st.dataframe(
                po,
                use_container_width=True,
                hide_index=True,
                height=420
            )
            render_csv_download(
                po,
                "Unduh Purchase Order Bersih (CSV)",
                "po_bersih.csv",
                "dl_clean_po"
            )

        st.success(
            "Data cleaning selesai dengan kondisi 0 missing value dan 0 duplikat identik. "
            "Dataset bersih siap digunakan untuk tahap EDA, Feature Engineering, Clustering, dan Apriori."
        )

    # --------------------------------------------------------
    # TAB 5: PERBANDINGAN VISUAL (UAT-1.3.9)
    # --------------------------------------------------------

    with tab_visual:

        st.subheader("Perbandingan Data Sebelum dan Sesudah Cleaning")

        comparison_records = []
        for name, raw_df in raw_frames.items():
            clean_df = clean_frames[name]
            comparison_records.extend([
                {
                    "Dataset": name,
                    "Tahap": "Sebelum Cleaning",
                    "Jumlah Baris": len(raw_df)
                },
                {
                    "Dataset": name,
                    "Tahap": "Sesudah Cleaning",
                    "Jumlah Baris": len(clean_df)
                }
            ])

        comparison_df = pd.DataFrame(comparison_records)

        fig_rows = px.bar(
            comparison_df,
            x="Dataset",
            y="Jumlah Baris",
            color="Tahap",
            barmode="group",
            text="Jumlah Baris",
            color_discrete_sequence=["#64748b", "#38a3f1"]
        )

        st.plotly_chart(
            style_figure(fig_rows),
            use_container_width=True,
            key="prep_visual_rows"
        )

        st.divider()

        col_vis1, col_vis2 = st.columns(2)

        with col_vis1:
            st.subheader("Perbandingan Missing Value")

            missing_records = []
            for _, row in quality_report.iterrows():
                missing_records.extend([
                    {
                        "Dataset": row["Dataset"],
                        "Tahap": "Sebelum Cleaning",
                        "Jumlah Missing": row["Missing Sebelum Cleaning"]
                    },
                    {
                        "Dataset": row["Dataset"],
                        "Tahap": "Sesudah Cleaning",
                        "Jumlah Missing": row["Missing Setelah Cleaning"]
                    }
                ])

            missing_df = pd.DataFrame(missing_records)

            fig_missing = px.bar(
                missing_df,
                x="Dataset",
                y="Jumlah Missing",
                color="Tahap",
                barmode="group",
                text="Jumlah Missing",
                color_discrete_sequence=["#f59e0b", "#10b981"]
            )

            st.plotly_chart(
                style_figure(fig_missing),
                use_container_width=True,
                key="prep_visual_missing"
            )

        with col_vis2:
            st.subheader("Perbandingan Duplikat Identik")

            dup_records = []
            for _, row in quality_report.iterrows():
                dup_records.extend([
                    {
                        "Dataset": row["Dataset"],
                        "Tahap": "Sebelum Cleaning",
                        "Jumlah Duplikat": row["Duplikat Identik Sebelum"]
                    },
                    {
                        "Dataset": row["Dataset"],
                        "Tahap": "Sesudah Cleaning",
                        "Jumlah Duplikat": row["Duplikat Identik Setelah"]
                    }
                ])

            dup_df = pd.DataFrame(dup_records)

            fig_dup = px.bar(
                dup_df,
                x="Dataset",
                y="Jumlah Duplikat",
                color="Tahap",
                barmode="group",
                text="Jumlah Duplikat",
                color_discrete_sequence=["#ef4444", "#10b981"]
            )

            st.plotly_chart(
                style_figure(fig_dup),
                use_container_width=True,
                key="prep_visual_duplicates"
            )

        st.divider()

        st.subheader("Ringkasan Tabel Audit")

        st.dataframe(
            quality_report,
            use_container_width=True,
            hide_index=True
        )
        render_csv_download(
            quality_report,
            "Unduh Tabel Perbandingan Audit (CSV)",
            "perbandingan_audit_cleaning.csv",
            "dl_visual_quality_report"
        )


elif page == "EDA":

    st.header("Exploratory Data Analysis")

    st.write(
        "Eksplorasi mendalam untuk memahami pola penggunaan sparepart, "
        "distribusi gejala kerusakan, aktivitas Work Order, riwayat "
        "pengadaan, dan kondisi stok."
    )

    render_eda(
        wo,
        po,
        stock,
        catalog,
        key_prefix="eda_page"
    )


elif page == "Feature Engineering":

    st.header("Feature Engineering")

    st.write(
        "Pembentukan fitur dan representasi data sebelum "
        "proses clustering dan association rule mining."
    )

    render_feature_engineering(
        wo,
        po,
        catalog,
        key_prefix="fe_page"
    )


elif page == "Clustering K-Means":

    st.header("Clustering K-Means")

    st.caption("Pengelompokan deskripsi sparepart berdasarkan kemiripan teks.")

    render_clustering_kmeans(
        clustered=clustered,
        cluster_groups=cluster_groups,
        cluster_metrics=cluster_metrics,
        k_experiment_results=k_experiment_results,
        k_table=k_table,
        selected_k=selected_k,
        selection_reason=selection_reason,
        selected_silhouette_cosine=selected_silhouette_cosine,
        selected_silhouette_euclidean=selected_silhouette_euclidean,
        selected_ari_mean=selected_ari_mean,
        selected_singleton_count=selected_singleton_count,
        k_min=k_min,
        k_max=k_max,
        key_prefix="km_page"
    )


elif page == "Association Rule Apriori":

    st.header("Association Rule Apriori")

    st.caption(
        "Pola penggunaan sparepart bersama, hubungan gejala dengan sparepart, "
        "serta perbandingan keselarasan pola Work Order (WO) dan Purchase Order (PO)."
    )

    render_apriori(
        wo=wo,
        po=po,
        catalog=catalog,
        model_results=model_results,
        desc_map=desc_map,
        selected_k=selected_k,
        key_prefix="apriori_page",
    )

elif page == "Request Service":

    st.header("Request Service")

    st.caption("Rekomendasi sparepart untuk teknisi, ketersediaan stok, dan riwayat pengadaan.")

    tab_0, tab_1, tab_2 = st.tabs([
        "Rekomendasi Servis",
        "Ketersediaan Stok",
        "Integrasi Data PO",
    ])

    with tab_0:

        st.subheader("Request Service")

        st.write(
            "Masukkan gejala kerusakan, sparepart utama, atau keduanya. "
            "Analisis gejala dan analisis sparepart dijalankan terpisah. "
            "Hanya sparepart berstatus READY dengan Lift > 1 yang "
            "direkomendasikan."
        )

        symptom_values = (
            wo["SYMPTOM"]
            .dropna()
            .astype(str)
            .str.strip()
            .unique()
            .tolist()
        )

        symptoms = [
            value for value in symptom_values
            if value.lower() not in UNKNOWN_LABELS
        ]

        symptoms = ["Tidak dipilih"] + sorted(symptoms)

        parts = sorted(
            catalog["PART_NUMBER"]
            .dropna()
            .astype(str)
            .str.strip()
            .unique()
            .tolist()
        )

        parts = ["Tidak dipilih"] + parts

        CANDIDATE_COLUMNS = [
            "Part Number",
            "Deskripsi",
            "Brand",
            "Confidence (%)",
            "Lift",
            "Support (%)",
            "Stok Terakhir",
            "Status Stok",
            "Metode Analisis"
        ]

        def show_rows(rows, columns=None):

            if not rows:
                return

            frame = pd.DataFrame(rows)

            if columns:
                frame = frame[
                    [c for c in columns if c in frame.columns]
                ]

            st.dataframe(
                frame,
                use_container_width=True,
                hide_index=True
            )

        def render_symptom_analysis(analysis):

            st.subheader("Berdasarkan Gejala")

            st.caption(f"Gejala: {analysis['symptom']}")

            primary = analysis.get("primary_part")

            if primary is None:

                st.info(
                    "Belum ada sparepart berstatus READY dengan Lift > 1 "
                    "untuk gejala ini."
                )

                return

            c1, c2 = st.columns(2)

            c1.metric("Sparepart Utama", str(primary["Part Number"]))

            c2.metric("Nama Sparepart", str(primary["Deskripsi"]))

            st.caption(
                f"Stok: {primary['Stok Terakhir']} | "
                f"Status: {primary['Status Stok']} | "
                f"Metode: {primary['Metode Analisis']}"
            )

            st.markdown("**Kandidat sparepart**")

            show_rows(analysis["candidate_parts"], CANDIDATE_COLUMNS)

            st.markdown("**Bundling: sparepart pendukung kandidat utama**")

            if analysis["supporting_parts"]:

                show_rows(analysis["supporting_parts"], CANDIDATE_COLUMNS)

            else:

                st.info(
                    "Belum ada bundling valid (Lift > 1, stok READY) "
                    "untuk kandidat utama."
                )

        def render_part_analysis(analysis):

            info = analysis["main_part_info"]

            st.subheader("Berdasarkan Sparepart")

            c1, c2, c3 = st.columns(3)

            c1.metric("Sparepart", str(info["Part Number"]))

            c2.metric("Nama Sparepart", str(info["Deskripsi"]))

            c3.metric("Stok Terakhir", f"{info['Stok Terakhir']:,}")

            st.caption(
                f"Brand: {info['Brand']} | Shelf: {info['Shelf']} | "
                f"Status stok: {info['Status Stok']} | "
                f"Status PO terakhir: {info['Status PO Terakhir']}"
            )

            if str(info["Status Stok"]).strip().upper() != "READY":

                st.warning(
                    "Sparepart yang dipilih tidak berstatus READY."
                )

            st.markdown("**Bundling: sparepart yang biasa dipasangkan**")

            if analysis["supporting_parts"]:

                show_rows(analysis["supporting_parts"], CANDIDATE_COLUMNS)

            else:

                st.info(
                    "Belum ada bundling valid (Lift > 1, stok READY) "
                    "untuk sparepart ini."
                )

            st.markdown("**Gejala yang pernah tercatat pada Work Order**")

            symptoms_found = analysis["associated_symptoms"]

            if symptoms_found:

                top = symptoms_found[0]

                st.success(
                    f"Sparepart ini paling sering dipakai untuk "
                    f"**{top['Gejala Kerusakan']}** "
                    f"({top['Jumlah Work Order']} Work Order)."
                )

                show_rows(
                    symptoms_found,
                    [
                        "Gejala Kerusakan",
                        "Jumlah Work Order",
                        "Confidence (%)",
                        "Support (%)",
                        "Lift",
                        "Metode Analisis"
                    ]
                )

            else:

                st.info(
                    "Sparepart ini belum pernah tercatat pada Work Order."
                )

        with st.form("request_service_form", clear_on_submit=False):

            st.subheader("Input Kebutuhan Servis")

            st.caption(
                "Kedua input bersifat opsional. Cukup isi salah satu "
                "untuk menjalankan pencarian rekomendasi."
            )

            selected_symptom = st.selectbox(
                "Gejala Kerusakan",
                symptoms,
                key="request_symptom"
            )

            selected_part = st.selectbox(
                "Sparepart Utama",
                parts,
                format_func=lambda part: (
                    "Tidak dipilih"
                    if part == "Tidak dipilih"
                    else format_part_label(part, desc_map)
                ),
                key="request_main_part"
            )

            submitted = st.form_submit_button(
                "Tampilkan Rekomendasi",
                use_container_width=True,
                type="primary"
            )

        if submitted:

            normalized_part = (
                None if selected_part == "Tidak dipilih"
                else selected_part
            )

            normalized_symptom = (
                None if selected_symptom == "Tidak dipilih"
                else selected_symptom
            )

            if normalized_part is None and normalized_symptom is None:

                st.session_state.pop("tbs_request", None)

                st.warning(
                    "Pilih minimal satu input: gejala kerusakan "
                    "atau sparepart utama."
                )

            else:

                try:

                    st.session_state["tbs_request"] = (
                        build_request_recommendations(
                            normalized_part,
                            normalized_symptom,
                            model_results,
                            catalog,
                            wo
                        )
                    )

                except Exception as error:

                    st.session_state.pop("tbs_request", None)

                    st.error("Rekomendasi gagal diproses.")

                    st.exception(error)

        if "tbs_request" in st.session_state:

            request_data = st.session_state["tbs_request"]

            symptom_analysis = request_data.get("symptom_analysis")

            part_analysis = request_data.get("part_analysis")

            relationship = request_data.get("relationship")

            st.divider()

            st.subheader("Hasil Analisis")

            st.info(
                "Hanya sparepart berstatus **READY** dengan **Lift > 1** "
                "yang ditampilkan sebagai rekomendasi."
            )

            if relationship is not None:

                both = relationship["both_work_orders"]

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("WO dengan gejala + sparepart", both)

                c2.metric("WO dengan sparepart", relationship["part_work_orders"])

                c3.metric("WO dengan gejala", relationship["symptom_work_orders"])

                c4.metric(
                    "Porsi WO sparepart",
                    f"{relationship['share_of_part_work_orders_pct']}%"
                )

                if both > 0:

                    st.success(
                        "Gejala dan sparepart pernah tercatat pada Work Order "
                        "yang sama. Ini bukan konfirmasi kompatibilitas teknis."
                    )

                else:

                    st.warning(
                        "Gejala dan sparepart yang dipilih tidak pernah "
                        "tercatat bersamaan pada Work Order. Berikut "
                        "penjelasan agar tidak salah mengambil barang: kiri "
                        "adalah yang seharusnya ditarik untuk gejala, kanan "
                        "adalah untuk apa sparepart tersebut biasanya dipakai."
                    )

            if symptom_analysis and part_analysis:

                left, right = st.columns(2)

                with left:
                    render_symptom_analysis(symptom_analysis)

                with right:
                    render_part_analysis(part_analysis)

            elif symptom_analysis:

                render_symptom_analysis(symptom_analysis)

            elif part_analysis:

                render_part_analysis(part_analysis)

            st.divider()

            st.subheader("Pesan ke Admin")

            whatsapp_text = _build_whatsapp_message(request_data)

            admin_number = _get_admin_whatsapp_number()

            if admin_number:

                whatsapp_url = (
                    "https://api.whatsapp.com/send"
                    f"?phone={admin_number}&text={quote(whatsapp_text)}"
                )

            else:

                whatsapp_url = (
                    "https://api.whatsapp.com/send"
                    f"?text={quote(whatsapp_text)}"
                )

            st.link_button(
                "📲 Pesan ke Admin via WhatsApp",
                whatsapp_url,
                use_container_width=True
            )

            if not admin_number:

                st.caption(
                    "Nomor admin belum diatur. Isi TBS_ADMIN_WA_NUMBER di "
                    "secrets atau environment variable agar pesan langsung "
                    "terkirim ke admin. Tanpa itu, WhatsApp akan meminta "
                    "memilih kontak."
                )

            with st.expander("Lihat teks pesan"):

                st.code(whatsapp_text, language=None)

            st.warning(
                "Rekomendasi adalah pola historis, bukan jaminan "
                "kompatibilitas teknis. Verifikasi teknisi tetap diperlukan."
            )

    with tab_1:

        st.subheader("Informasi Ketersediaan Stok Katalog")

        st.write(
            "Menyajikan kondisi ketersediaan stok katalog (READY / REORDER REQUIRED). "
            "Status pada katalog merupakan snapshot data dan tetap perlu dikonfirmasi."
        )

        reorder_catalog = catalog[
            catalog["REMARK"].fillna("").astype(str).str.upper()
            .eq("REORDER REQUIRED")
        ].copy()

        ready_catalog = catalog[
            catalog["REMARK"].fillna("").astype(str).str.upper()
            .eq("READY")
        ].copy()

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Unique Part Number",
            f"{catalog['PART_NUMBER'].nunique():,}"
        )

        c2.metric(
            "Sparepart READY",
            f"{len(ready_catalog):,}"
        )

        c3.metric(
            "Sparepart Reorder Required",
            f"{len(reorder_catalog):,}"
        )

        st.divider()

        st.subheader("Distribusi Kondisi Stok")

        stock_status = (
            catalog["REMARK"].fillna("Tidak diketahui")
            .value_counts()
            .rename_axis("Status Stok")
            .reset_index(name="Jumlah Part Number")
        )

        if not stock_status.empty:

            fig = px.bar(
                stock_status,
                x="Status Stok",
                y="Jumlah Part Number",
                text="Jumlah Part Number",
                color="Status Stok"
            )

            st.plotly_chart(
                style_figure(fig),
                use_container_width=True,
                key="procurement_stock_status"
            )

        st.divider()

        st.subheader("Filter Katalog dan Ketersediaan")

        filter_col1, filter_col2 = st.columns(2)

        stock_status_options = ["Semua"] + sorted(
            catalog["REMARK"].dropna().astype(str).unique().tolist()
        )

        with filter_col1:

            selected_stock_status = st.selectbox(
                "Status Stok",
                stock_status_options,
                key="procurement_filter_stock"
            )

        with filter_col2:

            keyword = st.text_input(
                "Cari Part Number atau Deskripsi",
                key="procurement_keyword"
            )

        catalog_filtered = catalog.copy()

        if selected_stock_status != "Semua":

            catalog_filtered = catalog_filtered[
                catalog_filtered["REMARK"].astype(str).eq(selected_stock_status)
            ]

        if keyword.strip():

            search_mask = (
                catalog_filtered["PART_NUMBER"].astype(str).str.contains(
                    keyword.strip(), case=False, na=False
                )
                | catalog_filtered["DESCRIPTION"].astype(str).str.contains(
                    keyword.strip(), case=False, na=False
                )
            )

            catalog_filtered = catalog_filtered[search_mask]

        catalog_columns = [
            column for column in [
                "PART_NUMBER",
                "DESCRIPTION",
                "BRAND",
                "SHELF",
                "FIRST_STOCK",
                "WORK_IN",
                "DROP_OUT",
                "LAST_STOCK",
                "REMARK",
                "LATEST_PO_ID",
                "LATEST_PO_DATE",
                "LATEST_SUPPLIER",
                "LATEST_PO_STATUS"
            ]
            if column in catalog_filtered.columns
        ]

        st.caption(
            f"Menampilkan {len(catalog_filtered):,} dari {len(catalog):,} Part Number."
        )

        st.dataframe(
            catalog_filtered[catalog_columns],
            use_container_width=True,
            hide_index=True,
            height=420
        )

        render_csv_download(
            catalog_filtered[catalog_columns],
            "Unduh Data Katalog & Ketersediaan (CSV)",
            "request_katalog_ketersediaan.csv",
            "procurement_dl_catalog"
        )

        if not reorder_catalog.empty:

            st.warning(
                "Periksa sparepart berstatus REORDER REQUIRED sebelum "
                "menentukan kebutuhan pembelian."
            )

    with tab_2:

        st.subheader("Integrasi Data Purchase Order (PO)")

        st.write(
            "Menyajikan riwayat pengadaan sparepart (Received, Pending, dan Partial) "
            "berdasarkan data Purchase Order sebagai konteks tambahan."
        )

        pending_catalog = catalog[
            catalog["LATEST_PO_STATUS"].fillna("").astype(str).str.upper()
            .isin(["PENDING", "PARTIAL"])
        ].copy()

        received_po = po[
            po["STATUS"].fillna("").astype(str).str.upper()
            .eq("RECEIVED")
        ].copy()

        p1, p2, p3 = st.columns(3)

        p1.metric(
            "Total Purchase Order",
            f"{po['PO_ID'].nunique():,}"
        )

        p2.metric(
            "Baris PO Received",
            f"{len(received_po):,}"
        )

        p3.metric(
            "Part dengan PO Pending / Partial",
            f"{len(pending_catalog):,}"
        )

        st.divider()

        st.subheader("Status Purchase Order")

        po_status = (
            po["STATUS"].fillna("Tidak diketahui")
            .value_counts()
            .rename_axis("Status PO")
            .reset_index(name="Jumlah Transaksi")
        )

        if not po_status.empty:

            fig = px.pie(
                po_status,
                names="Status PO",
                values="Jumlah Transaksi",
                hole=0.55
            )

            st.plotly_chart(
                style_figure(fig),
                use_container_width=True,
                key="procurement_po_status"
            )

        st.divider()

        st.subheader("Riwayat Purchase Order")

        po_filter_options = ["Semua"] + sorted(
            po["STATUS"].dropna().astype(str).unique().tolist()
        )

        selected_po_status = st.selectbox(
            "Filter Status Pengadaan",
            po_filter_options,
            key="procurement_filter_po"
        )

        po_filtered = po.copy()

        if selected_po_status != "Semua":

            po_filtered = po_filtered[
                po_filtered["STATUS"].astype(str).eq(selected_po_status)
            ]

        po_columns = [
            column for column in [
                "PO_ID",
                "PO_DATE",
                "SUPPLIER",
                "PART_NUMBER",
                "DESCRIPTION",
                "QTY_ORDERED",
                "STATUS"
            ]
            if column in po_filtered.columns
        ]

        st.caption(
            f"Menampilkan {len(po_filtered):,} baris transaksi Purchase Order."
        )

        st.dataframe(
            po_filtered[po_columns],
            use_container_width=True,
            hide_index=True,
            height=420
        )

        render_csv_download(
            po_filtered[po_columns],
            "Unduh Riwayat Purchase Order (CSV)",
            "request_riwayat_po.csv",
            "procurement_dl_po"
        )

elif page == "Laporan & Evaluasi Model":

    st.header("Laporan & Evaluasi Model")

    st.caption("Evaluasi K-Means dan Apriori, kualitas model, serta batasan kompatibilitas.")

    tab_0, tab_1, tab_2 = st.tabs([
        "Model Evaluasi",
        "Akurasi Model",
        "Kompatibilitas",
    ])

    with tab_0:

        st.subheader("Model Evaluasi")

        st.write(
            "Evaluasi K-Means mencakup Silhouette Cosine dan Euclidean, "
            "Inertia, distribusi ukuran cluster, singleton, serta stabilitas "
            "ARI antar-random seed. Evaluasi Apriori tetap menggunakan "
            "Support, Confidence, dan Lift."
        )

        score_cosine = cluster_metrics.get(
            "silhouette_score_cosine",
            cluster_metrics.get("silhouette_score")
        )

        score_euclidean = cluster_metrics.get(
            "silhouette_score_euclidean"
        )

        inertia_value = cluster_metrics.get("inertia")

        c1, c2, c3 = st.columns(3)

        c1.metric("K Operasional", f"{selected_k}")

        c2.metric(
            "Silhouette Score",
            f"{score_cosine:.4f}"
            if score_cosine is not None
            else "Tidak tersedia"
        )

        c3.metric(
            "Inertia",
            f"{inertia_value:,.4f}"
            if inertia_value is not None
            else "Tidak tersedia"
        )

        c5, c6, c7 = st.columns(3)

        c5.metric(
            "Rata-rata ARI (5 seed)",
            f"{selected_ari_mean:.4f}"
            if selected_ari_mean is not None
            else "Tidak tersedia"
        )

        c6.metric(
            "Std ARI (5 seed)",
            f"{selected_ari_std:.4f}"
            if selected_ari_std is not None
            else "Tidak tersedia"
        )

        c7.metric(
            "Jumlah Singleton",
            f"{selected_singleton_count:,}"
        )

        st.info(selection_reason)

        st.warning(
            "ARI pada evaluasi ini membandingkan konsistensi hasil clustering "
            "antar-random seed. ARI bukan accuracy dan tidak menunjukkan "
            "kesesuaian dengan label kebenaran karena dataset tidak memiliki "
            "ground truth cluster."
        )

        st.divider()
        st.subheader(f"Perbandingan Kandidat K={k_min} sampai K={k_max}")

        if not k_table.empty:

            st.dataframe(
                k_table,
                use_container_width=True,
                hide_index=True
            )

            cosine_column = (
                "Rata-rata Silhouette Cosine (5 seed)"
                if "Rata-rata Silhouette Cosine (5 seed)" in k_table.columns
                else "Silhouette Cosine"
            )

            euclidean_column = (
                "Rata-rata Silhouette Euclidean (5 seed)"
                if "Rata-rata Silhouette Euclidean (5 seed)" in k_table.columns
                else "Silhouette Euclidean"
            )

            inertia_column = (
                "Rata-rata Inertia (5 seed)"
                if "Rata-rata Inertia (5 seed)" in k_table.columns
                else "Inertia"
            )

            ari_column = (
                "Rata-rata ARI (5 seed)"
                if "Rata-rata ARI (5 seed)" in k_table.columns
                else None
            )

            plot_specs = [
                (
                    cosine_column,
                    "Silhouette Score pada Setiap Kandidat K",
                    "evaluation_silhouette_cosine_by_k"
                ),
                (
                    inertia_column,
                    "Inertia pada Setiap Kandidat K",
                    "evaluation_inertia_by_k"
                ),
            ]

            for column_name, chart_title, chart_key in plot_specs:

                if column_name in k_table.columns:

                    valid_plot = k_table.dropna(
                        subset=[column_name]
                    )

                    if not valid_plot.empty:

                        fig = px.line(
                            valid_plot,
                            x="Jumlah Cluster (K)",
                            y=column_name,
                            markers=True,
                            title=chart_title
                        )

                        st.plotly_chart(
                            style_figure(fig),
                            use_container_width=True,
                            key=chart_key
                        )

            if ari_column is not None:

                valid_ari = k_table.dropna(
                    subset=[ari_column]
                )

                if not valid_ari.empty:

                    fig = px.line(
                        valid_ari,
                        x="Jumlah Cluster (K)",
                        y=ari_column,
                        markers=True,
                        title="Stabilitas Cluster berdasarkan Adjusted Rand Index"
                    )

                    st.plotly_chart(
                        style_figure(fig),
                        use_container_width=True,
                        key="evaluation_ari_by_k"
                    )

        else:

            st.warning("Tabel eksperimen K-Means belum tersedia.")

        st.divider()
        st.subheader("Evaluasi Association Rule Mining")

        rule_summary = pd.DataFrame([
            {
                "Jenis Rule": "Antarsparepart",
                "Jumlah Rule": len(part_rules),
                "Rata-rata Support (%)": (
                    round(part_rules["support"].mean() * 100, 2)
                    if not part_rules.empty else 0
                ),
                "Rata-rata Confidence (%)": (
                    round(part_rules["confidence"].mean() * 100, 2)
                    if not part_rules.empty else 0
                ),
                "Rata-rata Lift": (
                    round(part_rules["lift"].mean(), 4)
                    if not part_rules.empty else 0
                )
            },
            {
                "Jenis Rule": "Gejala ke Sparepart",
                "Jumlah Rule": len(symptom_rules),
                "Rata-rata Support (%)": (
                    round(symptom_rules["support"].mean() * 100, 2)
                    if not symptom_rules.empty else 0
                ),
                "Rata-rata Confidence (%)": (
                    round(symptom_rules["confidence"].mean() * 100, 2)
                    if not symptom_rules.empty else 0
                ),
                "Rata-rata Lift": (
                    round(symptom_rules["lift"].mean(), 4)
                    if not symptom_rules.empty else 0
                )
            }
        ])

        st.dataframe(
            rule_summary,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Support menunjukkan proporsi transaksi yang memuat pola. "
            "Confidence menunjukkan kekuatan aturan bersyarat, sedangkan "
            "Lift membandingkan kemunculan konsekuen dengan frekuensi "
            "dasarnya. Lift > 1 menunjukkan asosiasi positif."
        )

        st.divider()
        st.subheader("Catatan Interpretasi")

        st.warning(
            "Cluster K-Means menunjukkan kemiripan deskripsi teks, bukan "
            "kesamaan spesifikasi atau kompatibilitas teknis sparepart. "
            "Hasil tetap perlu ditinjau oleh teknisi."
        )

    with tab_1:

        st.subheader("Akurasi dan Kualitas Model")

        st.write(
            "Halaman ini merangkum ukuran kualitas model yang tersedia "
            "berdasarkan karakteristik metode dan data yang digunakan."
        )

        st.warning(
        "K-Means merupakan metode unsupervised learning dan dataset "
        "tidak menyediakan label cluster acuan (ground truth). Karena itu, "
        "accuracy dalam bentuk persentase benar/salah tidak dapat dihitung "
        "secara valid. Kualitas clustering ditinjau menggunakan Silhouette "
        "Score, Inertia, distribusi cluster, dan stabilitas ARI antar-seed."
        )

        score = cluster_metrics.get(
            "silhouette_score_cosine",
            cluster_metrics.get("silhouette_score")
        )

        score_euclidean = cluster_metrics.get(
            "silhouette_score_euclidean"
        )

        inertia_value = cluster_metrics.get("inertia")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Silhouette Score",
            f"{score:.4f}" if score is not None else "Tidak tersedia"
        )

        c2.metric(
            "Inertia",
            f"{inertia_value:,.4f}"
            if inertia_value is not None else "Tidak tersedia"
        )

        c3.metric(
            "Jumlah Cluster",
            safe_int(cluster_metrics.get("n_clusters_found", 0))
        )

        st.metric(
            "Stabilitas ARI (rata-rata 5 seed)",
            f"{selected_ari_mean:.4f}"
            if selected_ari_mean is not None
            else "Tidak tersedia"
        )

        st.caption(
            "ARI mengukur kesesuaian pengelompokan antar-random seed, "
            "bukan accuracy terhadap label ground truth."
        )

        if score is not None:

            if score >= 0.50:
                st.success(
                    "Silhouette Score menunjukkan pemisahan cluster relatif kuat. "
                    "Tetap lakukan pemeriksaan deskripsi dan validasi teknis."
                )
            elif score >= 0.25:
                st.info(
                    "Silhouette Score menunjukkan pemisahan cluster yang masih "
                    "moderat atau lemah. Hasil perlu ditinjau lebih lanjut."
                )
            else:
                st.warning(
                    "Silhouette Score rendah. Struktur cluster belum terpisah "
                    "dengan baik sehingga hasil tidak boleh dianggap sebagai "
                    "kelompok sparepart yang pasti mirip."
                )
        else:

            st.warning(
                "Silhouette Score tidak dapat dihitung pada konfigurasi data "
                "saat ini. Periksa jumlah deskripsi unik dan cluster yang terbentuk."
            )

        st.divider()
        st.subheader("Kualitas Association Rule")

        tab_part, tab_symptom = st.tabs([
            "Rule Antarsparepart",
            "Rule Gejala ke Sparepart"
        ])

        with tab_part:

            if not part_rules.empty:

                st.dataframe(
                    make_rules_display(part_rules, desc_map),
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info("Belum ada rule antarsparepart yang memenuhi parameter.")

        with tab_symptom:

            if not symptom_rules.empty:

                st.dataframe(
                    make_rules_display(symptom_rules, desc_map),
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info("Belum ada rule gejala menuju sparepart yang memenuhi parameter.")

        st.divider()
        st.subheader("Batasan Evaluasi")

        limitations = pd.DataFrame([
            {
                "Metode": "K-Means",
                "Ukuran yang digunakan": "Silhouette Score dan Inertia",
                "Tidak dapat disimpulkan": "Accuracy klasifikasi tanpa ground truth"
            },
            {
                "Metode": "Apriori",
                "Ukuran yang digunakan": "Support, Confidence, dan Lift",
                "Tidak dapat disimpulkan": "Akurasi prediksi tanpa data uji berlabel"
            }
        ])

        st.dataframe(
            limitations,
            use_container_width=True,
            hide_index=True
        )

    with tab_2:

        st.subheader("Analisis Kompatibilitas Sparepart")

        st.write(
            "Pemeriksaan hubungan sparepart berdasarkan "
            "kemiripan deskripsi dan pola penggunaan historis."
        )

        st.warning(
            "Penting: dataset belum memiliki master data "
            "kompatibilitas resmi. Karena itu, sistem tidak "
            "menetapkan status FIT atau NOT FIT secara otomatis."
        )

        st.subheader("1. Kemiripan Deskripsi")

        st.write(
            "K-Means membagi deskripsi sparepart ke dalam cluster "
            "berdasarkan fitur teks. Anggota cluster merupakan "
            "kandidat untuk ditinjau, bukan bukti kompatibilitas."
        )

        if not cluster_groups.empty:

            st.dataframe(
                cluster_groups,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "Belum tersedia kelompok kemiripan."
            )

        st.divider()

        st.subheader("2. Hubungan Penggunaan pada Work Order")

        if not part_rules.empty:

            compatibility_display = part_rules.copy()

            compatibility_display["Pasangan Sparepart"] = (
                compatibility_display.apply(
                    lambda row: (
                        format_part_label(
                            row["PART_NUMBER"],
                            desc_map
                        )
                        + " + "
                        + format_part_label(
                            row["RECOMMENDED_PART"],
                            desc_map
                        )
                    ),
                    axis=1
                )
            )

            display_columns = [
                "Pasangan Sparepart",
                "support",
                "confidence",
                "lift",
                "PO_PAIR_COUNT",
                "PO_ALIGNMENT"
            ]

            compatibility_display = (
                compatibility_display[display_columns]
                .rename(columns={
                    "support": "Support WO",
                    "confidence": "Confidence WO",
                    "lift": "Lift",
                    "PO_PAIR_COUNT": "Jumlah Pasangan PO",
                    "PO_ALIGNMENT": "Status Kemunculan PO"
                })
            )

            compatibility_display["Support WO"] = (
                compatibility_display["Support WO"] * 100
            ).round(2)

            compatibility_display["Confidence WO"] = (
                compatibility_display["Confidence WO"] * 100
            ).round(2)

            compatibility_display["Lift"] = (
                compatibility_display["Lift"].round(3)
            )

            st.dataframe(
                compatibility_display,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "Belum tersedia pola asosiasi antarsparepart."
            )

        st.divider()

        st.subheader("3. Batasan Pemeriksaan Kompatibilitas")

        limitations = pd.DataFrame([
            {
                "Aspek": "Kemiripan deskripsi",
                "Informasi yang tersedia":
                    "Kemiripan teks antarsparepart",
                "Kesimpulan":
                    "Kandidat kemiripan, bukan kompatibilitas teknis"
            },
            {
                "Aspek": "Riwayat Work Order",
                "Informasi yang tersedia":
                    "Sparepart yang digunakan bersama",
                "Kesimpulan":
                    "Hubungan historis penggunaan"
            },
            {
                "Aspek": "Purchase Order",
                "Informasi yang tersedia":
                    "Pasangan sparepart dalam pengadaan",
                "Kesimpulan":
                    "Riwayat pengadaan, bukan bukti kesesuaian"
            },
            {
                "Aspek": "Spesifikasi teknis",
                "Informasi yang tersedia":
                    "Belum tersedia master spesifikasi teknis",
                "Kesimpulan":
                    "Perlu verifikasi teknisi atau referensi OEM"
            }
        ])

        st.dataframe(
            limitations,
            use_container_width=True,
            hide_index=True
        )