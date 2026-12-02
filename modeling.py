import numpy as np
import pandas as pd
from itertools import combinations

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    davies_bouldin_score,
    adjusted_rand_score,
)

# ============================================================
# 1. DEFAULT PARAMETERS
# ============================================================

DEFAULT_N_CLUSTERS = 10
DEFAULT_K_CANDIDATES = list(range(2, 8))
DEFAULT_RANDOM_STATE = 42
DEFAULT_N_INIT = 20
DEFAULT_STABILITY_RUNS = 5
STABILITY_THRESHOLD = 0.80

DEFAULT_MIN_SUPPORT = 0.05
DEFAULT_MIN_CONFIDENCE = 0.60
DEFAULT_MIN_LIFT = 1.0

UNKNOWN_VALUES = {"", "nan", "none", "null", "n/a", "na"}

# Alias normalisasi deskripsi.
# DESCRIPTION asli tidak diubah; alias hanya dipakai untuk clustering.
DESCRIPTION_ALIASES = {
    "niplle": "nipple",
    "thust washer": "thrust washer",
    "scaper ring": "scraper ring",
    "slevee": "sleeve",
    "guide slevee": "guide sleeve",
    "creankshaf seal rear": "crankshaft seal rear",
    "oil dipstik": "oil dipstick",
    "steal disc": "steel disc",
    "hyd. cluth": "hyd. clutch",
}


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def clean_text(value):
    """Membersihkan teks tanpa menghilangkan informasi penting."""
    if pd.isna(value):
        return ""

    value = " ".join(str(value).strip().split())

    if value.lower() in UNKNOWN_VALUES:
        return ""

    return value


def normalize_description(value):
    """Normalisasi deskripsi tanpa mengubah teks sumber."""
    normalized = clean_text(value).casefold()

    if not normalized:
        return ""

    return DESCRIPTION_ALIASES.get(normalized, normalized)


def build_character_tfidf(texts):
    """
    Membentuk matriks Character TF-IDF.

    Representasi yang sama dipakai oleh model utama,
    evaluasi stabilitas, dan eksperimen pemilihan K.
    """
    cleaned_texts = [
        clean_text(text).casefold()
        for text in texts
        if clean_text(text)
    ]

    if not cleaned_texts:
        raise ValueError("Tidak ada deskripsi valid untuk membentuk TF-IDF.")

    vectorizer_configs = [
        {
            "analyzer": "char_wb",
            "ngram_range": (2, 5),
            "label": "Character TF-IDF char_wb (2-5)"
        },
        {
            "analyzer": "char",
            "ngram_range": (1, 3),
            "label": "Character TF-IDF char (1-3)"
        }
    ]

    errors = []

    for config in vectorizer_configs:
        try:
            vectorizer = TfidfVectorizer(
                analyzer=config["analyzer"],
                ngram_range=config["ngram_range"],
                sublinear_tf=True,
                lowercase=True
            )

            matrix = vectorizer.fit_transform(cleaned_texts)

            if matrix.shape[1] > 0:
                return matrix, config["label"], vectorizer

        except ValueError as error:
            errors.append(str(error))

    raise ValueError(
        "Matriks Character TF-IDF tidak dapat dibentuk. "
        "Periksa isi deskripsi sparepart. " + " | ".join(errors)
    )


def validate_columns(df, required, source):
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Kolom {sorted(missing)} tidak ditemukan "
            f"pada dataset {source}."
        )


def get_single_item(itemset):
    if len(itemset) != 1:
        return None

    return next(iter(itemset))


def empty_po_patterns():
    return pd.DataFrame(columns=[
        "PART_A", "PART_B", "PO_PAIR_COUNT", "PO_PAIR_SUPPORT"
    ])


def empty_procurement():
    return pd.DataFrame(columns=[
        "PART_NUMBER", "LATEST_PO_ID", "LATEST_PO_DATE",
        "LATEST_SUPPLIER", "LATEST_PO_STATUS"
    ])


# ============================================================
# 3. K-MEANS CLUSTERING
# ============================================================

def fit_kmeans(
    X,
    n_clusters,
    random_state=DEFAULT_RANDOM_STATE,
    n_init=DEFAULT_N_INIT
):
    """Menjalankan K-Means pada matriks TF-IDF sparse."""
    model = KMeans(
        n_clusters=int(n_clusters),
        init="k-means++",
        n_init=int(n_init),
        random_state=int(random_state),
        algorithm="lloyd"
    )

    labels = model.fit_predict(X)

    return model, labels


def _safe_silhouette(X, labels, metric):
    """Silhouette aman: None jika tidak dapat dihitung."""
    unique_labels = np.unique(labels)

    if not 1 < len(unique_labels) < len(labels):
        return None

    try:
        return float(silhouette_score(X, labels, metric=metric))
    except (ValueError, FloatingPointError):
        return None

def _safe_davies_bouldin(X, labels):
    """Davies-Bouldin Index aman: None jika tidak dapat dihitung."""
    unique_labels = np.unique(labels)

    if not 1 < len(unique_labels) < len(labels):
        return None

    try:
        X_dense = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        return float(davies_bouldin_score(X_dense, labels))
    except (ValueError, FloatingPointError):
        return None


def _prepare_descriptions(catalog):
    """
    Menyiapkan deskripsi untuk clustering.

    Mengembalikan:
    - valid          : baris katalog dengan deskripsi.
    - missing_desc   : baris katalog tanpa deskripsi.
    - desc           : satu baris per deskripsi ternormalisasi.
    - alias_info     : ringkasan pemakaian alias.
    """
    validate_columns(
        catalog,
        {"PART_NUMBER", "DESCRIPTION"},
        "Katalog Sparepart"
    )

    data = catalog.copy()
    data["PART_NUMBER"] = data["PART_NUMBER"].apply(clean_text)
    data["DESCRIPTION"] = data["DESCRIPTION"].apply(clean_text)

    data = data[data["PART_NUMBER"].ne("")].copy()

    valid = data[data["DESCRIPTION"].ne("")].copy()
    missing_desc = data[data["DESCRIPTION"].eq("")].copy()

    base_normalized = valid["DESCRIPTION"].apply(
        lambda value: clean_text(value).casefold()
    )

    valid["NORMALIZED_DESCRIPTION"] = valid["DESCRIPTION"].apply(
        normalize_description
    )

    alias_info = {
        "unique_descriptions_before_alias": int(base_normalized.nunique()),
        "alias_descriptions_used": sorted(
            set(base_normalized).intersection(DESCRIPTION_ALIASES.keys())
        ),
        "alias_part_number_rows": int(
            base_normalized.isin(DESCRIPTION_ALIASES.keys()).sum()
        )
    }

    if valid.empty:
        desc = pd.DataFrame(columns=[
            "NORMALIZED_DESCRIPTION", "DESCRIPTION",
            "PART_NUMBER_COUNT", "PART_NUMBERS"
        ])
    else:
        desc = (
            valid.groupby("NORMALIZED_DESCRIPTION", as_index=False)
            .agg(
                DESCRIPTION=("DESCRIPTION", "first"),
                PART_NUMBER_COUNT=("PART_NUMBER", "nunique"),
                PART_NUMBERS=(
                    "PART_NUMBER",
                    lambda values: " / ".join(sorted(set(values)))
                )
            )
        )

    return valid, missing_desc, desc, alias_info


# ============================================================
# 4. CLUSTERING MODEL
# ============================================================

def run_clustering(
    catalog,
    n_clusters=DEFAULT_N_CLUSTERS,
    random_state=DEFAULT_RANDOM_STATE,
    n_init=DEFAULT_N_INIT
):
    """
    Mengelompokkan deskripsi sparepart menggunakan K-Means.

    Tahapan:
    1. Validasi Part Number dan Description.
    2. Normalisasi deskripsi.
    3. Menggabungkan deskripsi yang identik.
    4. Membentuk fitur Character TF-IDF.
    5. Menjalankan K-Means.
    6. Menghitung Inertia dan Silhouette.
    7. Memetakan hasil cluster kembali ke Part Number.

    Cluster adalah kelompok kemiripan teks,
    bukan bukti kompatibilitas teknis sparepart.

    Return: (clustered, cluster_summary, cluster_metrics)
    """
    try:
        requested_k = int(n_clusters)
    except (TypeError, ValueError):
        raise ValueError("Jumlah cluster (K) harus berupa bilangan bulat.")

    if requested_k < 2:
        raise ValueError("Jumlah cluster (K) minimal 2.")

    if int(n_init) < 1:
        raise ValueError("n_init minimal 1.")

    valid, missing_desc, desc, alias_info = _prepare_descriptions(catalog)

    n_descriptions = len(desc)

    if n_descriptions <= requested_k:
        raise ValueError(
            f"K={requested_k} harus lebih kecil dari jumlah "
            f"deskripsi unik ({n_descriptions}) agar "
            "Silhouette dapat dievaluasi."
        )

    # --------------------------------------------------------
    # TF-IDF + K-MEANS
    # --------------------------------------------------------

    X, vectorizer_name, _ = build_character_tfidf(
        desc["NORMALIZED_DESCRIPTION"].astype(str).tolist()
    )

    model, labels = fit_kmeans(
        X,
        n_clusters=requested_k,
        random_state=random_state,
        n_init=n_init
    )

    actual_cluster_count = int(np.unique(labels).size)

    if actual_cluster_count != requested_k:
        raise ValueError(
            f"K={requested_k} diminta, tetapi hanya "
            f"{actual_cluster_count} cluster yang terbentuk."
        )

    inertia = float(model.inertia_)
    silhouette_cosine = _safe_silhouette(X, labels, "cosine")
    silhouette_euclidean = _safe_silhouette(X, labels, "euclidean")
    davies_bouldin = _safe_davies_bouldin(X, labels)

    desc["RAW_CLUSTER"] = labels

    # --------------------------------------------------------
    # CLUSTER SUMMARY
    # --------------------------------------------------------

    grouped = list(desc.groupby("RAW_CLUSTER", dropna=False))

    grouped.sort(
        key=lambda item: (
            -int(item[1]["PART_NUMBER_COUNT"].sum()),
            -len(item[1]),
            str(item[0])
        )
    )

    raw_to_group = {}
    raw_to_type = {}
    cluster_summaries = []

    for index, (raw_id, group) in enumerate(grouped, start=1):
        group_id = f"KM-{index:02d}"
        description_count = int(len(group))

        group_type = (
            "K-Means cluster"
            if description_count >= 2
            else "Singleton cluster - review"
        )

        raw_to_group[raw_id] = group_id
        raw_to_type[raw_id] = group_type

        cluster_summaries.append({
            "RAW_CLUSTER": int(raw_id),
            "GROUP_ID": group_id,
            "GROUP_TYPE": group_type,
            "PART_NUMBER_COUNT": int(group["PART_NUMBER_COUNT"].sum()),
            "DESCRIPTION_COUNT": description_count,
            "DESCRIPTIONS": " / ".join(
                sorted(group["DESCRIPTION"].astype(str).unique())
            ),
            "PART_NUMBERS": " / ".join(sorted(
                pn
                for values in group["PART_NUMBERS"].astype(str)
                for pn in values.split(" / ")
                if pn
            ))
        })

    desc["GROUP_ID"] = desc["RAW_CLUSTER"].map(raw_to_group)
    desc["GROUP_TYPE"] = desc["RAW_CLUSTER"].map(raw_to_type)

    summary_columns = [
        "RAW_CLUSTER", "GROUP_ID", "GROUP_TYPE", "PART_NUMBER_COUNT",
        "DESCRIPTION_COUNT", "DESCRIPTIONS", "PART_NUMBERS"
    ]

    summary = pd.DataFrame(cluster_summaries, columns=summary_columns)

    # --------------------------------------------------------
    # MAP CLUSTER TO ORIGINAL PART NUMBER
    # --------------------------------------------------------

    mapping = valid.merge(
        desc[[
            "NORMALIZED_DESCRIPTION", "RAW_CLUSTER",
            "GROUP_ID", "GROUP_TYPE"
        ]],
        on="NORMALIZED_DESCRIPTION",
        how="left"
    )

    if not missing_desc.empty:
        missing_desc = missing_desc.copy()
        missing_desc["NORMALIZED_DESCRIPTION"] = ""
        missing_desc["RAW_CLUSTER"] = np.nan
        missing_desc["GROUP_ID"] = "MISSING"
        missing_desc["GROUP_TYPE"] = "Missing description"

    mapping = pd.concat(
        [mapping, missing_desc],
        ignore_index=True,
        sort=False
    )

    mapping["GROUP_ID"] = mapping["GROUP_ID"].fillna("REVIEW")
    mapping["GROUP_TYPE"] = mapping["GROUP_TYPE"].fillna(
        "Unique description - review"
    )
    mapping["CLUSTER"] = mapping["GROUP_ID"]

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    similarity_parts = int(summary.loc[
        summary["GROUP_TYPE"].eq("K-Means cluster"),
        "PART_NUMBER_COUNT"
    ].sum())

    singleton_parts = int(summary.loc[
        summary["GROUP_TYPE"].eq("Singleton cluster - review"),
        "PART_NUMBER_COUNT"
    ].sum())

    exact_parts = int(desc.loc[
        desc["PART_NUMBER_COUNT"].gt(1),
        "PART_NUMBER_COUNT"
    ].sum())

    missing_parts = int(mapping.loc[
        mapping["GROUP_TYPE"].eq("Missing description"),
        "PART_NUMBER"
    ].nunique())

    metrics = {
        "vectorization": vectorizer_name,
        "requested_k": requested_k,
        "n_clusters_found": actual_cluster_count,
        "cluster_count": actual_cluster_count,
        "total_part_numbers": int(mapping["PART_NUMBER"].nunique()),
        "unique_descriptions": int(n_descriptions),
        "inertia": inertia,
        "silhouette_score": silhouette_cosine,
        "silhouette_score_cosine": silhouette_cosine,
        "silhouette_score_euclidean": silhouette_euclidean,
        "davies_bouldin_index": davies_bouldin,
        "similarity_part_numbers": similarity_parts,
        "singleton_part_numbers": singleton_parts,
        "exact_description_part_numbers": exact_parts,
        "missing_description_part_numbers": missing_parts,
        **alias_info
    }

    return mapping, summary, metrics


# ============================================================
# 4A. EKSPERIMEN PEMILIHAN K (ELBOW + SILHOUETTE + STABILITAS)
# ============================================================

def run_kmeans_experiments(
    catalog,
    k_candidates=DEFAULT_K_CANDIDATES,
    random_state=DEFAULT_RANDOM_STATE,
    n_init=DEFAULT_N_INIT,
    stability_runs=DEFAULT_STABILITY_RUNS
):
    """
    Menguji beberapa kandidat K pada representasi TF-IDF yang sama.

    Untuk setiap K dijalankan beberapa random seed, lalu dihitung:
    - Inertia (dasar Elbow Method),
    - Silhouette Cosine dan Euclidean (serta nilai per sampel untuk Silhouette Plot),
    - Davies-Bouldin Index (DBI),
    - ARI antar-seed (stabilitas),
    - jumlah cluster singleton dan porsi cluster terbesar.

    Return: (results, k_table, selected_k, selection_reason)
    """
    _, _, desc, _ = _prepare_descriptions(catalog)

    n_descriptions = len(desc)

    if n_descriptions < 3:
        raise ValueError(
            "Deskripsi unik terlalu sedikit untuk eksperimen K."
        )

    X, _, _ = build_character_tfidf(
        desc["NORMALIZED_DESCRIPTION"].astype(str).tolist()
    )

    stability_runs = max(int(stability_runs), 1)
    seeds = [int(random_state) + i for i in range(stability_runs)]

    results = {}
    rows = []

    for k in sorted({int(value) for value in k_candidates}):

        if k < 2 or k >= n_descriptions:
            continue

        runs = []

        for seed in seeds:
            model, labels = fit_kmeans(
                X, k, random_state=seed, n_init=n_init
            )
            runs.append({
                "labels": labels,
                "inertia": float(model.inertia_),
                "cosine": _safe_silhouette(X, labels, "cosine"),
                "euclidean": _safe_silhouette(X, labels, "euclidean"),
                "dbi": _safe_davies_bouldin(X, labels),
            })

        def mean_of(key):
            values = [r[key] for r in runs if r[key] is not None]
            return float(np.mean(values)) if values else None

        base = runs[0]
        base_labels = base["labels"]
        base_sizes = np.bincount(base_labels, minlength=k)

        try:
            sample_sil_cosine = silhouette_samples(
                X, base_labels, metric="cosine"
            )
        except Exception:
            sample_sil_cosine = None

        try:
            sample_sil_euclidean = silhouette_samples(
                X, base_labels, metric="euclidean"
            )
        except Exception:
            sample_sil_euclidean = None

        ari_values = [
            float(adjusted_rand_score(base_labels, r["labels"]))
            for r in runs[1:]
        ]

        ari_mean = float(np.mean(ari_values)) if ari_values else None
        ari_std = float(np.std(ari_values)) if ari_values else None

        singleton_count = int((base_sizes == 1).sum())
        largest_share = float(base_sizes.max() / base_sizes.sum() * 100)

        results[k] = {
            "labels": base_labels,
            "sample_silhouette_cosine": sample_sil_cosine,
            "sample_silhouette_euclidean": sample_sil_euclidean,
            "inertia": base["inertia"],
            "silhouette_cosine": base["cosine"],
            "silhouette_euclidean": base["euclidean"],
            "davies_bouldin_index": base["dbi"],
            "mean_inertia": mean_of("inertia"),
            "mean_silhouette_cosine": mean_of("cosine"),
            "mean_silhouette_euclidean": mean_of("euclidean"),
            "mean_dbi": mean_of("dbi"),
            "singleton_count": singleton_count,
            "largest_cluster_share": largest_share,
            "stability": {
                "ari_mean": ari_mean,
                "ari_std": ari_std,
                "runs": stability_runs
            }
        }

        rows.append({
            "Jumlah Cluster (K)": k,
            "Inertia": base["inertia"],
            "Silhouette Cosine": base["cosine"],
            "Silhouette Euclidean": base["euclidean"],
            "Davies-Bouldin Index": base["dbi"],
            "Rata-rata Inertia (5 seed)": mean_of("inertia"),
            "Rata-rata Silhouette Cosine (5 seed)": mean_of("cosine"),
            "Rata-rata Silhouette Euclidean (5 seed)": mean_of("euclidean"),
            "Rata-rata DBI (5 seed)": mean_of("dbi"),
            "Rata-rata ARI (5 seed)": ari_mean,
            "Simpangan Baku ARI": ari_std,
            "Cluster Singleton": singleton_count,
            "Cluster Terbesar (%)": round(largest_share, 2)
        })

    k_table = pd.DataFrame(rows)

    if k_table.empty:
        raise ValueError(
            "Tidak ada kandidat K yang valid untuk jumlah deskripsi unik."
        )

    selected_k, selection_reason = _select_operational_k(k_table)

    return results, k_table, selected_k, selection_reason


def _select_operational_k(k_table):
    """
    Memilih K operasional berdasarkan kombinasi evaluasi:
    Silhouette Cosine rata-rata tertinggi di antara kandidat stabil
    (ARI >= ambang), disertai laporan Inertia (Elbow) dan Davies-Bouldin Index.
    """
    score_col = "Rata-rata Silhouette Cosine (5 seed)"
    ari_col = "Rata-rata ARI (5 seed)"

    pool = k_table.dropna(subset=[score_col])

    if pool.empty:
        k = int(k_table["Jumlah Cluster (K)"].iloc[0])
        return k, (
            f"Silhouette tidak tersedia; K={k} dipakai sebagai "
            "kandidat pertama."
        )

    stable = pool[pool[ari_col].fillna(0) >= STABILITY_THRESHOLD]

    if not stable.empty:
        best = stable.sort_values(
            [score_col, "Jumlah Cluster (K)"],
            ascending=[False, True]
        ).iloc[0]
        best_k = int(best["Jumlah Cluster (K)"])
        best_sil = float(best[score_col])
        best_dbi = float(best.get("Davies-Bouldin Index", 0.0) or 0.0)
        best_inertia = float(best.get("Inertia", 0.0) or 0.0)
        reason = (
            f"K={best_k} dipilih berdasarkan evaluasi gabungan: memiliki "
            f"Silhouette Cosine rata-rata tertinggi ({best_sil:.4f}) di antara kandidat stabil "
            f"(ARI >= {STABILITY_THRESHOLD:.2f}), dengan Davies-Bouldin Index {best_dbi:.4f} "
            f"dan Inertia {best_inertia:.2f}."
        )
    else:
        best = pool.sort_values(
            [score_col, "Jumlah Cluster (K)"],
            ascending=[False, True]
        ).iloc[0]
        best_k = int(best["Jumlah Cluster (K)"])
        best_sil = float(best[score_col])
        best_dbi = float(best.get("Davies-Bouldin Index", 0.0) or 0.0)
        best_inertia = float(best.get("Inertia", 0.0) or 0.0)
        reason = (
            f"K={best_k} dipilih berdasarkan Silhouette Cosine rata-rata tertinggi ({best_sil:.4f}), "
            f"dengan Davies-Bouldin Index {best_dbi:.4f} dan Inertia {best_inertia:.2f}; "
            f"belum ada kandidat dengan ARI >= {STABILITY_THRESHOLD:.2f} sehingga hasil perlu ditinjau hati-hati."
        )

    return best_k, reason


# ============================================================
# 5. WORK ORDER TRANSACTIONS
# ============================================================

def create_wo_transactions(wo):
    """
    Satu Work Order menjadi satu transaksi.
    Setiap Part Number dihitung satu kali per Work Order.
    """
    validate_columns(wo, {"WORK_ORDER_ID", "PART_NUMBER"}, "Work Order")

    transactions = []

    for _, group in wo.groupby("WORK_ORDER_ID"):
        parts = sorted({
            clean_text(value)
            for value in group["PART_NUMBER"]
            if clean_text(value)
        })

        if parts:
            transactions.append(["PART::" + part for part in parts])

    return transactions


# ============================================================
# 6. SYMPTOM AND PART TRANSACTIONS
# ============================================================

def create_symptom_transactions(wo):
    """Transaksi berisi gejala dan sparepart dalam satu Work Order."""
    validate_columns(
        wo,
        {"WORK_ORDER_ID", "SYMPTOM", "PART_NUMBER"},
        "Work Order"
    )

    transactions = []

    for _, group in wo.groupby("WORK_ORDER_ID"):
        symptoms = {
            clean_text(value)
            for value in group["SYMPTOM"]
            if clean_text(value)
        }

        parts = {
            clean_text(value)
            for value in group["PART_NUMBER"]
            if clean_text(value)
        }

        items = (
            {"SYMPTOM::" + value for value in symptoms}
            | {"PART::" + value for value in parts}
        )

        if len(items) >= 2:
            transactions.append(sorted(items))

    return transactions


# ============================================================
# 7. TRANSACTION ENCODING
# ============================================================

def encode_transactions(transactions):

    if not transactions:
        return pd.DataFrame()

    cleaned_transactions = []

    for transaction in transactions:
        items = sorted({
            clean_text(item)
            for item in transaction
            if clean_text(item)
        })

        if items:
            cleaned_transactions.append(items)

    if not cleaned_transactions:
        return pd.DataFrame()

    encoder = TransactionEncoder()

    encoded = encoder.fit(
        cleaned_transactions
    ).transform(cleaned_transactions)

    return pd.DataFrame(encoded, columns=encoder.columns_)


# ============================================================
# 8. APRIORI ASSOCIATION RULE MINING
# ============================================================

def run_apriori(
    transactions,
    min_support=DEFAULT_MIN_SUPPORT,
    min_confidence=DEFAULT_MIN_CONFIDENCE,
    min_lift=DEFAULT_MIN_LIFT
):
    """
    Menjalankan algoritma Apriori.

    Frequent itemsets dibatasi maksimal dua item
    agar menghasilkan aturan 1 item -> 1 item.

    Aturan hanya dipertahankan jika Lift > min_lift
    (asosiasi positif, bukan sekadar kebetulan).
    """
    if not 0 < min_support <= 1:
        raise ValueError("Min support harus berada antara 0 dan 1.")

    if not 0 <= min_confidence <= 1:
        raise ValueError("Min confidence harus berada antara 0 dan 1.")

    encoded = encode_transactions(transactions)

    if encoded.empty:
        return pd.DataFrame(), pd.DataFrame()

    frequent_items = apriori(
        encoded,
        min_support=min_support,
        use_colnames=True,
        max_len=2
    )

    if frequent_items.empty:
        return frequent_items, pd.DataFrame()

    has_pairs = frequent_items["itemsets"].map(len).ge(2).any()

    if not has_pairs:
        return frequent_items, pd.DataFrame()

    rules = association_rules(
        frequent_items,
        metric="confidence",
        min_threshold=min_confidence
    )

    if rules.empty:
        return frequent_items, rules

    rules = rules[
        rules["antecedents"].map(len).eq(1)
        & rules["consequents"].map(len).eq(1)
    ].copy()

    rules = rules.replace([np.inf, -np.inf], np.nan)

    rules = rules.dropna(subset=["support", "confidence", "lift"])

    # Filter validitas: hanya asosiasi positif (Lift > 1).
    rules = rules[rules["lift"] > float(min_lift)].copy()

    rules = rules.sort_values(
        ["confidence", "lift", "support"],
        ascending=False
    ).reset_index(drop=True)

    return frequent_items, rules


# ============================================================
# 9. EXTRACT SPAREPART RULES
# ============================================================

def extract_part_rules(rules):

    if rules.empty:
        return pd.DataFrame()

    result = rules.copy()

    result["ANTECEDENT"] = result["antecedents"].apply(get_single_item)
    result["CONSEQUENT"] = result["consequents"].apply(get_single_item)

    result = result[
        result["ANTECEDENT"].astype(str).str.startswith("PART::")
        & result["CONSEQUENT"].astype(str).str.startswith("PART::")
    ].copy()

    result["PART_NUMBER"] = result["ANTECEDENT"].str.replace(
        "PART::", "", regex=False
    )

    result["RECOMMENDED_PART"] = result["CONSEQUENT"].str.replace(
        "PART::", "", regex=False
    )

    return result.reset_index(drop=True)


# ============================================================
# 10. EXTRACT SYMPTOM RULES
# ============================================================

def extract_symptom_rules(rules):

    if rules.empty:
        return pd.DataFrame()

    result = rules.copy()

    result["ANTECEDENT"] = result["antecedents"].apply(get_single_item)
    result["CONSEQUENT"] = result["consequents"].apply(get_single_item)

    result = result[
        result["ANTECEDENT"].astype(str).str.startswith("SYMPTOM::")
        & result["CONSEQUENT"].astype(str).str.startswith("PART::")
    ].copy()

    result["SYMPTOM"] = result["ANTECEDENT"].str.replace(
        "SYMPTOM::", "", regex=False
    )

    result["RECOMMENDED_PART"] = result["CONSEQUENT"].str.replace(
        "PART::", "", regex=False
    )

    return result.reset_index(drop=True)


# ============================================================
# 10A. EXTRACT SPAREPART TO SYMPTOM RULES
# ============================================================

def extract_part_symptom_rules(rules):
    """Mengambil aturan arah PART_NUMBER -> SYMPTOM dari Apriori."""

    if rules.empty:
        return pd.DataFrame()

    result = rules.copy()

    result["ANTECEDENT"] = result["antecedents"].apply(get_single_item)
    result["CONSEQUENT"] = result["consequents"].apply(get_single_item)

    result = result[
        result["ANTECEDENT"].astype(str).str.startswith("PART::")
        & result["CONSEQUENT"].astype(str).str.startswith("SYMPTOM::")
    ].copy()

    result["PART_NUMBER"] = result["ANTECEDENT"].str.replace(
        "PART::", "", regex=False
    )

    result["SYMPTOM"] = result["CONSEQUENT"].str.replace(
        "SYMPTOM::", "", regex=False
    )

    return result.reset_index(drop=True)


# ============================================================
# 11. PURCHASE ORDER PATTERN ANALYSIS
# ============================================================

def analyze_po_patterns(po):
    """Pasangan sparepart yang pernah muncul pada PO yang sama."""

    validate_columns(po, {"PO_ID", "PART_NUMBER"}, "Purchase Order")

    if po.empty:
        return empty_po_patterns()

    data = po.copy()

    data["PO_ID"] = data["PO_ID"].apply(clean_text)
    data["PART_NUMBER"] = data["PART_NUMBER"].apply(clean_text)

    data = data[data["PO_ID"].ne("") & data["PART_NUMBER"].ne("")]

    total_po = data["PO_ID"].nunique()

    if total_po == 0:
        return empty_po_patterns()

    pair_counter = {}

    for _, group in data.groupby("PO_ID"):
        parts = sorted(set(group["PART_NUMBER"]))

        for pair in combinations(parts, 2):
            pair_counter[pair] = pair_counter.get(pair, 0) + 1

    records = [
        {
            "PART_A": pair[0],
            "PART_B": pair[1],
            "PO_PAIR_COUNT": int(count),
            "PO_PAIR_SUPPORT": count / total_po
        }
        for pair, count in pair_counter.items()
    ]

    if not records:
        return empty_po_patterns()

    return pd.DataFrame(
        records,
        columns=["PART_A", "PART_B", "PO_PAIR_COUNT", "PO_PAIR_SUPPORT"]
    ).sort_values(
        "PO_PAIR_COUNT",
        ascending=False
    ).reset_index(drop=True)


# ============================================================
# 12. COMPARE WORK ORDER AND PURCHASE ORDER
# ============================================================

def compare_wo_po(part_rules, po_patterns):
    """
    Memeriksa apakah pasangan sparepart pada WO
    juga muncul pada PO. Pemeriksaan tidak berarah.
    """
    result = part_rules.copy()

    if "PO_PAIR_COUNT" not in result.columns:
        result["PO_PAIR_COUNT"] = 0

    if "PO_PAIR_SUPPORT" not in result.columns:
        result["PO_PAIR_SUPPORT"] = 0.0

    if "PO_ALIGNMENT" not in result.columns:
        result["PO_ALIGNMENT"] = "Tidak ditemukan"

    if result.empty or po_patterns.empty:
        return result

    po_lookup = {}

    for _, row in po_patterns.iterrows():
        key = tuple(sorted([str(row["PART_A"]), str(row["PART_B"])]))
        po_lookup[key] = (
            int(row["PO_PAIR_COUNT"]),
            float(row["PO_PAIR_SUPPORT"])
        )

    counts = []
    supports = []

    for _, row in result.iterrows():
        key = tuple(sorted([
            str(row["PART_NUMBER"]),
            str(row["RECOMMENDED_PART"])
        ]))

        count, support = po_lookup.get(key, (0, 0.0))

        counts.append(count)
        supports.append(support)

    result["PO_PAIR_COUNT"] = counts
    result["PO_PAIR_SUPPORT"] = supports

    result["PO_ALIGNMENT"] = np.where(
        result["PO_PAIR_COUNT"] > 0,
        "Ditemukan pada PO",
        "Tidak ditemukan"
    )

    return result


# ============================================================
# 13. LATEST PROCUREMENT INFORMATION
# ============================================================

def get_latest_procurement(po):

    if po.empty:
        return empty_procurement()

    validate_columns(
        po,
        {"PART_NUMBER", "PO_ID", "PO_DATE", "SUPPLIER", "STATUS"},
        "Purchase Order"
    )

    data = po.copy()

    data["PO_DATE"] = pd.to_datetime(data["PO_DATE"], errors="coerce")
    data["PART_NUMBER"] = data["PART_NUMBER"].apply(clean_text)

    data = data[data["PART_NUMBER"].ne("")]

    if data.empty:
        return empty_procurement()

    latest = (
        data.sort_values(
            ["PO_DATE", "PO_ID"],
            na_position="first",
            kind="stable"
        )
        .drop_duplicates(subset=["PART_NUMBER"], keep="last")
        [["PART_NUMBER", "PO_ID", "PO_DATE", "SUPPLIER", "STATUS"]]
        .rename(columns={
            "PO_ID": "LATEST_PO_ID",
            "PO_DATE": "LATEST_PO_DATE",
            "SUPPLIER": "LATEST_SUPPLIER",
            "STATUS": "LATEST_PO_STATUS"
        })
    )

    return latest.reset_index(drop=True)


# ============================================================
# 14. ENRICH RECOMMENDATIONS
# ============================================================

def enrich_recommendations(recommendations, catalog, procurement):

    if recommendations.empty:
        return recommendations.copy()

    result = recommendations.copy()

    catalog_columns = [
        "PART_NUMBER", "DESCRIPTION", "BRAND",
        "SHELF", "LAST_STOCK", "REMARK"
    ]

    available_columns = [
        column for column in catalog_columns
        if column in catalog.columns
    ]

    catalog_info = (
        catalog[available_columns]
        .drop_duplicates(subset=["PART_NUMBER"])
        .rename(columns={
            "PART_NUMBER": "RECOMMENDED_PART",
            "DESCRIPTION": "PART_DESCRIPTION",
            "BRAND": "PART_BRAND",
            "SHELF": "PART_SHELF",
            "LAST_STOCK": "PART_LAST_STOCK",
            "REMARK": "PART_REMARK"
        })
    )

    result = result.merge(catalog_info, on="RECOMMENDED_PART", how="left")

    if not procurement.empty:
        procurement_info = procurement.rename(
            columns={"PART_NUMBER": "RECOMMENDED_PART"}
        )

        procurement_columns = [
            column for column in procurement_info.columns
            if column == "RECOMMENDED_PART" or column not in result.columns
        ]

        result = result.merge(
            procurement_info[procurement_columns],
            on="RECOMMENDED_PART",
            how="left"
        )

    return result


# ============================================================
# 15. RECOMMENDATION BY MAIN SPAREPART
# ============================================================

def recommend_by_part(selected_part, part_rules, catalog, procurement):

    if part_rules.empty:
        return pd.DataFrame()

    selected_part = clean_text(selected_part)

    recommendations = part_rules[
        part_rules["PART_NUMBER"].astype(str).eq(selected_part)
    ].copy()

    if recommendations.empty:
        return recommendations

    recommendations = recommendations.sort_values(
        ["confidence", "lift", "support"],
        ascending=False
    )

    return enrich_recommendations(
        recommendations, catalog, procurement
    ).reset_index(drop=True)


# ============================================================
# 16. RECOMMENDATION BY SYMPTOM
# ============================================================

def recommend_by_symptom(selected_symptom, symptom_rules, catalog, procurement):

    if symptom_rules.empty:
        return pd.DataFrame()

    selected_symptom = clean_text(selected_symptom)

    recommendations = symptom_rules[
        symptom_rules["SYMPTOM"].astype(str).eq(selected_symptom)
    ].copy()

    if recommendations.empty:
        return recommendations

    recommendations = recommendations.sort_values(
        ["confidence", "lift", "support"],
        ascending=False
    )

    return enrich_recommendations(
        recommendations, catalog, procurement
    ).reset_index(drop=True)


# ============================================================
# 17. RUN ALL MODELS
# ============================================================

def run_all_models(
    data,
    min_support=DEFAULT_MIN_SUPPORT,
    min_confidence=DEFAULT_MIN_CONFIDENCE,
    n_clusters=DEFAULT_N_CLUSTERS,
    random_state=DEFAULT_RANDOM_STATE,
    n_init=DEFAULT_N_INIT,
    k_candidates=()
):
    """Menjalankan K-Means, Apriori, dan analisis pengadaan."""

    missing = {"wo", "po", "stock_summary"} - set(data.keys())

    if missing:
        raise ValueError(f"Data input tidak lengkap: {sorted(missing)}")

    wo = data["wo"]
    po = data["po"]
    catalog = data["stock_summary"]

    # A. K-MEANS (deskripsi sparepart)
    clustered, cluster_summary, cluster_metrics = run_clustering(
        catalog,
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=n_init
    )

    # B. TRANSAKSI WORK ORDER
    part_transactions = create_wo_transactions(wo)
    symptom_transactions = create_symptom_transactions(wo)

    # C. APRIORI SPAREPART
    part_itemsets, part_raw_rules = run_apriori(
        part_transactions,
        min_support=min_support,
        min_confidence=min_confidence
    )

    part_rules = extract_part_rules(part_raw_rules)

    # D. APRIORI GEJALA
    symptom_itemsets, symptom_raw_rules = run_apriori(
        symptom_transactions,
        min_support=min_support,
        min_confidence=min_confidence
    )

    symptom_rules = extract_symptom_rules(symptom_raw_rules)
    part_symptom_rules = extract_part_symptom_rules(symptom_raw_rules)

    # E. POLA PURCHASE ORDER
    po_patterns = analyze_po_patterns(po)

    # F. WO VS PO
    part_rules = compare_wo_po(part_rules, po_patterns)

    # G. PROCUREMENT TERAKHIR
    procurement = get_latest_procurement(po)

    # H. EKSPERIMEN K (opsional)
    if k_candidates:
        _, k_experiments, _, _ = run_kmeans_experiments(
            catalog,
            k_candidates=k_candidates,
            random_state=random_state,
            n_init=n_init
        )
    else:
        k_experiments = pd.DataFrame()

    parameters = {
        "clustering_method": "K-Means Clustering",
        "vectorization": cluster_metrics.get(
            "vectorization", "Character TF-IDF char_wb (2-5)"
        ),
        "distance_metric": "Euclidean (K-Means objective)",
        "silhouette_metric": "Cosine and Euclidean (both reported)",
        "n_clusters": int(n_clusters),
        "random_state": int(random_state),
        "n_init": int(n_init),
        "k_candidates": (
            list(k_candidates) if k_candidates
            else list(DEFAULT_K_CANDIDATES)
        ),
        "association_method": "Apriori Association Rule Mining",
        "min_support": min_support,
        "min_confidence": min_confidence
    }

    return {
        "clustered": clustered,
        "cluster_summary": cluster_summary,
        "cluster_groups": cluster_summary,
        "cluster_metrics": cluster_metrics,
        "part_transactions": part_transactions,
        "symptom_transactions": symptom_transactions,
        "part_itemsets": part_itemsets,
        "symptom_itemsets": symptom_itemsets,
        "part_rules": part_rules,
        "symptom_rules": symptom_rules,
        "part_symptom_rules": part_symptom_rules,
        "po_patterns": po_patterns,
        "procurement": procurement,
        "k_experiments": k_experiments,
        "k_results": k_experiments,
        "catalog": catalog,
        "parameters": parameters
    }


# ============================================================
# 18. COMPATIBILITY FUNCTION
# ============================================================

def run_kmeans_experiment(
    catalog,
    n_clusters=DEFAULT_N_CLUSTERS,
    random_state=DEFAULT_RANDOM_STATE,
    n_init=DEFAULT_N_INIT
):
    """Menjalankan K-Means untuk satu nilai K."""

    return run_clustering(
        catalog,
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=n_init
    )