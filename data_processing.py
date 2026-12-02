"""
TBS Sparepart Intelligence - Data Processing Module
Skema Capstone: Scientific Method (SM)

Fungsi utama:
- Membaca workbook bulanan Work Order dan Purchase Order.
- Membaca katalog sparepart dengan header Excel pada baris kedua.
- Mengaudit missing value per kolom, data kosong katalog, dan klasifikasi data ganda.
- Membersihkan data secara bertahap (0 missing value, 0 duplikat identik)
  serta mencatat seluruh baris yang dihapus lengkap dengan alasannya.
- Menyusun katalog satu baris per Part Number.
"""

import re
import numpy as np
import pandas as pd


UNKNOWN_VALUES = {"", "nan", "none", "null", "n/a", "na"}

CONFIDENTIAL_COLUMNS = {
    "UNIT_PRICE",
    "AMOUNT",
    "PRICE",
    "TOTAL_PRICE",
    "TOTAL_AMOUNT",
    "HARGA",
    "TOTAL_HARGA",
    "SUBTOTAL",
    "MARGIN",
}


def _col_key(column):
    return re.sub(
        r"_+",
        "_",
        re.sub(r"[^A-Z0-9]+", "_", str(column).strip().upper())
    ).strip("_")


def normalize_columns(df):
    """Menyeragamkan nama kolom menjadi UPPER_SNAKE_CASE."""
    result = df.copy()
    result.columns = [
        re.sub(
            r"_+",
            "_",
            re.sub(r"\s+", "_", str(column).strip().upper())
        ).strip("_")
        for column in result.columns
    ]
    return result


def drop_confidential_columns(df):
    """Menghapus kolom harga/nominal (confidential) dan kolom kosong tak bernama."""
    result = normalize_columns(df)

    confidential_found = [
        col for col in result.columns
        if _col_key(col) in CONFIDENTIAL_COLUMNS
    ]

    empty_unnamed = [
        col for col in result.columns
        if str(col).startswith("UNNAMED") and result[col].isna().all()
    ]

    to_drop = confidential_found + [
        col for col in empty_unnamed if col not in confidential_found
    ]

    safe_df = result.drop(columns=to_drop, errors="ignore")
    return safe_df, confidential_found


def normalize_part_number(value):
    """Menjaga Part Number sebagai teks dan menghapus akhiran .0 dari Excel."""
    if pd.isna(value):
        return ""

    if isinstance(value, (int, np.integer)):
        return str(int(value))

    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))

    value = str(value).strip()

    if value.lower() in UNKNOWN_VALUES:
        return ""

    if value.endswith(".0"):
        value = value[:-2]

    return value


def _clean_text_cell(value):
    """Membersihkan spasi berlebih dan mengenali token kosong."""
    if pd.isna(value):
        return ""
    text = " ".join(str(value).strip().split())
    if text.lower() in (UNKNOWN_VALUES | {"tidak diketahui"}):
        return ""
    return text


def _is_missing_series(series):
    """Mengembalikan mask boolean untuk nilai NA, string kosong, atau token missing."""
    missing = series.isna().copy()
    if (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    ):
        normalized = (
            series.astype("string")
            .str.strip()
            .str.lower()
        )
        missing_tokens = UNKNOWN_VALUES | {"tidak diketahui"}
        missing = missing | normalized.isin(missing_tokens)
    return missing.fillna(True)


def _missing_mask(frame):
    """Matriks boolean missing value untuk seluruh kolom pada dataframe."""
    if frame is None or frame.empty:
        return pd.DataFrame(index=frame.index if frame is not None else [])
    mask = pd.DataFrame(index=frame.index)
    for col in frame.columns:
        mask[col] = _is_missing_series(frame[col])
    return mask


def read_monthly_excel(source):
    """
    Membaca seluruh sheet bulanan dalam satu workbook dan menggabungkannya.
    Nama sheet disimpan pada kolom SOURCE_SHEET.
    """
    excel = pd.ExcelFile(source)
    frames = []

    for sheet_name in excel.sheet_names:
        frame = pd.read_excel(excel, sheet_name=sheet_name)
        frame["SOURCE_SHEET"] = sheet_name
        frames.append(frame)

    if not frames:
        raise ValueError("Workbook tidak memiliki sheet yang dapat dibaca.")

    return pd.concat(frames, ignore_index=True)


def read_stock_excel(source):
    """
    Membaca sheet katalog. Pada file STOCK SEPT-2026.xlsx,
    nama kolom berada pada baris kedua (header=1).
    """
    excel = pd.ExcelFile(source)

    target_sheet = next(
        (
            sheet for sheet in excel.sheet_names
            if sheet.strip().upper() == "KATALOG BARANG"
        ),
        excel.sheet_names[0]
    )

    frame = pd.read_excel(
        excel,
        sheet_name=target_sheet,
        header=1
    )
    frame = normalize_columns(frame)

    if "PART_NUMBER" not in frame.columns:
        frame = pd.read_excel(
            excel,
            sheet_name=target_sheet,
            header=0
        )
        frame = normalize_columns(frame)

    if "PART_NUMBER" not in frame.columns:
        raise ValueError(
            "Kolom PART NUMBER tidak ditemukan pada sheet katalog."
        )

    return frame


def _first_valid(values):
    for value in values:
        if pd.notna(value):
            text = str(value).strip()
            if text and text.lower() not in UNKNOWN_VALUES:
                return text
    return ""


def _join_unique(values):
    items = sorted({
        str(value).strip()
        for value in values
        if pd.notna(value)
        and str(value).strip()
        and str(value).strip().lower() not in UNKNOWN_VALUES
    })
    return " / ".join(items) if items else ""


def _aggregate_remark(values):
    """Mempertahankan status stok secara konservatif."""
    statuses = sorted({
        str(value).strip().upper()
        for value in values
        if pd.notna(value)
        and str(value).strip()
        and str(value).strip().lower() not in UNKNOWN_VALUES
        and str(value).strip().lower() != "tidak diketahui"
    })

    if "REORDER REQUIRED" in statuses:
        return "REORDER REQUIRED"

    if statuses:
        return " / ".join(statuses)

    return ""


def _collect_pn_examples(raw_series, normalized_series, limit=10):
    """Mengambil contoh nyata Part Number yang berubah saat normalisasi."""
    rows = []
    seen = set()
    for before, after in zip(raw_series, normalized_series):
        if pd.isna(before):
            continue
        before_str = str(before)
        if before_str != after and after != "" and (before_str, after) not in seen:
            seen.add((before_str, after))
            rows.append({
                "Sebelum Normalisasi": before_str,
                "Sesudah Normalisasi": after,
            })
            if len(rows) >= limit:
                break
    return pd.DataFrame(rows)


def _describe_missing_reason(dataset_name, missing_cols, total_cols):
    """Menyusun keterangan jelas mengapa suatu baris dihapus karena missing value."""
    cols_text = ", ".join(missing_cols)
    if len(missing_cols) >= max(total_cols - 1, 1):
        return f"Baris kosong / tidak valid pada file sumber (kosong di: {cols_text})"
    if "PART_NUMBER" in missing_cols:
        return f"Identitas PART_NUMBER kosong sehingga tidak dapat direlasikan (kosong di: {cols_text})"
    if dataset_name == "Work Order" and "WORK_ORDER_ID" in missing_cols:
        return f"Identitas WORK_ORDER_ID kosong (kosong di: {cols_text})"
    if dataset_name == "Purchase Order" and "PO_ID" in missing_cols:
        return f"Identitas PO_ID kosong (kosong di: {cols_text})"
    if "DESCRIPTION" in missing_cols:
        return (
            "Deskripsi sparepart (DESCRIPTION) kosong — dihapus agar hasil akhir "
            f"0 missing value dan valid untuk clustering teks (kosong di: {cols_text})"
        )
    if "PO_DATE" in missing_cols:
        return f"Tanggal PO_DATE kosong atau format tanggal tidak valid (kosong di: {cols_text})"
    return f"Terdapat missing value pada kolom: {cols_text}"


def _clean_single_dataset(
    raw_df,
    dataset_name,
    required_cols,
    text_cols,
    numeric_cols,
    date_cols=(),
    upper_cols=(),
    title_cols=(),
):
    """
    Membersihkan satu dataset secara bertahap sambil mencatat:
    - log langkah cleaning (before -> after),
    - seluruh baris yang dihapus (lengkap semua kolom + alasan),
    - contoh normalisasi Part Number.
    """
    steps = []
    removed_list = []

    raw_rows_initial = len(raw_df)
    df, confidential_dropped = drop_confidential_columns(raw_df)
    raw_safe = df.copy()

    missing_required = [col for col in required_cols if col not in df.columns]
    if missing_required:
        raise ValueError(
            f"Kolom wajib {missing_required} tidak ditemukan pada data {dataset_name}."
        )

    # Langkah 1: Penghapusan kolom confidential & normalisasi header
    steps.append({
        "Tahap": "Langkah 1",
        "Proses Cleaning": "Normalisasi Nama Kolom & Penghapusan Kolom Rahasia",
        "Baris Sebelum": raw_rows_initial,
        "Baris Sesudah": len(df),
        "Baris Dihapus": 0,
        "Keterangan": (
            f"Nama kolom diseragamkan ke UPPER_SNAKE_CASE. "
            + (
                f"Kolom confidential ({', '.join(confidential_dropped)}) dihapus."
                if confidential_dropped
                else "Tidak ada kolom harga confidential pada dataset ini."
            )
        ),
    })

    # Simpan indeks baris data asli untuk pelacakan audit
    df = df.copy()
    df.insert(0, "BARIS_DATA_ASAL", range(1, len(df) + 1))
    analysis_cols = [col for col in df.columns if col != "BARIS_DATA_ASAL"]

    # Langkah 2: Penggabungan sheet bulanan (khusus WO/PO) + Normalisasi Part Number & Teks
    raw_pn = df["PART_NUMBER"].copy()
    df["PART_NUMBER"] = df["PART_NUMBER"].apply(normalize_part_number)
    pn_examples = _collect_pn_examples(raw_pn, df["PART_NUMBER"])
    changed_pn_count = int(
        (raw_pn.fillna("").astype(str) != df["PART_NUMBER"]).sum()
    )

    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].apply(_clean_text_cell)

    sheet_note = ""
    if "SOURCE_SHEET" in df.columns:
        sheet_count = int(df["SOURCE_SHEET"].nunique())
        sheet_note = f"Menggabungkan {sheet_count} sheet bulanan. "

    steps.append({
        "Tahap": "Langkah 2",
        "Proses Cleaning": "Normalisasi Part Number & Pembersihan Spasi Teks",
        "Baris Sebelum": len(df),
        "Baris Sesudah": len(df),
        "Baris Dihapus": 0,
        "Keterangan": (
            f"{sheet_note}Format PART_NUMBER diseragamkan menjadi teks "
            f"(menghapus akhiran '.0' Excel pada {changed_pn_count} baris) "
            "dan spasi berlebih pada kolom teks dibersihkan."
        ),
    })

    # Langkah 3: Konversi tipe data numerik & tanggal
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    type_parts = []
    if numeric_cols:
        type_parts.append(f"numerik ({', '.join(numeric_cols)})")
    if date_cols:
        type_parts.append(f"tanggal ({', '.join(date_cols)})")

    steps.append({
        "Tahap": "Langkah 3",
        "Proses Cleaning": "Konversi Tipe Data",
        "Baris Sebelum": len(df),
        "Baris Sesudah": len(df),
        "Baris Dihapus": 0,
        "Keterangan": (
            f"Mengonversi kolom {' dan '.join(type_parts)} ke tipe data sesuai; "
            "nilai yang tidak dapat dikonversi ditandai sebagai missing value."
        ),
    })

    # Langkah 4: Penghapusan baris dengan missing value
    before_missing = len(df)
    mask = _missing_mask(df[analysis_cols])
    has_missing = mask.any(axis=1)

    if has_missing.any():
        removed_missing = df.loc[has_missing].copy()
        reasons = []
        missing_col_labels = []
        for idx in removed_missing.index:
            m_cols = [col for col in analysis_cols if bool(mask.loc[idx, col])]
            missing_col_labels.append(", ".join(m_cols))
            reasons.append(
                _describe_missing_reason(dataset_name, m_cols, len(analysis_cols))
            )
        removed_missing["KATEGORI_HAPUS"] = "Missing Value"
        removed_missing["KOLOM_BERMASALAH"] = missing_col_labels
        removed_missing["ALASAN_DIHAPUS"] = reasons
        removed_list.append(removed_missing)

    df = df.loc[~has_missing].copy()
    removed_missing_count = before_missing - len(df)

    steps.append({
        "Tahap": "Langkah 4",
        "Proses Cleaning": "Penghapusan Baris Mengandung Missing Value",
        "Baris Sebelum": before_missing,
        "Baris Sesudah": len(df),
        "Baris Dihapus": removed_missing_count,
        "Keterangan": (
            f"Menghapus {removed_missing_count} baris yang memiliki nilai kosong "
            "pada kolom analisis sehingga tersisa 0 missing value."
            if removed_missing_count > 0
            else "Tidak ditemukan baris dengan missing value pada tahap ini (0 baris dihapus)."
        ),
    })

    # Langkah 5: Standardisasi huruf (uppercase / titlecase)
    for col in upper_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.upper()

    for col in title_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.title()

    std_cols = list(upper_cols) + list(title_cols)
    steps.append({
        "Tahap": "Langkah 5",
        "Proses Cleaning": "Standardisasi Format Nilai Kategori",
        "Baris Sebelum": len(df),
        "Baris Sesudah": len(df),
        "Baris Dihapus": 0,
        "Keterangan": (
            f"Menyeragamkan penulisan huruf pada kolom {', '.join(std_cols)}."
            if std_cols
            else "Mempertahankan format standar kolom kategori."
        ),
    })

    # Langkah 6: Penghapusan duplikat identik (seluruh kolom analisis sama)
    before_dup = len(df)
    dup_mask = df.duplicated(subset=analysis_cols, keep="first")

    if dup_mask.any():
        removed_dup = df.loc[dup_mask].copy()
        removed_dup["KATEGORI_HAPUS"] = "Duplikat Identik"
        removed_dup["KOLOM_BERMASALAH"] = "Seluruh kolom analisis"
        removed_dup["ALASAN_DIHAPUS"] = (
            "Baris duplikat identik (seluruh nilai kolom sama persis dengan baris sebelumnya)"
        )
        removed_list.append(removed_dup)

    df = df.loc[~dup_mask].copy()
    removed_dup_count = before_dup - len(df)

    steps.append({
        "Tahap": "Langkah 6",
        "Proses Cleaning": "Penghapusan Data Duplikat Identik",
        "Baris Sebelum": before_dup,
        "Baris Sesudah": len(df),
        "Baris Dihapus": removed_dup_count,
        "Keterangan": (
            f"Menghapus {removed_dup_count} baris duplikat identik "
            "(seluruh kolom analisis sama) sehingga tersisa 0 duplikat identik."
            if removed_dup_count > 0
            else "Tidak ditemukan baris duplikat identik (0 baris dihapus)."
        ),
    })

    # Langkah 7 (khusus Katalog): Catatan agregasi Part Number berulang beda Brand/Shelf
    if dataset_name == "Katalog Sparepart":
        unique_pn_count = int(df["PART_NUMBER"].nunique())
        repeated_pn_groups = int(
            df["PART_NUMBER"].value_counts().gt(1).sum()
        )
        steps.append({
            "Tahap": "Langkah 7",
            "Proses Cleaning": "Agregasi Master Katalog per Part Number Unik",
            "Baris Sebelum": len(df),
            "Baris Sesudah": unique_pn_count,
            "Baris Dihapus": 0,
            "Keterangan": (
                f"Terdapat {repeated_pn_groups} Part Number yang muncul lebih dari satu kali "
                "karena perbedaan Brand/Shelf/Stok (bukan duplikat identik). Baris tersebut "
                f"diagregasi menjadi {unique_pn_count} Part Number unik pada Master Katalog "
                "agar total stok tetap akurat."
            ),
        })

    clean_df = df.drop(columns=["BARIS_DATA_ASAL"]).reset_index(drop=True)

    if removed_list:
        removed_df = pd.concat(removed_list, ignore_index=True)
    else:
        removed_df = pd.DataFrame(
            columns=["BARIS_DATA_ASAL"] + analysis_cols + [
                "KATEGORI_HAPUS", "KOLOM_BERMASALAH", "ALASAN_DIHAPUS"
            ]
        )

    return clean_df, raw_safe, pd.DataFrame(steps), removed_df, pn_examples, confidential_dropped


def clean_data_with_audit(wo_raw, po_raw, stock_raw):
    """
    Membersihkan tiga sumber data (0 missing value, 0 duplikat identik)
    serta mengembalikan artefak audit lengkap untuk ditampilkan di dashboard.

    Return: (wo, po, stock, cleaning_artifacts)
    """
    wo, wo_raw_safe, wo_steps, wo_removed, wo_pn_ex, wo_conf = _clean_single_dataset(
        raw_df=wo_raw,
        dataset_name="Work Order",
        required_cols=[
            "WORK_ORDER_ID", "UNIT_BRAND", "SYMPTOM",
            "PART_NUMBER", "DESCRIPTION", "BRAND_PART",
            "SHELF", "QTY"
        ],
        text_cols=[
            "WORK_ORDER_ID", "UNIT_BRAND", "SYMPTOM",
            "DESCRIPTION", "BRAND_PART", "SHELF"
        ],
        numeric_cols=["QTY"],
    )

    po, po_raw_safe, po_steps, po_removed, po_pn_ex, po_conf = _clean_single_dataset(
        raw_df=po_raw,
        dataset_name="Purchase Order",
        required_cols=[
            "PO_ID", "PO_DATE", "SUPPLIER", "PART_NUMBER",
            "DESCRIPTION", "BRAND_PART", "SHELF",
            "QTY_ORDERED", "STATUS"
        ],
        text_cols=[
            "PO_ID", "SUPPLIER", "DESCRIPTION",
            "BRAND_PART", "SHELF", "STATUS"
        ],
        numeric_cols=["QTY_ORDERED"],
        date_cols=["PO_DATE"],
        title_cols=["STATUS"],
    )

    stock, stock_raw_safe, stock_steps, stock_removed, stock_pn_ex, stock_conf = _clean_single_dataset(
        raw_df=stock_raw,
        dataset_name="Katalog Sparepart",
        required_cols=[
            "PART_NUMBER", "DESCRIPTION", "BRAND", "SHELF",
            "FIRST_STOCK", "WORK_IN", "DROP_OUT",
            "LAST_STOCK", "REMARK"
        ],
        text_cols=["DESCRIPTION", "BRAND", "SHELF", "REMARK"],
        numeric_cols=["FIRST_STOCK", "WORK_IN", "DROP_OUT", "LAST_STOCK"],
        upper_cols=["REMARK"],
    )

    cleaning_artifacts = {
        "raw_safe": {
            "Work Order": wo_raw_safe,
            "Purchase Order": po_raw_safe,
            "Katalog Sparepart": stock_raw_safe,
        },
        "steps": {
            "Work Order": wo_steps,
            "Purchase Order": po_steps,
            "Katalog Sparepart": stock_steps,
        },
        "removed_rows": {
            "Work Order": wo_removed,
            "Purchase Order": po_removed,
            "Katalog Sparepart": stock_removed,
        },
        "pn_examples": {
            "Work Order": wo_pn_ex,
            "Purchase Order": po_pn_ex,
            "Katalog Sparepart": stock_pn_ex,
        },
        "confidential_dropped": {
            "Work Order": wo_conf,
            "Purchase Order": po_conf,
            "Katalog Sparepart": stock_conf,
        },
    }

    return wo, po, stock, cleaning_artifacts


def clean_data(wo_raw, po_raw, stock_raw):
    """Wrapper kompatibel yang mengembalikan (wo, po, stock)."""
    wo, po, stock, _ = clean_data_with_audit(wo_raw, po_raw, stock_raw)
    return wo, po, stock


def make_catalog_summary(stock, po=None):
    """
    Membentuk katalog satu baris per Part Number.
    Variasi brand dan shelf tetap dipertahankan sebagai informasi gabungan.
    """
    catalog = (
        stock.groupby("PART_NUMBER", as_index=False)
        .agg(
            DESCRIPTION=("DESCRIPTION", _first_valid),
            BRAND=("BRAND", _join_unique),
            SHELF=("SHELF", _join_unique),
            FIRST_STOCK=("FIRST_STOCK", "sum"),
            WORK_IN=("WORK_IN", "sum"),
            DROP_OUT=("DROP_OUT", "sum"),
            LAST_STOCK=("LAST_STOCK", "sum"),
            REMARK=("REMARK", _aggregate_remark)
        )
    )

    if po is None or po.empty:
        catalog["LATEST_PO_ID"] = "-"
        catalog["LATEST_PO_DATE"] = pd.NaT
        catalog["LATEST_SUPPLIER"] = "-"
        catalog["LATEST_PO_STATUS"] = "Belum ada riwayat PO"
        return catalog

    po_data = po.copy()

    po_data["PO_DATE"] = pd.to_datetime(
        po_data["PO_DATE"],
        errors="coerce"
    )

    latest = (
        po_data
        .sort_values(
            ["PO_DATE", "PO_ID"],
            na_position="first"
        )
        .drop_duplicates(
            subset=["PART_NUMBER"],
            keep="last"
        )
        [[
            "PART_NUMBER", "PO_ID", "PO_DATE",
            "SUPPLIER", "STATUS"
        ]]
        .rename(columns={
            "PO_ID": "LATEST_PO_ID",
            "PO_DATE": "LATEST_PO_DATE",
            "SUPPLIER": "LATEST_SUPPLIER",
            "STATUS": "LATEST_PO_STATUS"
        })
    )

    catalog = catalog.merge(
        latest,
        on="PART_NUMBER",
        how="left"
    )

    catalog["LATEST_PO_ID"] = catalog["LATEST_PO_ID"].fillna("-")
    catalog["LATEST_SUPPLIER"] = catalog["LATEST_SUPPLIER"].fillna("-")
    catalog["LATEST_PO_STATUS"] = catalog["LATEST_PO_STATUS"].fillna(
        "Belum ada riwayat PO"
    )

    return catalog


def summarize_data_sources(wo, po, stock):
    """Ringkasan jumlah baris dan identitas unik dari setiap sumber data."""
    return pd.DataFrame([
        {
            "Sumber Data": "Katalog Sparepart",
            "Jumlah Baris": len(stock),
            "Identitas": "Part Number",
            "Identitas Unik": stock["PART_NUMBER"].nunique()
        },
        {
            "Sumber Data": "Work Order",
            "Jumlah Baris": len(wo),
            "Identitas": "Work Order ID",
            "Identitas Unik": wo["WORK_ORDER_ID"].nunique()
        },
        {
            "Sumber Data": "Purchase Order",
            "Jumlah Baris": len(po),
            "Identitas": "PO ID",
            "Identitas Unik": po["PO_ID"].nunique()
        }
    ])


def validate_part_number_coverage(wo, po, stock):
    """Memeriksa Part Number WO/PO yang belum tercatat pada katalog."""
    catalog_parts = set(stock["PART_NUMBER"].astype(str))
    wo_parts = set(wo["PART_NUMBER"].astype(str))
    po_parts = set(po["PART_NUMBER"].astype(str))

    return pd.DataFrame([
        {
            "Pemeriksaan": "Part Number unik pada katalog",
            "Hasil": len(catalog_parts)
        },
        {
            "Pemeriksaan": "Part Number WO yang tidak ada di katalog",
            "Hasil": len(wo_parts - catalog_parts)
        },
        {
            "Pemeriksaan": "Part Number PO yang tidak ada di katalog",
            "Hasil": len(po_parts - catalog_parts)
        }
    ])


def _count_missing_cells(frame):
    """Menghitung NA, string kosong, dan token missing yang umum."""
    if frame is None or frame.empty:
        return 0
    return int(_missing_mask(frame).to_numpy().sum())


def _count_exact_duplicates(frame):
    """Menghitung jumlah baris duplikat identik pada dataframe."""
    if frame is None or frame.empty:
        return 0
    temp = frame.copy()
    if "PART_NUMBER" in temp.columns:
        temp["PART_NUMBER"] = temp["PART_NUMBER"].apply(normalize_part_number)
    return int(temp.duplicated(keep="first").sum())


def audit_data_quality(raw_frames, clean_frames):
    """
    Membandingkan jumlah baris, missing value, dan duplikat identik
    sebelum dan sesudah cleaning.
    """
    if set(raw_frames) != set(clean_frames):
        raise ValueError(
            "Key raw_frames dan clean_frames harus sama agar audit seimbang."
        )

    records = []

    for name, raw_df in raw_frames.items():
        clean_df = clean_frames[name]

        raw_rows = len(raw_df)
        clean_rows = len(clean_df)

        records.append({
            "Dataset": name,
            "Baris Sebelum Cleaning": raw_rows,
            "Baris Setelah Cleaning": clean_rows,
            "Baris Dihapus": raw_rows - clean_rows,
            "Missing Sebelum Cleaning": _count_missing_cells(raw_df),
            "Missing Setelah Cleaning": _count_missing_cells(clean_df),
            "Duplikat Identik Sebelum": _count_exact_duplicates(raw_df),
            "Duplikat Identik Setelah": _count_exact_duplicates(clean_df),
        })

    return pd.DataFrame(records)


def audit_missing_values_detail(raw_frames, clean_frames):
    """
    Menampilkan rincian missing value per kolom sebelum dan sesudah cleaning
    untuk setiap dataset beserta status penanganannya.
    """
    rows = []
    for name, raw_df in raw_frames.items():
        clean_df = clean_frames[name]
        raw_mask = _missing_mask(raw_df)
        clean_mask = _missing_mask(clean_df)

        for col in raw_df.columns:
            before_cnt = int(raw_mask[col].sum()) if col in raw_mask.columns else 0
            after_cnt = int(clean_mask[col].sum()) if col in clean_mask.columns else 0

            if before_cnt == 0 and after_cnt == 0:
                status = "Tidak ada missing value"
            elif before_cnt > 0 and after_cnt == 0:
                status = "Dibersihkan (baris dengan nilai kosong dihapus)"
            else:
                status = "Masih terdapat missing value"

            rows.append({
                "Dataset": name,
                "Kolom": col,
                "Missing Sebelum Cleaning": before_cnt,
                "Missing Setelah Cleaning": after_cnt,
                "Status Penanganan": status,
            })

    return pd.DataFrame(rows)


def audit_catalog_missing_rows(stock_raw_safe):
    """
    Menampilkan seluruh baris katalog mentah yang memiliki nilai kosong
    lengkap dengan jumlah sel kosong, kolom kosong, penyebab, dan keputusannya.
    """
    if stock_raw_safe is None or stock_raw_safe.empty:
        return pd.DataFrame()

    df = stock_raw_safe.copy()
    mask = _missing_mask(df)
    has_missing = mask.any(axis=1)

    if not has_missing.any():
        return pd.DataFrame()

    result = df.loc[has_missing].copy()
    result.insert(0, "BARIS_DATA_ASAL", result.index + 1)

    col_lists = []
    cell_counts = []
    causes = []
    decisions = []

    for idx in result.index:
        m_cols = [col for col in df.columns if bool(mask.loc[idx, col])]
        col_lists.append(", ".join(m_cols))
        cell_counts.append(len(m_cols))
        causes.append(_describe_missing_reason("Katalog Sparepart", m_cols, len(df.columns)))
        decisions.append("Dihapus pada tahap Data Cleaning")

    result["JUMLAH_SEL_KOSONG"] = cell_counts
    result["KOLOM_KOSONG"] = col_lists
    result["KETERANGAN_PENYEBAB"] = causes
    result["KEPUTUSAN_CLEANING"] = decisions

    return result.reset_index(drop=True)


def audit_duplicate_data(raw_frames):
    """
    Mengklasifikasikan data ganda (double) pada seluruh dataset:
    - Duplikat identik (seluruh kolom sama) -> Dihapus
    - Part Number berulang dengan variasi Brand/Shelf/Stok (Katalog) -> Diagregasi
    - Baris mengandung missing value -> Dihapus pada tahap missing value

    Return: (summary_df, detail_dict)
    """
    summary_rows = []
    detail_dict = {}

    for name, raw_df in raw_frames.items():
        df = raw_df.copy()
        if "PART_NUMBER" in df.columns:
            df["PART_NUMBER"] = df["PART_NUMBER"].apply(normalize_part_number)

        mask_missing = _missing_mask(df).any(axis=1)
        valid_df = df.loc[~mask_missing].copy()

        exact_dup_mask = valid_df.duplicated(keep="first")
        exact_dup_count = int(exact_dup_mask.sum())

        if name == "Katalog Sparepart":
            dedup_valid = valid_df.loc[~exact_dup_mask].copy()
            pn_counts = dedup_valid["PART_NUMBER"].value_counts()
            repeated_pn = pn_counts[pn_counts > 1]
            repeated_groups = int(len(repeated_pn))
            repeated_rows_total = int(repeated_pn.sum())

            detail_frames = []

            if mask_missing.any():
                m_part = df.loc[mask_missing].copy()
                m_part.insert(0, "BARIS_DATA_ASAL", m_part.index + 1)
                m_part["KATEGORI_DATA_GANDA"] = "Baris Kosong / Missing Value"
                m_part["PENANGANAN"] = "Dihapus (tahap pembersihan missing value)"
                detail_frames.append(m_part)

            if exact_dup_count > 0:
                all_exact_mask = valid_df.duplicated(keep=False)
                d_part = valid_df.loc[all_exact_mask].copy()
                d_part.insert(0, "BARIS_DATA_ASAL", d_part.index + 1)
                d_part["KATEGORI_DATA_GANDA"] = "Duplikat Identik (Seluruh Kolom Sama)"
                d_part["PENANGANAN"] = "Baris ganda dihapus (disisakan 1 baris)"
                detail_frames.append(d_part)

            if repeated_groups > 0:
                v_part = dedup_valid[
                    dedup_valid["PART_NUMBER"].isin(repeated_pn.index)
                ].copy()
                v_part.insert(0, "BARIS_DATA_ASAL", v_part.index + 1)
                v_part["KATEGORI_DATA_GANDA"] = "Part Number Sama (Variasi Brand/Shelf/Stok)"
                v_part["PENANGANAN"] = "Diagregasi menjadi 1 baris per Part Number di Master Katalog"
                detail_frames.append(v_part)

            detail_dict[name] = (
                pd.concat(detail_frames, ignore_index=True)
                if detail_frames
                else pd.DataFrame()
            )

            summary_rows.append({
                "Dataset": name,
                "Total Baris Awal": len(df),
                "Baris Missing Value": int(mask_missing.sum()),
                "Duplikat Identik (Dihapus)": exact_dup_count,
                "Kelompok Part Number Variasi (Diagregasi)": f"{repeated_groups} ({repeated_rows_total} baris)",
                "Keterangan": (
                    "Duplikat identik & missing value dihapus; "
                    "Part Number yang sama dengan beda Brand/Shelf/Stok diagregasi."
                ),
            })
        else:
            if exact_dup_count > 0:
                all_exact_mask = valid_df.duplicated(keep=False)
                d_part = valid_df.loc[all_exact_mask].copy()
                d_part.insert(0, "BARIS_DATA_ASAL", d_part.index + 1)
                d_part["KATEGORI_DATA_GANDA"] = "Duplikat Identik (Seluruh Kolom Sama)"
                d_part["PENANGANAN"] = "Baris ganda dihapus (disisakan 1 baris)"
                detail_dict[name] = d_part.reset_index(drop=True)
            else:
                detail_dict[name] = pd.DataFrame()

            summary_rows.append({
                "Dataset": name,
                "Total Baris Awal": len(df),
                "Baris Missing Value": int(mask_missing.sum()),
                "Duplikat Identik (Dihapus)": exact_dup_count,
                "Kelompok Part Number Variasi (Diagregasi)": "— (transaksi wajar berulang)",
                "Keterangan": (
                    "Baris duplikat identik dihapus; Part Number yang muncul pada "
                    "transaksi berbeda dipertahankan sebagai riwayat valid."
                ),
            })

    return pd.DataFrame(summary_rows), detail_dict


def audit_part_number_variations(stock):
    """
    Menampilkan Part Number yang memiliki lebih dari satu baris katalog
    (variasi deskripsi, brand, dan shelf).
    """
    if "PART_NUMBER" not in stock.columns:
        raise ValueError(
            "Kolom PART_NUMBER tidak ditemukan pada katalog."
        )

    data = stock.copy()
    data["PART_NUMBER"] = data["PART_NUMBER"].apply(normalize_part_number)
    data = data[data["PART_NUMBER"].ne("")].copy()

    columns = [
        "PART_NUMBER", "JUMLAH_CATATAN",
        "JUMLAH_DESKRIPSI", "VARIASI_DESKRIPSI",
        "JUMLAH_BRAND", "VARIASI_BRAND",
        "JUMLAH_SHELF", "VARIASI_SHELF"
    ]

    if data.empty:
        return pd.DataFrame(columns=columns)

    def unique_values(series):
        return sorted({
            str(value).strip()
            for value in series
            if pd.notna(value)
            and str(value).strip()
            and str(value).strip().lower()
            not in (UNKNOWN_VALUES | {"tidak diketahui"})
        })

    records = []

    for part_number, group in data.groupby("PART_NUMBER", sort=True):
        if len(group) <= 1:
            continue

        descriptions = unique_values(
            group["DESCRIPTION"] if "DESCRIPTION" in group else pd.Series(dtype=object)
        )
        brands = unique_values(
            group["BRAND"] if "BRAND" in group else pd.Series(dtype=object)
        )
        shelves = unique_values(
            group["SHELF"] if "SHELF" in group else pd.Series(dtype=object)
        )

        records.append({
            "PART_NUMBER": part_number,
            "JUMLAH_CATATAN": int(len(group)),
            "JUMLAH_DESKRIPSI": len(descriptions),
            "VARIASI_DESKRIPSI": " / ".join(descriptions) if descriptions else "-",
            "JUMLAH_BRAND": len(brands),
            "VARIASI_BRAND": " / ".join(brands) if brands else "-",
            "JUMLAH_SHELF": len(shelves),
            "VARIASI_SHELF": " / ".join(shelves) if shelves else "-",
        })

    result = pd.DataFrame(records)

    if result.empty:
        return pd.DataFrame(columns=columns)

    return result.sort_values(
        ["JUMLAH_CATATAN", "PART_NUMBER"],
        ascending=[False, True]
    ).reset_index(drop=True)