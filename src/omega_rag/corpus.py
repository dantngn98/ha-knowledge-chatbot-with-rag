"""Corpus knowledge from v1 (titles, handbook page mapping, relevance labels) plus query aliases."""
from __future__ import annotations

import re

import pandas as pd

HANDBOOK = "Starkey_Technical_Product_Handbook.pdf"

# Titles go into every chunk header. Both product names are included because the 2025
# flyers say "Omega AI" while the 2026 sheets and handbook say "Omega AI+".
TITLES = {
    "Starkey_Omega_AI__Wireless_Tech_Tiers_ITC_R.pdf": "Omega AI+ (Omega AI) ITC R In-The-Canal Rechargeable - technical data sheet",
    "Starkey_Omega_AI__Wireless_Tech_Tiers_RIC_312.pdf": "Omega AI+ (Omega AI) RIC 312 Receiver-In-Canal - technical data sheet",
    "Starkey_Omega_AI__Wireless_Tech_Tiers_mRIC_R_LED.pdf": "Omega AI+ (Omega AI) mRIC R micro Receiver-In-Canal Rechargeable - technical data sheet",
    "Starkey_Omega_AI__Non-Wireless_Tech_Tiers_CIC_R_NW.pdf": "Omega AI+ (Omega AI) CIC R NW Completely-In-Canal Rechargeable Non-Wireless - technical data sheet",
    "Starkey_Omega_AI__Non-Wireless_Tech_Tiers_IIC_NW.pdf": "Omega AI+ (Omega AI) IIC NW Invisible-In-Canal Non-Wireless - technical data sheet",
    HANDBOOK: "Starkey Technical Product Handbook, Fall 2026 (Omega AI+)",
    "Starkey_Accessory_Compatiblity_Guide_-_Fall_26.pdf": "Starkey Accessory Compatibility Guide, Fall 2026 (chargers, accessories, apps)",
    "DNN_360_Feature_Summary.pdf": "DNN 360 feature summary (Omega AI), Nov 2025",
    "Health_and_Wellness_Feature_Summary.pdf": "Health and Wellness feature summary (Omega AI & Edge AI), Nov 2025",
    "LE_Audio_Feature_Summary_-_O.pdf": "Bluetooth LE Audio and Auracast feature summary (Omega AI & Edge AI), Feb 2026",
}


ALIASES = {
    r"\bomega ai\+?": "Omega AI+ Omega AI",
    r"\bmric\b": "mRIC micro Receiver-In-Canal",
    r"\bric\b": "RIC Receiver-In-Canal",
    r"\bitc\b": "ITC In-The-Canal",
    r"\biic\b": "IIC Invisible-In-Canal",
    r"\bcic\b": "CIC Completely-In-Canal",
    r"\bnw\b": "NW Non-Wireless",
    r"\bauracast\b": "Auracast LE Audio",
    r"\bcustom[- ]?cased\b": "Custom Cased CUSTOM CASED",
}


def printed_to_pdf_page(fname: str, printed: int) -> int:
    """The handbook PDF stores two printed pages per PDF page. Other files are 1:1."""
    return printed // 2 + 1 if fname == HANDBOOK else printed


def expand_query(query: str) -> str:
    extra = [exp for pat, exp in ALIASES.items() if re.search(pat, query, flags=re.I)]
    return query if not extra else f"{query} ({' '.join(extra)})"


def parse_pages(text: str) -> list[int]:
    """'1-2' -> [1, 2]; '17' -> [17]. Accepts both hyphen and en dash ranges."""
    pages: list[int] = []
    for a, b, single in re.findall(r"(\d+)\s*[–-]\s*(\d+)|(\d+)", text):
        pages.extend(range(int(a), int(b) + 1) if a else [int(single)])
    return pages


def relevant_set(src_cell, page_cell) -> set[tuple[str, int]]:
    """(file, pdf_page) pairs that count as a correct retrieval.

    Text in parentheses (e.g. 'trap: 21') is ignored. An empty set marks an
    unanswerable question. 'Handbook 22; flyer 1' style cells pair pages with files.
    """
    src = "" if pd.isna(src_cell) else str(src_cell)
    if not src.strip() or src.strip().lower().startswith("none"):
        return set()
    files = [s.strip() for s in src.split(";") if s.strip().lower().endswith(".pdf")]
    page_txt = re.sub(r"\(.*?\)", "", "" if pd.isna(page_cell) else str(page_cell))
    parts = [p for p in page_txt.split(";") if p.strip()]
    rel: set[tuple[str, int]] = set()
    if len(parts) == len(files) and len(files) > 1:
        for f, part in zip(files, parts):
            rel |= {(f, printed_to_pdf_page(f, p)) for p in parse_pages(part)}
    else:
        for f in files:
            rel |= {(f, printed_to_pdf_page(f, p)) for p in parse_pages(page_txt)}
    return rel
