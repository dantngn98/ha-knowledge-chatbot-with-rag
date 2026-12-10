"""Chunk headers, page mapping, tokenizer and alias expansion."""
from omega_rag.corpus import HANDBOOK, expand_query, parse_pages, printed_to_pdf_page, relevant_set
from omega_rag.ingest import page_annotations
from omega_rag.retrieval import tokenize



def test_variant_annotations():
    std = page_annotations("x_Tech_Tiers_mRIC.pdf", "Matrices: L, M, P\nBattery: Lithium-ion", True)
    cc = page_annotations("x_Tech_Tiers_mRIC.pdf", "Matrices: L, M, P, UP\nCUSTOM\nCASED", True)
    itc = page_annotations("x_Tech_Tiers_ITC.pdf", "Matrices: L, M, P, UP", False)
    assert "variant: standard (not Custom Cased)" in std and "Matrices: L, M, P" in std
    assert "variant: Custom Cased" in cc and "Matrices: L, M, P, UP" in cc
    assert itc == ["Matrices: L, M, P, UP"]  # no variant label on sheets without a Custom Cased page
    flyer = page_annotations("Health.pdf", "Respiratory Rate* NEW\n*Omega AI Only", False)
    assert flyer == ["footnotes: *Omega AI Only"]


def test_page_mapping_and_ranges():
    assert printed_to_pdf_page(HANDBOOK, 17) == 9
    assert printed_to_pdf_page(HANDBOOK, 30) == 16
    assert printed_to_pdf_page("other.pdf", 3) == 3
    assert parse_pages("1–2") == [1, 2] and parse_pages("1-2") == [1, 2]
    assert relevant_set(HANDBOOK, "17 (trap: 21)") == {(HANDBOOK, 9)}
    assert relevant_set("None (distractor: x.pdf)", "-") == set()
    assert relevant_set(f"{HANDBOOK}; flyer.pdf", "22; 1") == {(HANDBOOK, 12), ("flyer.pdf", 1)}


def test_tokenizer_keeps_identifiers():
    toks = tokenize("StarLink Premium Charger 3.0 P00014593 Omega AI+ RIC 312")
    for t in ("p00014593", "3.0", "ai+", "312"):
        assert t in toks


def test_alias_expansion():
    assert "micro Receiver-In-Canal" in expand_query("UP receiver for the mRIC R?")
    assert expand_query("What is QuickSIN?") == "What is QuickSIN?"
