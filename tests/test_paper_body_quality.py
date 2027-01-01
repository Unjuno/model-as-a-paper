from scripts.tokenize_research_shards import body_quality


def test_repeated_document_markers_do_not_automatically_reject_a_paper():
    prose = "The result follows from the measured distribution and supports the conclusion. " * 30
    body = (r"\documentclass{article}\begin{document}\section{Results}" + prose
            + r"\begin{verbatim}\begin{document} sample \end{verbatim}" + prose
            + r"\end{document}\end{document}")
    assert body_quality(body, "resolved") == "screened"


def test_plain_tex_with_structure_and_terminal_marker_is_screened():
    prose = "We compare the observations and derive the following result. " * 30
    body = r"\documentstyle{article}\title{A study}\section{Results}" + prose + r"\bye"
    assert body_quality(body, "single") == "screened"


def test_unstructured_markerless_and_one_sided_documents_remain_for_review():
    assert body_quality("An unstructured text. " * 50, "single") == "review_document_boundaries"
    one_sided = r"\begin{document}\section{Results}" + "A result. " * 100
    assert body_quality(one_sided, "single") == "review_document_boundaries"


def test_fallback_and_short_or_nul_bodies_remain_flagged():
    prose = "A coherent paper body with measurable observations. " * 30
    body = r"\begin{document}\section{Results}" + prose + r"\end{document}"
    assert body_quality(body, "fallback") == "review_concatenated_files"
    assert body_quality("short", "single") == "short_or_nul"
    assert body_quality(body + "\x00", "single") == "short_or_nul"
