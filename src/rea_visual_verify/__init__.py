"""rea-visual-verify: CPU-only visual fidelity, infographic parity, and design-tree tools."""

from .design_tree import (
    classify_depth,
    classify_zone,
    decompose_design_tree,
    evaluate_mutation_gate,
)
from .poster_decompose import (
    analyze_palette,
    check_ocr_claim_parity,
    compute_layout_vector,
    detect_opaque_cards,
    layout_correlation,
    oklab_distance,
    retrieve_mmr_references,
    wcag_contrast,
)
from .visual_match import compare_visual_pair, compute_edge_iou, compute_worst_zones

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "analyze_palette",
    "check_ocr_claim_parity",
    "classify_depth",
    "classify_zone",
    "compare_visual_pair",
    "compute_edge_iou",
    "compute_layout_vector",
    "compute_worst_zones",
    "decompose_design_tree",
    "detect_opaque_cards",
    "evaluate_mutation_gate",
    "layout_correlation",
    "oklab_distance",
    "retrieve_mmr_references",
    "wcag_contrast",
]
