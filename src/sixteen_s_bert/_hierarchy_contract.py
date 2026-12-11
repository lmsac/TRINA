"""Shared domain constants for routed hierarchy prediction."""

ROUTING_LABELS = (
    "Acidobacteriota",
    "Actinomycetota",
    "Bacillota",
    "Bacteroidota",
    "Chloroflexota",
    "Cyanobacteriota",
    "Planctomycetota",
    "Pseudomonadota",
    "Thermodesulfobacteriota",
    "Verrucomicrobiota",
    "Other Bacteria",
    "Archaea",
    "Other",
)
ROUTABLE_LABELS = ROUTING_LABELS[:-1]
NAMED_BACTERIAL_PHYLA = frozenset(ROUTING_LABELS[:10])
TAXONOMY_RANKS = ("domain", "phylum", "class", "order", "family", "genus")
DOWNSTREAM_RANKS = ("class", "order", "family", "genus")


def _hierarchy_output_columns():
    columns = [
        "prediction_mode",
        "prediction_status",
        "prediction_error_code",
        "prediction_error_detail",
        "routing_label",
        "routing_confidence",
    ]
    columns.extend(f"predicted_{rank}" for rank in TAXONOMY_RANKS)
    columns.extend(f"predicted_{rank}_source" for rank in TAXONOMY_RANKS)
    for rank in DOWNSTREAM_RANKS:
        columns.extend(
            (
                f"{rank}_raw_label",
                f"{rank}_raw_confidence",
                f"{rank}_confidence",
                f"{rank}_confidence_status",
                f"{rank}_tree_override",
            )
        )
    columns.extend(
        (
            "threshold_reached",
            "fill_anchor_rank",
            "taxonomy_consistent",
            "conflict_ranks",
        )
    )
    return tuple(columns)


HIERARCHY_OUTPUT_COLUMNS = _hierarchy_output_columns()
