"""The only place paths are defined for the n-gram mismatch study."""
from pathlib import Path

PROJECT_ROOT = Path("/scratch/09749/atutej/marin_speculator")
# Matched-regen paired stores: per row, the original conversation (orig_*) and the target's own regeneration (tg_*), both tokenized for Dr. Doom.
STORES = {
    "datakit": PROJECT_ROOT / "runs/matched_regen/datakit_full/paired",
    "nemotron_v2": PROJECT_ROOT / "runs/matched_regen/nemotron_v2_full/paired",
    "perfectblend": PROJECT_ROOT / "runs/matched_regen/perfectblend_full/paired",
}
