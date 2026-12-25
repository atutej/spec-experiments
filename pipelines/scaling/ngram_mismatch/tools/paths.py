"""The only place paths are defined for the n-gram mismatch study."""
from pathlib import Path

PROJECT_ROOT = Path("/scratch/09749/atutej/marin_speculator")
# Matched-regen paired stores: per row, the original conversation (orig_*) and the target's own regeneration (tg_*), both tokenized for Dr. Doom.
STORES = {
    "datakit": PROJECT_ROOT / "runs/matched_regen/datakit_full/paired",
    "nemotron_v2": PROJECT_ROOT / "runs/matched_regen/nemotron_v2_full/paired",
    "perfectblend": PROJECT_ROOT / "runs/matched_regen/perfectblend_full/paired",
}
DRDOOM_MODEL = "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom"
# Nemotron-Cascade-2 version.
CASCADE_MODEL = "nvidia/Nemotron-Cascade-2-30B-A3B"
CASCADE_RAW = PROJECT_ROOT / "data/scaling/ngram_mismatch/cascade_raw"
CASCADE_CORPORA = PROJECT_ROOT / "data/scaling/ngram_mismatch/cascade_corpora"
CASCADE_ROLLOUTS = PROJECT_ROOT / "runs/scaling/ngram_mismatch/cascade_rollouts"
