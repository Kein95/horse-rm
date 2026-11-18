"""Shared architecture constants and the base training recipe.

These are the defaults the recipe is built on (multi-frame configuration).
Per-dataset settings (resolution, frame count, charset, epochs, fold scheme)
are supplied through ``configs/*.yaml`` and override the values here. The base
recipe is shared across all datasets; only those few axes differ.
"""

# --- Charset (36 alphanumerics; index 0 reserved as blank/EOS-pad sentinel) ---
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR2IDX = {c: i + 1 for i, c in enumerate(CHARS)}   # 1..36
IDX2CHAR = {i + 1: c for i, c in enumerate(CHARS)}
IDX2CHAR[0] = ""
NUM_CLASSES = len(CHARS) + 1                          # 37 (chars + blank)

# --- PARSeq vocabulary (charset extended with special tokens) ---
BOS_ID = NUM_CLASSES          # 37
EOS_ID = NUM_CLASSES + 1      # 38
PAD_ID = NUM_CLASSES + 2      # 39
PARSEQ_VOCAB = NUM_CLASSES + 3   # 40 = blank(0) + chars(1..36) + BOS + EOS + PAD
PARSEQ_HEAD_OUT = NUM_CLASSES    # 37 output classes (0..36)
MAX_PLATE_LEN = 7                # fixed-length plates (Brazilian/Mercosur)
PARSEQ_REFINE_ITERS = 2          # AR+refine cloze passes
PARSEQ_NUM_LAYERS = 1            # full PARSeq: single decoder layer
PARSEQ_NHEADS = 8
PARSEQ_MAX_GEN_PERMS = 6         # K permutations for permutation language modelling
PARSEQ_DECODE_MODES = ["ar", "nar", "ar_refine"]
ENSEMBLE_TEMP = 1.0              # per-mode soft-vote temperature (plain softmax)

# --- Image geometry (multi-frame base recipe) ---
IMG_HEIGHT, IMG_WIDTH = 36, 96
NUM_FRAMES = 5

# --- Reproducibility ---
SEED = 42

# --- Cross-validation (stratified scenario-balanced pool) ---
NUM_FOLDS = 5
SCENARIO_B_POOL = 10000          # full pool: 2000 Brazilian + 8000 Mercosur layouts
VAL_PER_FOLD = 2000
VAL_BRA_QUOTA = 400
VAL_MER_QUOTA = 1600

# --- Optimisation ---
BATCH_SIZE = 64
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0
NUM_EPOCHS = 30
PATIENCE = 5

# --- SVTRv2-Base encoder ---
SVTR_DIMS = [128, 256, 384]
SVTR_DEPTHS = [6, 6, 6]
SVTR_NUM_HEADS = [4, 8, 12]
SVTR_MIXER = [
    ["Conv"] * 6,
    ["Conv", "Conv", "FGlobal", "Global", "Global", "Global"],
    ["Global"] * 6,
]
SVTR_SUB_K = [[1, 1], [2, 1], [-1, -1]]
SVTR_DROP_PATH = 0.2
SVTR_MLP_RATIO = 4
SVTR_USE_POS_EMBED = False

# --- Edge prior / EMA / augmentation ---
LAMBDA_EDGE = 0.1                # weight on the edge-imagination L1 term
EMA_DECAY = 0.99
EMA_WARMUP = 5
USE_SYNTHETIC = True
USE_STN = True
USE_EDGE = True                  # set False for the edge-off regime-map ablation

# --- Layout-constrained decoding ---
USE_LAYOUT_CONSTRAINT = True

# --- Strip-occlusion augmentation ---
OCCLUSION_MASK_PROB = 0.2
OCCLUSION_STRIP_WIDTH = 4
USE_OCCLUSION_MASK = True
