"""Explicit FORCE 2020 class mapping: original code -> index -> name.

The index order is the one used by the official starter notebook and the
official penalty matrix (`penalty_matrix.npy`), so A[i, j] is indexed by these
class ids. No classes are merged or remapped.
"""
CLASSES = [
    # (FORCE code, index, name)
    (30000, 0, "Sandstone"),
    (65030, 1, "Sandstone/Shale"),
    (65000, 2, "Shale"),
    (80000, 3, "Marl"),
    (74000, 4, "Dolomite"),
    (70000, 5, "Limestone"),
    (70032, 6, "Chalk"),
    (88000, 7, "Halite"),
    (86000, 8, "Anhydrite"),
    (99000, 9, "Tuff"),
    (90000, 10, "Coal"),
    (93000, 11, "Basement"),
]
N_CLASSES = len(CLASSES)
CODE_TO_IDX = {code: idx for code, idx, _ in CLASSES}
IDX_TO_CODE = {idx: code for code, idx, _ in CLASSES}
CLASS_NAMES = [name for _, _, name in CLASSES]
SHALE_IDX = CODE_TO_IDX[65000]

LABEL_COL = "FORCE_2020_LITHOFACIES_LITHOLOGY"

# Base logs used as model inputs. Logs with >70 % missing in training or
# inconsistent availability across sets (SGR, DTS, DCAL, RMIC, RXO, ROPA,
# MUDWEIGHT, RSHA, ROP) are not used.
BASE_LOGS = ["CALI", "BS", "RHOB", "GR", "NPHI", "PEF", "DTC", "SP", "DRHO", "RMED", "RDEP"]
LOG10_LOGS = {"RMED", "RDEP"}
LOCATION_COLS = ["X_LOC", "Y_LOC", "Z_LOC"]
CAT_COLS = ["GROUP", "FORMATION"]
