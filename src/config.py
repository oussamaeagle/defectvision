"""Configuration centrale : chemins, catégories, hyperparamètres."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "mvtec"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

# 2 objets mécaniques + 2 textures. metal_nut contient une classe de défaut
# « flip » (écrou retourné) : pas de symétrie en augmentation pour cette catégorie.
CATEGORIES = ["screw", "metal_nut", "grid", "carpet"]
TEXTURES = {"grid", "carpet"}
NO_FLIP = {"metal_nut"}

SEED = 0
NUM_THREADS = 2
VAL_FRACTION = 0.15  # part des images « good » du train mises de côté (seuil, suivi)

# Autoencodeurs
AE_SIZE = 128
AE_LATENT = 128
AE_WIDTHS = (16, 32, 64, 128)
AE_EPOCHS = 15
AE_MAX_MINUTES = 4.5  # garde-fou : CPU partagé avec d autres calculs
AE_BATCH = 16
AE_LR = 2e-3

# PaDiM
PADIM_SIZE = 224
PADIM_DIMS = 100  # dimensions tirées au hasard parmi les 448 de ResNet18 (couches 1-3)

# Seuils (choisis uniquement sur les images « good » de validation)
IMAGE_THR_QUANTILE = 0.99
PIXEL_THR_QUANTILE = 0.995

METHODS = ["ae_l2", "ae_ssim", "padim"]
METHOD_LABELS = {
    "ae_l2": "AE (MSE)",
    "ae_ssim": "AE (SSIM + L1)",
    "padim": "PaDiM (ResNet18)",
}
