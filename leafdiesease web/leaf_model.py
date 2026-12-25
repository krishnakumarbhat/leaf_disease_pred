"""Grape leaf diseases from a photo: features (HoG, LBP, GLCM), training, and prediction.

    python leaf_model.py compare DATA     # table: every feature with SVM and KNN, five-fold, no leaf on both sides
    python leaf_model.py train DATA       # writes model.joblib with the best combination
    python leaf_model.py photo.jpg        # one prediction

DATA is a clone of https://github.com/spMohanty/PlantVillage-Dataset (raw/color/Grape___* and leaf_grouping are enough).
"""
import json
import pathlib
import sys

import joblib
import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODEL = pathlib.Path(__file__).with_name("model.joblib")
CLASSES = {"Grape___Black_rot": "black rot", "Grape___Esca_(Black_Measles)": "measles (esca)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "leaf blight", "Grape___healthy": "healthy"}


def gray(image, size):
    return np.asarray(image.convert("L").resize((size, size)))


def hog_features(image):
    return hog(gray(image, 80), orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), transform_sqrt=True)


def lbp_features(image):
    codes = local_binary_pattern(gray(image, 256), 8, 1, method="uniform")
    return np.bincount(codes.astype(int).ravel(), minlength=10) / codes.size


def glcm_features(image):
    table = graycomatrix(gray(image, 256) // 8, [1, 3], [0, np.pi / 2], levels=32, symmetric=True, normed=True)
    return np.concatenate([graycoprops(table, p).ravel() for p in ("contrast", "homogeneity", "energy", "correlation")])


def all_features(image):
    return np.concatenate([f(image) for f in (hog_features, lbp_features, glcm_features)])


FEATURES = {"LBP": lbp_features, "GLCM": glcm_features, "HoG": hog_features, "HoG + LBP + GLCM": all_features}
CLASSIFIERS = {"SVM": lambda: SVC(C=10), "KNN": lambda: KNeighborsClassifier(9)}


def pipeline(classifier, width):
    """PCA only for long features: it makes the model small and does not hurt."""
    return make_pipeline(StandardScaler(), *([PCA(120, random_state=0)] if width > 200 else []), CLASSIFIERS[classifier]())


def read(data):
    """Images, class numbers, and the number of the leaf: some leaves were photographed several times."""
    data = pathlib.Path(data)
    same = json.loads((data / "leaf_grouping" / "leaf-map.json").read_text())
    images, y, leaf = [], [], []
    for number, folder in enumerate(CLASSES):
        for file in sorted((data / "raw" / "color" / folder).iterdir()):
            with Image.open(file) as photo:
                images.append(photo.convert("RGB"))
            y.append(number)
            leaf.append(leaf_of(file, same))
    return images, np.array(y), np.unique(leaf, return_inverse=True)[1]


def leaf_of(file, same):
    key = file.stem.split("___")[-1].split("copy")[0].strip().lower()
    return f"{file.parent.name}/{min(same[key])}" if key in same else f"{file.parent.name}/{key}"


def table_of(f, images):
    """One row of features per photo, on four processor cores."""
    return np.array(joblib.Parallel(n_jobs=4, batch_size=64)(joblib.delayed(f)(i) for i in images), dtype=np.float32)


def folds(x, y, leaf):
    return StratifiedGroupKFold(5, shuffle=True, random_state=0).split(x, y, leaf)


def compare(data):
    images, y, leaf = read(data)
    print(f"{len(y)} photos of {len(set(leaf))} leaves, classes {np.bincount(y)}; the largest class alone gives {np.bincount(y).max() / len(y):.3f}", flush=True)
    print("| Features | Classifier | Accuracy | Balanced accuracy |\n|---|---|---|---|")
    for name, f in FEATURES.items():
        x = table_of(f, images)
        for classifier in CLASSIFIERS:
            guess = np.empty_like(y)
            parts = []
            for fit, test in folds(x, y, leaf):
                guess[test] = pipeline(classifier, x.shape[1]).fit(x[fit], y[fit]).predict(x[test])
                parts.append(accuracy_score(y[test], guess[test]))
            print(f"| {name} | {classifier} | {accuracy_score(y, guess):.3f} (folds {min(parts):.3f} to {max(parts):.3f}) | {balanced_accuracy_score(y, guess):.3f} |", flush=True)
            if (name, classifier) == ("HoG + LBP + GLCM", "SVM"):
                table = confusion_matrix(y, guess)
    print("Rows: true class, columns: answer of the last SVM. Order:", ", ".join(CLASSES.values()))
    print(table)


def train(data):
    images, y, _ = read(data)
    x = table_of(FEATURES["HoG + LBP + GLCM"], images)
    joblib.dump({"model": pipeline("SVM", x.shape[1]).fit(x, y), "classes": list(CLASSES.values())}, MODEL, compress=3)
    print(MODEL, MODEL.stat().st_size // 1024, "KB")


def detect_leaf_disease(photo, saved=None):
    """Name of the disease; `photo` is a path or an open file."""
    saved = saved or joblib.load(MODEL)
    with Image.open(photo) as image:
        x = FEATURES["HoG + LBP + GLCM"](image.convert("RGB")).astype(np.float32)
    return saved["classes"][int(saved["model"].predict(x[None])[0])]


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("compare", "train"):
        {"compare": compare, "train": train}[sys.argv[1]](sys.argv[2])
    elif len(sys.argv) == 2:
        print(detect_leaf_disease(sys.argv[1]))
    else:
        sys.exit(__doc__)
