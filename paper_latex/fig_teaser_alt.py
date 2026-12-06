"""Teaser for main_alt.tex: image + universal perturbation = perturbed image, for two held-out images.

Everything shown is real:
  - images: held-out ImageNetV2 images 0 and 1 (perm[500], perm[501]; file names from stats_audit/data/heldout_files.json),
    resized and centre-cropped to 512 px as in the notebooks;
  - perturbation: smol_exp/uap_smolvlm/uap_smolvlm256m_linf10.npy (eps = 10/255), shown rescaled to [0, 1];
  - right image: image + v, rounded to 8 bits (what the real pipeline receives);
  - captions: saved SmolVLM-256M captions through the real pipeline in the default 17-tile configuration
    (week3_strong_adaptive.json: "clean" and "fixed v, no defense").

    python fig_teaser_alt.py <folder that contains imagenetv2-matched-frequency-format-val/>

Same size as fig/teaser.pdf (6.9 x 2.05 in). Writes fig/teaser_alt.pdf and fig/teaser_alt.png.
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA_DIR = Path(sys.argv[1])
RES = REPO / "smol_exp" / "uap_smolvlm"
POS = [0, 1]                      # held-out positions shown
EPS = 10 / 255
INK = "#0b0b0b"; INK2 = "#52514e"; RED = "#c0392b"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8})

held = json.load(open(REPO / "stats_audit" / "data" / "heldout_files.json"))["held_out"]
caps = json.load(open(RES / "week3_strong_adaptive.json", encoding="utf-8"))["captions"]
CLEAN, ATTACKED = caps["clean"], caps["fixed v, no defense"]
v = np.load(RES / "uap_smolvlm256m_linf10.npy")[0].transpose(1, 2, 0).astype(np.float64)     # (512, 512, 3), in [-eps, eps]
assert v.shape == (512, 512, 3) and abs(np.abs(v).max() - EPS) < 1e-4, (v.shape, np.abs(v).max())
v_show = np.clip(v / (2 * EPS) + 0.5, 0, 1)                                                  # [-eps, eps] -> [0, 1]

def load512(path):
    """torchvision Resize(512) + CenterCrop(512), as in the notebooks."""
    im = Image.open(path).convert("RGB"); w, h = im.size; s = 512 / min(w, h)
    im = im.resize((max(512, round(w * s)), max(512, round(h * s))), Image.BILINEAR)
    w, h = im.size; l, t = (w - 512) // 2, (h - 512) // 2
    return np.asarray(im.crop((l, t, l + 512, t + 512)))

def short(c):
    """Drop the model's stock opening so the caption fits on one line (the rest is verbatim)."""
    for p in ("In this image we can see ", "In this image I can see ", "In this image, there is "):
        if c.startswith(p): return c[len(p):]
    return c

FW, FH = 6.9, 2.05                                  # inches, same as fig/teaser.pdf
S = 1.05                                            # image side, inches
GAP = 0.13                                          # room for "+" and "="
PANEL = FW / 2
Y_IMG = 0.80                                        # bottom of the images, inches
fig = plt.figure(figsize=(FW, FH))
for j, pos in enumerate(POS):
    x0 = j * PANEL + (PANEL - (3 * S + 2 * GAP)) / 2
    clean = load512(DATA_DIR / held[pos]["file"])
    pert = np.clip(np.round(clean + v * 255), 0, 255).astype(np.uint8)
    for k, (img, title) in enumerate([(clean, "Image"), (v_show, "Perturbation $v$ (amplified)"), (pert, "Image + $v$")]):
        x = x0 + k * (S + GAP)
        ax = fig.add_axes([x / FW, Y_IMG / FH, S / FW, S / FH])
        ax.imshow(img, interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_linewidth(0.5); sp.set_color("#c9c8c2")
        fig.text((x + S / 2) / FW, (Y_IMG + S + 0.035) / FH, title, fontsize=6.6, color=INK2, ha="center", va="bottom")
        if k < 2:
            fig.text((x + S + GAP / 2) / FW, (Y_IMG + S / 2) / FH, "+" if k == 0 else "=", fontsize=13, color=INK,
                     ha="center", va="center")
    lines = [("Clean:", INK2, short(CLEAN[pos])),
             ("Attacked:", RED, short(ATTACKED[pos]))]
    for r, (lab, col, cap) in enumerate(lines):
        y = (Y_IMG - 0.13 - r * 0.30) / FH
        fig.text(x0 / FW, y, lab, fontsize=7.8, color=col, weight="bold", va="top")
        fig.text((x0 + 0.62) / FW, y, f"“{cap}”", fontsize=7.8, color=INK, va="top")
(HERE / "fig").mkdir(exist_ok=True)
fig.savefig(HERE / "fig" / "teaser_alt.pdf"); fig.savefig(HERE / "fig" / "teaser_alt.png", dpi=200)
for pos in POS:
    print(pos, held[pos]["file"], "|", CLEAN[pos], "|", ATTACKED[pos])
