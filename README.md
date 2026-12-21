# Universal Adversarial Perturbations on a Tiny Vision-Language Model

Team project for the **EA Adversarial ML** course at École polytechnique, by Eva Tu, Josue Arbulú Pastor, Gurvan Nkouathio Kemnhou, Raathijan Kathir and David Niddam.

> 📄 **The project report is [`Universal_Perturbation_On_A_TinyVLM.pdf`](Universal_Perturbation_On_A_TinyVLM.pdf).**
> It holds the full method, every result with its confidence interval, the defenses, the limitations and the appendix with reproducibility details. This README only gives a short overview of the project and of what the repository contains.

## The project in short

We started from the paper **"Universal Adversarial Perturbations"** (Moosavi-Dezfooli et al., CVPR 2017): a single, nearly invisible noise pattern that fools an image classifier on most images. We first reproduced it on ImageNet classifiers (CNNs and Vision Transformers). We then carried the idea over to a **tiny vision-language model, SmolVLM-256M**, which describes images in text and is small enough to run on a phone.

Main findings (see the report for details and intervals):

- **One label-free perturbation** (ε = 10/255), built on 500 images by pushing the vision encoder's tokens away from their clean values, changes **71.5 %** of the captions of unseen images (splitting off) and **60.5 %** in the default tiled setup, against at most 4 % for random noise.
- **The attack lives in the global tile.** SmolVLM cuts each image into 16 local tiles plus one downscaled global view. The model reads its answer mostly from that global tile, so attacking it alone is enough.
- **Modelling the processor's resize** while training raises the attack to **85.5 %**. Targeting **middle encoder layers** together with the output reaches **83.5 %** and transfers better to SmolVLM-500M.
- **Defenses:** seven defenses look almost perfect against the fixed perturbation (1.5–8.5 % of captions changed), but the strongest **adaptive attacker** still changes **31–62.5 %**. No defense wins on both robustness and clean cost, and defending only the global tile is the weakest option, because the perturbation simply moves onto the local tiles.

## What is in this repository

```
EA_adversarial/
├── Universal_Perturbation_On_A_TinyVLM.pdf   ← THE PROJECT REPORT
│
├── smol_exp/            ← main work: UAPs on SmolVLM (the experiments of the report)
│   ├── 01_… to 15_….ipynb   one notebook per experiment (training, tiling, budget sweep,
│   │                        defenses, adaptive attacks, middle layers, resize modelling…)
│   ├── uap_smolvlm/         saved perturbations (.npy/.pt), result JSONs and figures
│   ├── reruns_code/         scripts for the re-runs and the middle-layer / transfer study
│   ├── minivlm/             earlier exploratory work on a mini VLM (code, results, reports)
│   └── readme.md            team work plan after the review of the first draft
│
├── stats_audit/         ← statistical audit: Wilson intervals, McNemar tests, provenance of every number
├── paper_latex/         ← LaTeX sources of the report (CVPR template), figure scripts, earlier drafts
├── figures/             ← figures from the exploratory phase
│
├── UAP Notebooks/       ← first replication of the 2017 paper on GoogLeNet (Colab, ImageNetV2)
├── Experiments ViT/     ← PyTorch port of the authors' code: replication on ImageNet (81 % on ResNet-50),
│                          six architectures incl. ViTs, and a noise defense vs. an adaptive (EOT) attacker
└── Interesting Papers/  ← recent papers that build on the original UAP work, with our summary
```

**Where to start:** read the report, then the `smol_exp/` notebooks in order. Appendix F of the report lists the library versions and GPUs used (results can change slightly with other `transformers` versions). The experiments of Sections 4.1 and 4.3 are in notebook 13 and `smol_exp/reruns_code/`; Section 4.4 is in notebook 15.

**Large files:** the fine-tuned encoder checkpoints (`smol_exp/uap_smolvlm/encoder_FT-*.pt`) are over GitHub's 100 MB limit and are not in the repository; they are kept in the team's shared Google Drive folder.

The classifier experiments (`UAP Notebooks/`, `Experiments ViT/`) were the first phase of the project; `Experiments ViT/python/README.md` explains how to run them.

## Main references

1. S.-M. Moosavi-Dezfooli, A. Fawzi, O. Fawzi, P. Frossard. *Universal adversarial perturbations*. CVPR 2017. [arXiv:1610.08401](https://arxiv.org/abs/1610.08401)
2. A. Marafioti et al. *SmolVLM: Redefining small and efficient multimodal models*. 2025. [arXiv:2504.05299](https://arxiv.org/abs/2504.05299)
3. H.-S. Kim et al. *Exploiting vision encoder vulnerabilities for universal adversarial perturbations on large vision-language models* (VEV-UAP). 2024. [arXiv:2412.08108](https://arxiv.org/abs/2412.08108)

The full reference list is in the report. The PyTorch port in `Experiments ViT/` is a fork of the authors' official code, [LTS4/universal](https://github.com/LTS4/universal).
