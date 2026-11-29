# What Does Privacy Cost? Federated Facial Expression Recognition

CSBP 499 semester project, topic #10 (Privacy Preserving Federated Affect Recognition).

Five simulated institutions each hold labelled face images they may not share. They train
one shared expression model with FedAvg, where only model weights travel. We measure what
that costs compared with normal centralized training: accuracy, communication, fairness
across sites and privacy leakage. Labels are FER+ (10 annotators per image, majority vote,
8 classes). Three real pretrained models are compared:

| Model | What is trained | Values that travel per site per round |
| --- | --- | --- |
| **ResNet-18** (ImageNet weights) | Everything, at 112 px | 11.2 M (≈45 MB in fp32) |
| **CLIP ViT-B/16 + LoRA** | Rank-8 adapters on attention q and v in all 12 layers + a linear head, at 224 px | ≈0.3 M (≈1.2 MB) |
| **CLIP ViT-B/16 + linear head** | Only a linear layer on frozen features | ≈4 k (≈16 KB) |

The head's backbone (CLIP vs DINOv2) is chosen on the public validation split. The small CNN
from the first version can still be run (`--backbone cnn`) as a from-scratch reference.

## Research question and hypotheses

**RQ.** With FER+ split across 5 sites, how much macro-F1 does federated training lose
compared with centralized training as label skew grows, at what communication cost, and who
pays for it?

- **H1** On an even split, FedAvg is within 2 macro-F1 points of centralized training that
  gets the same number of passes over the data.
- **H2** Accuracy falls as label skew grows (Dirichlet α = 100 → 0.5 → 0.1).
- **H3** Adapting a pretrained model through a few trainable values (LoRA, linear head)
  matches full fine-tuning at a small fraction of the communication.
- **H4** Weighting every site equally, instead of by its size, raises the worst-served site
  under strong skew.
- **H5** Letting each site fine-tune the final layer on its own data (personalization)
  raises the worst-served site under strong skew.
- **H6** FedProx, with μ tuned on the validation split, beats FedAvg under skew.
- **H7** Uploading updates in 16-bit floats halves the upload with under 1 point of loss.

`results_v3/summary.md` gives a verdict for each one, per model, from the measured numbers.
Differences are paired by seed and only called "supported" when the mean gain is larger than
its spread across seeds.

## Setup (WSL Ubuntu, RTX 50-series)

```
cd ~/projects/CSBP499
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

Install check on fake data with random weights (a few minutes, no dataset or internet):

```
FEDFER_RANDOM_INIT=1 python run_all.py --synthetic --smoke --out results_smoke --data data_smoke
```

The first real run downloads ResNet-18 (≈45 MB), CLIP ViT-B/16 (≈600 MB) and DINOv2-small
(≈90 MB) once. After that everything runs offline.

## Data

FER+ needs the **CSV version** of FER2013, because its labels are matched by row:

1. `data/fer2013.csv` from the Kaggle "Challenges in Representation Learning: Facial
   Expression Recognition Challenge" page (Data tab; you must join the competition, which
   needs a phone-verified Kaggle account). `icml_face_data.csv` from the same page also works.
2. `data/fer2013new.csv` from github.com/microsoft/FERPlus.

| Split | Images (FER+) | Used for |
| --- | --- | --- |
| Training | ≈28,400 | Divided among the 5 sites. Never leaves a site in federated runs. |
| PublicTest (val) | ≈3,580 | A small public set the server holds: picks the backbone, FedProx μ, the best round, the confidence temperature, the "not sure" threshold and class weights. |
| PrivateTest (test) | ≈3,570 | Final numbers only, used once per run. |

Each image gets the majority vote of its 10 annotators. Images that FER+ removed, whose
majority is unknown or not-a-face, or that tie, are dropped. `--labels ferplus7` drops
contempt to get FER2013's 7 classes; `--labels fer` uses the original FER2013 labels and also
works with the image-folder version (`data/train/<class>/`, `data/test/<class>/`).

## Run everything

```
tmux new -s fer
source .venv/bin/activate
python run_all.py --quick      # seed 0 of everything (roughly 10 h on an RTX 5060 Laptop)
python run_all.py              # adds seeds 1 and 2 (roughly 15 h more); finished runs are skipped
```

Order: the head backbone choice, then per model the FedProx μ search, then for each seed:
centralized, local-only, FedAvg at three skews, FedProx at two, equal-weight FedAvg at two,
fp16 uploads. It is safe to stop (Ctrl+C) and restart. Rough GPU time per run: head < 1 min,
ResNet-18 ≈ 15 min, CLIP LoRA ≈ 30 min. Results land in `results_v3/`:

- `summary.md`: model and μ choices, headline table, hypothesis verdicts, per-model tables
  (accuracy with 95% bootstrap CI, communication, fairness incl. personalization, privacy,
  confidence), per-class recall
- `tables/*.csv`: the same tables for the report
- `figures/*.png`: skew, communication (log scale), worst-site fairness, privacy, site emotion
  mix, and per model: learning curves, per-class recall, confusion matrix, reliability diagram
- `runs/*.json`: every number of every run; `models/*.pt`: the trained parts of each model

Single experiments (each picks the right learning rate, optimizer, size and rounds itself):

```
python -m fedfer.central   --backbone resnet18 --labels ferplus --seed 0
python -m fedfer.fedavg    --backbone clip_b16_lora --labels ferplus --alpha 0.1 --seed 0
python -m fedfer.fedavg    --backbone resnet18 --labels ferplus --alpha 0.1 --mu 0.01
python -m fedfer.fedavg    --backbone resnet18 --labels ferplus --alpha 0.1 --agg uniform
python -m fedfer.fedavg    --backbone resnet18 --labels ferplus --alpha 0.5 --fp16
python -m fedfer.local_only --backbone clip_b16 --labels ferplus --alpha 0.5
python -m fedfer.report --out results_v3
```

## Demos

**1. Live federated training.** The shared model improves round by round while the number of
face images sent stays at zero:

```
python demo/live_fedavg.py --backbone clip_b16 --labels ferplus --rounds 8
```

**2. Expression check-in (laptop or Jetson).** Export a trained model to ONNX (the graph
takes a 48×48 grey face and does its own resizing), then run the check-in:

```
python -m fedfer.export_onnx --model results_v3/models/resnet18_ferplus_fedavg_a0.5_E2_s0.pt
python demo/checkin.py --onnx deploy/resnet18_ferplus_fedavg_a0.5_E2_s0.onnx
python demo/checkin.py --onnx deploy/resnet18_ferplus_fedavg_a0.5_E2_s0.onnx --benchmark 200
```

The check-in asks for consent, finds the face, and shows "Possible expression: …
(confidence)" or "Not sure", with frames per second and network status. It saves nothing.
`--images <folder>` runs it over a folder of photos named by their true expression.

**On the Jetson Orin Nano** (JetPack 6.x, inference only): copy `demo/checkin.py`,
`requirements-jetson.txt` and the `.onnx` + `.json` pair from `deploy/`, then
`python3 -m pip install -r requirements-jetson.txt` and run `checkin.py` as above. No PyTorch
is needed. ResNet-18 is the practical model there; the LoRA model's ONNX file is ≈350 MB and
slow on CPU.

## Testing on other datasets and demographic groups

A model trained on FER+ is tested, unchanged, on faces from a dataset it never saw. Get each
dataset from its authors (not from re-uploads) and unpack it under `data/`:

| Dataset | What it adds | Get it from |
| --- | --- | --- |
| ExpW (91,793 web faces, 7 classes) | A large in-the-wild test set | the authors' page at CUHK MMLab |
| RAF-DB basic (3,068 test faces) | Real gender, race and age-group labels | the authors, by email request |
| KDEF (straight-on photos of 70 actors) | Posed lab photos: a hard domain shift; gender | kdef.se, free registration |

```
python -m fedfer.crossdata --dataset expw --root data/ExpW --model results_v3/models/*_fedavg_a0.5_*_s0.pt
python -m fedfer.crossdata --dataset rafdb --root data/RAF-DB --model results_v3/models/*_s0.pt
```

Scores use only the classes both label sets share. When a dataset has demographic labels,
accuracy is also reported per group (worst group, best-minus-worst gap).

For datasets without them, `fedfer.annotate_fairface` estimates each face's *apparent* gender,
race and age with the public FairFace model (download `res34_fair_align_multi_7_20190809.pt`
from github.com/dchen236/FairFace). Run it once per dataset before `crossdata`:

```
python -m fedfer.annotate_fairface --dataset expw --root data/ExpW --weights data/fairface/res34_fair_align_multi_7_20190809.pt
```

These are a classifier's estimates of how a face looks, not the person's identity, and the
report must say so. Real RAF-DB labels, when available, are the stronger evidence.

## What is measured

- **Accuracy:** test accuracy and macro-F1 with a 95% bootstrap interval, per-class recall,
  confusion matrix. Mean ± std over 3 seeds, each a different split across sites.
- **Compute matching:** centralized and local-only training get rounds × local epochs passes
  over the data, the same as FedAvg, so the comparison is about federation, not training time.
- **Communication:** MB uploaded and downloaded, and MB needed to reach 95% of centralized
  validation macro-F1. Frozen pretrained weights are downloaded once from a public source and
  carry no private data.
- **Fairness across sites:** the shared model is scored on each site's own emotion mix (worst
  site, best-minus-worst gap). The centralized model scored on the same mixes separates what
  federation causes from what the mix itself causes. Personalized scores show what each site
  gets after fine-tuning the final layer locally.
- **Privacy risk:** a loss-threshold membership-inference attack. AUC, plus the true-positive
  rate at 1% and 0.1% false positives, which is what matters for the most exposed people.
- **Confidence:** calibration error after temperature scaling, and a "not sure" threshold
  with its coverage and accuracy.

## Files

| File | Purpose |
| --- | --- |
| `fedfer/data.py` | FER2013 / FER+ loading, official split, Dirichlet split across sites |
| `fedfer/features.py` | Frozen CLIP / DINOv2 features for the linear head, cached once |
| `fedfer/model.py` | ResNet-18, CLIP + LoRA, linear head, small CNN; what travels |
| `fedfer/engine.py` | Training, metrics, CIs, calibration, fairness, personalization, attack |
| `fedfer/central.py` | Centralized baseline |
| `fedfer/fedavg.py` | FedAvg, FedProx, equal-weight averaging, fp16 uploads |
| `fedfer/local_only.py` | Each site alone |
| `fedfer/report.py` | Tables, hypothesis verdicts, figures |
| `fedfer/crossdata.py` | Test a trained model on ExpW, RAF-DB or KDEF, per demographic group |
| `fedfer/annotate_fairface.py` | Apparent gender / race / age estimates with FairFace |
| `fedfer/export_onnx.py` | ONNX export of any trained model, checked against PyTorch |
| `run_all.py` | Runs the whole study |
| `demo/` | Live training demo and the check-in |

## Honest limits

- Sites are simulated. FER2013 has no person IDs, so a "site" is a group of strangers' faces
  with a chosen emotion mix, not a real institution.
- FER2013 images were collected from the web without the subjects' consent. Our privacy
  analysis covers the training pipeline, not the dataset's origin.
- CLIP, DINOv2 and ImageNet were pretrained on large web image collections that may include
  some of the same source photos (never with these expression labels).
- The membership attack here is a simple one; a stronger attack (Phase 2: LiRA) may find more.
  No formal privacy guarantee is claimed in this phase (Phase 2 adds DP-SGD).
- FER+ has no demographic labels. Fairness across gender, race and age is measured on other
  datasets, with real labels (RAF-DB) or estimated apparent ones (FairFace), which carry
  FairFace's own errors and binary gender scheme.
- A facial expression is not a felt emotion. The demo says "possible expression".

## References

1. McMahan et al. Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS 2017.
2. Li et al. Federated Optimization in Heterogeneous Networks (FedProx). MLSys 2020.
3. Goodfellow et al. Challenges in Representation Learning: A Report on Three Machine Learning Contests. ICONIP 2013. (FER2013)
4. Barsoum et al. Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution. ICMI 2016. (FER+)
5. Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR 2024.
6. Radford et al. Learning Transferable Visual Models From Natural Language Supervision. ICML 2021. (CLIP)
7. Hsu, Qi, Brown. Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification. arXiv 2019.
8. Hsieh et al. The Non-IID Data Quagmire of Decentralized Machine Learning. ICML 2020.
9. Li, Sanjabi, Beirami, Smith. Fair Resource Allocation in Federated Learning. ICLR 2020.
10. Kairouz et al. Advances and Open Problems in Federated Learning. Foundations and Trends in ML, 2021.
11. Zhu, Liu, Han. Deep Leakage from Gradients. NeurIPS 2019.
12. Yeom et al. Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting. CSF 2018.
13. Abadi et al. Deep Learning with Differential Privacy. CCS 2016.
14. Konečný et al. Federated Learning: Strategies for Improving Communication Efficiency. arXiv 2016.
15. Guo et al. On Calibration of Modern Neural Networks. ICML 2017.
16. Geifman, El-Yaniv. Selective Classification for Deep Neural Networks. NeurIPS 2017.
17. Barrett et al. Emotional Expressions Reconsidered. Psychological Science in the Public Interest, 2019.
18. Shome, Kar. FedAffect: Few-Shot Federated Learning for Facial Expression Recognition. ICCV Workshops 2021.
19. Siddiqui et al. FedNet: Federated Implementation of Neural Networks for Facial Expression Recognition. DASA 2022.
20. Xie et al. FER-FL: Robust Federated Learning for Facial Expression Recognition in Heterogeneous Environments. Pattern Recognition, 2026.
21. He et al. Deep Residual Learning for Image Recognition. CVPR 2016. (ResNet)
22. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
23. Carlini et al. Membership Inference Attacks From First Principles. IEEE S&P 2022. (TPR at low FPR, LiRA)
24. Efron, Tibshirani. An Introduction to the Bootstrap. Chapman & Hall, 1993.
25. Karkkainen, Joo. FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age. WACV 2021.
26. Zhang, Luo, Loy, Tang. From Facial Expression Recognition to Interpersonal Relation Prediction. IJCV 2018. (ExpW)
27. Li, Deng, Du. Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild. CVPR 2017. (RAF-DB)
28. Lundqvist, Flykt, Öhman. The Karolinska Directed Emotional Faces (KDEF). Karolinska Institutet, 1998.
29. Dominguez-Catena, Paternain, Galar. Gender Stereotyping Impact in Facial Expression Recognition. ECML PKDD Workshops 2022.
