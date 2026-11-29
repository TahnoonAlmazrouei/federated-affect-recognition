<div align="center">

# What Does Privacy Cost?

**Federated facial expression recognition, measured four ways: accuracy, communication, fairness and privacy.**

Five labs train one expression model together. No face ever leaves its lab: only model updates travel.<br>
The shared model then runs offline on an NVIDIA Jetson Orin Nano with a live camera.

Trains on one laptop with an 8 GB NVIDIA GPU.

[![CI](https://github.com/TahnoonAlmazrouei/federated-affect-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/TahnoonAlmazrouei/federated-affect-recognition/actions/workflows/ci.yml)
![release](https://img.shields.io/badge/release-v1.0-2ea043)
![methods](https://img.shields.io/badge/methods-FedAvg%20%2B%20FedProx%20%2B%20DP--SGD-1f63b8)
![models](https://img.shields.io/badge/models-ResNet--18%20%7C%20CLIP%20%2B%20LoRA-6a44c2)
![edge](https://img.shields.io/badge/edge-Jetson%20Orin%20Nano%20%2B%20Docker-76B900?logo=nvidia&logoColor=white)
![license](https://img.shields.io/badge/code-MIT-0b7a5c)

<img src="docs/banner.svg" width="100%" alt="Five labs send only model updates to a server, which sends back one shared model">

[Results](#results) · [How it works](#how-it-works) · [Edge demo](#edge-demo-federated-model-on-a-jetson-orin-nano) · [Get started](#get-started) · [Limits](#honest-limits)

*CSBP499 Affective Computing, Group G7 · UAE University*

</div>

---

## In one minute

Five simulated institutions each hold face images they are not allowed to share. They train **one** expression model together, and **only model updates travel, never a face**. We then measure what that costs, four ways, for the same models, data and compute:

| | |
|---|---|
| **Accuracy** | Federation is nearly free on an even split (within about 1 macro-F1 point of centralized) and **17 to 26 points better than training alone**. Strong label skew costs 4 to 12 points. |
| **Communication** | CLIP + LoRA is the best federated model (**69.4 macro-F1**) while sending **75× less data** than full fine-tuning (179 MB vs 13.4 GB over training). |
| **Fairness** | Fine-tuning the last layer at each site lifts the worst-served site by **17 to 27 points**. FedProx gives no reliable gain. |
| **Privacy** | A membership-inference attack finds only 1.1 to 2.7% of members at 1% false positives. DP-SGD costs 15 points at ε = 1 and **erases rare expressions** (disgust recall 41% → 3%) while overall accuracy looks unchanged. |
| **Edge AI** | The federated ResNet-18 runs **fully offline on a Jetson Orin Nano GPU at 5.5 ms per face** (183 faces/s), with a consent-gated live camera demo. |

97 training runs, 3 data splits (seeds), 7 hypotheses, about 17 hours on one 8 GB laptop GPU.

---

## How it works

```mermaid
flowchart LR
    subgraph S1[Site 1]
        D1[(faces stay here)] --> T1[train locally]
    end
    subgraph S2[Site 2]
        D2[(faces stay here)] --> T2[train locally]
    end
    subgraph S3[Site 3 to 5]
        D3[(faces stay here)] --> T3[train locally]
    end
    T1 -- update only --> AGG{{Server: average updates<br/>FedAvg / FedProx}}
    T2 -- update only --> AGG
    T3 -- update only --> AGG
    AGG -- new shared model --> T1
    AGG -- new shared model --> T2
    AGG -- new shared model --> T3
    AGG --> ONNX[Export to ONNX]
    ONNX --> EDGE[Jetson Orin Nano<br/>offline check-in]
```

Each round the server sends the shared model to all five sites, each site trains on its own faces and returns only its update, and the server averages the updates. Because sites see different mixes of expressions (label skew, controlled with a Dirichlet split), the study asks **who pays** for federation.

<p align="center"><img src="docs/figures/site_mix.png" width="92%" alt="Emotion mix at each of the five simulated sites for three skew levels"></p>
<p align="center"><sub>The five simulated sites at three skew levels (α = 100, 0.5, 0.1): nearly identical, moderately different, very lopsided.</sub></p>

### Three ways to federate a pretrained model

| Model | What is trained and sent | Values per round | Per site per round |
|---|---|---:|---:|
| **ResNet-18** (ImageNet) | every layer, 112 px | 11.2 M | 45 MB |
| **CLIP ViT-B/16 + LoRA** | rank-8 adapters on attention q and v, plus a linear layer, 224 px | 0.3 M | 1.2 MB |
| **CLIP ViT-B/16 + linear head** | one linear layer on frozen features | 4,104 | 16 KB |

Every federated setting is matched against **two baselines** with the same compute: **centralized** training (the ceiling) and **local-only** training (each site alone).

---

## Results

### Accuracy: test macro-F1 (%), mean ± std over three seeds

| Model | Centralized | Local-only | FedAvg α=100 (even) | FedAvg α=0.5 | FedAvg α=0.1 (strong skew) |
|---|---:|---:|---:|---:|---:|
| CLIP head | 66.5 ± 0.6 | 46.5 ± 1.7 | 66.3 ± 0.2 | 66.1 ± 0.9 | 61.9 ± 0.7 |
| **CLIP + LoRA** | **74.2 ± 1.3** | 52.8* | 72.9* | **69.4 ± 1.3** | **62.7 ± 3.7** |
| ResNet-18 | 71.2 ± 1.5 | 42.4 ± 3.0 | 71.2 ± 0.2 | 68.4 ± 2.0 | 59.4 ± 3.4 |

<sub>* one seed. Each score carries a 95% bootstrap interval of about ±3 to 4 points.</sub>

<p align="center"><img src="docs/figures/skew.png" width="92%" alt="Macro-F1 under growing label skew for each model"></p>

### Hypotheses: what held and what did not

| | CLIP head | CLIP + LoRA | ResNet-18 |
|---|---|---|---|
| **H1** Even split: FedAvg within 2 points of centralized | yes (−0.3) | yes* (−1.3) | yes (0.0) |
| **H2** Accuracy falls as label skew grows | yes (−4.4) | yes (−10.2) | yes (−11.8) |
| **H3** Few trainable values match full fine-tuning at <10% of the traffic | no (−2.3) | **yes** (+1.0, 1.3% of MB) | reference |
| **H4** Equal site weights raise the worst site | yes (+7.9) | direction* | unclear (+5.6 ± 9.9) |
| **H5** Per-site last layer raises the worst site | yes (+17.4) | yes (+23.6) | yes (+26.6) |
| **H6** Tuned FedProx beats FedAvg under skew | no (≈0) | no* | only α=0.5 (+1.2) |
| **H7** fp16 uploads halve traffic with <1 point lost | yes | yes* | yes |

<sub>* one seed. A hypothesis is "supported" only when the mean paired gain over seeds exceeds its spread. Negative results are reported as they came out.</sub>

### Communication

<p align="center"><img src="docs/figures/communication.png" width="75%" alt="Validation macro-F1 against total data sent, log scale"></p>

CLIP + LoRA reaches the best federated score while sending **179 MB** in total. Full ResNet-18 fine-tuning sends **13.4 GB**, about 216× the size of the raw dataset (62 MB): privacy bought at a large network price. fp16 uploads halve the upload with −0.0 to +0.7 points.

### Fairness across sites

<p align="center"><img src="docs/figures/fairness_worst_site.png" width="75%" alt="Accuracy of the worst-served site for each method"></p>

Under strong skew the centralized model still serves every site at 78 to 83% on that site's own mix, so the mixes themselves are not the problem: federation leaves the worst site up to 23 points behind. Personalization (each site fine-tunes the final layer locally) lifts the worst site of every model by 17 to 27 points.

### Privacy: membership inference and DP-SGD

<p align="center"><img src="docs/figures/privacy.png" width="62%" alt="Membership-inference AUC and true-positive rate at 1% false positives"></p>

- Training on one small site leaks most (AUC 0.67 to 0.78). **FedAvg leaks no more than centralized training** (0.52 to 0.56 vs 0.52 to 0.60).
- Leakage grows with the number of trained values: head < LoRA < ResNet-18.
- Attack method: the loss-threshold attack of Yeom et al., scored at low false-positive rates as recommended by Carlini et al. It gives a **lower bound** on leakage, so a formal guarantee is added with DP-SGD (Opacus RDP accountant).

| ε (per site) | Noise σ | Macro-F1 | Accuracy | Attack AUC | Recall: disgust / fear / contempt |
|---|---:|---:|---:|---:|---|
| no DP | – | 66.1 ± 0.9 | 82.8 | 0.517 | 41 / 53 / 26 |
| ∞ (clipping only) | 0 | 56.9 ± 1.0 | 83.8 | 0.509 | **3 / 27 / 0** |
| 8 | 2.0 | 55.9 ± 0.5 | 82.9 | 0.510 | 0 / 26 / 3 |
| 3 | 4.5 | 54.5 ± 0.8 | 81.1 | 0.512 | 2 / 23 / 5 |
| 1 | 12.1 | 50.8 ± 1.0 | 76.9 | 0.513 | 2 / 23 / 3 |

<p align="center"><img src="docs/figures/dp_tradeoff.png" width="80%" alt="DP-SGD privacy budget against macro-F1 and attack AUC"></p>

> **The finding we care about most:** per-face gradient clipping alone leaves overall accuracy unchanged but wipes out the rare expressions. Rare classes are learned from a few faces that must move the model a lot, and clipping caps exactly that. A single accuracy number would hide it.

### Error analysis and confidence

<table>
<tr>
<td width="50%"><img src="docs/figures/confusion_lora.png" alt="Confusion matrix, CLIP + LoRA"></td>
<td width="50%"><img src="docs/figures/reliability_lora.png" alt="Reliability diagram after temperature scaling"></td>
</tr>
<tr>
<td align="center"><sub>Confusions are the ones humans make: contempt vs neutral, disgust vs anger, fear vs surprise.</sub></td>
<td align="center"><sub>After temperature scaling, calibration error is 1.5 to 2.5%. The demo answers "Not sure" below a calibrated threshold.</sub></td>
</tr>
</table>

Happy, neutral and surprise reach 85 to 95% recall for every model. Disgust (22 test faces), contempt (26) and fear (92) stay at 26 to 59%.

### Unseen photos and demographic groups

All models were tested, unchanged, on **91,793 unseen ExpW photos**, with apparent age, gender and race estimated by the public FairFace model. Every model loses **20 to 31 points** on unseen photos; FedAvg and centralized versions are within 1.3 points of each other, so federation does not hurt generalization. Faces estimated as 60+ trail the youngest group by 7 to 9 points for all six models. These are estimates of appearance, not identities.

---

## Edge demo: federated model on a Jetson Orin Nano

A consent-gated **expression check-in** runs fully on the device: it asks for consent, finds the face, shows *"Possible expression: happy (78%)"* or *"Not sure"*, and **saves and sends nothing** (it shows live whether the network is on).

| Device | CPU, ms per face (faces/s) | GPU (CUDA), ms per face (faces/s) |
|---|---:|---:|
| Laptop, RTX 50-series 8 GB (ORT 1.32) | 2.1 (472) | **1.8** (543) |
| Jetson Orin Nano, 25 W (ORT 1.23) | 15.4 (65) | **5.5** (183) |

<sub>ResNet-18 exported to ONNX (outputs match PyTorch to 1.4×10⁻⁵), batch size 1, mean of 1,000 runs after 20 warm-up runs.</sub>

On the Jetson the GPU is 2.8× faster than its CPU, and 6× faster than a 30 fps camera delivers frames.

```mermaid
flowchart LR
    CAM[USB camera] --> J[Jetson Orin Nano<br/>face detect + ONNX Runtime CUDA]
    J -- annotated video only,<br/>local link --> L[Laptop browser]
    J -. no internet needed .- X((offline))
```

### Run it

Get the exported model first (it is not stored in git; see **Get the model** below), then:

```bash
# Laptop or Jetson with a screen: opens a window
python demo/checkin.py --onnx deploy/resnet18_ferplus_fedavg_a0.5_E2_s0.onnx --smooth 0.6

# Headless Jetson: stream the annotated video to a browser on your laptop
python3 demo/checkin.py --onnx deploy/resnet18_ferplus_fedavg_a0.5_E2_s0.onnx --smooth 0.6 --serve 8080
# then open http://<jetson-ip>:8080   (USB-C link: http://192.168.55.1:8080)

# Speed test
python demo/checkin.py --onnx deploy/resnet18_ferplus_fedavg_a0.5_E2_s0.onnx --benchmark 500
```

Useful options: `--camera N`, `--video FILE`, `--cpu` (force CPU), `--images FOLDER` (run on a folder of photos), `--hide-face` (pixelate the face).

**WSL users:** WSL cannot open the Windows webcam. Run `py demo/cam_share.py` in Windows PowerShell and pass `--video http://<windows-ip>:8081/stream` inside WSL.

### Docker (x86 CPU, x86 GPU, and Jetson ARM64)

```bash
docker build -t fer-checkin:cpu .
docker run --rm fer-checkin:cpu --benchmark 500

# NVIDIA GPU (laptop)
docker build -t fer-checkin:gpu --build-arg ORT="onnxruntime-gpu[cuda,cudnn]==1.32.0" .
docker run --rm --gpus all fer-checkin:gpu --benchmark 500

# ARM64 image for the Jetson, built on a laptop
docker buildx build --platform linux/arm64 -t fer-checkin:cpu-arm64 --load .
```

Measured in Docker: laptop GPU 1.8 ms, laptop CPU 2.9 ms, Jetson CPU 18.4 ms per face. For the Jetson GPU use the native install below (`requirements-jetson.txt`, NVIDIA's `onnxruntime-gpu` build for JetPack 6).

---

## Get started

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # NVIDIA RTX 50-series
pip install -r requirements.txt
```

**Install check** on fake data with random weights (a few minutes, no dataset, no internet):

```bash
FEDFER_RANDOM_INIT=1 python run_all.py --synthetic --smoke --out results_smoke --data data_smoke
```

### Data (not included)

| File | Where from |
|---|---|
| `data/fer2013.csv` | Kaggle, *Challenges in Representation Learning: Facial Expression Recognition* (join the competition) |
| `data/fer2013new.csv` | github.com/microsoft/FERPlus (FER+ labels) |
| ExpW, FairFace model | from their authors, for the cross-dataset test |

FER+ labels are the majority vote of 10 annotators; removed, unknown, not-a-face and tied faces are dropped, giving 26,940 train / 3,396 validation / 3,376 test faces over 8 expressions. The server uses only the small validation set to pick the backbone, FedProx μ, best round, calibration temperature and "not sure" threshold. Test data is used once per run.

### Reproduce the study

```bash
python run_all.py --quick                                   # seed 0 of everything (about 10 h)
python run_all.py --seeds 1 2 --models clip_b16 resnet18    # more seeds; finished runs are skipped
python -m fedfer.run_dp                                     # DP-SGD experiments
python -m fedfer.report --out results_v3                    # tables, verdicts, figures
```

Safe to stop (Ctrl+C) and restart. Every run's numbers are saved as JSON next to the model choices made on validation data.

### Get the model

```bash
python -m fedfer.export_onnx --model results_v3/models/resnet18_ferplus_fedavg_a0.5_E2_s0.pt
# writes deploy/*.onnx and deploy/*.json (classes, temperature, threshold)
```

Or download the pre-exported `.onnx` + `.json` pair from this repository's **Releases** page into `deploy/`.

### Jetson Orin Nano (JetPack 6.x, inference only)

Copy `demo/checkin.py`, `requirements-jetson.txt` and the `.onnx` + `.json` pair, then `python3 -m pip install -r requirements-jetson.txt`. No PyTorch needed. For the GPU, install NVIDIA's `onnxruntime-gpu` wheel for JetPack 6 (jetson-ai-lab index), then run with `--serve` if there is no monitor.

---

## Beyond the face: affective computing perspective

A facial expression is **not** a felt emotion. Emotion also depends on context, culture and how a person appraises a situation. The results show why this matters in practice: models trained on one dataset lose 20 to 31 points on photos from another, and older faces are served worst. So the system says *"possible expression"*, never *"you feel"*, answers *"Not sure"* when it should, is opt-in, offline and stores nothing, and reports per-site and per-group accuracy instead of one average. A natural next step is combining the face with voice and context.

## Honest limits

- Sites are **simulated** label splits of FER2013 (no person IDs), not real institutions with their own cameras and populations.
- FER2013 was collected from the web without the subjects' consent. Our privacy claims cover our pipeline, not the data's origin.
- The membership attack is a simple one. Stronger attacks (LiRA, gradient inversion) are future work. DP-SGD was applied to the linear head.
- Disgust and contempt are rare, so macro-F1 is sensitive to a few faces. Some LoRA settings use one seed and are reported as direction only.
- Demographic groups are FairFace estimates with their own errors and a binary gender scheme.
- Not for judging feelings, honesty or suitability, and not for surveillance.

## Repository layout

```
fedfer/
  data.py            FER2013/FER+ loading, official split, Dirichlet split across sites
  features.py        frozen CLIP / DINOv2 features, cached once
  model.py           ResNet-18, CLIP + LoRA, linear head
  engine.py          training, metrics, bootstrap CIs, calibration, fairness, membership attack
  central.py         centralized baseline          local_only.py   each site alone
  fedavg.py          FedAvg, FedProx, equal weights, fp16 uploads
  dp_fedavg.py       DP-SGD at every site (Opacus)  run_dp.py      DP experiment runner
  redo_mia.py        membership attack with float64 logit margins
  crossdata.py       test on ExpW (and other sets) per demographic group
  annotate_fairface.py   apparent gender / race / age with FairFace
  export_onnx.py     ONNX export, checked against PyTorch
  report.py          tables, hypothesis verdicts, figures
demo/
  checkin.py         consent-gated expression check-in (window or --serve browser stream)
  cam_share.py       share the Windows webcam with WSL
  live_fedavg.py     live federated training demo
run_all.py           runs the whole study
Dockerfile           CPU / GPU / ARM64 images for the check-in
scripts/preflight.sh checks to run before pushing
```

## Team

**CSBP499 Affective Computing, Section 01, Group G7**: Tahnoon Almazrouei, Ali Alghaithi, Mohamed Alqaydi, Khalifa Ahmed Alkaabi, Omar Khalfan Alnaqbi.

## References

McMahan et al., *FedAvg*, AISTATS 2017 · Li et al., *FedProx*, MLSys 2020 · Goodfellow et al., *FER2013*, ICONIP 2013 · Barsoum et al., *FER+*, ICMI 2016 · Hsu et al., *Non-IID data (Dirichlet split)*, 2019 · Hu et al., *LoRA*, ICLR 2022 · Radford et al., *CLIP*, ICML 2021 · He et al., *ResNet*, CVPR 2016 · Yeom et al., *Privacy risk and overfitting*, CSF 2018 · Carlini et al., *LiRA*, IEEE S&P 2022 · Abadi et al., *DP-SGD*, CCS 2016 · Bagdasaryan et al., *Disparate impact of DP*, NeurIPS 2019 · Guo et al., *Calibration*, ICML 2017 · Karkkainen & Joo, *FairFace*, WACV 2021 · Zhang et al., *ExpW*, IJCV 2018 · Barrett et al., *Emotional expressions reconsidered*, 2019.

## License

Code: [MIT](LICENSE). Datasets and pretrained models keep their own licences and are not distributed here.
