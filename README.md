<div align="center">

# Fast-REUA: Fast Reasoning-Use Agent for 3D City-Scale Reasoning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/#fileId=https://huggingface.co/datasets/yuzaiyangy/cityanchor-reua-eval/blob/main/CityAnchor_Colab_Inference.ipynb)
[![Hugging Face Package](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Inference%20Code%20%26%20Frozen%20Package-ffc107)](https://huggingface.co/datasets/yuzaiyangy/cityanchor-reua-eval)
[![Task](https://img.shields.io/badge/Task-City--Scale%203D%20Grounding%20%26%20Reasoning-2563eb)](#quantitative-comparisons)
[![Latency](https://img.shields.io/badge/Latency-~0.48s%E2%80%930.57s%20%2F%20query-16a34a)](#quantitative-comparisons)

</div>

---

## 📢 Open-Source Release & Online Reproduction

> [!IMPORTANT]
> **Current Open-Source Scope (`CityAnchor` Inference & Interactive Active-Camera Demo):**  
> We currently open-source the **unified single-model inference evaluation and interactive active-camera visualization on `CityAnchor` (`CityAnchor-NO` & `CityAnchor-ND`)**:
> - **▶️ [Run & Inspect Online in Google Colab](https://colab.research.google.com/#fileId=https://huggingface.co/datasets/yuzaiyangy/cityanchor-reua-eval/blob/main/CityAnchor_Colab_Inference.ipynb)** — Pre-populated with complete `Tesla T4` execution logs (zero-wait preview upon opening), while allowing one-click live GPU re-execution and interactive switching across queries to visualize the active camera's step-by-step approach.
> - **🤗 [Pull Inference Code & Frozen Runtime from Hugging Face](https://huggingface.co/datasets/yuzaiyangy/cityanchor-reua-eval)** — Hosts the standalone inference script (`eval_cityanchor.py`) and sealed inference-only runtime artifacts (`2.5 GB`), fetched automatically by Colab or local evaluation.

**Fast-REUA** formulates city-scale 3D language understanding as a **closed-loop Active Vision** process driven by a fast **Reasoning-Use Agent**. Instead of passively processing millions of urban 3D points in an open-loop pass, Fast-REUA screens full-block proposals via a continuous-coverage value network, dynamically shifts and zooms its virtual camera onto landmark-anchored local neighborhoods, terminates confident targets early ($\pi_{0.6}$ early stopping) while disambiguating close competitors side by side, and outputs **both the 3D Grounding Bounding Box and the full-resolution (~2.87M points/scene) 3D Point-Level Reasoning Mask in a single sub-second pass**.

---

## 📊 Quantitative Comparisons

### Table 1: City-Scale 3D Visual Grounding (`Acc@0.25` / `Acc@0.50`)

**Bold** denotes the best performance and <u>underline</u> denotes the second-best performance (`Task-S`: Task-specific 3D grounding; `MLLM`: MLLM-based framework; `Agent`: Agentic reasoning framework).

| Method | Venue | Paradigm | CityRefer-NO<br>`A@0.25` / `A@0.50` | CityRefer-ND<br>`A@0.25` / `A@0.50` | CityAnchor-NO<br>`A@0.25` / `A@0.50` | CityAnchor-ND<br>`A@0.25` / `A@0.50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| InstanceRefer [[1]](#references) | ICCV'21 | Task-S | 4.09 / 3.64 | 1.93 / 1.76 | 1.58 / 1.35 | 3.04 / 2.31 |
| 3DVG-Transformer [[2]](#references) | ICCV'21 | Task-S | 7.73 / 5.69 | 9.64 / 8.12 | 4.16 / 2.38 | 6.25 / 4.17 |
| EDA [[3]](#references) | CVPR'23 | Task-S | 6.96 / 5.53 | 8.39 / 5.84 | 5.15 / 3.09 | 7.14 / 4.29 |
| CityRefer [[4]](#references) | NeurIPS'23 | Task-S | 8.34 / 7.47 | 5.07 / 3.49 | 5.73 / 4.16 | 6.07 / 3.95 |
| CityAnchor [[5]](#references) | ICLR'25 | MLLM | 50.69 / 46.86 | 53.17 / 50.37 | 41.23 / 35.11 | 47.81 / 43.40 |
| CityVG [[6]](#references) | ACL'26 | Agent | 55.38 / 50.92 | 57.68 / 53.52 | 44.29 / 38.65 | 50.67 / 47.17 |
| WCLONet [[7]](#references) | AAAI'27 | MLLM | 54.97 / 49.91 | 56.72 / 53.82 | 45.70 / 39.46 | 52.59 / 46.57 |
| CitySTAR [[8]](#references) | NeurIPS'26 | Agent | <u>72.54</u> / <u>71.68</u> | <u>82.67</u> / <u>80.68</u> | <u>62.60</u> / <u>61.07</u> | <u>56.52</u> / <u>53.04</u> |
| **Fast-REUA (Ours)** | — | **Agent** | **74.27** / **72.37** | **88.25** / **86.65** | **67.18** / **63.36** | **68.70** / **66.09** |

### Table 2: City-Scale 3D Reasoning (Point-Level `mIoU`)

Fast-REUA produces point-level 3D reasoning segmentation masks and 3D grounding boxes **simultaneously in one unified sub-second inference pass** (`0.49s–0.57s/query` on modern BF16 GPUs):

| Method | Venue | Paradigm | CityRefer (`mIoU`) | CityAnchor (`mIoU`) |
| :--- | :---: | :---: | :---: | :---: |
| CityRefer [[4]](#references) | NeurIPS'23 | Task-S | 17.63 | 14.92 |
| CityAnchor [[5]](#references) | ICLR'25 | MLLM | 20.76 | 17.85 |
| WCLONet [[7]](#references) | AAAI'27 | MLLM | <u>41.65</u> | <u>38.46</u> |
| **Fast-REUA (Ours)** | — | **Agent** | **68.50** | **62.45** |

---

## 🎥 Closed-Loop Active Camera Trajectory Visualization

Below are the **4 interactive visualization cases across 2 city blocks** (`Scene 10` in `CityAnchor-NO` and `Scene 02` in `CityAnchor-ND`) included at the end of our [Google Colab Notebook](https://colab.research.google.com/#fileId=https://huggingface.co/datasets/yuzaiyangy/cityanchor-reua-eval/blob/main/CityAnchor_Colab_Inference.ipynb), illustrating how our virtual camera progressively narrows its field of view from a **490m × 490m urban block** down to **local reference landmarks**, performs **value-guided continuous physical zoom**, and outputs **joint 3D box & 3D point-level masks**:

### Case 1 — `CityAnchor-NO` | `Scene 10` | `Vehicle`
> **Query:** *"A red car is parked under a tree next to a low building with a red roof and white walls."*

<table>
  <tr>
    <td width="24%" align="center">
      <img src="assets/val_NO_10_points_GTv3_q1.gif" width="100%" alt="Case 1 Animated Camera Zoom"/><br/>
      <sub><b>Animated Active-Camera Approach</b><br/>(490m &rarr; 56m &rarr; 14.0m &rarr; 3D Mask)</sub>
    </td>
    <td width="76%" align="center">
      <img src="assets/val_NO_10_points_GTv3_q1.png" width="100%" alt="Case 1 4-Step Progression"/><br/>
      <sub><b>4-Step Closed-Loop Trajectory:</b> Global Value Screen &rarr; Landmark Context &rarr; Physical Zoom &amp; Early-Stop &rarr; Joint 3D Box &amp; 3D Mask</sub>
    </td>
  </tr>
</table>

---

### Case 2 — `CityAnchor-NO` | `Scene 10` | `HighVegetation (Tree)`
> **Query:** *"A sparsely populated green tree grows inside a fence surrounded by four buildings, two of which have black roofs."*

<table>
  <tr>
    <td width="24%" align="center">
      <img src="assets/val_NO_10_points_GTv3_q88.gif" width="100%" alt="Case 2 Animated Camera Zoom"/><br/>
      <sub><b>Animated Active-Camera Approach</b><br/>(490m &rarr; 60m &rarr; 15.0m &rarr; 3D Mask)</sub>
    </td>
    <td width="76%" align="center">
      <img src="assets/val_NO_10_points_GTv3_q88.png" width="100%" alt="Case 2 4-Step Progression"/><br/>
      <sub><b>4-Step Closed-Loop Trajectory:</b> Global Value Screen &rarr; Fence &amp; 4-Building Context &rarr; Physical Zoom &rarr; Joint 3D Box &amp; 3D Mask</sub>
    </td>
  </tr>
</table>

---

### Case 3 — `CityAnchor-ND` | `Scene 02` | `Truck`
> **Query:** *"Inside a fence on a grassy field was a yellow truck with a white front. Near the truck is a small tree, and behind it is a 12m high red building."*

<table>
  <tr>
    <td width="24%" align="center">
      <img src="assets/val_ND_2_points_GTv3_q2.gif" width="100%" alt="Case 3 Animated Camera Zoom"/><br/>
      <sub><b>Animated Active-Camera Approach</b><br/>(490m &rarr; 60m &rarr; 16.4m &rarr; 3D Mask)</sub>
    </td>
    <td width="76%" align="center">
      <img src="assets/val_ND_2_points_GTv3_q2.png" width="100%" alt="Case 3 4-Step Progression"/><br/>
      <sub><b>4-Step Closed-Loop Trajectory:</b> Global Value Screen &rarr; Fenced Grassy Field Context &rarr; Physical Zoom &rarr; Joint 3D Box &amp; 3D Mask</sub>
    </td>
  </tr>
</table>

---

### Case 4 — `CityAnchor-ND` | `Scene 02` | `Building`
> **Query:** *"The building is four stories tall, approximately 13 meters high and 37 meters wide. In front of it stands another building, to the right are two trees, a 15-meter high building is located on the left, and there is a small open area behind it."*

<table>
  <tr>
    <td width="24%" align="center">
      <img src="assets/val_ND_2_points_GTv3_q106.gif" width="100%" alt="Case 4 Animated Camera Zoom"/><br/>
      <sub><b>Animated Active-Camera Approach</b><br/>(490m &rarr; 143m &rarr; 64.3m &rarr; 3D Mask)</sub>
    </td>
    <td width="76%" align="center">
      <img src="assets/val_ND_2_points_GTv3_q106.png" width="100%" alt="Case 4 4-Step Progression"/><br/>
      <sub><b>4-Step Closed-Loop Trajectory:</b> Global Value Screen &rarr; Multi-Building Relational Context &rarr; Physical Zoom &rarr; Joint 3D Box &amp; 3D Mask</sub>
    </td>
  </tr>
</table>

---

## 🚀 Quick Start (`CityAnchor` Inference)

### Option 1: Zero-Setup Online Reproduction & Visualization (Recommended)
Click **[Open in Google Colab](https://colab.research.google.com/#fileId=https://huggingface.co/datasets/yuzaiyangy/cityanchor-reua-eval/blob/main/CityAnchor_Colab_Inference.ipynb)** to:
1. Inspect the pre-saved `Tesla T4` full benchmark logs (`CityAnchor-NO` & `CityAnchor-ND`) and interactive visualization output immediately with zero waiting;
2. Run **Cell 1 &rarr; Cell 3** to load frozen weights once into GPU memory, then run **Cell 4 (`CityAnchor-NO`)**, **Cell 5 (`CityAnchor-ND`)**, or switch queries interactively in **Cell 6**.

### Option 2: Pull Inference Code & Package from Hugging Face Hub
All inference code (`eval_cityanchor.py`) and frozen evaluation artifacts are hosted at [`yuzaiyangy/cityanchor-reua-eval`](https://huggingface.co/datasets/yuzaiyangy/cityanchor-reua-eval):

```bash
pip install -q "transformers==5.17.0" "peft>=0.18.0" "accelerate>=1.10.0" \
    "safetensors>=0.6.0" "huggingface_hub>=1.0.0" "flash-linear-attention==0.5.2" \
    einops pillow scipy opencv-python-headless

python -c '
from huggingface_hub import snapshot_download
snapshot_download("yuzaiyangy/cityanchor-reua-eval", repo_type="dataset", local_dir="./cityanchor-reua-eval")
'

VLX_ATTN_IMPL=sdpa OMP_NUM_THREADS=4 python ./cityanchor-reua-eval/eval_cityanchor.py --split both
```

---

## 📚 References

- **[1] InstanceRefer:** Zhihao Yuan, Xu Yan, Yinghong Liao, Ruimao Zhang, Sheng Wang, Zhen Li, and Shuguang Cui. *"InstanceRefer: Cooperative Holistic Understanding for Visual Grounding on Point Clouds through Instance Multi-level Contextual Referring."* In **ICCV**, 2021.
- **[2] 3DVG-Transformer:** Lichen Zhao, Daigang Cai, Lu Sheng, and Dong Xu. *"3DVG-Transformer: Relation Modeling for Visual Grounding on Point Clouds."* In **ICCV**, 2021.
- **[3] EDA:** Yanmin Wu, Xinhua Cheng, Renrui Zhang, Zesen Cheng, and Jian Zhang. *"EDA: Explicit Text-Decoupling and Dense Alignment for 3D Visual Grounding."* In **CVPR**, 2023.
- **[4] CityRefer:** Taiki Miyanishi, Fumiya Kitamori, Shuhei Kurita, Jungdae Lee, Motoaki Kawanabe, and Nakamasa Inoue. *"CityRefer: Geography-aware 3D Visual Grounding Dataset on City-scale Point Cloud Data."* In **NeurIPS**, 2023.
- **[5] CityAnchor:** Juzhan Li, Haowei Wang, et al. *"CityAnchor: City-scale 3D Visual Grounding with Multi-modality LLMs."* In **ICLR**, 2025.
- **[6] CityVG:** J. Zhang and H. Wang. *"CityVG: Contrastive Fine-Tuning and Reward-Based Chain-of-Thought Reasoning for Zero-Shot City-Scale 3D Visual Grounding."* In **ACL**, 2026.
- **[7] WCLONet:** Zaiyang Yu, Wangyu Wu, Huang Zhang, Hongjia Xing, Pinjie Xu, and Changshuo Wang. *"Learning 'Where to Look': Weakly-Supervised Viewpoint Optimization via Differentiable Rendering for City-Scale 3D Reasoning."* In **AAAI**, 2027.
- **[8] CitySTAR:** Shuai Zhang, et al. *"CitySTAR: Structured and Topology-Aware Reasoning for Open-Vocabulary Urban 3D Grounding."* In **NeurIPS**, 2026 (`arXiv:2609.19911`).
