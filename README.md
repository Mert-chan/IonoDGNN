<p align="center">
  <img src="visuals/pics/IonoDGNN Logo.png" alt="IonoBench Logo" width="300"/>
</p>

[![arXiv](https://img.shields.io/badge/arXiv-2604.18379-b31b1b?logo=arxiv&logoColor=white)](https://doi.org/10.48550/arXiv.2604.18379)
[![HF Dataset](https://img.shields.io/badge/HF%20Dataset-IonoDGNN-blue?logo=huggingface)](https://huggingface.co/datasets/Mertjhan/IonoDGNN)

Forecasting Ionospheric Irregularities on GNSS Lines of Sight Using Dynamic Graphs with Ephemeris Conditioning
*Submitted to Transactions on Geosciences and Remote Sensing (IEEE)*


<p align="center">
  <img src="visuals/anim/events/ev20250306_60min_v2.gif" alt="IonoDGNN 60-minute event forecast animation" width="900">
</p>
<p align="center">
  <em>60-minute ahead event probability forecast during the 2025-03-06 irregularity event. Left: Node predictions per line of sight. Right: observed ROTI. Below two timeseries: One showing prediction disturbed Line of Sight (LoS) along with observed events with a background of true event, true quiet, miss, false alarm bars and a mean ROTI line graph showing standart deviation along LoS.</em>
</p>

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/Mert-chan/IonoDGNN.git
cd IonoDGNN

# 2. Create the conda environment
conda create -n ionodgnn python=3.11 -y
conda activate ionodgnn

# 3. Install apexpy (requires C and Fortran compilers)
conda install gcc gfortran -y
pip install apexpy

# 4. Install remaining dependencies
pip install -r requirements.txt
```

> **Note:** `requirements.txt` uses PyTorch for CUDA 12.8. You can change the `torch` version depending on your system.

## Getting Started

Step by step instructions and results are in the [`notebooks/`](notebooks) directory:

| Notebook | Content |
|---|---|
| [`0_dataset.ipynb`](notebooks/0_dataset.ipynb) | Download dataset and observe structure, observations, segmentation, data splits |
| [`1_graph.ipynb`](notebooks/1_graph.ipynb) | Dynamic graph construction from GNSS lines of sight |
| [`2_model_ablation.ipynb`](notebooks/2_model_ablation.ipynb) | Model and ablation results |
| [`3_coverage_dropout.ipynb`](notebooks/3_coverage_dropout.ipynb) | Robustness to station and satellite dropout |
| [`4_test_events.ipynb`](notebooks/4_test_events.ipynb) | Event visualizations |

## Training

Experiments run through the CLI entry point in `source/`:

```bash
cd source
python run.py --model_type ionodgnn --run_name full
python run.py --eval_only --checkpoint exp_runs/run_XXXX_ionodgnn/best_model.pt
```
