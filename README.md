<p align="center">
  <img src="visuals/pics/IonoDGNN Logo.png" alt="IonoBench Logo" width="300"/>
</p>

[![arXiv](https://img.shields.io/badge/arXiv-2604.18379-b31b1b?logo=arxiv&logoColor=white)](https://doi.org/10.48550/arXiv.2604.18379)
[![HF Dataset](https://img.shields.io/badge/HF%20Dataset-IonoDGNN-blue?logo=huggingface)](https://huggingface.co/datasets/Mertjhan/IonoDGNN)

Forecasting Ionospheric Irregularities on GNSS Lines of Sight Using Dynamic Graphs with Ephemeris Conditioning       
*Published to Transactions on Geosciences and Remote Sensing (IEEE), doi: 10.1109/TGRS.2026.3745099*

---

This project experiments with dynamic graphs for GNSS data. The starting motivation is simple: we cut the preprocessing that turns scattered GNSS observations into a grid, and give the model what is actually observed, as it is. Each line of sight observation is a node, and the graph changes every 5 minutes as satellites move. We apply this idea to forecasting ionospheric irregularities defined by Rate of TEC Index (ROTI).

Since future satellite locations are known from ephemerides, the future observation locations are also known. The project demonstrates that this changing observation field can be modeled with the proposed masking logic, and that the model can predict on satellites that rise only during the forecast window, with no observation history through the graph representation.

Whether this representation offers advantages to conventional gridded data is a question for future work. Current possible usage includes any per-LoS prediction rather than a spatial approximation. 
For instance, availability augmentation systems like GBAS and SBAS depend on satellite geometry which can benefit from accurate LoS prediction for operational planning.

---

Below is a hour-ahead prediction from a night with post-sunset irregularity affected around Singapore:

<p align="center">
  <img src="visuals/anim/events/ev20250306_60min_v2.gif" alt="IonoDGNN 60-minute event forecast animation" width="900">
</p>
<p align="center">
  <em>60-minute ahead event probability forecast during the 2025-03-06 irregularity event. Left: Node predictions per line of sight. Right: observed ROTI. Below two timeseries: One showing prediction disturbed Line of Sight (LoS) along with observed events with a background of true event, true quiet, miss, false alarm bars and a mean ROTI line graph showing standart deviation along LoS.</em>
</p>

## Setup

Tested on Linux, Python 3.11, CUDA 12.8.

```bash
git clone https://github.com/Mert-chan/IonoDGNN.git
cd IonoDGNN

conda create -n ionodgnn python=3.11 -y
conda activate ionodgnn

# apexpy builds from source: needs gcc and gfortran
conda install -c conda-forge gcc gfortran -y   # Linux only, skip if already installed
pip install apexpy

pip install -r requirements.txt
```

> **Notes**
> - Windows/macOS: install gcc and gfortran yourself, see the [apexpy installation guide](https://apexpy.readthedocs.io/en/develop/installation.html).
> - `requirements.txt` pins PyTorch for CUDA 12.8 on Linux. On other systems, install `torch` for your platform and drop the `torch`, `triton` and `nvidia-*` lines.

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
