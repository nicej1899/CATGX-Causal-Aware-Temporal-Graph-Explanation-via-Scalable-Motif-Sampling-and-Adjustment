# CATGX: Causal-Aware Temporal Graph Explanation

Implementation of "CATGX: Causal-Aware Temporal Graph Explanation via Scalable Motif Sampling and Adjustment" for KDD 2026.

## Project Structure

```
CATGX/
├── data/                   # Data loading and preprocessing
├── models/                 # TGN model implementation
├── motifs/                 # Temporal motif definitions and mining
├── explainer/              # CATGX explanation framework
├── utils/                  # Utility functions
├── train_tgn.py           # Script to train TGN model
├── run_catgx.py           # Script to generate CATGX explanations
└── requirements.txt       # Python dependencies
```

## Setup

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Download datasets:**
The script will automatically download UCI-Messages (UCIM) and UCI-Forum (UCIF) datasets.

## Usage

### Step 1: Train TGN Model

```bash
python train_tgn.py --dataset ucim --epochs 50 --lr 0.0001
python train_tgn.py --dataset ucif --epochs 50 --lr 0.0001
```

### Step 2: Generate CATGX Explanations

```bash
python run_catgx.py --dataset ucim --model_path checkpoints/tgn_ucim.pt --top_k 5
python run_catgx.py --dataset ucif --model_path checkpoints/tgn_ucif.pt --top_k 5
```

## Key Features

- **Stage I**: Scalable motif occurrence sampling using HNSW index
- **Stage II**: Motif-level featurization
- **Stage III**: Weighted codebook construction (Pattern, Context, Entity)
- **Stage IV**: Adjustment-inspired explanation generation

## Datasets

- **UCI-Messages (UCIM)**: User-to-user message interactions
- **UCI-Forum (UCIF)**: Bipartite user-forum interactions

## Citation

```bibtex
@inproceedings{catgx2026,
  title={CATGX: Causal-Aware Temporal Graph Explanation via Scalable Motif Sampling and Adjustment},
  booktitle={KDD},
  year={2026}
}
```
