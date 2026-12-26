# Fashion-MNIST Clothing Classifier

Deep Learning and Neural Networks course project. The goal is to classify clothing images
(for example for an online store that sorts product photos automatically).

Authors: Mo'Ayyad Samarat

## Phase 1: linear baseline
- `phase1_linear_baseline.ipynb`: loads Fashion-MNIST and trains a linear classifier
- Split: 50,000 train / 10,000 validation / 10,000 test (seed 42)
- Baseline result: 84.7% validation accuracy

## Phase 2: MLP training and baseline evaluation
- `phase2_mlp_baseline.ipynb`: preprocessing pipeline, linear model vs MLP (784-256-128-10, ReLU),
  training and validation curves, accuracy / precision / recall / macro-F1, confusion matrices and error analysis
- Results on the validation set (the test set is kept locked until the end):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Majority class | 9.45% | 0.017 |
| Linear | 84.62% | 0.844 |
| MLP | 89.09% | 0.892 |

- `figures/` contains the plots, and `outputs/` contains the saved settings, results and split indices
- Training took about 5 to 6 minutes per model on a CPU (Python 3.13.0, PyTorch 2.16.0, seed 42)

## How to run
1. Create a virtual environment: `python -m venv .venv`
2. Activate it: `.venv\Scripts\activate` (Windows Command Prompt), `source .venv/Scripts/activate` (Git Bash)
   or `source .venv/bin/activate` (Mac/Linux)
3. Install the libraries: `pip install -r requirements.txt`
4. Open a notebook and run all cells. The dataset downloads automatically.