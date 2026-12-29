# Fashion-MNIST Clothing Classifier

Deep Learning and Neural Networks course project. The goal is to classify clothing images
(for example for an online store that sorts product photos automatically).

Authors: Mo'Ayyad Samarat and Said Mansi

## Phase 1: linear baseline
- `phase1_linear_baseline.ipynb`: loads Fashion-MNIST and trains a linear classifier
- Split: 50,000 train / 10,000 validation / 10,000 test (seed 42)
- Baseline result: 84.7% validation accuracy

## Phase 2: MLP training and baseline evaluation
- `phase2_mlp_baseline.ipynb`: preprocessing pipeline, linear model vs MLP (784-256-128-10, ReLU),
  training and validation curves, accuracy / precision / recall / macro-F1, confusion matrices and error analysis
- Validation results: linear 84.62% (macro-F1 0.844), MLP 89.09% (macro-F1 0.892)

## Phase 3: CNN architecture comparison
- `train.py` (training script), `models.py`, `data.py`, `make_configs.py` (creates the experiment configurations),
  `run_all.sh` (runs all experiments) and `phase3_analysis.ipynb` (tables, curves, error inspection)
- Every run saves its configuration, best checkpoint, learning curves and predictions in `runs/`,
  and adds a row to `runs/experiment_log.csv` (the ResNet18 checkpoint is too large for GitHub and is not uploaded)
- Models compared: MLP, custom CNN (2 convolution blocks), ResNet18 pretrained on ImageNet (transfer learning)
- Controlled experiments: A) CNN depth (1, 2 or 3 blocks), B) regularization (batch normalization, dropout 0.3)
- The test set is kept locked for the final phase, so all results are on the validation set

| Model | Accuracy | Macro-F1 | Trained parameters | Training time |
|---|---|---|---|---|
| MLP | 89.53% | 0.8957 | 235,146 | 25 s |
| Custom CNN (2 blocks) | 92.06% | 0.9205 | 421,642 | 654 s |
| ResNet18 (transfer learning) | 92.30% | 0.9232 | 8,398,858 (of 11,181,642) | 2,133 s |
| CNN, 1 block | 91.44% | 0.9152 | 804,554 | 386 s |
| CNN, 3 blocks | 92.21% | 0.9229 | 241,546 | 894 s |
| CNN + batch normalization | 92.07% | 0.9213 | 421,834 | 909 s |
| CNN + dropout 0.3 | 92.23% | 0.9225 | 421,642 | 738 s |

Training times are from a laptop CPU (Python 3.13.0, PyTorch 2.16.0, seed 42).

## How to run
1. Create a virtual environment: `python -m venv .venv`
2. Activate it: `.venv\Scripts\activate` (Windows Command Prompt), `source .venv/Scripts/activate` (Git Bash)
   or `source .venv/bin/activate` (Mac/Linux)
3. Install the libraries: `pip install -r requirements.txt`
4. Phases 1 and 2: open the notebook and run all cells. The dataset downloads automatically.
5. Phase 3: run `python make_configs.py`, then `python train.py --config configs/cnn_base.json`
   for one experiment (add `--smoke` for a quick test) or `./run_all.sh` for all of them
   (about 1.5 hours on a CPU), then open `phase3_analysis.ipynb`.