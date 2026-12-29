
# this is a bash fule to Run every experiment one after the other instead of running them manually 
# (we should activate the virtual environment first).
set -e
for c in mlp_base cnn_base cnn_depth1 cnn_depth3 cnn_bn cnn_dropout resnet18_ft; do
  echo "===== $c ====="
  python train.py --config configs/$c.json
done
echo "All runs finished."
