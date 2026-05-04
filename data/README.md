# Datasets

The training pipeline expects two public datasets, downloaded manually:

* **ESC-50** — <https://github.com/karolpiczak/ESC-50>. Includes a `siren`
  class plus 49 environmental classes that act as easy negatives. Folds 1-3
  → train, fold 4 → val, fold 5 → test.

* **UrbanSound8K** — <https://urbansounddataset.weebly.com/urbansound8k.html>.
  Provides more siren variants (police / ambulance / fire) and the
  intentionally-confusable `car_horn` class. Folds 1-8 → train, fold 9 → val,
  fold 10 → test.

Once downloaded:

```bash
python data/prepare_dataset.py \
    --out data/cache \
    --esc50   data/raw/ESC-50-master \
    --urban8k data/raw/UrbanSound8K
```

This produces `data/cache/{train,val,test}.csv` plus `data/cache/clips/*.npy`,
each clip a 16 kHz 1 s float32 window in `[-1, 1]`.
