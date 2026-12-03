# Crescent classification: sigma = 1

Archived run: 64 training samples (32 per class), 16 held-out samples, residual stream dimension 2, depth 64, hidden width 64, tanh activation, fixed targets (+/-1.5, 0). Seed 0; sigma=1; A initialized with standard deviation 1/sqrt(2), B with standard deviation 0.02, biases zero. Full-batch Adam: learning rate 0.00025, beta1=0.9, beta2=0.999, epsilon=1e-8, no weight decay. Mean squared error averaged over both output coordinates and all samples. 120000 updates.

## Archived weights and data

`dataset.npz` contains the original training and test data. Run `python restore_checkpoints.py` in this directory to reconstruct the original 462-checkpoint archive and verify its SHA-256 hash. Stored weights use row layout `[A row 0, A row 1, b, B column 0, B column 1, c]`; stored states are actual activations across all 65 depth nodes.

## Training

Requires Python with NumPy and a C++ compiler (the archived run used float32, GCC and fast-math vectorized tanh).

```sh
python prepare.py
g++ -O3 -march=native -ffast-math -fopenmp-simd train.cpp -o train
./train 120000
```

Minor numerical differences are possible across compilers and CPUs. The archived training history and console output are in `training.csv` and `run.log`.

## Rendering the archived run

Requires NumPy, Matplotlib and Pillow. From this directory, run:

```sh
python restore_checkpoints.py
python render.py --no-gif
python render_smooth.py
```

Keep all three checkpoint parts: together they reconstruct the exact archived `checkpoints.npz`. The two rendering scripts cover the original crescent snapshots, decision boundaries and training animation; the separate scripts for the supplementary plateau, target-loop and sharpness figures have not all been archived here.

## Selected checkpoints

| Update | MSE | Training accuracy |
|---:|---:|---:|
| 0 | 1.3147242 | 68.75% |
| 280 | 0.4314259 | 85.9375% |
| 1000 | 0.0718757583 | 100% |
| 120000 | 6.5531e-10 | 100% |

First perfect training classification: update 791. See the [figures](../figures/) for the corresponding plots and animations.
