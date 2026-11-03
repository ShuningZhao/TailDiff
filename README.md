<h1 align="center">TailDiff: Tail-Guided Diffusion for Risk-Sensitive Generation</h1>

<p align="center">
  <strong>NeurIPS 2026</strong><br>
  Shuning Zhao, Patrick Wong, Leran Zhang, Rongshang Li, Xiaolin Hu<br>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#method">Method</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#citation">Citation</a>
</p>

Official implementation of **TailDiff**, a training-free inference-time guidance
method for improving the tail fidelity of pretrained diffusion models.

## Overview

Generative models can match typical observations while underestimating the
frequency and severity of rare events. In risk-sensitive applications, these
tail errors directly affect stress testing, capital allocation, and other
decisions based on Value-at-Risk (VaR) and Expected Shortfall (ES).

TailDiff steers the reverse diffusion process with a differentiable distributional
tail score. It uses a soft quantile boundary and the associated lower-tail law
of generated projections to guide sampling against fixed reference observations,
while keeping the pretrained backbone frozen.

<p align="center">
  <img src="assets/tail-guidance.png" width="920" alt="Conceptual illustration of TailDiff reshaping the left tail while largely preserving the bulk distribution, alongside a close-up of tail misspecification.">
</p>

*Conceptual illustration from the paper. Matching the bulk distribution can leave
substantial errors in the tail, where rare outcomes matter most.*

## Method

At each active low-noise reverse step, TailDiff:

1. Forms a clean-path estimate and computes differentiable scalar projections.
2. Constructs a soft quantile boundary and a soft lower-tail distribution for each projection.
3. Scores the generated quantile–tail-law pair against fixed reference projections using **tail-law CRPS (TL–CRPS)**.
4. Backpropagates the score to the noisy paths and shifts the reverse mean before sampling the next state.

<p align="center">
  <img src="assets/method-overview.png" width="1100" alt="TailDiff pipeline: denoise and project a noisy batch, construct its soft quantile and tail law, compute TL–CRPS against fixed reference projections, and update the reverse mean.">
</p>

*Grey denotes the pretrained DDPM, blue denotes the TailDiff guidance branch, and
orange denotes the fixed reference branch. Model parameters remain unchanged.*

The financial implementation provides individual-stock and static-portfolio
profit-and-loss (PnL) projections, with optional differentiable mean-reversion
and trend-following strategies.

## Installation

**Requirements:** Python 3.10–3.12. The dependency versions in
`requirements.txt` were validated with Python 3.12 and PyTorch 2.5.1 in an
end-to-end GPU run covering data preparation, training, and guided sampling.
A CUDA-capable GPU is recommended for training and sampling.

```bash
git clone https://github.com/ShuningZhao/TailDiff.git
cd TailDiff
python -m pip install -r requirements.txt
```

For a hardware-specific installation, install the PyTorch 2.5.1 build matching
your CUDA runtime or CPU before running `pip install -r requirements.txt`.
The code supports CPU execution through `--cpu`.

## Getting started

### 1. Configure data and output paths

Create a local configuration:

```bash
cp config.yaml config.local.yaml
```

In `config.local.yaml`, set the following fields to a location with sufficient
space for trajectories, checkpoints, and generated samples:

```yaml
data_root: /path/to/artifacts
output_root: /path/to/artifacts
```

Run the commands below from the repository root. The default dataset contains
five assets and 100 timesteps per trajectory.

### 2. Prepare synthetic data and projections

Generate 60,000 synthetic trajectories and the static-portfolio matrices:

```bash
python data/gen_synthetic.py --config config.local.yaml --len 60000 --seed 7
python data/gen_static_port.py --config config.local.yaml --seed 7
```

The default configuration uses the first 50,000 trajectory CSVs in lexicographic
order for training, with the remaining trajectories held out. Portfolio matrices
are generated separately for training and held-out projections. Use a fresh data
root for an independent run, as these commands overwrite same-named outputs.

### 3. Train the diffusion backbone

```bash
CUDA_VISIBLE_DEVICES=0 python models/ddpm.py \
  --config config.local.yaml \
  --version TailDiff --model_id 0 --seed 7
```

With the default training configuration, the final checkpoint is saved to
`<output_root>/Models/TailDiff/diffusion_id0_epoch_4000.pt`.
TailDiff guidance is applied after training and requires no further optimisation
of the backbone parameters.

### 4. Generate with TailDiff guidance

Replace `/path/to/artifacts` with the output root configured above:

```bash
CUDA_VISIBLE_DEVICES=0 python inference/inference_ddpm_tailcrps_guided.py \
  --config config.local.yaml \
  --checkpoint-path /path/to/artifacts/Models/TailDiff/diffusion_id0_epoch_4000.pt \
  --out /path/to/artifacts/Gens/taildiff.npy \
  --n-samples 1000 --batch-size 1000 \
  --guidance-scale 10 --guidance-start-pct 0.30 --seed 7
```

The output is a NumPy array of returns in the original units, with shape
`(number_of_paths, number_of_assets, number_of_timesteps)`.

| Option | Purpose |
| --- | --- |
| `--guidance-scale` | Strength of the guidance update. Set to `0` for unguided DDPM sampling. |
| `--guidance-start-pct` | Fraction of the low-noise reverse timeline in which guidance is active. |
| `--tail-prob` | Lower-tail probability, default `0.05`. |
| `--include-mr --include-tf` | Include soft mean-reversion and trend-following projections. |
| `--grad-checkpoint-loss` | Reduce loss-related memory use by recomputing intermediate values during backpropagation. |
| `--cpu` | Run on CPU. |

Guidance uses training reference paths by default. At the 5% tail level, the
recommended batch size is 1,000 paths. The loss skips projections with fewer
than eight effective generated tail samples.

### Using your own data or a pretrained checkpoint

Store one CSV per trajectory under `<data_root>/gan_data/<data_name>/`, with
one column per ticker and one row per timestep. Update `data_name`, `tickers`,
`n_rows`, `n_cols`, and the training split size `len` in the configuration, then
generate the corresponding portfolio matrices.

The sampler accepts checkpoints containing the `model_state`, `mean`, and `std`
fields produced by the included trainer. Use matching architecture, trajectory
shape, and diffusion-step settings in the configuration. The guided sampler uses
standard normalisation and a linear beta schedule. Datasets and pretrained
checkpoints are not bundled with the code.

## Code structure

```text
TailDiff/
├── data/          # Synthetic trajectories, dataset loading, and projection preparation
├── inference/     # TailDiff guided sampling
├── losses/        # TL–CRPS and differentiable PnL projections
├── models/        # DDPM backbone and training
├── utils/         # Configuration and strategy utilities
├── assets/        # Figures from the paper
├── config.yaml    # Default configuration
└── requirements.txt
```

## Citation

If you use TailDiff in your research, please cite:

```bibtex
@inproceedings{zhao2026taildiff,
  title     = {{TailDiff}: Tail-Guided Diffusion for Risk-Sensitive Generation},
  author    = {Zhao, Shuning and Wong, Patrick and Zhang, Leran and Li, Rongshang and Hu, Xiaolin},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Licence

The code is released under the [MIT licence](LICENSE).
