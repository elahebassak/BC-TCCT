# BC-TCCT: Block-Circulant Structural Priors for Transformer Decoding of Tail-Biting Convolutional Codes

Code, raw results and supplementary material for the paper

> **Block-Circulant Structural Priors for Transformer Decoding of Tail-Biting Convolutional Codes**
> Elaheh Bassak and Elvino Sousa, Department of Electrical and Computer Engineering, University of Toronto.
> Submitted to IEEE ICASSP 2027 (paper 12799).

**Supplementary material to the author response:** [`supplementary/BC-TCCT_supplementary.pdf`](supplementary/BC-TCCT_supplementary.pdf)
It answers every reviewer comment with new measurements (tables and figures), and every number in it is produced from the files in [`results/`](results) by [`supplementary/make_figures.py`](supplementary/make_figures.py).

## The idea in one paragraph

A tail-biting convolutional code (TBCC) with `n` coded bits per trellis section is a quasi-cyclic block code of shift index `n`: shifting a codeword by one trellis section gives another codeword. Its parity-check matrix can therefore be written in block-circulant form. BC-TCCT exploits this in a syndrome-based Transformer decoder: the error-correction patterns collapse to `n` shift classes, every weight matrix is reconstructed from `2n` representative rows by a stride-`n` shift operator (3 to 6% of the parameters of the unconstrained model), and attention is modulated by a learned prior on distances in the wrapped (circular) Tanner graph. A single forward pass decodes within 0.08 to 0.81 nats of exact maximum likelihood on codes with up to 16 trellis states.

## Repository layout

| Path | Content |
|---|---|
| `codes.py` | The five tail-biting codes, trellis tables, tail-biting encoder, wrapped block-circulant parity-check matrices (rectangular and square), Tanner-graph distances, ECCT mask. Building a code asserts orthogonality, rank, the block-circulant structure and quasi-cyclic closure. |
| `classical.py` | Exact maximum-likelihood decoding (all `2^{km}` anchored Viterbi passes, batched) and the wrap-around Viterbi algorithm WAVA(I) of Shao, Lin and Fossorier, on CPU or GPU. |
| `model.py` | The Transformer decoder. `--tie none` (unshared weights), `--tie body` (BC-TCCT as in the paper), `--tie full` (exactly group-shift-equivariant variant); `--prior mask` (ECCT binary mask) or `--prior dist` (circular Tanner-distance prior); `--pcm square` or `--pcm rect`. |
| `train.py` | Training with automatic checkpoint and resume, final evaluation (BER, FER, measured equivariance). |
| `time_decoders.py` | Same-device decoding time of all decoders and operation counts. |
| `collect.py` | Summary tables of all results (`results/summary.md`). |
| `tests/` | `test_classical.py` (exact ML equals brute-force ML on short blocks of every code family), `test_model.py` (parameter counts of Table 1 of the paper, exact equivariance of `--tie full`, training step of every variant). |
| `configs/` | One line per training run, grouped in tiers (see below). |
| `slurm/` | Job scripts for a Slurm cluster (tested on Rorqual, Digital Research Alliance of Canada). |
| `results/` | Raw JSON results of every run reported in the supplementary material. |
| `supplementary/` | LaTeX source, figures, tables and PDF of the supplementary material, and `make_figures.py`. |

## Installation

Python 3.10 or newer, PyTorch 2.x and NumPy:

```bash
pip install -r requirements.txt
python codes.py                 # builds and verifies the five codes
python tests/test_model.py      # about 20 s on a CPU
python tests/test_classical.py  # a few minutes on a CPU
```

## Usage

```bash
# exact ML and WAVA(1/2/4), BER and FER at 4/5/6 dB
python classical.py --code "(2,1,3)" --ebn0 4 5 6 --decoders ML WAVA1 WAVA2 WAVA4

# BC-TCCT as in the paper (1000 epochs of 1000 batches of 128)
python train.py --code "(2,1,7)" --tie body --prior dist --seed 0

# unshared-weight model, exactly equivariant variant, ECCT-style baseline
python train.py --code "(2,1,7)" --tie none --prior dist --seed 0
python train.py --code "(2,1,7)" --tie full --prior dist --seed 0
python train.py --code "(2,1,7)" --tie none --prior mask --pcm rect --d 80 --seed 0

# same-device timing
python time_decoders.py --device cuda --batches 1 2048
```

Codes: `(2,1,3)`, `(2,1,4)`, `(3,2,3)`, `(2,1,7)` (IEEE 802.11 generators, L = 20) and `(3,1,7)` (LTE generators, L = 40).

## Reproducing the supplementary material

On a Slurm cluster (set your account in `slurm/config.sh`, then `bash slurm/setup_env.sh` once):

| Command | Experiment |
|---|---|
| `bash slurm/submit.sh classical` | Exact ML and WAVA for the five codes |
| `bash slurm/submit.sh timing` | Same-device timing |
| `bash slurm/submit.sh min` | Unshared model, BC-TCCT with three seeds and the fully equivariant variant on (2,1,3) and (2,1,7) |
| `bash slurm/submit.sh A` / `B` / `C` / `D` / `E` | The same experiments on all five codes, and the one-component-at-a-time ablation |

Then

```bash
python collect.py                         # results/summary.md
python supplementary/make_figures.py      # supplementary/figures and supplementary/tables
cd supplementary && pdflatex BC-TCCT_supplementary.tex && pdflatex BC-TCCT_supplementary.tex
```

BER is measured over the N codeword bits and reported as -ln(BER), as in the paper.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

MIT, see `LICENSE`.
