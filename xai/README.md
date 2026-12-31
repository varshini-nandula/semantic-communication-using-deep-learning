# Phase 2 XAI and Phase 3 selector tools

This directory contains research analysis code for the UDeepSC_FSM baseline. It is kept outside `UDeepSC_FSM/` so the base-paper implementation remains distinct from the research contribution.

## Current scope

- `channel_validation.py` measures BER across SNR using the active `modulator.py` QAM/channel path. It does not replace that path.
- `gradcam_image.py` computes an image reconstruction-target Grad-CAM-style adaptation at CBR 1.0 and supports a weight-randomization sanity comparison.
- `fsm_alignment.py` captures FSM mask-generator logits externally, reconstructs the native sequential top-k IDs, and compares probabilities and final selections against CBR-1 attribution scores.
- `faithfulness.py` evaluates deletion/insertion curves for Grad-CAM, patch variance, Sobel edge energy, and random rankings using a documented patch replacement and disjoint score/evaluation noise seeds.
- `selector.py` implements external hook-based native, Grad-CAM oracle, patch-variance, edge-energy, and random selector comparisons. The oracle averages five CBR-1 score passes by default and uses different evaluation seeds.
- `plumbing_smoke.py` checks decoder geometry, Grad-CAM finiteness/randomization, and per-stage token/feature parity on one random-weight CIFAR image.
- `imgr_experiment_manifest.template.json` lists the metadata to fill in after Kaggle training.
- `attention_rollout_text.py` is parked. It currently captures through FSM-pruned layers, where token positions/sequence lengths change; do not use its rollout outputs as valid token attributions until it is restricted to pre-FSM layers or tracks permutations, and enforces a parity threshold.
- `exact_shapley_modalities.py` provides exact Shapley calculation for three modality players (eight coalitions). Running it on a task requires an aligned MSA dataset and a caller-provided scalar utility.
- Speech attribution is intentionally gated until the real speech minibatch, target alignment, loss, and output path are verified.

## Environment and checkpoint

Run from the project root with the baseline dependencies installed. Each script accepts a strict model checkpoint (`model` or a raw state dict); incompatible/missing weights raise an error. The checkpoint architecture must match the baseline `UDeepSC_model` defaults. Typical commands:

```bash
python xai/channel_validation.py --snrs -6 0 6 10 14 --symbols 100000 --seed 2026 --channel AWGN --output artifacts/channel_validation/channel_awgn.json --plot artifacts/channel_validation/channel_awgn.png
python xai/channel_validation.py --snrs -6 0 6 10 14 --symbols 100000 --seed 2026 --channel RAYLEIGH --output artifacts/channel_validation/channel_rayleigh.json --plot artifacts/channel_validation/channel_rayleigh.png
python xai/channel_validation.py --snrs -6 0 6 10 14 --symbols 100000 --seed 2026 --channel RICIAN --output artifacts/channel_validation/channel_rician.json --plot artifacts/channel_validation/channel_rician.png
python xai/plumbing_smoke.py --data-path UDeepSC_FSM/data --output scratch/plumbing_smoke.json
python xai/gradcam_image.py --checkpoint PATH --data-path PATH --output-dir xai_outputs --samples 10 --snr 10
python xai/fsm_alignment.py --checkpoint PATH --data-path PATH --output-dir xai_outputs --samples 10 --snrs -6 0 6 10 14 --cbrs 0.25 0.5 0.75
python xai/faithfulness.py --checkpoint PATH --data-path PATH --output-dir xai_outputs --samples 100 --snr 10
python xai/selector.py --checkpoint PATH --data-path UDeepSC_FSM/data --output-dir xai_outputs/selector --samples 100 --snrs -6 0 6 10 14 --cbrs 0.25 0.5 0.75 1.0 --score-draws 5
```

The image commands use the baseline CIFAR test split and preprocessing. `plumbing_smoke.py` uses locally initialized random model weights; it only checks decoder geometry, gradients, randomization response, and FSM/selector instrumentation. It passed one CPU image at CBR 0.25, 0.5, 0.75, and 1.0: the baseline and adapter returned identical tensors and PSNR (7.7381 dB), Grad-CAM was finite with 49 patch scores, randomization changed its ranking (Spearman 0.6184), and the native FSM and all four hook selectors retained identical per-stage counts at every tested CBR. This is plumbing evidence only, not an explanation or quality result. Use a task-trained `imgr` checkpoint for image reconstruction claims; the existing `imgc` smoke checkpoint is not suitable. Faithfulness includes Grad-CAM, patch pixel variance, mean Sobel gradient magnitude, and random ranking; it writes per-sample curves, AUC mean/std/95% intervals, and an AUC plot. The selector writes per-sample results, grouped mean/std JSON and CSV, and a PSNR-versus-CBR plot. The BER command is a small standalone channel experiment and writes data/plot only when the output flags are supplied.

## Channel contract

The active Python path is Gray-coded 16-QAM, four uncoded bits per VQ index, Es/N0 in dB relative to pre-fading average symbol energy, complex AWGN with N0/2 per real component, independent flat Rayleigh `h ~ CN(0,1)` per symbol, and ideal CSI zero-forcing for fading. Rician uses normalized average fading power and K=1. The neural model's active forward path is hard NumPy modulation/demodulation; its VQ straight-through expression supplies a surrogate gradient around the hard path. `Channels.AWGN/Rayleigh` is not the active model path. The AWGN check uses an exact Gray 16-QAM reference computed from the four 4-PAM decision regions per real axis; a high-SNR approximation showed excessive low-SNR error and was not used as the acceptance reference. Seeded AWGN, Rayleigh, and Rician data/plots are in `artifacts/channel_validation/`.

## Interpretation limits

Reconstruction-target Grad-CAM is a task-adapted gradient attribution, not canonical class-score Grad-CAM. The straight-through gradient is a surrogate for a hard discrete channel. Attribution is computed with every candidate retained; FSM comparisons use lower controlled rates. The image comparison reports 49 spatial patches separately from the FSM task token. Results should include checkpoint, source revision, data split, SNR, channel, and CBR metadata.

The baseline MSA loader now accepts a configurable data root and dataset. Training selects `train.pkl`; validation defaults to `dev.pkl`; final evaluation can explicitly select `test.pkl` using `--msa_eval_split test`. The expected MSA files are not present in this workspace, so modality Shapley remains gated on aligned data and a trained MSA model.

The image oracle selector under Phase 3 uses five independent score-pass noise seeds and separate evaluation seeds. The selector and all cheap baselines must receive matched evaluation channel seeds. The task token is candidate ID 49; its selector score/policy is recorded separately from patch IDs 0–48.

## Kaggle `imgr` checkpoint handoff

The local workspace has no verified reconstruction checkpoint, and training is not run by this tool. For the current baseline, run on a Kaggle GPU from `UDeepSC_FSM/` after installing the dependencies and attaching CIFAR-10. `--epochs 300` defines one global learning-rate schedule; `--end_epoch` limits the current session while preserving that schedule. Checkpoints contain model, optimizer, scaler, and random-generator state, and `--auto_resume` restores the latest task checkpoint under the same output directory.

```bash
python udeepsc_main.py --model UDeepSC_model --ta_sel imgr --ta_perform imgr \
  --data_path ./data --input_size 224 --batch_size 64 --num_samples 15000 \
  --epochs 300 --end_epoch 50 --save_freq 10 \
  --num_workers 2 --device cuda --seed 2026 \
  --output_dir /kaggle/working/udeepsc_fsm_imgr_phase3_resumable

# Next Kaggle session/cell: continue through epoch 100 from the latest save.
python udeepsc_main.py --model UDeepSC_model --ta_sel imgr --ta_perform imgr \
  --data_path ./data --input_size 224 --batch_size 64 --num_samples 15000 \
  --epochs 300 --end_epoch 100 --save_freq 10 --auto_resume \
  --num_workers 2 --device cuda --seed 2026 \
  --output_dir /kaggle/working/udeepsc_fsm_imgr_phase3_resumable
```

Repeat with `--end_epoch 150`, `200`, `250`, then `300`, keeping all other options and `--output_dir` unchanged. `--auto_resume` advances from the latest checkpoint; a stop after epoch 89 with `--save_freq 10` resumes from checkpoint 79 and retrains only the unfinished portion. The current one-task sampler caps the epoch at 15,000 training examples. Because `--ta_perform imgr` enables held-out evaluation in the training loop, each epoch evaluates CIFAR-10 test data. The final checkpoint path is `/kaggle/working/udeepsc_fsm_imgr_phase3_resumable/ckpt_imgr/checkpoint-299.pth`. Kaggle working files can disappear when a runtime is reset, so download or save checkpoint artifacts between sessions. Record the source revision, split, seed, configuration, and final held-out loss/PSNR; don’t treat an expected path as proof that training completed.
