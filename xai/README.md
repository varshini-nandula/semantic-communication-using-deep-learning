# Phase 2 XAI tools

This directory contains research analysis code for the UDeepSC_FSM baseline. It is kept outside `UDeepSC_FSM/` so the base-paper implementation remains distinct from the research contribution.

## Current scope

- `channel_validation.py` measures BER across SNR using the active `modulator.py` QAM/channel path. It does not replace that path.
- `gradcam_image.py` computes an image reconstruction-target Grad-CAM-style adaptation at CBR 1.0 and supports a weight-randomization sanity comparison.
- `fsm_alignment.py` captures FSM mask-generator logits externally, reconstructs the native sequential top-k IDs, and compares probabilities and final selections against CBR-1 attribution scores.
- `faithfulness.py` evaluates deletion curves for attribution and random rankings using a documented patch replacement.
- `attention_rollout_text.py` captures text encoder attention externally and checks the reconstructed attention output against the baseline module output before producing rollout scores.
- `exact_shapley_modalities.py` provides exact Shapley calculation for three modality players (eight coalitions). Running it on a task requires an aligned MSA dataset and a caller-provided scalar utility.
- Speech attribution is intentionally gated until the real speech minibatch, target alignment, loss, and output path are verified.

## Environment and checkpoint

Run from the project root with the baseline dependencies installed. Each script accepts a strict model checkpoint (`model` or a raw state dict); incompatible/missing weights raise an error. The checkpoint architecture must match the baseline `UDeepSC_model` defaults. Typical commands:

```bash
python xai/channel_validation.py --snrs -6 0 6 10 14 --symbols 100000
python xai/gradcam_image.py --checkpoint PATH --data-path PATH --output-dir xai_outputs --samples 10 --snr 10
python xai/fsm_alignment.py --checkpoint PATH --data-path PATH --output-dir xai_outputs --samples 10 --snrs -6 0 6 10 14 --cbrs 0.25 0.5 0.75
python xai/faithfulness.py --checkpoint PATH --data-path PATH --output-dir xai_outputs --samples 10 --snr 10
python xai/attention_rollout_text.py --checkpoint PATH --output-dir xai_outputs --snr 10
```

The image commands use the baseline CIFAR test split and preprocessing. No model training or large evaluation is started automatically. Use a task-trained `imgr` checkpoint for image reconstruction claims; the existing `imgc` smoke checkpoint is not suitable. The BER command is a small standalone channel experiment.

## Channel contract

The active Python path is Gray-coded 16-QAM, four uncoded bits per VQ index, Es/N0 in dB relative to pre-fading average symbol energy, complex AWGN with N0/2 per real component, independent flat Rayleigh `h ~ CN(0,1)` per symbol, and ideal CSI zero-forcing for fading. Rician uses normalized average fading power and K=1. The neural model's active forward path is hard NumPy modulation/demodulation; its VQ straight-through expression supplies a surrogate gradient around the hard path. `Channels.AWGN/Rayleigh` is not the active model path.

## Interpretation limits

Reconstruction-target Grad-CAM is a task-adapted gradient attribution, not canonical class-score Grad-CAM. The straight-through gradient is a surrogate for a hard discrete channel. Attribution is computed with every candidate retained; FSM comparisons use lower controlled rates. The image comparison reports 49 spatial patches separately from the FSM task token. Results should include checkpoint, source revision, data split, SNR, channel, and CBR metadata.

MSA split selection in the baseline currently needs correction before exact modality Shapley can be run: `dev.pkl` is loaded but the legacy loader selects `test.pkl` for every non-training request, and the configured MSA files are not present in this workspace.
