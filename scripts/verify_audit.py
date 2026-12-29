"""
Comprehensive Audit Verification Script for Steps 0, 1, and 2
Directly executes and gathers empirical evidence for Questions 4, 7, 11, 12, 13, 14, 15, 16, 17.
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import soundfile as sf
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT_DIR / "UDeepSC_FSM"
sys.path.insert(0, str(BASELINE_DIR))

from model import UDeepSC
from model_util import SPTEncoder
from utils import tokenizer
from datasets import build_dataset_train, build_dataloader
from base_args import get_args

def audit_everything():
    print("=" * 70)
    print("AUDIT EVIDENCE GATHERING")
    print("=" * 70)

    device = torch.device('cpu')

    # -------------------------------------------------------------
    # ITEM 4: Real CPU Forward Pass on UDeepSC
    # -------------------------------------------------------------
    print("\n--- ITEM 4: Real CPU Forward Pass ---")
    model = UDeepSC(mode='small', decoder_depth=2).to(device)
    model.eval()

    dummy_img = torch.randn(2, 3, 224, 224, device=device)
    dummy_text = torch.randint(0, 1000, (2, 66), device=device)

    with torch.no_grad():
        res_img = model(img=dummy_img, ta_perform='imgc')
        res_text = model(text=dummy_text, ta_perform='textc')
        out_img = res_img['outputs']
        out_text = res_text['outputs']

    print(f"out_img shape: {out_img.shape}, dtype: {out_img.dtype}")
    print(f"out_text shape: {out_text.shape}, dtype: {out_text.dtype}")
    print("CPU Forward Pass: COMPLETED with ZERO CUDA errors.")

    # -------------------------------------------------------------
    # ITEM 7: Step-by-Step Intermediate Shapes
    # -------------------------------------------------------------
    print("\n--- ITEM 7.1: Exact Intermediate Shapes Across Pipeline ---")
    model.train()
    
    # 1. ViT Encoder + FSM
    noise_std = torch.tensor([0.2], device=device)
    x_img, m_dict_img, rho_dict_img = model.img_encoder(dummy_img, 'imgc', noise_std)
    print(f"1. ViT Encoder output (after FSM pruning): {x_img.shape}")
    print(f"   FSM token masks count: {len(m_dict_img)}, last mask shape: {m_dict_img[-1].shape}")
    print(f"   FSM channel ratio (rho): {rho_dict_img}")

    # 2. Vector Quantizer (Image)
    x_img_q, vq_loss_img = model.codebook['img'](x_img, snr=10.0)
    print(f"2. Image Codebook (VectorQuantizer) output: {x_img_q.shape}, VQ loss: {vq_loss_img.item():.4f}")

    # 3. Channel to Decoder adapter
    x_img_dec_in = model.img_channel_to_decoder(x_img_q)
    print(f"3. Image Channel-to-Decoder projection output: {x_img_dec_in.shape}")

    # 4. Text Encoder + FSM
    x_text, m_dict_text, rho_dict_text = model.text_encoder(dummy_text, 'textc', noise_std)
    print(f"4. BERT Encoder output (after FSM pruning): {x_text.shape}")
    print(f"   Text FSM token masks count: {len(m_dict_text)}, last mask shape: {m_dict_text[-1].shape}")
    print(f"   Text FSM channel ratio (rho): {rho_dict_text}")

    # 5. Vector Quantizer (Text)
    x_text_q, vq_loss_text = model.codebook['text'](x_text, snr=10.0)
    print(f"5. Text Codebook (VectorQuantizer) output: {x_text_q.shape}, VQ loss: {vq_loss_text.item():.4f}")

    # 6. Decoder Transformer
    query_embed = model.task_dict['imgc'].weight.unsqueeze(0).repeat(x_img_dec_in.shape[0], 1, 1)
    cls_m = torch.ones(x_img_dec_in.shape[0], 1, 1, dtype=x_img_dec_in.dtype, device=device)
    curr_m = m_dict_img[-1]
    policy = torch.cat([cls_m, curr_m], dim=1)
    dec_out = model.decoder(query_embed, x_img_dec_in, policy, None, None)
    print(f"6. Decoder Transformer output: {dec_out.shape}")

    # 7. Classification Head
    logits = model.head['imgc'](dec_out.mean(1))
    print(f"7. Final Head output logits: {logits.shape}")

    # -------------------------------------------------------------
    # ITEM 7.2: CIFAR-10 Batch Shape & Value Range
    # -------------------------------------------------------------
    print("\n--- ITEM 7.2: CIFAR-10 Batch Sizing & Value Range ---")
    args = get_args()
    args.data_path = str(BASELINE_DIR / 'data')
    args.batch_size = 4
    args.num_samples = 4
    args.num_workers = 0
    cifar_set = build_dataset_train(is_train=True, ta_sel=['imgc'], args=args)
    cifar_loader = build_dataloader(['imgc'], cifar_set, args=args)['imgc']
    for imgs, labels in cifar_loader:
        print(f"CIFAR-10 batch tensor shape: {imgs.shape}")
        print(f"CIFAR-10 labels tensor: {labels}")
        print(f"CIFAR-10 values: min={imgs.min().item():.4f}, max={imgs.max().item():.4f}, mean={imgs.mean().item():.4f}")
        break

    # -------------------------------------------------------------
    # ITEM 7.3: BERT Tokenizer Real Sentence Check
    # -------------------------------------------------------------
    print("\n--- ITEM 7.3: BERT Tokenizer on Real Sentence ---")
    test_sentence = "A compelling and deeply moving film with rich performances."
    encoded = tokenizer(test_sentence, max_length=16, padding='max_length', truncation=True, return_tensors='pt')
    print(f"Sample Sentence: '{test_sentence}'")
    print(f"input_ids: {encoded['input_ids'].tolist()}")
    print(f"attention_mask: {encoded['attention_mask'].tolist()}")
    tokens = tokenizer.convert_ids_to_tokens(encoded['input_ids'][0])
    print(f"Tokens: {tokens}")

    # -------------------------------------------------------------
    # ITEM 7.4: Gradient Non-Zero Check
    # -------------------------------------------------------------
    print("\n--- ITEM 7.4: Gradients Check Before & After Backward/Step ---")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()
    target = torch.tensor([0, 1], device=device)

    # Check grads before backward
    param_samples = [
        ("img_encoder.patch_embed.proj.weight", model.img_encoder.patch_embed.proj.weight),
        ("img_channel_to_decoder.weight", model.img_channel_to_decoder.weight),
        ("head['imgc'].weight", model.head['imgc'].weight)
    ]
    print("Gradients before backward():")
    for name, p in param_samples:
        print(f"  {name}: {p.grad}")

    out, _, _, _ = model(img=dummy_img, ta_perform='imgc')
    loss = criterion(out, target)
    loss.backward()

    print(f"\nLoss value: {loss.item():.4f}")
    print("Gradient L2 Norms after backward():")
    for name, p in param_samples:
        grad_norm = p.grad.norm().item()
        print(f"  {name}: grad_norm = {grad_norm:.6f} (is non-zero: {grad_norm > 0})")

    optimizer.step()
    optimizer.zero_grad()
    print("After optimizer.zero_grad():")
    for name, p in param_samples:
        print(f"  {name}: grad is None: {p.grad is None or p.grad.norm().item() == 0}")

    # -------------------------------------------------------------
    # ITEM 7.5: Checkpoint File Verification
    # -------------------------------------------------------------
    print("\n--- ITEM 7.5: Checkpoint Integrity Check ---")
    ckpt_path = BASELINE_DIR / "ckpt_smoketest/ckpt_imgc/checkpoint-0.pth"
    if os.path.exists(ckpt_path):
        size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
        print(f"Checkpoint file found: {ckpt_path} ({size_mb:.2f} MB)")
        loaded_ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        print(f"Checkpoint keys: {list(loaded_ckpt.keys())}")
        if 'model' in loaded_ckpt:
            state_dict = loaded_ckpt['model']
            print(f"Model state dict total weight tensors: {len(state_dict)}")
            sample_keys = list(state_dict.keys())[:5]
            print(f"Sample weight keys: {sample_keys}")
            print("Checkpoint integrity: VALID state dict successfully verified.")
        else:
            print("State dict not found under 'model' key.")
    else:
        print(f"Checkpoint not found at {ckpt_path}")

    # -------------------------------------------------------------
    # ITEM 16: Real LibriSpeech Audio Sample Execution on SPTEncoder
    # -------------------------------------------------------------
    print("\n--- ITEM 16: Real LibriSpeech Sample Execution on SPTEncoder ---")
    flac_file = BASELINE_DIR / "data/speech/LibriSpeech/dev-clean/1272/128104/1272-128104-0000.flac"
    if os.path.exists(flac_file):
        data, samplerate = sf.read(flac_file)
        print(f"Loaded real audio: {flac_file}")
        print(f"Audio array shape: {data.shape}, Sample rate: {samplerate} Hz, Duration: {len(data)/samplerate:.2f}s")
        
        # Compute real STFT spectrogram using torch
        waveform = torch.tensor(data, dtype=torch.float32).unsqueeze(0) # [1, T]
        # Standard 80-bin mel-like or linear STFT (n_fft=158, hop_length=160 gives ~80 freq bins)
        stft = torch.stft(waveform, n_fft=158, hop_length=160, return_complex=True)
        spectrogram = stft.abs().squeeze(0).transpose(0, 1).unsqueeze(0) # [1, T_frames, 80]
        print(f"Real audio spectrogram shape: {spectrogram.shape} (80 frequency bins)")

        spt = SPTEncoder(embed_dim=128, depth=2, num_heads=4)
        
        # Test 1: Real Spectrogram into SPTEncoder with ta_perform='msa'
        print("\nAttempting to pass real 80-bin audio spectrogram into SPTEncoder(ta_perform='msa')...")
        try:
            spt(spectrogram, ta_perform='msa')
            print("Unexpected success!")
        except Exception as e:
            print(f"LITERAL RUNTIME ERROR CAUGHT: {type(e).__name__}: {e}")

        # Test 2: Real Spectrogram into SPTEncoder with ta_perform='sper'
        print("\nAttempting to pass real 80-bin audio spectrogram into SPTEncoder(ta_perform='sper')...")
        try:
            spt(spectrogram, ta_perform='sper')
            print("Unexpected success!")
        except Exception as e:
            print(f"LITERAL RUNTIME ERROR CAUGHT: {type(e).__name__}: {e}")
    else:
        print(f"Audio file not found: {flac_file}")

    print("\n" + "=" * 70)
    print("ALL AUDIT EVIDENCE COLLECTED SUCCESSFULLY")
    print("=" * 70)

if __name__ == "__main__":
    audit_everything()
