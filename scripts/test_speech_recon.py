"""
Unit Test: Speech Reconstruction Pipeline (Phase 1.3)
Verifies:
  1. SPTEncoder_FSM forward pass (training & eval).
  2. Full UDeepSC model forward pass with ta_perform='sper'.
  3. Loss computation and backward pass (gradient check).
  4. imgr and textr with FSM sanity check.
"""

import sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT_DIR / "UDeepSC_FSM"
sys.path.insert(0, str(BASELINE_DIR))

from model import UDeepSC_model
from model_util import SPTEncoder_FSM

def test_spt_encoder_standalone():
    print("=== [Test 1] SPTEncoder_FSM Standalone Forward Pass ===")
    encoder = SPTEncoder_FSM(num_mels=80, max_time_steps=128, embed_dim=128, depth=4, num_heads=4)
    dummy_input = torch.randn(2, 128, 80)
    noise_std = torch.tensor([0.1])
    
    # Eval mode
    encoder.eval()
    with torch.no_grad():
        x, m_group, rho_list = encoder(dummy_input, ta_perform='sper', noise_std=noise_std)
        print(f"  [Eval] Output shape: {x.shape}, m_group len: {len(m_group)}, rho_list: {rho_list}")
        assert x.ndim == 3, f"Expected 3D tensor, got {x.shape}"
        assert x.shape[0] == 2, f"Batch size mismatch: {x.shape[0]}"

    # Train mode
    encoder.train()
    x_train, m_group_train, rho_train = encoder(dummy_input, ta_perform='sper', noise_std=noise_std)
    print(f"  [Train] Output shape: {x_train.shape}, m_group len: {len(m_group_train)}")
    assert len(m_group_train) == 2, f"Expected 2 FSM mask layers, got {len(m_group_train)}"
    print("  --> PASS: SPTEncoder_FSM standalone verified.")


def test_full_model_sper():
    print("\n=== [Test 2] Full UDeepSC Model Speech Reconstruction ('sper') ===")
    model = UDeepSC_model(pretrained=False)
    dummy_speech = torch.randn(2, 128, 80)
    
    # 1. Eval mode
    model.eval()
    with torch.no_grad():
        out_eval = model(speech=dummy_speech, ta_perform='sper', test_snr=torch.FloatTensor([10]))
        outputs = out_eval['outputs']
        print(f"  [Eval] outputs shape: {outputs.shape}")
        assert outputs.shape == (2, 128, 80), f"Expected [2, 128, 80], got {outputs.shape}"
        assert 'rho' in out_eval and 'mask' in out_eval, "Missing rho or mask in eval output"

    # 2. Train mode & Backward pass
    model.train()
    out_train, m_dict, rho_dict, cb_loss = model(speech=dummy_speech, ta_perform='sper')
    print(f"  [Train] out_train shape: {out_train.shape}, cb_loss: {cb_loss}")
    assert out_train.shape == (2, 128, 80), f"Expected [2, 128, 80], got {out_train.shape}"
    
    # Compute reconstruction MSE loss
    recon_loss = F.mse_loss(out_train, dummy_speech)
    total_loss = recon_loss + cb_loss.get('spe', torch.tensor(0.0))
    print(f"  [Train] Recon MSE Loss: {recon_loss.item():.4f}")
    
    total_loss.backward()
    
    # Check that speech encoder gradients exist and are non-zero
    grad_norm = sum(p.grad.norm().item() for p in model.spe_encoder.parameters() if p.grad is not None)
    print(f"  [Train] Speech Encoder Total Gradient Norm: {grad_norm:.4f}")
    assert grad_norm > 0, "Gradients failed to backpropagate to spe_encoder!"
    print("  --> PASS: Full model 'sper' forward, backward, and gradients verified.")


def test_multimodal_reconstruction_sanity():
    print("\n=== [Test 3] Multimodal Reconstruction Sanity Check (imgr & textr) ===")
    model = UDeepSC_model(pretrained=False)
    model.eval()

    # Image reconstruction
    dummy_img = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out_imgr = model(img=dummy_img, ta_perform='imgr', test_snr=torch.FloatTensor([12]))
        print(f"  [imgr] outputs shape: {out_imgr['outputs'].shape}")
        assert out_imgr['outputs'].ndim == 3, f"Expected 3D tensor for imgr, got {out_imgr['outputs'].shape}"

    # Text reconstruction
    dummy_text = torch.randint(0, 1000, (2, 32))
    with torch.no_grad():
        out_textr = model(text=dummy_text, ta_perform='textr', test_snr=torch.FloatTensor([12]))
        print(f"  [textr] outputs shape: {out_textr['outputs'].shape}")
        assert out_textr['outputs'].ndim == 3, f"Expected 3D tensor for textr, got {out_textr['outputs'].shape}"

    print("  --> PASS: All multimodal reconstruction tasks pass without KeyError.")


if __name__ == "__main__":
    print("Running Speech Reconstruction Pipeline Smoke Tests...\n")
    test_spt_encoder_standalone()
    test_full_model_sper()
    test_multimodal_reconstruction_sanity()
    print("\nALL UNIT TESTS PASSED SUCCESSFULLY! (Phase 1.3 Verified)")
