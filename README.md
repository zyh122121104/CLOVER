# CLOVER: Clinical-US Lesion Overview for Variant Evaluation and Risk

PyTorch implementation of CLOVER for ovarian tumour classification. The model uses a ViT-Base image encoder together with a clinical hypernetwork branch, which generates sample-adaptive weights and biases for the first MLP linear layer (fc1) of Transformer blocks 6, 8, and 10. `model_vit.py` also provides Concat-ViT and the original ViT definition used for loading ImageNet-pretrained weights.

## Environment

- Python 3.8.20
- PyTorch 2.4.1
- CUDA (a version compatible with your PyTorch 2.4.1 build)
- NVIDIA GPU with 24 GB VRAM recommended (training was performed on 2 × NVIDIA GeForce RTX 4090, 24 GB each)
- CPU: Intel Core i9-14900K (training setup)

Only PyTorch is required to run `model_vit.py`; no additional packages are needed.

## Installation

```bash
pip install torch==2.4.1
```

## Quick Start

```python
import torch
from model_vit import hyper_vit_base_patch16_224

model = hyper_vit_base_patch16_224(
    num_classes=3,
    clinical_dim=9,
    hyper_layers=[6, 8, 10],
)

x = torch.randn(4, 3, 224, 224)    # ultrasound images
clinical = torch.randn(4, 9)       # 9-D clinical features

logits = model(x, clinical)        # (4, 3)
```

## Training Setup

- Optimizer: AdamW, initial learning rate 1×10⁻⁴, weight decay 5×10⁻²
- Batch size: 16
- 100 epochs with cosine annealing learning-rate decay
- The checkpoint with the lowest validation loss is selected for testing
- Random seed: 42
