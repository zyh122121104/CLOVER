# CLOVER: Clinical-US Lesion Overview for Variant Evaluation and Risk

A multimodal deep learning framework for ovarian tumour classification. A ViT-Base image encoder is conditioned on clinical data through a shared clinical embedding network and three independent hypernetwork generators, which dynamically produce the weights and biases of the first MLP linear layer (fc1) in Transformer blocks 6, 8, and 10.

## Model Architecture

### 1. Overall Pipeline

```mermaid
flowchart LR
    %% ================= Image branch =================
    subgraph IMG["Image branch · ViT-Base (224×224, patch 16, 768-D, 12 heads)"]
        direction LR
        I0["Ultrasound image<br/>224×224×3"] --> P0["Patch embedding<br/>16×16 → 196 tokens"]
        P0 --> T0["[CLS] + positional encoding<br/>197×768"]
        T0 --> B05["L0–L5"]
        B05 --> B6["L6<br/>HyperMLP"]
        B6 --> B7["L7"]
        B7 --> B8["L8<br/>HyperMLP"]
        B8 --> B9["L9"]
        B9 --> B10["L10<br/>HyperMLP"]
        B10 --> B11["L11"]
        B11 --> N0["LayerNorm + [CLS]<br/>768-D"]
        N0 --> H0["Classifier<br/>Linear 768 → 3"]
    end

    %% ================= Clinical branch and hypernetworks =================
    C0[("Raw clinical features<br/>(B, 9)")] --> M0["Shared clinical embedding MLP<br/>9→32 → ReLU → 32"]
    M0 --> E0[("Shared clinical embedding c<br/>(B, 32)")]
    E0 --> G0["Three independent hypernetwork generators<br/>h1 / h2 / h3"]
    G0 -.->|"dynamic W1, b1"| B6
    G0 -.->|"dynamic W2, b2"| B8
    G0 -.->|"dynamic W3, b3"| B10

    %% ================= Styles =================
    classDef img fill:#e2eef2,stroke:#1f6e8c,color:#0b3a4a,stroke-width:1px
    classDef dyn fill:#fbe7da,stroke:#d97742,color:#7a3b16,stroke-width:1.5px
    classDef clin fill:#f2f8fb,stroke:#7fb3c4,color:#0b3a4a,stroke-width:1px
    classDef cls fill:#e6f0e9,stroke:#3e7c59,color:#22432f,stroke-width:1px
    classDef frozen fill:#f1f3f5,stroke:#c4cbd3,color:#4a5560,stroke-width:1px

    class I0,P0,T0,N0 img
    class B6,B8,B10,G0 dyn
    class C0,M0,E0 clin
    class B05,B7,B9,B11 frozen
    class H0 cls

    style IMG fill:#fafbfb,stroke:#dde2e7,color:#252a31
```

### 2. Hypernetwork Generator Details

```mermaid
flowchart LR
    E0[("Shared clinical embedding c<br/>(B, 32)")]

    subgraph H1["Generator h1 → injected into L6"]
        WG1["weights_gen<br/>Linear 32 → 2,359,296"] --> RW1["Reshape W1<br/>(B, 3072, 768)"]
        BG1["bias_gen<br/>Linear 32 → 3,072"] --> RB1["Reshape b1<br/>(B, 3072)"]
    end

    subgraph H2["Generator h2 → injected into L8"]
        WG2["weights_gen<br/>Linear 32 → 2,359,296"] --> RW2["Reshape W2<br/>(B, 3072, 768)"]
        BG2["bias_gen<br/>Linear 32 → 3,072"] --> RB2["Reshape b2<br/>(B, 3072)"]
    end

    subgraph H3["Generator h3 → injected into L10"]
        WG3["weights_gen<br/>Linear 32 → 2,359,296"] --> RW3["Reshape W3<br/>(B, 3072, 768)"]
        BG3["bias_gen<br/>Linear 32 → 3,072"] --> RB3["Reshape b3<br/>(B, 3072)"]
    end

    E0 --> WG1
    E0 --> BG1
    E0 --> WG2
    E0 --> BG2
    E0 --> WG3
    E0 --> BG3

    classDef clin fill:#f2f8fb,stroke:#7fb3c4,color:#0b3a4a,stroke-width:1px
    classDef hyper fill:#fff7ef,stroke:#e6a47a,color:#7a3b16,stroke-width:1px
    classDef res fill:#fbe7da,stroke:#d97742,color:#7a3b16,stroke-width:1px

    class E0 clin
    class WG1,BG1,WG2,BG2,WG3,BG3 hyper
    class RW1,RB1,RW2,RB2,RW3,RB3 res

    style H1 fill:#fffaf5,stroke:#e6a47a,color:#7a3b16
    style H2 fill:#fffaf5,stroke:#e6a47a,color:#7a3b16
    style H3 fill:#fffaf5,stroke:#e6a47a,color:#7a3b16
```

## Key Implementation Details

| Component | Configuration |
| --- | --- |
| Image encoder | ViT-Base: 224×224×3, patch 16, embed dim 768, depth 12, 12 heads, MLP ratio 4 (hidden 3072) |
| Clinical embedding | Linear(9→32) → ReLU → Linear(32→32); all three hypernetworks share the same clinical embedding c |
| Modulated blocks | Block indices 6 / 8 / 10 (0-based, i.e., the 7th / 9th / 11th block) |
| Dynamic layer | The first MLP linear layer fc1 (768→3072) of each modulated block is replaced by HyperLinearLayer; fc2 and the attention modules keep their default structure |
| Weight generation | `weights_gen`: Linear(32→768×3072 = 2,359,296); `bias_gen`: Linear(32→3,072) |
| Injection | W is reshaped to (B, 3072, 768) and b to (B, 3072); per-sample `F.linear(x_i, W_i, b_i)` is applied within the batch |
| Classifier head | [CLS] → LayerNorm → Linear(768→3) |

> Note: The three generators have independent parameters (not shared with each other); only the preceding clinical embedding network and its output c are shared across all three generators. Non-modulated blocks retain their ImageNet-pretrained weights. The Mermaid diagrams are rendered natively by GitHub and can also be previewed with a Mermaid extension in VS Code.
