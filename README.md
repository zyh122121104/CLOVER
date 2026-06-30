# Hypernetwork-ViT 模型结构图
```mermaid
graph TD
    %% ========== 1. 左侧：临床特征输入 ==========
    ClinRaw[("临床原始特征<br>（B, 9）")] 

    %% ========== 2. 共享的临床嵌入网络（只画1个） ==========
    subgraph Shared_MLP [共享临床嵌入网络（Shared across all blocks）]
        direction LR
        L1[Linear<br>9 → 32] --> ReLU[ReLU] --> L2[Linear<br>32 → 32]
    end
    ClinRaw --> Shared_MLP
    Shared_MLP --> SharedEmb[("共享临床表征<br>（B, 32）")]

    %% ========== 3. 三个独立的超网络生成器（叠放） ==========
    subgraph Generators [超网络生成器 Hypernetworks = {h1, h2, h3}]
        direction TB
        
        subgraph Gen1 [h1（对应 Block 6）]
            direction TB
            SharedEmb --> WG1[weights_gen<br>Linear 32→2359296]
            SharedEmb --> BG1[bias_gen<br>Linear 32→3072]
            WG1 --> ReshapeW1["Reshape<br>→ (B, 3072, 768)"]
            BG1 --> ReshapeB1["Reshape<br>→ (B, 3072)"]
        end

        subgraph Gen2 [h2（对应 Block 8）]
            direction TB
            SharedEmb --> WG2[weights_gen<br>Linear 32→2359296]
            SharedEmb --> BG2[bias_gen<br>Linear 32→3072]
            WG2 --> ReshapeW2["Reshape<br>→ (B, 3072, 768)"]
            BG2 --> ReshapeB2["Reshape<br>→ (B, 3072)"]
        end

        subgraph Gen3 [h3（对应 Block 10）]
            direction TB
            SharedEmb --> WG3[weights_gen<br>Linear 32→2359296]
            SharedEmb --> BG3[bias_gen<br>Linear 32→3072]
            WG3 --> ReshapeW3["Reshape<br>→ (B, 3072, 768)"]
            BG3 --> ReshapeB3["Reshape<br>→ (B, 3072)"]
        end
    end

    %% ========== 4. 输入到 ViT 主干网络的 HyperMLP ==========
    subgraph ViT_Backbone [ViT 主干网络（仅画出被调制的 Block）]
        direction LR
        Block6[HyperMLP Block 6] --> Block8[HyperMLP Block 8] --> Block10[HyperMLP Block 10]
    end

    %% 连接（带箭头虚线表示动态生成）
    ReshapeW1 -.->|动态权重 W| Block6
    ReshapeB1 -.->|动态偏置 b| Block6
    ReshapeW2 -.->|动态权重 W| Block8
    ReshapeB2 -.->|动态偏置 b| Block8
    ReshapeW3 -.->|动态权重 W| Block10
    ReshapeB3 -.->|动态偏置 b| Block10

    %% ========== 样式美化 ==========
    style Shared_MLP fill:#e6f2ff,stroke:#0066cc,stroke-width:2px
    style Gen1 fill:#fff9e6,stroke:#ffaa00,stroke-width:2px
    style Gen2 fill:#fff9e6,stroke:#ffaa00,stroke-width:2px
    style Gen3 fill:#fff9e6,stroke:#ffaa00,stroke-width:2px
    style Generators fill:#f5f5f5,stroke:#999,stroke-dasharray: 5 5
    style ViT_Backbone fill:#f0fff0,stroke:#2e8b57,stroke-width:2px
