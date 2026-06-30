import torch
import torch.nn as nn
from functools import partial
from collections import OrderedDict

def drop_path(x, drop_prob: float = 0., training: bool = False):
    """
    Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class PatchEmbed(nn.Module):
    """
    2D Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_c=3, embed_dim=768, norm_layer=None):
        super().__init__()
        img_size = (img_size, img_size)
        patch_size = (patch_size, patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."

        # flatten: [B, C, H, W] -> [B, C, HW]
        # transpose: [B, C, HW] -> [B, HW, C]
        x = self.proj(x).flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x


class Attention(nn.Module):
    def __init__(self,
                 dim,   # 输入token的dim
                 num_heads=8,
                 qkv_bias=False,
                 qk_scale=None,
                 attn_drop_ratio=0.,
                 proj_drop_ratio=0.):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop_ratio)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop_ratio)

    def forward(self, x):
        # [batch_size, num_patches + 1, total_embed_dim]
        B, N, C = x.shape

        # qkv(): -> [batch_size, num_patches + 1, 3 * total_embed_dim]
        # reshape: -> [batch_size, num_patches + 1, 3, num_heads, embed_dim_per_head]
        # permute: -> [3, batch_size, num_heads, num_patches + 1, embed_dim_per_head]
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        # [batch_size, num_heads, num_patches + 1, embed_dim_per_head]
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        # transpose: -> [batch_size, num_heads, embed_dim_per_head, num_patches + 1]
        # @: multiply -> [batch_size, num_heads, num_patches + 1, num_patches + 1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # @: multiply -> [batch_size, num_heads, num_patches + 1, embed_dim_per_head]
        # transpose: -> [batch_size, num_patches + 1, num_heads, embed_dim_per_head]
        # reshape: -> [batch_size, num_patches + 1, total_embed_dim]
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    """
    MLP as used in Vision Transformer, MLP-Mixer and related networks
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(nn.Module):
    def __init__(self,
                 dim,
                 num_heads,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 qk_scale=None,
                 drop_ratio=0.,
                 attn_drop_ratio=0.,
                 drop_path_ratio=0.,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm):
        super(Block, self).__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                              attn_drop_ratio=attn_drop_ratio, proj_drop_ratio=drop_ratio)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path_ratio) if drop_path_ratio > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop_ratio)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class HyperNetwork2D(nn.Module):
    """超网络：根据临床特征生成主网络某一层的所有权重和偏置"""
    def __init__(self, embedding_model, embedding_output_size, num_weights, num_biases):
        super().__init__()
        self.embedding_model = embedding_model
        self.num_weights = num_weights
        self.num_biases = num_biases
        self.weights_gen = nn.Linear(embedding_output_size, num_weights)
        self.bias_gen = nn.Linear(embedding_output_size, num_biases)

    def forward(self, clinical_emb):
        weights = self.weights_gen(clinical_emb)
        biases = self.bias_gen(clinical_emb)
        return weights, biases


class HyperLinearLayer(nn.Module):
    """由超网络动态生成权重的全连接层，支持多维输入（如 [B, N, C]）"""
    def __init__(self, in_features, out_features, embedding_model, embedding_output_size):
        super().__init__()
        num_weights = in_features * out_features
        num_biases = out_features
        self.hyper_net = HyperNetwork2D(embedding_model, embedding_output_size, num_weights, num_biases)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, clinical_emb):
        # x shape: [B, N, in_features] 或 [B, in_features]
        batch_size = x.shape[0]
        # 判断输入维度
        if x.dim() == 3:
            B, N, C = x.shape
            x_flat = x.view(B * N, C)          # [B*N, C]
        else:
            B = batch_size
            N = 1
            x_flat = x                          # [B, C]
        weights, biases = self.hyper_net(clinical_emb)  # [B, num_weights], [B, num_biases]
        out_flat = torch.zeros(x_flat.shape[0], self.out_features, device=x.device, dtype=x.dtype)
        for i in range(B):
            w = weights[i].reshape(self.out_features, self.in_features)
            b = biases[i]
            start = i * N
            end = (i + 1) * N
            out_flat[start:end] = torch.nn.functional.linear(x_flat[start:end], w, b)
        if x.dim() == 3:
            out = out_flat.view(B, N, self.out_features)
        else:
            out = out_flat
        return out


class HyperMlp(nn.Module):
    """
    MLP with hypernetwork-modulated first linear layer.
    如果 use_hyper=True，则 fc1 替换为 HyperLinearLayer，否则为普通 Linear。
    """
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0., use_hyper=False,
                 embedding_model=None, embedding_output_size=None):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.use_hyper = use_hyper
        if use_hyper and embedding_model is not None:
            self.fc1 = HyperLinearLayer(in_features, hidden_features,
                                        embedding_model, embedding_output_size)
        else:
            self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, clinical_emb=None):
        if self.use_hyper:
            x = self.fc1(x, clinical_emb)
        else:
            x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class HyperBlock(nn.Module):
    """
    Transformer Block with optional hypernetwork-modulated MLP.
    """
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop_ratio=0., attn_drop_ratio=0., drop_path_ratio=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 use_hyper=False, embedding_model=None, embedding_output_size=None):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                              attn_drop_ratio=attn_drop_ratio, proj_drop_ratio=drop_ratio)
        self.drop_path = DropPath(drop_path_ratio) if drop_path_ratio > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = HyperMlp(in_features=dim, hidden_features=mlp_hidden_dim,
                            act_layer=act_layer, drop=drop_ratio,
                            use_hyper=use_hyper,
                            embedding_model=embedding_model,
                            embedding_output_size=embedding_output_size)

    def forward(self, x, clinical_emb=None):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        # 如果 MLP 使用了超网络，则传入 clinical_emb
        if self.mlp.use_hyper:
            x = x + self.drop_path(self.mlp(self.norm2(x), clinical_emb))
        else:
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class HyperVisionTransformer(nn.Module):
    """
    Vision Transformer with hypernetwork modulation on specified blocks.
    Args:
        img_size, patch_size, in_c, num_classes, embed_dim, depth, num_heads, mlp_ratio, ...
        clinical_dim: 临床特征维度
        hyper_layers: 需要调制的 Block 索引列表，例如 [6, 8, 10] 表示第7、9、11个Block
        embedding_hidden: 临床嵌入网络的隐层维度
    """
    def __init__(self, img_size=224, patch_size=16, in_c=3, num_classes=3,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, qkv_bias=True,
                 qk_scale=None, representation_size=None, distilled=False,
                 drop_ratio=0., attn_drop_ratio=0., drop_path_ratio=0.,
                 norm_layer=None, act_layer=None,
                 clinical_dim=9, hyper_layers=None, embedding_hidden=32):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depth = depth
        self.hyper_layers = hyper_layers if hyper_layers is not None else []
        self.clinical_embedding = nn.Sequential(
            nn.Linear(clinical_dim, embedding_hidden),
            nn.ReLU(),
            nn.Linear(embedding_hidden, embedding_hidden)
        )
        self.embedding_output_size = embedding_hidden

        # Patch embedding
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size,
                                      in_c=in_c, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        self.num_tokens = 2 if distilled else 1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_ratio)

        # Stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_ratio, depth)]

        # 构建 Blocks，根据 hyper_layers 决定哪些 Block 使用超网络
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU
        self.blocks = nn.ModuleList()
        for i in range(depth):
            use_hyper = (i in self.hyper_layers)
            block = HyperBlock(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop_ratio=drop_ratio, attn_drop_ratio=attn_drop_ratio,
                drop_path_ratio=dpr[i], act_layer=act_layer, norm_layer=norm_layer,
                use_hyper=use_hyper,
                embedding_model=self.clinical_embedding if use_hyper else None,
                embedding_output_size=self.embedding_output_size if use_hyper else None
            )
            self.blocks.append(block)

        self.norm = norm_layer(embed_dim)

        # Representation layer
        if representation_size and not distilled:
            self.has_logits = True
            self.num_features = representation_size
            self.pre_logits = nn.Sequential(OrderedDict([
                ("fc", nn.Linear(embed_dim, representation_size)),
                ("act", nn.Tanh())
            ]))
        else:
            self.has_logits = False
            self.pre_logits = nn.Identity()
            self.num_features = embed_dim

        # Classifier head (可选是否调制)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()
        self.head_dist = None
        if distilled:
            self.head_dist = nn.Linear(self.embed_dim, self.num_classes) if num_classes > 0 else nn.Identity()

        # 权重初始化
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.dist_token is not None:
            nn.init.trunc_normal_(self.dist_token, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(_init_vit_weights)

    def forward_features(self, x, clinical_emb):
        # x: [B, C, H, W]
        x = self.patch_embed(x)   # [B, num_patches, embed_dim]
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        if self.dist_token is None:
            x = torch.cat((cls_token, x), dim=1)   # [B, 197, 768]
        else:
            dist_token = self.dist_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_token, dist_token, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)

        # 逐块前向，需要将 clinical_emb 传给使用了超网络的块
        for block in self.blocks:
            if hasattr(block, 'mlp') and block.mlp.use_hyper:
                x = block(x, clinical_emb)
            else:
                x = block(x)
        x = self.norm(x)
        if self.dist_token is None:
            return self.pre_logits(x[:, 0])
        else:
            return x[:, 0], x[:, 1]

    def forward(self, x, clinical):
        """
        x: 图像张量 [batch, 3, H, W]
        clinical: 临床特征 [batch, clinical_dim]
        """
        clinical_emb = self.clinical_embedding(clinical)
        x = self.forward_features(x, clinical_emb)
        if self.head_dist is not None:
            x, x_dist = self.head(x[0]), self.head_dist(x[1])
            if self.training and not torch.jit.is_scripting():
                return x, x_dist
            else:
                return (x + x_dist) / 2
        else:
            x = self.head(x)
        return x


# ========================= 5. 便捷构建函数 =========================
def hyper_vit_base_patch16_224(num_classes=3, clinical_dim=9, hyper_layers=None):
    if hyper_layers is None:
        hyper_layers = [6, 8, 10]   # 调制第7、9、11个Block (0-index)
    return HyperVisionTransformer(img_size=224, patch_size=16,
                                  embed_dim=768, depth=12, num_heads=12,
                                  num_classes=num_classes, clinical_dim=clinical_dim,
                                  hyper_layers=hyper_layers, embedding_hidden=32)


def hyper_vit_base_patch32_224(num_classes=3, clinical_dim=9, hyper_layers=None):
    if hyper_layers is None:
        hyper_layers = [6, 8, 10]
    return HyperVisionTransformer(img_size=224, patch_size=32,
                                  embed_dim=768, depth=12, num_heads=12,
                                  num_classes=num_classes, clinical_dim=clinical_dim,
                                  hyper_layers=hyper_layers, embedding_hidden=32)


# 以下函数保留原始 ViT 的定义（用于加载预训练权重，但不直接使用）
def vit_base_patch16_224(num_classes=1000):
    # 原始 ViT，保持兼容
    return VisionTransformer(img_size=224, patch_size=16,
                             embed_dim=768, depth=12, num_heads=12,
                             representation_size=None, num_classes=num_classes)


# 辅助函数
def _init_vit_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=.01)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.zeros_(m.bias)
        nn.init.ones_(m.weight)


# ========================= 6. 临床信息直接拼接的 ViT（无超网络） =========================
class ConcatVisionTransformer(nn.Module):
    """
    Vision Transformer with clinical features concatenated to the [CLS] token embedding.
    Args:
        img_size, patch_size, in_c, num_classes, embed_dim, depth, num_heads, mlp_ratio, ...
        clinical_dim: 临床特征维度
        concat_dropout: 拼接后分类头的 dropout 比率
    """
    def __init__(self, img_size=224, patch_size=16, in_c=3, num_classes=3,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, qkv_bias=True,
                 qk_scale=None, representation_size=None, distilled=False,
                 drop_ratio=0., attn_drop_ratio=0., drop_path_ratio=0.,
                 norm_layer=None, act_layer=None,
                 clinical_dim=9, concat_dropout=0.5):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.clinical_dim = clinical_dim

        # Patch embedding
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size,
                                      in_c=in_c, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        self.num_tokens = 2 if distilled else 1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_ratio)

        # Stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_ratio, depth)]

        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU
        self.blocks = nn.Sequential(*[
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                  qkv_bias=qkv_bias, qk_scale=qk_scale,
                  drop_ratio=drop_ratio, attn_drop_ratio=attn_drop_ratio,
                  drop_path_ratio=dpr[i], norm_layer=norm_layer, act_layer=act_layer)
            for i in range(depth)
        ])
        self.norm = norm_layer(embed_dim)

        # 分类头：将 [CLS] 特征与临床特征拼接
        self.classifier = nn.Sequential(
            nn.Dropout(concat_dropout),
            nn.Linear(embed_dim + clinical_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(concat_dropout),
            nn.Linear(512, num_classes)
        )

        # 权重初始化
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.dist_token is not None:
            nn.init.trunc_normal_(self.dist_token, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(_init_vit_weights)

    def forward(self, x, clinical):
        """
        x: 图像张量 [batch, 3, H, W]
        clinical: 临床特征张量 [batch, clinical_dim]
        """
        # 图像特征提取
        x = self.patch_embed(x)                     # [B, num_patches, embed_dim]
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        if self.dist_token is None:
            x = torch.cat((cls_token, x), dim=1)    # [B, 197, embed_dim]
        else:
            dist_token = self.dist_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_token, dist_token, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        x = self.blocks(x)
        x = self.norm(x)
        # 取出 [CLS] token 特征
        cls_feat = x[:, 0]                          # [B, embed_dim]
        # 拼接临床特征
        combined = torch.cat([cls_feat, clinical], dim=1)  # [B, embed_dim + clinical_dim]
        # 分类
        out = self.classifier(combined)
        return out

# 便捷构建函数
def concat_vit_base_patch16_224(num_classes=3, clinical_dim=9, concat_dropout=0.5):
    return ConcatVisionTransformer(img_size=224, patch_size=16,
                                   embed_dim=768, depth=12, num_heads=12,
                                   num_classes=num_classes, clinical_dim=clinical_dim,
                                   concat_dropout=concat_dropout)
