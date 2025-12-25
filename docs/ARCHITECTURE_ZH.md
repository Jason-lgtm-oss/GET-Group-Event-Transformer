# GET: Group Event Transformer 中文架构文档

> 本文档详细介绍了GET（Group Event Transformer）模型的代码架构、技术原理和实现细节。GET是发表在ICCV 2023上的研究成果，专注于事件相机视觉处理。

---

## 目录

1. [项目概述](#1-项目概述)
2. [系统架构概览](#2-系统架构概览)
3. [核心模块详解](#3-核心模块详解)
4. [关键技术亮点](#4-关键技术亮点)
5. [代码结构详解](#5-代码结构详解)
6. [训练与推理流程](#6-训练与推理流程)
7. [实验结果与性能](#7-实验结果与性能)
8. [配置参数说明](#8-配置参数说明)
9. [参考资源](#9-参考资源)

---

## 1. 项目概述

### 1.1 GET模型简介

**GET（Group Event Transformer）** 是一种专门为事件相机（Event Camera）设计的深度学习架构，由Yansong Peng、Yueyi Zhang、Zhiwei Xiong、Xiaoyan Sun和Feng Wu于2023年在国际计算机视觉大会（ICCV）上发表。

事件相机是一种新型的视觉传感器，与传统相机不同，它以异步方式记录像素亮度变化，产生包含时间戳、位置和极性的事件流。这种工作方式赋予事件相机独特的优势：
- 高时间分辨率（微秒级）
- 低功耗
- 高动态范围
- 无运动模糊

### 1.2 核心创新点

GET模型的主要技术创新包括：

| 创新点 | 描述 | 优势 |
|--------|------|------|
| **E2SRC** | 事件到稀疏表示转换 | 将事件流高效编码为结构化的token表示 |
| **GTE** | 群组令牌嵌入 | 使用群组卷积生成语义丰富的token |
| **EDSA** | 事件动态自注意力 | 双头注意力机制，分别处理空间和时间关系 |
| **GTA** | 群组令牌聚合层 | 重叠群组卷积 + 最大池化，实现高效下采样 |
| **CPB-MLP** | 相对位置编码 | 可学习的相对位置偏置，提升位置感知能力 |

### 1.3 事件相机视觉处理背景

传统卷积神经网络（CNN）在处理事件数据时面临以下挑战：

1. **稀疏性**：事件数据本质上是稀疏的，标准CNN难以高效处理
2. **时序依赖**：事件包含精确的时间信息，需要建模长程依赖
3. **表示学习**：如何从原始事件中提取有效的特征表示

GET模型通过以下设计应对这些挑战：
- **稀疏编码**：E2SRC将事件转换为稀疏的token表示
- **双路注意力**：EDSA同时建模空间局部性和时间相关性
- **层次化结构**：多阶段设计逐步提取多尺度特征

---

## 2. 系统架构概览

### 2.1 整体结构框图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              GET 整体架构                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   原始事件流                    核心处理流程                    分类输出       │
│   (t, x, y, p)                                                                 │
│       │                                                                           │
│       ▼                                                                           │
│   ┌─────────────────────────────────────────┐                                 │
│   │           E2SRC 事件编码模块              │                                 │
│   │  ┌─────────────────────────────────────┐│                                 │
│   │  │  时间分割 (group_num // 2 个时间槽)  ││                                 │
│   │  │  空间分割 (patch_size x patch_size)  ││                                 │
│   │  │  多索引映射算法                       ││                                 │
│   │  │  直方图编码 (极性权重 + 时间权重)      ││                                 │
│   │  └─────────────────────────────────────┘│                                 │
│   └─────────────────────────────────────────┘                                 │
│                    │                                                         │
│                    ▼                                                         │
│   ┌─────────────────────────────────────────┐                                 │
│   │           GTE 群组令牌嵌入               │                                 │
│   │  ┌─────────────────────────────────────┐│                                 │
│   │  │  群组卷积 (groups=group_num)         ││                                 │
│   │  │  Group_Mlp 进一步处理               ││                                 │
│   │  └─────────────────────────────────────┘│                                 │
│   └─────────────────────────────────────────┘                                 │
│                    │                                                         │
│                    ▼                                                         │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │                    GET Transformer 骨干网络                       │       │
│   │                                                                  │       │
│   │   Stage 1                                                       │       │
│   │   ┌──────────────────────────────────────────────────────────┐  │       │
│   │   │  GTE(仅第一层) → [EDSABlock × depth] → GTA(除最后层)      │  │       │
│   │   └──────────────────────────────────────────────────────────┘  │       │
│   │                            ↓                                      │       │
│   │   Stage 2                                                       │       │
│   │   ┌──────────────────────────────────────────────────────────┐  │       │
│   │   │  [EDSABlock × depth] → GTA(除最后层)                      │  │       │
│   │   └──────────────────────────────────────────────────────────┘  │       │
│   │                            ↓                                      │       │
│   │   Stage N                                                       │       │
│   │   ┌──────────────────────────────────────────────────────────┐  │       │
│   │   │  [EDSABlock × depth] → (无GTA)                           │  │       │
│   │   └──────────────────────────────────────────────────────────┘  │       │
│   │                            ↓                                      │       │
│   └─────────────────────────────────────────────────────────────────┘       │
│                    │                                                         │
│                    ▼                                                         │
│   ┌─────────────────────────────────────────┐                                 │
│   │  Norm → AvgPool → Flatten → Linear Head  │                                 │
│   └─────────────────────────────────────────┘                                 │
│                    │                                                         │
│                    ▼                                                         │
│               类别概率分布                                                    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 核心模块划分

GET模型由以下核心模块组成：

| 模块 | 文件位置 | 功能描述 |
|------|----------|----------|
| **E2SRC** | `event_based/event_token.py` | 事件到稀疏表示的转换 |
| **GTE** | `models/GET.py` | 群组令牌嵌入层 |
| **EDSA** | `models/GET.py` | 事件动态自注意力模块 |
| **GTA** | `models/GET.py` | 群组令牌聚合层（含OGConv） |
| **MLP** | `models/GET.py` | 群组化前馈网络 |
| **Data Pipeline** | `data/build.py` | 数据加载和增强 |

### 2.3 数据流处理管道

```
事件数据加载 → 事件增强 → E2SRC编码 → GTE嵌入 → GET骨干网络 → 分类头
     ↓              ↓           ↓           ↓            ↓           ↓
  spikingjelly   随机翻转    多索引映射   群组卷积    层次化Transformer  softmax
  Dataset接口    随机裁剪    直方图编码   Group_Mlp   多阶段处理       交叉熵损失
```

---

## 3. 核心模块详解

### 3.1 事件编码模块 (Event Encoding)

#### 3.1.1 E2SRC：事件到稀疏表示转换

E2SRC（Event to Sparse Representation Conversion）是GET模型的核心创新之一，负责将原始事件流转换为结构化的token表示。

**核心原理**：

E2SRC采用多维直方图编码策略，将事件映射到一个4D tensor中：
- **时间维度**：将事件序列分割为 `group_num // 2` 个时间槽
- **极性维度**：区分正负事件（2个通道）
- **空间维度**：按照 `patch_size` 划分空间patch

**代码实现**（`event_based/event_token.py`）：

```python
class E2SRC_Module(nn.Module):
    @torch.no_grad()
    def __init__(self, shape, group_num, patch_size):
        self.H, self.W = int(shape[1]) - 1, int(shape[0]) - 1
        self.time_div = group_num // 2  # 时间分割数量
        self.patch_size = patch_size if isinstance(patch_size, tuple) else (patch_size, patch_size)

    def forward(self, x):  # Input: x → [N, 4] tensor, each row is (t, x, y, p)
        """
        Given a set of events, return event tokens.
        """
        x = x[x != torch.inf].reshape(-1, 4)  # 移除填充
        PH, PW = int((self.H + 1) / self.patch_size[0]), int((self.W + 1) / self.patch_size[1])
        Token_num, Patch_size, b = int(PH * PW), int(self.patch_size[0] * self.patch_size[1]), 1e-4
        y = torch.zeros([self.time_div, 2, 2, Patch_size, Token_num], dtype=x[0].dtype, device=x[0].device)
        
        # 计算权重
        w = x[:, 3] != 2  # 极性权重
        wt = torch.div(x[:, 0] - x[0, 0], x[-1, 0] - x[0, 0] + 1e-4)  # 时间权重
        
        # 计算token和position索引
        Position = torch.div(x[:, 1], (self.W / PW + b), rounding_mode='floor') + \
                   torch.div(x[:, 2], (self.H / PH + b), rounding_mode='floor') * PW
        Token = torch.floor(x[:, 1] % (self.W / PW + 1e-4)) + \
                torch.floor(x[:, 2] % (self.H / PH + b)) * int((self.W + 1) / PW)
        
        # 时间分割
        t_double = x[:, 0].double()
        DTime = torch.floor(self.time_div * torch.div(t_double - t_double[0], t_double[-1] - t_double[0] + 1))
        
        # 多索引映射和直方图编码
        bins = torch.as_tensor((self.time_div, 2, Patch_size, Token_num)).to(x.device)
        x_nd = torch.cat([DTime.unsqueeze(1), x[:, 3].unsqueeze(1), 
                          Token.unsqueeze(1), Position.unsqueeze(1)], dim=1).permute(1, 0).int()
        x_1d, index = index_mapping(x_nd, bins)
        y[:, :, 0, :, :], y[:, :, 1, :, :] = get_repr(x_1d, index, bins=bins, weights=[w, wt])
        
        return y.reshape(1, -1, PH, PW)  # 输出形状: [1, group_num * 2 * patch_size^2, H//patch_size, W//patch_size]
```

**多索引映射算法**（`index_mapping`函数）：

```python
def index_mapping(sample, bins=None):
    """
    Multi-index mapping method from N-D to 1-D.
    将多维索引映射到一维索引，用于高效的直方图计算
    """
    device = sample.device
    bins = torch.as_tensor(bins).to(device)
    y = torch.max(sample, torch.zeros([], device=device, dtype=torch.int32))
    y = torch.min(y, bins.reshape(-1, 1))
    index = torch.ones_like(bins)
    index[1:] = torch.cumprod(torch.flip(bins[1:], [0]), -1).int()
    index = torch.flip(index, [0])
    l = torch.sum((index.reshape(-1, 1)) * y, 0)
    return l, index
```

#### 3.1.2 Group Token Embedding (GTE)：群组令牌嵌入

GTE层使用群组卷积将E2SRC的输出转换为更高维度的token表示。

**代码实现**（`models/GET.py`）：

```python
class GTE(nn.Module):
    def __init__(self, in_chans, hidden_dim, embed_dim, norm_layer=None, 
                 group_num=None, kernel_size=(3, 3)):
        super().__init__()
        
        self.in_chans = in_chans
        padding = ((1 - 1) + 1 * (kernel_size[0] - 1)) // 2
        # 群组卷积：groups=group_num 实现通道分组
        self.conv = nn.Conv2d(in_chans, hidden_dim // 4, kernel_size=kernel_size, 
                             groups=group_num, padding=padding)
        self.mlp = Group_Mlp(hidden_dim // 4, hidden_dim, embed_dim, 
                            norm_layer=norm_layer, group_num=1)
        
    def forward(self, x):  # (B C H W)
        """
        Embed 'Group Tokens' using group convolution and MLP.
        """
        x = self.conv(x)
        y = x.permute(0, 2, 3, 1).contiguous()
        y = self.mlp(y)
        y = y.permute(0, 3, 1, 2).contiguous()
        return y  # (B C H W)
```

**GTE的设计优势**：
1. **群组卷积**：减少参数量和计算量
2. **Group_Mlp**：进一步处理每个空间位置的特征
3. **特征融合**：融合不同群组的信息

#### 3.1.3 事件分组策略和时间分割机制

```
事件序列 ──────────────────────────────────────────────►
                                                          │
    ┌────────────────────────────────────────────────────┐│
    │              E2SRC 编码过程                          ││
    │                                                    ││
    │  时间轴 ───────────────────────────────────────►   ││
    │   │    │    │    │    │    │    │    │           ││
    │   ▼    ▼    ▼    ▼    ▼    ▼    ▼    ▼           ││
    │  ┌────┬────┬────┬────┬────┬────┬────┐           ││
    │  │ T1 │ T2 │ T3 │ T4 │ T5 │ T6 │... │ 时间槽     ││
    │  └────┴────┴────┴────┴────┴────┴────┘           ││
    │                                                    ││
    │  空间轴 ───────────────────────────────────────►   ││
    │   每个时间槽内：                                   ││
    │   - 按 patch_size 划分空间                        ││
    │   - 计算每个patch内的极性直方图                    ││
    │   - 计算每个patch内的时间权重                      ││
    │                                                    ││
    └────────────────────────────────────────────────────┘│
```

**关键参数说明**：

| 参数 | 含义 | 影响 |
|------|------|------|
| `group_num` | 时间分割数的2倍 | 时间分辨率控制 |
| `patch_size` | 空间patch大小 | 空间粒度控制 |
| `embed_split` | 嵌入分割数 | E2SRC输出的通道数控制 |

### 3.2 Transformer骨干网络 (GET Architecture)

#### 3.2.1 分阶段的Hierarchical设计

GET采用层次化的多阶段设计，每个阶段逐步降低空间分辨率同时提升特征维度。

**代码实现**（`models/GET.py`）：

```python
class GET(nn.Module):
    def __init__(self,
                 patch_size=4,
                 num_classes=10,
                 embed_dim=48,
                 depths=[2, 2, 8],           # 每个阶段的深度
                 num_heads=[3, 6, 12],        # 每个阶段的头数
                 window_size=8,
                 mlp_ratio=4.,
                 drop_rate=0.1,
                 attn_drop_rate=0.1,
                 drop_path_rate=0.1,
                 norm_layer=partial(LayerNormFP32, eps=1e-6),
                 use_checkpoint=False,
                 init_values=1e-5,
                 use_mlp_norm_layers=[],
                 rpe_hidden_dim=512,
                 frozen_stages=-1,
                 use_shift=True,
                 embed_split=24,
                 group_num=12):
        super().__init__()
        
        self.num_classes = num_classes
        self.depths = depths
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        
        # 构建多个阶段
        self.layers = nn.ModuleList()
        num_features = []
        for i_layer in range(self.num_layers):
            cur_dim = int(embed_dim * 2 ** i_layer)  # 特征维度翻倍
            num_features.append(cur_dim)
            
            # 除最后一个阶段外，都配备GTA下采样层
            if i_layer <= self.num_layers - 2:
                cur_downsample_layer = GTA
            else:
                cur_downsample_layer = None
                
            layer = BasicLayer(
                dim=int(embed_dim * 2 ** i_layer),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size[i_layer],
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=cur_downsample_layer,
                use_checkpoint=use_checkpoint[i_layer],
                init_values=init_values,
                use_mlp_norm=True if i_layer in use_mlp_norm_layers else False,
                use_shift=use_shift[i_layer],
                rpe_hidden_dim=self.rpe_hidden_dim,
                group_num=group_num,
                embed_dim=embed_dim
            )
            self.layers.append(layer)
        
        # 分类头
        self.norm = norm_layer(num_features[-1])
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(num_features[-1], num_classes) if num_classes > 0 else nn.Identity()
```

**层次结构图**：

```
输入 Token (H×W, C)
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│  Stage 1: embed_dim=48, depth=2, heads=3, window=8            │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │  GTE → [EDSA Block × 2] → GTA (下采样 2×)               │  │
│  └─────────────────────────────────────────────────────────┘  │
│                        ↓                                      │
│              Token: (H/2 × W/2, 96)                           │
│                        ↓                                      │
├───────────────────────────────────────────────────────────────┤
│  Stage 2: embed_dim=96, depth=2, heads=6, window=8            │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │  [EDSA Block × 2] → GTA (下采样 2×)                     │  │
│  └─────────────────────────────────────────────────────────┘  │
│                        ↓                                      │
│              Token: (H/4 × W/4, 192)                          │
│                        ↓                                      │
├───────────────────────────────────────────────────────────────┤
│  Stage 3: embed_dim=192, depth=8, heads=12, window=8          │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │  [EDSA Block × 8] (无下采样)                            │  │
│  └─────────────────────────────────────────────────────────┘  │
│                        ↓                                      │
│              Token: (H/4 × W/4, 384)                          │
│                        ↓                                      │
│  Norm → AvgPool → Flatten → Linear Head → Class Scores       │
└───────────────────────────────────────────────────────────────┘
```

#### 3.2.2 事件动态自注意力模块 (EDSA)

EDSA（Event Dynamic Self-Attention）是GET的核心创新，包含两个并行的注意力分支：
1. **空间注意力（WindowAttention）**：建模局部窗口内的空间关系
2. **时间注意力（GroupAttention）**：建模群组间的时间关系

**代码实现**（`models/GET.py`）：

```python
class EDSABlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., drop=0., attn_drop=0., drop_path=0.,
                 use_mlp_norm=False, act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 rpe_hidden_dim=512, group_num=12, embed_dim=48):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = 0  # GET不使用shift
        self.mlp_ratio = mlp_ratio
        
        # 双路注意力
        self.attn_spatial = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads, 
            attn_drop=attn_drop, proj_drop=drop, rpe_hidden_dim=rpe_hidden_dim)
        self.attn_temporal = GroupAttention(
            dim, window_size=to_2tuple(self.window_size), attn_drop=attn_drop, 
            proj_drop=drop, rpe_hidden_dim=rpe_hidden_dim, 
            group_num=group_num, embed_dim=embed_dim)
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
        # 归一化层
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.norm3 = norm_layer(dim)
        
        # 前馈网络
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Group_Mlp(in_features=dim, hidden_features=mlp_hidden_dim, 
                            act_layer=act_layer, drop=drop,
                            norm_layer=norm_layer if self.use_mlp_norm else None, 
                            group_num=1)
```

##### 3.2.2.1 空间注意力（WindowAttention）

WindowAttention实现标准的窗口多头自注意力，配合相对位置偏置。

**代码实现**（`models/GET.py`）：

```python
class WindowAttention(nn.Module):
    """ Window based multi-head self attention (W-MSA) module with relative position bias. """
    
    def __init__(self, dim, window_size, num_heads, attn_drop=0., proj_drop=0., rpe_hidden_dim=512):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        
        # 可学习的注意力缩放参数
        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True)
        
        # CPB-MLP: 生成相对位置偏置的MLP
        self.cpb_mlp = nn.Sequential(
            nn.Linear(2, rpe_hidden_dim, bias=True),
            nn.ReLU(inplace=True),
            LinearFP32(rpe_hidden_dim, num_heads, bias=False)
        )
        
        # 构建相对坐标表
        relative_coords_h = torch.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=torch.float32)
        relative_coords_w = torch.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=torch.float32)
        relative_coords_table = torch.stack(torch.meshgrid([relative_coords_h, relative_coords_w]))\
                                .permute(1, 2, 0).contiguous().unsqueeze(0)  # 1, 2*Wh-1, 2*Ww-1, 2
        
        # 坐标归一化和非线性变换
        relative_coords_table[:, :, :, 0] /= (self.window_size[0] - 1)
        relative_coords_table[:, :, :, 1] /= (self.window_size[1] - 1)
        relative_coords_table *= 8  # 归一化到 -8, 8
        relative_coords_table = torch.sign(relative_coords_table) * torch.log2(
                    torch.abs(relative_coords_table) + 1.0) / np.log2(8)  # log8变换
        self.register_buffer("relative_coords_table", relative_coords_table)
        
        # 计算窗口内每对token的相对位置索引
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)
        
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(dim))
        self.v_bias = nn.Parameter(torch.zeros(dim))
        
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x, mask=None):
        B_, N, C = x.shape
        
        # QKV投影
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B_, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 特征归一化
        q = custom_normalize(q.float(), dim=-1, eps=5e-5)
        k = custom_normalize(k.float(), dim=-1, eps=5e-5)
        
        # 注意力计算
        logit_scale = torch.clamp(self.logit_scale, max=torch.log(torch.tensor(1. / 0.01))).exp()
        attn = (q @ k.transpose(-2, -1)) * logit_scale.float()
        
        # 相对位置偏置
        relative_position_bias_table = self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads)
        relative_position_bias = relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        relative_position_bias = 16 * torch.sigmoid(relative_position_bias)  # 缩放
        attn = attn + relative_position_bias.unsqueeze(0)
        
        # 掩码处理
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        
        # 输出投影
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
```

**WindowAttention关键特性**：
- **窗口划分**：将特征图划分为不重叠的窗口
- **CPB-MLP**：使用MLP生成相对位置偏置，相比固定公式更灵活
- **Logit Scale**：可学习的注意力温度参数
- **Sigmoid缩放**：将偏置缩放到合理范围

##### 3.2.2.2 时间注意力（GroupAttention）

GroupAttention是GET的创新设计，在通道维度上进行群组间的关系建模。

**代码实现**（`models/GET.py`）：

```python
class GroupAttention(nn.Module):
    """ Group based W-MSA module with relative group bias. """
    
    def __init__(self, dim, window_size, attn_drop=0., proj_drop=0., rpe_hidden_dim=512, 
                 group_num=12, embed_dim=48):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads_i = window_size[0]  # 头数等于window_size
        
        # 群组参数
        self.group = group_num // (dim // embed_dim)  # 当前群组数
        self.dpg = dim // self.group  # 每群组的维度
        
        # 群组相对位置编码
        self.cpb_mlp_i = nn.Sequential(
            nn.Linear(2, rpe_hidden_dim, bias=True),
            nn.ReLU(inplace=True),
            LinearFP32(rpe_hidden_dim, self.num_heads_i, bias=False)
        )
        relative_coords_dpg = torch.arange(-(self.dpg - 1), self.dpg, dtype=torch.float32)
        relative_coords_group = torch.arange(-(self.group - 1), self.group, dtype=torch.float32)
        relative_coords_table_i = torch.stack(torch.meshgrid([relative_coords_dpg, relative_coords_group])) \
            .permute(1, 2, 0).contiguous().unsqueeze(0)  # 1, 2*dpg-1, 2*group-1, 2
        
        relative_coords_table_i[:, :, :, 0] = relative_coords_table_i[:, :, :, 0] / (self.dpg - 1) if self.dpg > 1 else 0
        relative_coords_table_i[:, :, :, 1] = relative_coords_table_i[:, :, :, 1] / (self.group - 1) if self.group > 1 else 0
        relative_coords_table_i *= 8
        relative_coords_table_i = torch.sign(relative_coords_table_i) * torch.log2(
            torch.abs(relative_coords_table_i) + 1.0) / np.log2(8)
        self.register_buffer("relative_coords_table_i", relative_coords_table_i)
        
        # 群组相对位置索引
        coords_dpg = torch.arange(self.dpg)
        coords_div = torch.arange(self.group)
        coords_i = torch.stack(torch.meshgrid([coords_dpg, coords_div]))  # 2, dpg, group
        coords_flatten_i = torch.flatten(coords_i, 1)  # 2, C
        relative_coords_i = coords_flatten_i[:, :, None] - coords_flatten_i[:, None, :]  # 2, C, C
        relative_coords_i = relative_coords_i.permute(1, 2, 0).contiguous()  # C, C, 2
        relative_coords_i[:, :, 0] += self.dpg - 1
        relative_coords_i[:, :, 1] += self.group - 1
        relative_coords_i[:, :, 0] *= 2 * self.group - 1
        relative_position_index_i = relative_coords_i.sum(-1)  # C, C
        self.register_buffer("relative_position_index_i", relative_position_index_i)
        
        self.qkv_i = nn.Linear(self.window_size[0] * self.window_size[1],
                              self.window_size[0] * self.window_size[1] * 3, bias=False)
        self.q_i_bias = nn.Parameter(torch.zeros(self.window_size[0] * self.window_size[1]))
        self.v_i_bias = nn.Parameter(torch.zeros(self.window_size[0] * self.window_size[1]))
        
        self.attn_drop_i = nn.Dropout(attn_drop)
        self.proj_i = nn.Linear(self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1])
        self.proj_drop_i = nn.Dropout(proj_drop)
        self.softmax_i = nn.Softmax(dim=-1)
    
    def forward(self, x_i):
        B_, N, C = x_i.shape
        
        # QKV投影（通道维度）
        qkv_i_bias = None
        if self.q_i_bias is not None:
            qkv_i_bias = torch.cat(
                (self.q_i_bias, torch.zeros_like(self.v_i_bias, requires_grad=False), self.v_i_bias))
        qkv_i = F.linear(input=x_i.permute(0, 2, 1), weight=self.qkv_i.weight, bias=qkv_i_bias)
        qkv_i = qkv_i.reshape(B_, C, 3, self.num_heads_i, -1).permute(2, 0, 3, 1, 4)
        q_i, k_i, v_i = qkv_i[0], qkv_i[1], qkv_i[2]
        
        # 归一化
        q_i = custom_normalize(q_i.float(), dim=-1, eps=5e-5)
        k_i = custom_normalize(k_i.float(), dim=-1, eps=5e-5)
        
        # 注意力计算
        attn_i = (q_i @ k_i.transpose(-2, -1))
        
        # 群组相对位置偏置
        relative_position_bias_table_i = self.cpb_mlp_i(self.relative_coords_table_i).view(-1, self.num_heads_i)
        relative_position_bias_i = relative_position_bias_table_i[self.relative_position_index_i.view(-1)].view(
            C, C, -1)
        relative_position_bias_i = relative_position_bias_i.permute(2, 0, 1).contiguous()
        relative_position_bias_i = 16 * torch.sigmoid(relative_position_bias_i)
        attn_i = attn_i + relative_position_bias_i.unsqueeze(0)
        
        attn_i = self.softmax_i(attn_i)
        attn_i = self.attn_drop_i(attn_i)
        x_i = (attn_i @ v_i).transpose(1, 2).reshape(B_, C, N)
        
        x_i = self.proj_i(x_i)
        x_i = self.proj_drop_i(x_i)
        return x_i.transpose(1, 2)  # (num_windows*B, N, C)
```

**GroupAttention设计思想**：
- **跨通道注意力**：将通道视为"时间"维度，建模不同群组间的依赖
- **群组划分**：根据 `group_num` 和 `embed_dim` 动态计算群组数
- **双路信息融合**：空间注意力和时间注意力的输出相加融合

##### 3.2.2.3 相对位置偏置机制(RPE)的实现细节

GET使用CPB-MLP（Continous Relative Position Bias MLP）生成相对位置偏置，相比绝对位置编码具有以下优势：

1. **更好的泛化性**：可以处理任意窗口大小
2. **更灵活**：可学习的MLP能捕捉复杂的空间关系
3. **对数变换**：对坐标进行log变换可以更好地处理远距离位置

**位置编码公式**：
```
相对坐标表: (-W+1, ..., W-1) × (-H+1, ..., H-1)
归一化: [0, 1]
对数变换: sign(x) × log2(|x| + 1) / log2(8)
MLP映射: 2 → rpe_hidden_dim → num_heads
```

##### 3.2.2.4 混精度设计

GET使用混合精度训练的关键组件：

```python
class LayerNormFP32(nn.LayerNorm):
    """FP32精度的LayerNorm，确保数值稳定性"""
    def forward(self, input: Tensor) -> Tensor:
        return F.layer_norm(
            input.float(), self.normalized_shape, self.weight.float(), 
            self.bias.float(), self.eps).type_as(input)


class LinearFP32(nn.Linear):
    """FP32精度的Linear层，用于关键计算"""
    def forward(self, input: Tensor) -> Tensor:
        return F.linear(input.float(), self.weight.float(),
                        self.bias.float() if self.bias is not None else None)
```

#### 3.2.3 群组令牌聚合层 (GTA)

GTA（Group Token Aggregation）负责在每个阶段结束时进行特征聚合和下采样。

**代码实现**（`models/GET.py`）：

```python
class GTA(nn.Module):
    """ Group Token Aggregation Layer.
    Including Overlapping Group Convolution and Max Pooling. """
    
    def __init__(self, dim, norm_layer=nn.LayerNorm, group_num=12, embed_dim=48):
        super().__init__()
        self.dim = dim
        mul = dim // embed_dim
        # 通道扩展：OGConv将通道数翻倍
        self.channelexpand = OGConv(dim, 2 * dim, norm_layer=norm_layer, group_num=group_num // mul)
        # 最大池化下采样：空间尺寸减半
        self.pool = Pool()
    
    def forward(self, x, H, W):
        """
        x is expected to have shape (B, H*W, C)
        """
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        x = x.view(B, H, W, C).permute(0, 3, 1, 2)
        
        # 重叠群组卷积 + 池化
        x = self.channelexpand(x)
        x = self.pool(x)
        
        x = x.permute(0, 2, 3, 1).reshape(B, -1, 2*C)
        return x  # (B, H//2*W//2, 2C)
```

##### 3.2.3.1 重叠群组卷积 (OGConv)

OGConv通过重叠的通道分组实现特征的聚合和扩展。

**代码实现**（`models/GET.py`）：

```python
class OGConv(nn.Module):
    def __init__(self, in_chans, embed_dim, kernel=3, norm_layer=None, group_num=None):
        super().__init__()
        
        self.in_chans = kernel * in_chans // group_num
        self.step = (kernel - 1) * in_chans // group_num
        self.new_group_num = group_num // 2
        self.padding = ((1 - 1) + 1 * (3 - 1)) // 2
        
        # 群组卷积
        self.conv = nn.Conv2d(
            in_channels=self.new_group_num * self.in_chans, 
            out_channels=embed_dim,
            kernel_size=(3, 3), 
            groups=self.new_group_num, 
            padding=self.padding)
        self.norm = norm_layer(embed_dim)
    
    def forward(self, x):  # (B C H W)
        """
        Overlapping group convolution layer.
        """
        B, C, H, W = x.shape
        pad_c = ((self.new_group_num - 1) * (C // self.new_group_num) + self.in_chans - C)
        x = torch.cat([x[:, :pad_c], x], dim=1)
        
        # Unfold操作实现重叠分组
        x_grouped = x.unfold(1, self.in_chans, self.step).permute(0, 1, 4, 2, 3)
        x_grouped = x_grouped.reshape(B, self.new_group_num * self.in_chans, H, W)
        
        out = self.conv(x_grouped)
        y = self.norm(out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        return y
```

**OGConv示意图**：

```
输入特征 (C, H, W)
       │
       ▼
┌─────────────────────────────────────────────┐
│  Unfold操作:                                │
│  ┌─────────────────────────────┐            │
│  │ [0:inc] [inc:2*inc] ...    │ 步长=inc   │
│  │           ↓                 │            │
│  │ 重叠窗口: 窗口大小=inc       │            │
│  │          × group_num        │            │
│  └─────────────────────────────┘            │
│                    ↓                        │
│  群组卷积 (groups=new_group_num)            │
│                    ↓                        │
│  输出: (2C, H, W)                           │
└─────────────────────────────────────────────┘
```

##### 3.2.3.2 最大池化下采样

```python
class Pool(nn.Module):
    def __init__(self, pad_type='same', kernel_size=3):
        super().__init__()
        self.pool = create_pool2d('max', kernel_size=kernel_size, stride=2, padding=pad_type)
    
    def forward(self, x):
        """
        x is expected to have shape (B, C, H, W)
        """
        x = self.pool(x)
        return x  # (B, C, H//2, W//2)
```

#### 3.2.4 前馈网络 (MLP)

GET使用群组化的MLP进行特征变换。

**代码实现**（`models/GET.py`）：

```python
class Group_Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, 
                 act_layer=nn.GELU, drop=0.1, norm_layer=None, mlpfp32=False, group_num=12):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.mlpfp32 = mlpfp32
        
        # 群组卷积实现分组MLP
        self.fc1 = nn.Conv2d(in_features, hidden_features, kernel_size=(1, 1), groups=group_num)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, kernel_size=(1, 1), groups=group_num)
        self.drop = nn.Dropout(drop)
        
        if norm_layer is not None:
            self.norm = norm_layer(hidden_features)
        else:
            self.norm = None
    
    def forward(self, x):
        need_reset_shape = False
        if x.dim() != 4:
            need_reset_shape = True
            hw = int(x.shape[1] ** 0.5)
            x = x.view(x.shape[0], hw, hw, -1)
        
        # 2D卷积操作
        x = self.fc1(x.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)
        
        if self.norm:
            x = self.norm(x)
        x = self.act(x)
        
        if self.mlpfp32:
            x = self.fc2.float()(x.type(torch.float32).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            x = self.drop.float()(x)
        else:
            x = self.fc2(x.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)
            x = self.drop(x)
        
        if need_reset_shape:
            x = x.view(x.shape[0], -1, x.shape[-1])
        return x
```

### 3.3 数据处理模块 (Data Pipeline)

#### 3.3.1 数据集支持

GET支持两个标准事件相机数据集：

| 数据集 | 类别数 | 特点 |
|--------|--------|------|
| **CIFAR10-DVS** | 10 | 32×32像素，事件流表示的CIFAR10图像 |
| **DVS128Gesture** | 11 | 128×128像素，手势识别数据集 |

**数据集构建**（`data/build.py`）：

```python
def build_loader(config):
    config.defrost()
    if 'dvs128gesture' in config.DATA.DATA_PATH:
        os.makedirs(config.DATA.DATA_PATH, exist_ok=True)
        dataset_train = DVS128Gesture(root=config.DATA.DATA_PATH, train=True)
        dataset_val = DVS128Gesture(root=config.DATA.DATA_PATH, train=False)
        config.MODEL.NUM_CLASSES = 11
    elif 'cifar10dvs' in config.DATA.DATA_PATH:
        os.makedirs(config.DATA.DATA_PATH, exist_ok=True)
        dataset_trainval = split_to_train_test_set(0.9, jelly_CIFAR10DVS(root=config.DATA.DATA_PATH), 10)
        dataset_train = CIFAR10DVS(dataset_trainval, train=True)
        dataset_val = CIFAR10DVS(dataset_trainval, train=False)       
        config.MODEL.NUM_CLASSES = 10
    config.freeze()
    
    # 分布式采样器
    num_tasks = dist.get_world_size()
    global_rank = dist.get_rank()
    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True)
    
    # 数据加载器
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, 
        sampler=sampler_train,
        batch_size=config.DATA.BATCH_SIZE,
        num_workers=config.DATA.NUM_WORKERS,
        pin_memory=config.DATA.PIN_MEMORY,
        drop_last=True,
        collate_fn=custom_collate_fn,
        persistent_workers=True
    )
```

#### 3.3.2 事件表示

原始事件表示为 `(t, x, y, p)` 四元组：

| 字段 | 含义 | 类型 |
|------|------|------|
| t | 时间戳 | float |
| x | x坐标 | float |
| y | y坐标 | float |
| p | 极性 (0=off, 1=on) | float |

**事件加载**（`data/build.py`）：

```python
def __getitem__(self, index):
    events, target = self.jelly_CIFAR10DVS.__getitem__(index)
    t = torch.tensor(events['t'].astype(np.float32)).unsqueeze(1)
    x = torch.tensor(events['x'].astype(np.float32)).unsqueeze(1)
    y = torch.tensor(events['y'].astype(np.float32)).unsqueeze(1)
    p = torch.tensor(events['p'].astype(np.float32)).unsqueeze(1)
    events = torch.cat([t, x, y, p], dim=1)  # [N, 4]
    return events, torch.tensor(target).long().squeeze(-1)
```

#### 3.3.3 数据增强策略

GET实现了多种事件数据增强方法：

```python
# 事件翻转
def flip_events(events, W=127):
    """
    Flip events horizontally.
    """
    events[:, 1] = W - events[:, 1]  # x坐标翻转
    return events

# 随机裁剪（空间或时间）
def random_crop(events, spatial_crop_range=[0.7, 126 / 127], time_crop_range=[0.6, 1.0]):
    """
    Randomly crop events in space and time.
    """
    if random.random() > 0.5:
        # 空间裁剪
        scale = torch.rand(2) * (spatial_crop_range[1] - spatial_crop_range[0]) + spatial_crop_range[0]
        crop_size_x = int(scale[0] * (max_x - min_x))
        crop_size_y = int(scale[1] * (max_y - min_y))
        # ... 裁剪逻辑
    else:
        # 时间裁剪
        time_crop_range[1] = (max_t - min_t - 1) / (max_t - min_t)
        scale = torch.rand(1) * (time_crop_range[1] - time_crop_range[0]) + time_crop_range[0]
        crop_size_t = int(scale * (max_t - min_t))
        # ... 时间裁剪逻辑
    return cropped_events
```

**增强策略配置**（`data/build.py`）：

```python
# CIFAR10-DVS
available_augmentations = [flip_events, random_crop]
weights = [30, 50, 20]  # 无增强、翻转、裁剪的概率权重
choices = [0, 1, 2]
k = random.choices(choices, weights)[0]

# DVS128Gesture
available_augmentations = [dummy, flip_events, random_crop]
weights = [25, 25, 50]
```

#### 3.3.4 自定义Collate函数

```python
def custom_collate_fn(batch):
    """
    处理变长事件序列的collate函数
    """
    events_list = [item[0] for item in batch]  # 变长事件张量列表
    labels_list = [item[1] for item in batch]
    labels = torch.stack(labels_list, 0)
    return events_list, labels
```

#### 3.3.5 数据预取器

```python
class data_prefetcher():
    def __init__(self, loader, device, prefetch=True, bs=1, embed_split=12, patch_size=4):
        self.loader = iter(loader)
        self.prefetch = prefetch
        self.device = device
        if prefetch and self.device=='cuda':
            self.stream = torch.cuda.Stream()
            self.preload()
        # 事件编码器
        self.e2s = E2SRC([128, 128], batch_size=bs, group_num=embed_split, patch_size=patch_size)
    
    def preload(self):
        try:
            self.next_samples, self.next_targets = next(self.loader)[0:2]
        except StopIteration:
            self.next_samples = None
            self.next_targets = None
            return
        
        with torch.cuda.stream(self.stream):
            self.next_samples, self.next_targets = to_cuda(
                self.next_samples, self.next_targets, self.device)
```

### 3.4 损失函数与优化

#### 3.4.1 损失函数

**Label Smoothing Cross Entropy**：

```python
# 使用timm库的实现
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy

if config.AUG.MIXUP > 0.:
    criterion = SoftTargetCrossEntropy()
elif config.MODEL.LABEL_SMOOTHING > 0.:
    criterion = LabelSmoothingCrossEntropy(smoothing=config.MODEL.LABEL_SMOOTHING)
else:
    criterion = torch.nn.CrossEntropyLoss()
```

**Label Smoothing公式**：
$$
\text{目标概率} = \begin{cases} 1 - \epsilon & \text{if } i = \text{true class} \\ \epsilon / (K-1) & \text{otherwise} \end{cases}
$$

其中 $\epsilon$ 是平滑参数（默认0.1）。

#### 3.4.2 优化器配置

```python
def build_optimizer(config, model):
    """Build optimizer, set weight decay of normalization to 0 by default."""
    skip = {}
    skip_keywords = {}
    if hasattr(model, 'no_weight_decay'):
        skip = model.no_weight_decay()
    if hasattr(model, 'no_weight_decay_keywords'):
        skip_keywords = model.no_weight_decay_keywords()
    
    parameters = set_weight_decay(model, skip, skip_keywords)
    
    opt_lower = config.TRAIN.OPTIMIZER.NAME.lower()
    optimizer = None
    if opt_lower == 'sgd':
        optimizer = optim.SGD(parameters, momentum=config.TRAIN.OPTIMIZER.MOMENTUM, 
                             nesterov=True, lr=config.TRAIN.BASE_LR, 
                             weight_decay=config.TRAIN.WEIGHT_DECAY)
    elif opt_lower == 'adamw':
        optimizer = optim.AdamW(parameters, eps=config.TRAIN.OPTIMIZER.EPS, 
                               betas=config.TRAIN.OPTIMIZER.BETAS,
                               lr=config.TRAIN.BASE_LR, 
                               weight_decay=config.TRAIN.WEIGHT_DECAY)
    
    return optimizer
```

#### 3.4.3 学习率调度策略

GET支持多种学习率调度器：

```python
def build_scheduler(config, optimizer, n_iter_per_epoch):
    num_steps = int(config.TRAIN.EPOCHS * n_iter_per_epoch)
    warmup_steps = int(config.TRAIN.WARMUP_EPOCHS * n_iter_per_epoch)
    decay_steps = int(config.TRAIN.LR_SCHEDULER.DECAY_EPOCHS * n_iter_per_epoch)
    multi_steps = [i * n_iter_per_epoch for i in config.TRAIN.LR_SCHEDULER.MULTISTEPS]
    
    lr_scheduler = None
    if config.TRAIN.LR_SCHEDULER.NAME == 'cosine':
        lr_scheduler = CosineLRScheduler(
            optimizer,
            t_initial=(num_steps - warmup_steps) if config.TRAIN.LR_SCHEDULER.WARMUP_PREFIX else num_steps,
            lr_min=config.TRAIN.MIN_LR,
            warmup_lr_init=config.TRAIN.WARMUP_LR,
            warmup_t=warmup_steps,
            cycle_limit=1,
            t_in_epochs=False,
            warmup_prefix=config.TRAIN.LR_SCHEDULER.WARMUP_PREFIX,
        )
    # ... 其他调度器
```

---

## 4. 关键技术亮点

### 4.1 事件表示创新

#### 4.1.1 E2SRC的多索引映射算法

E2SRC使用创新的多索引映射将4D事件数据高效编码为2D特征图：

**算法步骤**：
1. **时间分割**：将事件按时间分为 `T = group_num // 2` 个槽
2. **空间分块**：将传感器划分为 `H/patch_size × W/patch_size` 个patch
3. **极性区分**：分别统计正负事件
4. **权重计算**：综合极性权重和时间权重

**多索引映射公式**：
$$
\text{index} = t \times (2 \times P \times N) + p \times (P \times N) + \text{token} \times N + \text{position}
$$

其中：
- $T$: 时间槽数
- $P = 2$: 极性数
- $N = \text{patch\_size}^2$: 每个patch的事件容量
- $token$: patch索引
- $position$: patch内位置

#### 4.1.2 群组化稀疏表示的高效性

| 特性 | 传统方法 | E2SRC |
|------|----------|-------|
| 表示形式 | 密集张量 | 稀疏直方图 |
| 时间编码 | 时间面 | 时间权重 |
| 计算效率 | 低 | 高 |
| 内存占用 | 高 | 低 |

### 4.2 注意力机制创新

#### 4.2.1 EDSA的双头注意力设计

```
输入特征 (B, N, C)
       │
       ├────────────────────┐
       │                    │
       ▼                    ▼
┌─────────────┐    ┌─────────────┐
│ WindowAttention │  │ GroupAttention │
│ (空间建模)      │  │ (时间建模)     │
└─────────────┘    └─────────────┘
       │                    │
       └────────┬───────────┘
                │
                ▼
         特征相加融合
                │
                ▼
         输出 (B, N, C)
```

**双头注意力的互补性**：
- **WindowAttention**：捕捉局部空间上下文
- **GroupAttention**：捕捉跨通道/群组的时间依赖

#### 4.2.2 CPB-MLP的应用

CPB-MLP相比传统的正弦位置编码具有以下优势：

| 特性 | Sinusoidal PE | CPB-MLP |
|------|---------------|---------|
| 可学习性 | 固定 | 可学习 |
| 泛化性 | 差 | 好 |
| 表达力 | 有限 | 强 |
| 计算开销 | 低 | 中等 |

### 4.3 高效设计

#### 4.3.1 梯度检查点

```python
# 在BasicLayer中使用
for blk in self.blocks:
    blk.H, blk.W = H, W
    if self.use_checkpoint and self.training:
        x, x_i = checkpoint.checkpoint(blk, x, x_i, attn_mask)
    else:
        x, x_i = blk(x, x_i, attn_mask)
```

**梯度检查点原理**：
- 内存换计算：用额外的计算换取更低的内存占用
- 适合大模型训练

#### 4.3.2 混合精度训练

```python
# 自动混合精度
with torch.cuda.amp.autocast(enabled=config.AMP_ENABLE):
    outputs = model(samples)

# GradScaler
loss_scaler = NativeScalerWithGradNormCount()
loss_scaler(loss, optimizer, clip_grad=config.TRAIN.CLIP_GRAD,
            parameters=model.parameters(), create_graph=is_second_order,
            update_grad=(idx + 1) % config.TRAIN.ACCUMULATION_STEPS == 0)
```

**AMP优势**：
- FP16计算：内存占用减半
- Tensor Core加速：NVIDIA GPU专用加速
- 数值稳定性：Loss Scaler防止下溢

#### 4.3.3 分布式数据并行

```python
# DDP初始化
torch.distributed.init_process_group(backend='nccc', init_method='env://', 
                                     world_size=world_size, rank=rank)
torch.cuda.set_device(config.LOCAL_RANK)

# 模型封装
model = torch.nn.parallel.DistributedDataParallel(
    model, device_ids=[config.LOCAL_RANK], broadcast_buffers=False)
```

---

## 5. 代码结构详解

### 5.1 目录组织

```
GET-Group-Event-Transformer/
├── main.py                    # 训练和评估主入口
├── configs/                   # 配置文件目录
│   └── GET/
│       └── GET_48.yaml       # GET-48模型配置
├── models/                    # 模型定义
│   ├── __init__.py
│   ├── build.py              # 模型构建工厂函数
│   └── GET.py                # GET完整架构
├── data/                      # 数据处理
│   ├── __init__.py
│   ├── build.py              # 数据集和数据加载器构建
│   ├── mixup_custom.py       # Mixup/Cutmix增强
│   ├── samplers.py           # 采样器
│   └── data_prefetcher.py    # 数据预取
├── event_based/              # 事件处理工具
│   ├── event_token.py        # E2SRC事件编码
│   ├── image.py              # 事件到图像转换
│   └── voxel_grid.py         # Voxel Grid表示
├── utils/                    # 工具函数
│   ├── __init__.py
│   ├── config.py             # YACS配置管理
│   ├── optimizer.py          # 优化器构建
│   ├── lr_scheduler.py       # 学习率调度器
│   ├── logger.py             # 日志记录
│   └── utils.py              # 通用工具函数
└── docs/                      # 文档
    └── ARCHITECTURE_ZH.md    # 本文档
```

### 5.2 关键文件功能描述

#### 5.2.1 main.py

**功能**：训练和评估的入口文件

**主要职责**：
1. 命令行参数解析
2. 配置加载和更新
3. 分布式训练初始化
4. 模型训练循环
5. 验证和评估
6. 检查点保存

**核心函数**：

```python
def main(config):
    # 1. 构建数据加载器
    dataset_train, dataset_val, data_loader_train, data_loader_val, mixup_fn = build_loader(config)
    
    # 2. 创建E2SRC编码器
    e2s = E2SRC([128, 128], batch_size=config.DATA.BATCH_SIZE)
    
    # 3. 构建模型
    model = build_model(config)
    
    # 4. 分布式训练设置
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[config.LOCAL_RANK])
    
    # 5. 优化器和学习率调度器
    optimizer = build_optimizer(config, model)
    lr_scheduler = build_scheduler(config, optimizer, len(data_loader_train))
    
    # 6. 损失函数
    criterion = ...
    
    # 7. 训练循环
    for epoch in range(config.TRAIN.START_EPOCH, config.TRAIN.EPOCHS):
        train_one_epoch(...)
        validate(...)
```

#### 5.2.2 models/GET.py

**功能**：GET模型的完整实现

**包含类**：
- `LayerNormFP32`: FP32归一化层
- `LinearFP32`: FP32线性层
- `Conv`: 卷积层
- `Pool`: 池化层
- `Mlp`: 标准MLP
- `Group_Mlp`: 群组化MLP
- `GTE`: 群组令牌嵌入
- `OGConv`: 重叠群组卷积
- `GTA`: 群组令牌聚合层
- `window_partition/window_reverse`: 窗口划分/合并
- `WindowAttention`: 空间窗口注意力
- `GroupAttention`: 群组注意力
- `EDSABlock`: 事件动态自注意力块
- `BasicLayer`: 基本层
- `GET`: 完整模型

#### 5.2.3 data/build.py

**功能**：数据集构建和数据增强

**主要组件**：
- `build_loader()`: 构建数据加载器
- `CIFAR10DVS`: CIFAR10-DVS数据集类
- `DVS128Gesture`: DVS128手势数据集类
- `flip_events()`: 事件翻转
- `random_crop()`: 随机裁剪
- `custom_collate_fn()`: 自定义批处理

#### 5.2.4 event_based/event_token.py

**功能**：事件到token的转换

**主要组件**：
- `E2SRC`: 事件到稀疏表示转换
- `E2SRC_Module`: 单个样本的编码模块
- `index_mapping()`: 多索引映射算法
- `get_repr()`: 直方图编码
- `E2IMG`: 事件到图像转换

#### 5.2.5 utils/config.py

**功能**：使用YACS的配置管理

**配置结构**：
```python
_C.DATA                    # 数据配置
_C.MODEL                   # 模型配置
_C.MODEL.GET               # GET特有参数
_C.TRAIN                   # 训练配置
_C.TRAIN.LR_SCHEDULER      # 学习率调度
_C.TRAIN.OPTIMIZER         # 优化器配置
_C.AUG                     # 增强配置
_C.TEST                    # 测试配置
```

### 5.3 配置管理（YACS）

**配置加载流程**：

```python
# 1. 创建默认配置
config = _C.clone()

# 2. 从YAML文件加载
config.merge_from_file(args.cfg)

# 3. 从命令行参数覆盖
config.merge_from_list(args.opts)

# 4. 冻结配置（防止意外修改）
config.freeze()
```

---

## 6. 训练与推理流程

### 6.1 完整训练循环

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           GET 训练流程                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  1. 初始化                                                                  │
│     ├── 分布式训练初始化 (init_process_group)                               │
│     ├── 设置随机种子 (seed + rank)                                          │
│     ├── 创建输出目录                                                         │
│     └── 初始化日志                                                           │
│                                                                             │
│  2. 数据准备                                                                 │
│     ├── 构建数据集 (CIFAR10-DVS / DVS128Gesture)                           │
│     ├── 配置数据增强 (翻转、裁剪、Mixup)                                    │
│     └── 创建数据加载器 (DistributedSampler)                                 │
│                                                                             │
│  3. 模型构建                                                                 │
│     ├── 创建E2SRC编码器                                                     │
│     ├── 创建GET模型                                                         │
│     ├── DDP模型封装                                                         │
│     └── 计算模型参数量和FLOPs                                               │
│                                                                             │
│  4. 优化器和学习率调度器                                                     │
│     ├── AdamW优化器 (权重衰减分离)                                          │
│     ├── Cosine学习率调度 (Warmup)                                          │
│     └── 混合精度训练 (GradScaler)                                          │
│                                                                             │
│  5. 训练循环 (EPOCHS)                                                       │
│     ┌────────────────────────────────────────────────────────────────┐     │
│     │  for epoch in epochs:                                          │     │
│     │    ├── 更新sampler的epoch                                      │     │
│     │    ├── for batch in data_loader:                               │     │
│     │    │   ├── 数据预取 (E2SRC编码)                                │     │
│     │    │   ├── Mixup增强 (可选)                                    │     │
│     │    │   ├── 前向传播 (AMP)                                      │     │
│     │    │   ├── 计算损失                                            │     │
│     │    │   ├── 反向传播 (梯度累蓄)                                 │     │
│     │    │   ├── 梯度裁剪                                            │     │
│     │    │   └── 优化器更新                                          │     │
│     │    └── 学习率更新                                               │     │
│     └────────────────────────────────────────────────────────────────┘     │
│                                                                             │
│  6. 验证循环                                                                 │
│     ├── 关闭梯度计算                                                         │
│     ├── 遍历验证集                                                           │
│     ├── 计算Top-1/Top-5准确率                                               │
│     └── 同步分布式指标                                                       │
│                                                                             │
│  7. 检查点保存                                                               │
│     ├── 最佳检查点 (按验证准确率)                                           │
│     ├── 周期检查点                                                          │
│     └── 保存内容: 模型、优化器、调度器、scaler、epoch                       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 6.2 混合精度训练的工作流

```python
# 训练步骤
for idx in range(num_steps):
    # 1. 数据加载
    samples, targets = prefetcher.next()
    
    # 2. Mixup增强
    if mixup_fn is not None:
        samples, targets = mixup_fn(samples, targets)
    
    # 3. 混合精度前向传播
    with torch.cuda.amp.autocast(enabled=config.AMP_ENABLE):
        outputs = model(samples)
        loss = criterion(outputs, targets)
        loss = loss / config.TRAIN.ACCUMULATION_STEPS
    
    # 4. 反向传播 (自动缩放梯度)
    is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
    grad_norm = loss_scaler(loss, optimizer, clip_grad=config.TRAIN.CLIP_GRAD,
                           parameters=model.parameters(), create_graph=is_second_order,
                           update_grad=(idx + 1) % config.TRAIN.ACCUMULATION_STEPS == 0)
    
    # 5. 优化器更新
    if (idx + 1) % config.TRAIN.ACCUMULATION_STEPS == 0:
        optimizer.zero_grad()
        lr_scheduler.step_update(...)
```

### 6.3 分布式训练的数据同步

```python
# 梯度同步
def reduce_tensor(tensor):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= dist.get_world_size()
    return rt

# 在验证中使用
acc1 = reduce_tensor(acc1)
acc5 = reduce_tensor(acc5)
loss = reduce_tensor(loss)
```

### 6.4 推理优化

**推理配置**：

```python
# 关闭Dropout
model.eval()

# 关闭梯度计算
@torch.no_grad()
def validate(config, e2s, data_loader, model):
    # 更大的batch size
    prefetcher = data_prefetcher(data_loader, model.device, prefetch=True, 
                                 bs=2*config.DATA.BATCH_SIZE, ...)
    
    for idx in range(len(data_loader)):
        # 混合精度推理
        with torch.cuda.amp.autocast(enabled=config.AMP_ENABLE):
            output = model(events)
        
        # 计算指标
        acc1, acc5 = accuracy(output, targets, topk=(1, 5))
```

---

## 7. 实验结果与性能

### 7.1 基准数据集上的精度

| 数据集 | 指标 | 结果 | 论文报告 |
|--------|------|------|----------|
| **CIFAR10-DVS** | Top-1 Accuracy | **84.8%** | 84.8% |
| **DVS128Gesture** | Top-1 Accuracy | **97.9%** | 97.9% |

### 7.2 关键超参数配置

#### CIFAR10-DVS 配置

```bash
python -m torch.distributed.launch --nproc_per_node 8 --master_port 23333 main.py \
--use-checkpoint \
--batch-size 64 \
--epoch 1000 \
--embed_split 24 \
--group_num 12 \
--patch_size 4 \
--lr 0.001 \
--data-path datasets/cifar10dvs \
--cfg configs/GET/GET_48.yaml
```

#### DVS128Gesture 配置

```bash
python -m torch.distributed.launch --nproc_per_node 8 --master_port 23333 main.py \
--use-checkpoint \
--batch-size 64 \
--epoch 1000 \
--embed_split 48 \
--group_num 24 \
--patch_size 4 \
--lr 0.0008 \
--data-path datasets/dvs128gesture \
--cfg configs/GET/GET_48.yaml
```

### 7.3 超参数影响分析

| 参数 | CIFAR10-DVS | DVS128Gesture | 影响 |
|------|-------------|---------------|------|
| `embed_split` | 24 | 48 | E2SRC输出通道数，影响特征丰富度 |
| `group_num` | 12 | 24 | 时间分割数，影响时间分辨率 |
| `batch_size` | 64 | 64 | 批量大小 |
| `lr` | 0.001 | 0.0008 | 学习率 |
| `patch_size` | 4 | 4 | 空间patch大小 |

### 7.4 计算复杂度

**模型参数量**（GET_48配置）：
- Stage 1: embed_dim=48
- Stage 2: embed_dim=96
- Stage 3: embed_dim=192

**FLOPs计算**：
```python
# 在模型中实现
if hasattr(model, 'flops'):
    flops = model.flops()
    logger.info(f"number of GFLOPs: {flops / 1e9}")
```

---

## 8. 配置参数说明

### 8.1 模型配置参数

| 参数 | 默认值 | 范围 | 说明 |
|------|--------|------|------|
| `MODEL.TYPE` | 'GET' | - | 模型类型 |
| `MODEL.NAME` | 'GET_patch4_window8_48' | - | 模型名称 |
| `MODEL.GET.PATCH_SIZE` | 4 | 4, 8, 16 | 输入patch大小 |
| `MODEL.GET.EMBED_DIM` | 48 | 32, 48, 64 | 初始嵌入维度 |
| `MODEL.GET.DEPTHS` | [2, 2, 8] | - | 各阶段深度 |
| `MODEL.GET.NUM_HEADS` | [3, 6, 12] | - | 各阶段注意力头数 |
| `MODEL.GET.WINDOW_SIZE` | 8 | 4, 8, 16 | 窗口注意力大小 |
| `MODEL.GET.MLP_RATIO` | 4.0 | - | MLP隐藏层比例 |
| `MODEL.GET.EMBED_SPLIT` | 24 | 12, 24, 48 | E2SRC分割数 |
| `MODEL.GET.GROUP_NUM` | 12 | 12, 24 | 群组数 |

### 8.2 训练配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `TRAIN.EPOCHS` | 1000 | 训练轮数 |
| `TRAIN.BATCH_SIZE` | 128 | 批量大小 |
| `TRAIN.BASE_LR` | 8e-4 | 基础学习率 |
| `TRAIN.MIN_LR` | 5e-6 | 最小学习率 |
| `TRAIN.WARMUP_EPOCHS` | 20 | Warmup轮数 |
| `TRAIN.WEIGHT_DECAY` | 0.05 | 权重衰减 |
| `TRAIN.OPTIMIZER.NAME` | 'adamw' | 优化器类型 |
| `TRAIN.LR_SCHEDULER.NAME` | 'cosine' | 学习率调度器 |
| `TRAIN.USE_CHECKPOINT` | False | 梯度检查点 |
| `TRAIN.ACCUMULATION_STEPS` | 1 | 梯度累蓄步数 |

### 8.3 数据增强参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `AUG.MIXUP` | 0.8 | Mixup强度 |
| `AUG.CUTMIX` | 1.0 | Cutmix强度 |
| `AUG.MIXUP_MODE` | 'elem' | Mixup应用模式 |

---

## 9. 参考资源

### 9.1 论文引用

```bibtex
@article{peng2023get,
    title={GET: Group Event Transformer for Event-Based Vision},
    author={Yansong Peng and Yueyi Zhang and Zhiwei Xiong and Xiaoyan Sun and Feng Wu},
    booktitle={International Conference on Computer Vision (ICCV)},
    year={2023},
}
```

### 9.2 论文链接

- **arXiv**: https://arxiv.org/abs/2310.02642

### 9.3 相关数据集

| 数据集 | 描述 | 链接 |
|--------|------|------|
| **CIFAR10-DVS** | 基于事件的CIFAR10数据集 | spikingjelly自动下载 |
| **DVS128Gesture** | DVS手势识别数据集 | 需手动下载 |

### 9.4 依赖库版本

```
torch >= 1.12.0
torchvision >= 0.13.0
timm >= 0.9.0
yacs >= 0.1.8
spikingjelly >= 0.0.0
termcolor >= 2.3.0
opencv-python >= 4.7.0
```

### 9.5 安装命令

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117
pip install timm yacs spikingjelly termcolor opencv-python
```

---

## 附录：架构示意图

### A.1 EDSA双头注意力结构

```
                          EDSA Block 结构
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│   输入特征 x (B, H, W, C)                                       │
│         │                                                       │
│         ├───────────────────────────────────────────────────┐   │
│         │                                                   │   │
│         ▼                                                   ▼   │
│   ┌───────────────┐                                  ┌───────────────┐
│   │ WindowAttention │                                  │ GroupAttention │
│   │                │                                  │                │
│   │ - QKV Linear   │                                  │ - QKV Linear   │
│   │ - W-MSA        │                                  │ - Group Attn   │
│   │ - RPE (CPB)    │                                  │ - RPE (CPB)    │
│   │ - Ln FP32      │                                  │ - Ln FP32      │
│   └───────────────┘                                  └───────────────┘
│         │                                                   │   │
│         │                     ┌─────────────┐               │   │
│         │                     │    Add      │◄──────────────┘   │
│         │                     │   (双路)    │                   │
│         │                     └─────────────┘                   │
│         │                           │                           │
│         ▼                           ▼                           │
│   ┌───────────────┐                                  ┌───────────────┐
│   │    MLP        │                                  │               │
│   │ (Group_Mlp)   │                                  │               │
│   │               │                                  │               │
│   └───────────────┘                                  │               │
│         │                                           │               │
│         │                     ┌─────────────┐       │               │
│         │                     │    Add      │◄──────┘               │
│         │                     │   (残差)    │                       │
│         │                     └─────────────┘                       │
│         │                           │                               │
│         └───────────────────────────┴───────────────────────────┐   │
│                                                                   │   │
│                                                                   ▼   │
│                                                            输出特征 x  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### A.2 训练吞吐量测试

```python
@torch.no_grad()
def throughput(data_loader, model, logger):
    model.eval()
    
    for idx, (images, _) in enumerate(data_loader):
        images = images.cuda(non_blocking=True)
        batch_size = images.shape[0]
        for i in range(50):
            model(images)
        torch.cuda.synchronize()
        
        # 预热后测试
        tic1 = time.time()
        for i in range(30):
            model(images)
        torch.cuda.synchronize()
        tic2 = time.time()
        
        logger.info(f"batch_size {batch_size} throughput {30 * batch_size / (tic2 - tic1)}")
        return
```

---

*本文档基于GET项目源代码自动生成，版本信息请参考项目仓库。*
