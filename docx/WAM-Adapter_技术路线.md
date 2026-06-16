# WAM-Adapter 技术路线

## 0. 一句话定义

WAM-Adapter 不是在 FastWAM 上加插件，而是一套新的 **Adapter-native World-Action Model**。

它的核心设计是：

```text
Wan/WAM 风格的世界模型主干负责学习世界状态和动态；
Adapter 负责把多层 world representation 显式桥接到 action space；
Action Generator 负责生成 action chunk。
```

更具体地说：

```text
observation / history / language / proprio
        ↓
Latent Video World Backbone
        ↓
Multi-layer World Feature Bank
        ↓
ActionQuery + Gated Bridge Adapter
        ↓
Action Diffusion / Flow Matching Generator
        ↓
action chunk
```

这个项目要验证的不是“Adapter 参数更多所以更强”，而是：

> WAM 学到的世界表征不能默认等价为 policy 表征，需要一个显式的 world-to-action bridge。多层 Raw world features 和 action-centric ActionQuery features 是互补的，gated Bridge Attention 能更有效地把世界表征转成动作生成条件。

## 1. 项目边界

### 1.1 这套模型是什么

WAM-Adapter 是一套完整的世界-动作模型，包含：

- `World Backbone`：Wan/WAM 风格 latent video DiT，学习世界状态和动态。
- `World Feature Bank`：保存和压缩多层 world hidden states。
- `ActionQuery Encoder`：用 learnable query 从世界表征中抽取 action-relevant summary。
- `Bridge Adapter`：把 Raw world features 和 ActionQuery features 注入动作 latent。
- `Action Generator`：用 diffusion / flow matching 预测动作 chunk。
- `World Objective`：保留视频/世界预测损失，保证世界表征不是只服务短期动作拟合。

### 1.2 这套模型不是什么

它不是：

- `FastWAM + adapter`。
- 只在 Wan 最后一层接一个 MLP action head。
- 只做 VLA，没有 world modeling objective。
- 只生成未来视频再从视频里读动作。

FastWAM、LingBot-VA、VLA-Adapter 的作用是参考：

- `VLA-Adapter` 提供 bridge 思想。
- `FastWAM` 提供 WAM 训练范式和 action diffusion 参考。
- `LingBot-VA` 提供统一 video-action transformer、causal mask、KV cache 的参考。
- `Wan2.2` 提供强 world backbone 初始化和 latent video 表征。

但最终模型应该有自己的模块抽象和训练/推理路径。

## 2. 背后的核心判断

### 2.1 为什么 WAM 需要 Adapter

WAM 的 video backbone 学到的是 world dynamics representation，但动作控制需要的是 action-conditioned、task-conditioned、robot-body-conditioned 的表征。

这两者不是同一个东西：

```text
video generation feature:
    需要保留纹理、背景、外观、运动连续性。

action feature:
    需要突出物体状态、接触关系、可操作区域、目标进展、机器人自身状态。
```

如果直接把 WAM 最后一层 hidden state 接到动作头，会有三个问题：

- 最后一层可能更偏视频重建或生成语义，不一定最适合控制。
- Raw video tokens 数量大，包含大量和动作无关的信息。
- action head 缺少机制判断哪些 world features 该用、用多少。

VLA-Adapter 的启发是：不要把 backbone hidden state 粗暴送给 policy，要通过一种结构化 bridge 来转译。

### 2.2 为什么不是直接用 FastWAM

FastWAM 的思想是：

```text
video expert + action expert + MoT mixed attention
```

它证明了 video co-training 对 action 有用。但它的 action 读取 world information 的方式仍然偏隐式：

- action 和 video 在 MoT attention 里混合。
- 默认 action 只看第一帧 video tokens。
- Joint 版本虽然可以看全视频，但更像全量混合，不是 action-oriented bridge。
- 没有显式区分中层 Raw world feature 和深层 action-centric query feature。

WAM-Adapter 的目标是从一开始就把 `world -> action` 接口设计成主角。

## 3. 总体架构

### 3.1 主流程

```text
RGB/history frames
        ↓
Wan VAE
        ↓
latent observation tokens
        ↓
World Backbone
        ↓
selected-layer hidden states
        ↓
World Feature Bank
        ↓
ActionQuery Encoder
        ↓
Bridge Adapter
        ↓
Action Generator
```

语言和 proprio 的路径：

```text
language instruction -> text encoder -> text context
proprio              -> proprio encoder -> proprio token

text/proprio 同时进入:
    World Backbone condition
    ActionQuery Encoder
    Bridge Adapter / Action Generator
```

### 3.2 输入输出约定

训练 batch 推荐格式：

```python
{
    "video": Tensor[B, 3, T, H, W],
    "action": Tensor[B, H_a, D_a],
    "prompt": list[str] | None,
    "context": Tensor[B, L_txt, D_txt],
    "context_mask": BoolTensor[B, L_txt],
    "proprio": Tensor[B, D_p] | Tensor[B, T_p, D_p] | None,
    "action_is_pad": BoolTensor[B, H_a] | None,
    "image_is_pad": BoolTensor[B, T] | None,
}
```

核心中间张量：

```text
video_latent:        [B, C_v, T_z, H_z, W_z]
world_tokens_l:      [B, S_v, D_w]
world_memory_l:      [B, K_w, D_a_model]
action_queries:      [B, N_q, D_a_model]
noisy_action:        [B, H_a, D_a]
action_tokens:       [B, H_a, D_a_model]
pred_action_target:  [B, H_a, D_a]
```

推荐默认维度：

```text
D_w = 3072              # Wan2.2 TI2V-5B hidden dim
D_a_model = 1024        # action/adapter hidden dim
N_q = 64                # ActionQuery 数量
K_w = 64 / layer        # 每层 world memory tokens
selected_layers = [6, 12, 18, 24, 29]
```

## 4. 模块设计

### 4.1 World Backbone

World Backbone 是 Wan-style latent video DiT。

职责：

- 编码当前 observation / history。
- 在训练时预测 future video latent 或 masked video latent。
- 返回若干层 world hidden states。
- 支持 frozen、LoRA、full finetune 三种训练模式。

接口建议：

```python
class WanWorldBackbone(nn.Module):
    def forward(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        text_context: torch.Tensor,
        text_mask: torch.Tensor,
        return_layers: Sequence[int],
        predict_video: bool,
    ) -> WorldBackboneOutput:
        ...
```

输出：

```python
@dataclass
class WorldBackboneOutput:
    hidden_states: dict[int, torch.Tensor]
    final_tokens: torch.Tensor
    pred_video_velocity: torch.Tensor | None
    meta: dict
```

实现要点：

- 不要只取最后层。
- 在 DiT block 后保存 `post_block hidden states`。
- hidden states 是否 detach 必须可配置。
- 需要支持 gradient checkpointing。
- 需要保证和 Wan2.2 checkpoint 加载兼容。

训练模式：

```text
frozen_world:
    冻结 Wan backbone，只训练 adapter/action generator。

lora_world:
    训练 adapter/action generator + Wan 中后层 LoRA。

full_world:
    训练完整 world backbone + adapter/action generator。
```

第一版完整系统建议支持三种模式，但优先跑 `frozen_world` 和 `lora_world`。

### 4.2 World Feature Bank

World Feature Bank 负责把不同层的 world hidden states 变成 adapter 可用的 memory。

输入：

```text
hidden_states:
    layer_id -> [B, S_v, D_w]
```

输出：

```text
raw_by_layer:
    layer_id -> [B, S_v, D_a_model]

pooled_by_layer:
    layer_id -> [B, K_w, D_a_model]

concat_memory:
    [B, L_selected * K_w, D_a_model]
```

推荐实现：

```text
world hidden state
    -> LayerNorm
    -> Linear(D_w -> D_a_model)
    -> add layer embedding / frame embedding
    -> QueryPool / FramePool / TopK
    -> memory tokens
```

需要支持的压缩策略：

- `none`：全 token，用于小尺寸调试。
- `frame_pool`：每帧聚合一个或多个 token。
- `query_pool`：用 learnable pooling queries 压缩每层 token。
- `topk_saliency`：学习 saliency score 后选 top-k。

推荐默认：

```text
query_pool，每层 64 个 memory tokens。
```

原因：

- Wan token 数大，直接 all-token bridge 显存风险很高。
- query pooling 可学习，表达力比 average pooling 更强。
- 每层固定 token 数，方便后续 ablation。

### 4.3 ActionQuery Encoder

ActionQuery 是 learnable action-centric query tokens：

```text
Q_action: [N_q, D_a_model]
```

它的作用不是直接表示动作，而是从 world memory 里抽取“对动作有用的世界状态”。

推荐结构：

```text
learnable ActionQuery
    -> self-attention
    -> cross-attention to world memory
    -> optional cross-attention to text/proprio
    -> FFN
    -> ActionQuery memory
```

接口：

```python
class ActionQueryEncoder(nn.Module):
    def forward(
        self,
        world_memory: WorldMemory,
        text_context: torch.Tensor | None,
        text_mask: torch.Tensor | None,
        proprio_token: torch.Tensor | None,
    ) -> ActionQueryMemory:
        ...
```

设计选择：

```text
External ActionQuery:
    ActionQuery 不进入 Wan backbone，只在 backbone 输出后 cross-attend world memory。
    这是默认推荐。

In-Backbone ActionQuery:
    ActionQuery 插入 Wan DiT 主干，让 query 和 world tokens 一起经过 block。
    表达力更强，但更侵入，也更容易破坏 Wan 初始化分布。
```

成品系统可以预留两种模式，但建议第一条主线用 External ActionQuery。

### 4.4 Bridge Adapter

Bridge Adapter 是核心创新模块。

每一层 action latent 更新时，不只是 self-attention，而是同时读三类信息：

```text
self action tokens
ActionQuery memory
Raw / pooled world memory
```

一个 Bridge Adapter Block：

```text
X = X + SelfAttention(Norm(X), time_mod)
X = X + BridgeAttention(Norm(X), RawWorld, ActionQuery, gates)
X = X + Text/ProprioCrossAttention(Norm(X), context)
X = X + FFN(Norm(X), time_mod)
```

Bridge Attention 形式：

```text
Q = Wq X_action

K_self, V_self = Wk_self X_action, Wv_self X_action
K_aq,   V_aq   = Wk_aq ActionQuery, Wv_aq ActionQuery
K_raw,  V_raw  = Wk_raw WorldMemory, Wv_raw WorldMemory

score = concat(
    Q K_self^T,
    alpha_aq * Q K_aq^T,
    tanh(g_raw_l) * Q K_raw^T
)

out = softmax(score / sqrt(d)) @ concat(V_self, V_aq, V_raw)
```

关键点：

- Raw world features 必须 gate。
- gate 建议按 adapter layer 独立设置。
- ActionQuery 可以默认全量注入，也可以加可选 gate 做 ablation。
- Bridge Attention 需要记录 attention mass 和 gate 值，用于证明模型行为。

推荐默认：

```text
raw_gate_init = 0.0
raw_gate = tanh(g_raw)
action_query_gate = none
bridge_adapter_layers = 16
```

为什么 Raw 需要 gate：

```text
Raw world features 信息量大，但包含视频生成细节、背景、纹理、无关 token。
动作控制需要的是可操作状态，不是全部视觉细节。
```

### 4.5 Action Generator

Action Generator 建议使用 flow matching / diffusion，而不是只用 L1 regression。

输入：

```text
noisy_action_t: [B, H_a, D_a]
timestep:       [B]
world_memory
action_query_memory
text/proprio condition
```

输出：

```text
pred_action_velocity: [B, H_a, D_a]
```

结构：

```text
noisy_action
    -> Linear(D_a -> D_a_model)
    -> add timestep modulation
    -> BridgeAdapterStack
    -> LayerNorm
    -> Linear(D_a_model -> D_a)
```

推荐配置：

```yaml
action_model_dim: 1024
action_num_layers: 16
action_num_heads: 16
action_head_dim: 64
action_ffn_dim: 4096
action_horizon: dataset dependent
```

为什么不用纯 L1 作为主线：

- action distribution 可能多模态。
- diffusion / flow matching 和 WAM 生成式训练更一致。
- 可直接与 FastWAM 类 action diffusion baseline 对照。

但成品系统应该保留 deterministic L1 head 作为 ablation。

## 5. 训练目标

### 5.1 Action Flow Matching Loss

设 clean action 为 `a_0`，噪声为 `eps`，时间为 `t`：

```text
a_t = (1 - t) * a_0 + t * eps
target_v = eps - a_0
```

模型预测：

```text
v_theta = ActionGenerator(a_t, t, world_memory, action_query, text, proprio)
```

损失：

```text
L_action = MSE(v_theta, target_v)
```

带 padding mask：

```text
L_action = masked_mean(MSE over [B, H_a, D_a])
```

### 5.2 World Video Loss

World Backbone 不能完全失去 world modeling 目标。

推荐保留：

```text
L_world = MSE(pred_video_velocity, target_video_velocity)
```

预测对象可以是：

- future latent video。
- masked video latent。
- observation 后续帧。
- full video latent。

主线建议：

```text
condition on observation/history，预测 future latent video velocity。
```

### 5.3 Query Diversity Loss

防止 ActionQuery collapse：

```text
L_query_div = mean_offdiag(cosine_similarity(Q_i, Q_j)^2)
```

权重很小：

```text
lambda_query_div = 1e-4 ~ 1e-3
```

### 5.4 可选 World-Action Alignment Loss

可以加一个轻量辅助头：

```text
pooled ActionQuery memory -> predict action statistics
```

例如：

- action mean。
- gripper open/close。
- end-effector delta norm。

它用于辅助 ActionQuery 变得 action-aware，但不能压过主 loss。

### 5.5 总损失

```text
L = lambda_action * L_action
  + lambda_world  * L_world
  + lambda_query  * L_query_div
  + lambda_align  * L_align
```

推荐初始权重：

```yaml
lambda_action: 1.0
lambda_world: 0.2
lambda_query: 0.0005
lambda_align: 0.0
```

训练中可以 schedule：

```text
early:
    world loss 稍高，保持 backbone dynamics。

middle:
    action loss 主导。

late:
    task-specific finetune，world loss 降低但不一定归零。
```

## 6. 推理流程

### 6.1 Action-Only Inference

部署时不应该要求显式生成未来视频。

推理流程：

```text
1. 编码当前 observation/history 到 VAE latent。
2. World Backbone 前向一次。
3. 抽取 selected-layer world features。
4. World Feature Bank 压缩成 world memory。
5. ActionQuery Encoder 得到 action-centric memory。
6. Action Generator 迭代 denoise action chunk。
7. 执行前 K 步动作。
8. 新 observation 到来后 receding horizon 重算。
```

### 6.2 Cache 设计

需要缓存：

```python
@dataclass
class WorldFeatureCache:
    layer_ids: list[int]
    world_memory: torch.Tensor
    memory_by_layer: dict[int, torch.Tensor]
    action_query_memory: torch.Tensor
    text_context: torch.Tensor
    text_mask: torch.Tensor
    proprio_token: torch.Tensor | None
    meta: dict
```

action denoise 每一步只更新 noisy action：

```text
for tau in schedule:
    action_tokens = ActionEncoder(noisy_action_tau)
    action_tokens = BridgeAdapter(action_tokens, cached_world_memory, cached_action_query_memory)
    pred_v = ActionHead(action_tokens)
    noisy_action = scheduler.step(pred_v)
```

### 6.3 闭环控制

```text
observe
build world cache
predict action chunk H_a
execute first K actions
observe again
repeat
```

`K` 的选择：

- `K=1~2`：更 reactive，速度压力更大。
- `K=4~8`：更快，但闭环纠错慢。

成品系统要支持可配置 `exec_horizon`。

## 7. 工程实现路线

### 7.1 推荐包结构

不要把所有东西直接塞进 `wan/`，建议新增独立包：

```text
wam_adapter/
    __init__.py
    configs/
        model.py
        train.py
        data.py
    models/
        wam_adapter.py
        world_backbone.py
        world_feature_bank.py
        action_query.py
        bridge_adapter.py
        action_generator.py
        schedulers.py
    data/
        transforms.py
        collators.py
        normalization.py
    training/
        trainer.py
        losses.py
        checkpointing.py
    inference/
        policy.py
        cache.py
        rollout.py
    utils/
        tensor_checks.py
        logging.py
        distributed.py
```

这样做的原因：

- 保留 Wan2.2 原始代码作为 backbone。
- 降低和 upstream Wan 代码耦合。
- 更容易做自己的 checkpoint、训练、推理接口。

### 7.2 主模型 API

```python
class WAMAdapter(nn.Module):
    def build_inputs(self, batch) -> WAMAdapterInputs:
        ...

    def encode_world(self, inputs, return_feature_bank=True) -> WorldEncoding:
        ...

    def predict_action_velocity(
        self,
        noisy_action,
        action_timestep,
        world_encoding,
        text_context,
        text_mask,
        proprio=None,
    ) -> torch.Tensor:
        ...

    def training_loss(self, batch) -> tuple[torch.Tensor, dict[str, float]]:
        ...

    @torch.no_grad()
    def infer_action(self, observation, instruction, proprio=None, **kwargs) -> torch.Tensor:
        ...
```

核心 dataclass：

```python
@dataclass
class WorldEncoding:
    feature_bank: dict[int, torch.Tensor]
    world_memory: torch.Tensor
    action_query_memory: torch.Tensor
    video_prediction: torch.Tensor | None
    cache: WorldFeatureCache | None
```

### 7.3 Checkpoint 设计

checkpoint 应拆分保存：

```text
world_backbone
world_lora
world_feature_bank
action_query_encoder
bridge_adapter
action_generator
vae reference path
text encoder reference path
normalizer
config
```

原因：

- 可以冻结或替换 world backbone。
- 可以单独加载 adapter。
- 方便做 ablation。

### 7.4 Normalization

动作归一化必须是一级模块。

支持：

```text
mean/std
q01/q99
per-dataset stats
per-embodiment stats
gripper special handling
```

normalizer 必须和 checkpoint 一起保存。

## 8. 训练阶段

### Stage 0: Shape / Integration Smoke Test

目标：

- VAE encode 正常。
- World Backbone 返回 selected hidden states。
- World Feature Bank 输出固定 shape memory。
- ActionQuery Encoder 正常。
- Bridge Adapter 正常。
- action loss/video loss finite。

这阶段不关注性能。

### Stage 1: Adapter-Only Training

训练：

```text
WorldFeatureBank
ActionQueryEncoder
BridgeAdapter
ActionGenerator
```

冻结：

```text
Wan VAE
Text encoder
World Backbone
```

目的：

- 验证 pretrained world features 是否已经足够支持 action bridge。
- 降低训练不稳定来源。

### Stage 2: LoRA World Adaptation

训练：

```text
Adapter modules
ActionGenerator
World Backbone LoRA
```

LoRA 位置：

```text
self-attention q/k/v/o
cross-attention q/k/v/o
FFN projection
```

优先：

```text
中后层 LoRA，而不是全层 LoRA。
```

### Stage 3: Joint World-Action Training

训练：

```text
World Backbone selected layers or full backbone
Adapter
ActionGenerator
```

目标：

```text
L_action + lambda_world * L_world
```

这是完整 WAM-Adapter 的核心训练阶段。

### Stage 4: Deployment Fine-Tuning

针对具体机器人或仿真任务：

```text
降低 world loss
提高 action loss 权重
固定 action normalization
调小 exec_horizon
记录真实 closed-loop latency
```

## 9. 实验与 Ablation

必须做 ablation，否则很难证明“Adapter 思想”真的起作用。

### 9.1 主对照

```text
Baseline 1: final world feature + MLP / transformer action head
Baseline 2: final world feature + action diffusion
Baseline 3: Raw world features only
Baseline 4: ActionQuery only
Baseline 5: Raw + ActionQuery, no gate
Baseline 6: Raw + ActionQuery, gated
Baseline 7: FastWAM, if available
Baseline 8: LingBot-VA style unified model, if available
```

核心判断：

```text
gated Raw + ActionQuery > Raw only
gated Raw + ActionQuery > ActionQuery only
gated Raw + ActionQuery > ungated Raw + ActionQuery
```

### 9.2 Layer Ablation

```text
shallow: [3, 6]
middle:  [10, 15]
deep:    [24, 29]
mixed:   [6, 12, 18, 24, 29]
```

预期：

- middle Raw world features 对空间控制更有帮助。
- deep ActionQuery 对任务语义更有帮助。

### 9.3 Query Count Ablation

```text
N_q = 1, 8, 16, 32, 64, 128, 256
```

预期：

- 太少 query 不够表达 action-relevant state。
- 太多 query 冗余，可能干扰训练。
- 64 是合理起点。

### 9.4 Token Compression Ablation

```text
all tokens
frame_pool
query_pool K=16
query_pool K=64
query_pool K=128
topk_saliency
```

目标：

```text
找到 performance / memory / latency 的平衡。
```

### 9.5 Gate Diagnostics

必须记录：

```text
raw gate value per adapter layer
attention mass on raw world memory
attention mass on ActionQuery memory
attention mass on self action tokens
attention entropy
```

这些指标可以解释模型到底有没有按预期工作。

## 10. 评估指标

Offline：

```text
action L1
action MSE
flow matching loss
gripper accuracy
per-dimension error
temporal smoothness
```

Simulation：

```text
success rate
episode return
mean steps to success
failure mode
closed-loop latency
```

Deployment：

```text
control frequency
world cache build time
action denoise time
end-to-end latency
chunk stability
perturbation recovery
```

## 11. 推荐初始配置

```yaml
model:
  name: wam_adapter
  dtype: bf16

world:
  backbone: wan2.2_ti2v_5b
  checkpoint_path: Wan2.2-TI2V-5B
  train_mode: frozen_world
  selected_layers: [6, 12, 18, 24, 29]
  hidden_dim: 3072
  feature_mode: post_block
  predict_video: true
  gradient_checkpointing: true

world_memory:
  project_dim: 1024
  compression: query_pool
  tokens_per_layer: 64
  total_max_tokens: 320
  use_layer_embedding: true
  use_frame_embedding: true

action_query:
  num_queries: 64
  dim: 1024
  num_layers: 4
  num_heads: 16
  init: normal_0.02
  cross_attend_text: true
  cross_attend_proprio: true

bridge_adapter:
  dim: 1024
  num_layers: 16
  num_heads: 16
  head_dim: 64
  ffn_dim: 4096
  raw_gate_init: 0.0
  action_query_gate: none
  text_cross_attention: true
  dropout: 0.0

action:
  dim: 7
  horizon: 8
  generator: flow_matching
  scheduler_shift: 5.0
  num_train_timesteps: 1000
  inference_steps: 20

loss:
  lambda_action: 1.0
  lambda_world: 0.2
  lambda_query_div: 0.0005
  lambda_align: 0.0
```

## 12. 主要风险

### 12.1 显存和计算风险

Wan hidden dim 大，video token 多。

应对：

```text
selected layers
project to action dim
query pooling
bf16
gradient checkpointing
LoRA before full finetune
```

### 12.2 Raw feature 噪声风险

Raw world feature 可能包含大量动作无关信息。

应对：

```text
raw gate
layer-specific gate
token compression
gate diagnostics
ungated ablation
```

### 12.3 ActionQuery collapse

多个 query 学成同一个东西。

应对：

```text
query diversity loss
attention entropy logging
query count ablation
```

### 12.4 数据瓶颈

如果数据质量、动作归一化、embodiment mismatch 是主瓶颈，adapter 不一定提升。

应对：

```text
严格 normalizer
per-dataset/per-robot stats
clean task split
失败模式分析
```

### 12.5 贡献归因不清

如果只看到性能提升，可能是参数更多导致。

应对：

```text
parameter-matched baseline
Raw-only
ActionQuery-only
no-gate
final-layer-only
same action generator without bridge
```

## 13. 成品实现里必须有的能力

完整成品不只是能训练，还应该有：

- 可加载 Wan2.2 checkpoint。
- 可冻结 / LoRA / full finetune world backbone。
- 可配置 selected layers。
- 可配置 world memory compression。
- ActionQuery count 可配置。
- Bridge gates 可记录和可视化。
- action/video loss 都支持。
- action normalizer 随 checkpoint 保存。
- inference policy 独立于 trainer。
- 支持 world cache。
- 支持 receding-horizon action execution。
- 支持 ablation configs。
- 支持 resume training。
- 支持 offline eval 和 closed-loop eval。

## 14. 实现顺序

虽然目标是完整成品，但实现顺序应该降低不确定性：

```text
1. 建 wam_adapter 包和 config/dataclass。
2. 实现 ActionGenerator + BridgeAdapter，用 synthetic world memory 跑通。
3. 实现 WanWorldBackbone hidden-state extraction。
4. 实现 WorldFeatureBank projection + query pooling。
5. 实现 ActionQueryEncoder。
6. 接 action flow matching loss。
7. 接 video/world loss。
8. 写 trainer/checkpoint/normalizer。
9. 写 inference policy/world cache。
10. 写 ablation configs 和 diagnostics。
```

这不是 MVP 范围，而是完整系统的工程拆解。

## 15. 最终论文式表述

可以这样表述 WAM-Adapter：

> We propose WAM-Adapter, an adapter-native world-action model that explicitly bridges latent video world representations to action generation. A Wan-style world backbone learns multi-layer world dynamics features. Learnable ActionQuery tokens extract action-centric summaries from the world feature bank. A gated Bridge Adapter injects both Raw world features and ActionQuery features into a flow-matching action generator, enabling action-only inference while preserving world-model training benefits.

中文表述：

> 我们提出 WAM-Adapter，一种以 Adapter 为核心接口的世界-动作模型。模型用 Wan-style latent video backbone 学习多层世界动态表征，再通过 ActionQuery 和 gated Bridge Attention 将这些表征显式转译为动作生成条件。该设计保留了视频世界模型训练带来的动态理解能力，同时避免在推理时显式生成未来视频。

