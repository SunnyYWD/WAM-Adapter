# WAM-Adapter Technical Roadmap

## 0. Executive Summary

WAM-Adapter is not "FastWAM plus an adapter". It is an adapter-native World-Action Model (WAM): a model family in which a video world backbone learns latent world dynamics, and an explicit World-to-Action Adapter maps multi-layer world representations into an action generator.

The central hypothesis is:

> A video world model can learn rich world dynamics, but its hidden states are not automatically aligned with robot action generation. A dedicated adapter interface, built from multi-layer Raw world features, learnable ActionQuery tokens, and gated Bridge Attention, can convert world representations into action-friendly latent conditions more effectively than direct final-layer pooling or unstructured video-action token mixing.

This document defines the full model idea, architecture, training objective, inference path, implementation plan, and validation strategy. FastWAM, LingBot-VA, and VLA-Adapter are used as references, not as the model identity.

## 1. Project Positioning

### 1.1 What This Model Is

WAM-Adapter is a robot world-action model with four conceptual components:

```text
Observation / history / language / proprio
        |
        v
Latent Video World Backbone
        |
        v
Multi-layer World Feature Bank
        |
        v
ActionQuery + Bridge Adapter
        |
        v
Action Generator
```

The world backbone learns state and dynamics from video/observation data. The adapter is the action-facing interface. The action generator predicts an action chunk through diffusion or flow matching.

### 1.2 What This Model Is Not

WAM-Adapter is not:

- A small plugin added to FastWAM.
- A VLA model that only uses final hidden states for action prediction.
- A pure video generation model with an auxiliary action head.
- A policy model that ignores world-model training.

FastWAM is useful as an engineering and experimental reference because it already demonstrates that video co-training improves action learning. But WAM-Adapter should be implemented as its own model abstraction.

### 1.3 Core Contribution

The intended contribution is:

> A world-action architecture where the bridge from world representation to action is explicitly modeled using multi-layer world features, ActionQuery tokens, and gated Bridge Attention.

The contribution is not simply "more parameters". The important claim is that the interface between world representation and action matters.

## 2. Prior Art Lessons

### 2.1 From Wan2.2

Wan2.2 gives a strong latent video generation foundation:

- Video is compressed by Wan-VAE into spatio-temporal latents.
- Text is encoded by umT5.
- A Video DiT denoises latent video through flow matching.
- Intermediate DiT hidden states contain rich visual and temporal information.

For WAM-Adapter, Wan2.2 is useful as:

- The latent representation system.
- The world backbone initialization.
- The video/dynamics training objective.

### 2.2 From VLA-Adapter

VLA-Adapter provides the key bridge idea:

- Do not rely only on the final VLM hidden state.
- Middle-layer Raw visual-language features can be more useful for control than deepest features.
- ActionQuery features become more useful in deeper layers because they aggregate task-relevant information.
- Bridge Attention should combine action latents, Raw features, and ActionQuery features.
- Raw feature injection should be gated because it can contain irrelevant details.

The direct source-level pattern is:

```text
all_layers:
    raw/task tokens + action-query/action tokens -> multi_layer_hidden_states

action_head:
    action latent attends to:
        self tokens
        ActionQuery/action features
        Raw/task features with gate
```

For WAM-Adapter, the same idea is lifted from VLM-to-action into WAM-to-action:

```text
world hidden states + action-centric queries -> action denoising condition
```

### 2.3 From FastWAM

FastWAM provides a useful training lesson:

- Training with a video prediction objective is important.
- Test-time explicit future video rollout is not always necessary.
- Action diffusion can consume world information without generating full future video at inference.
- Caching video features can substantially reduce action inference cost.

For WAM-Adapter, FastWAM is a baseline and reference, not the architecture target.

### 2.4 From LingBot-VA

LingBot-VA is useful as a reference for:

- Unified video-action token sequences.
- Causal/window attention over interleaved video-action chunks.
- KV cache for asynchronous closed-loop inference.
- Training with noisy/clean video-action branches.

Its implementation suggests that a production WAM must care about streaming inference, cache lifecycle, and action chunk execution, not only offline loss.

## 3. Model Definition

### 3.1 Inputs

At time `t`, the model consumes:

```text
O_t      current observation image or video history
H_t      optional history frames
L        language instruction
P_t      optional proprioception
A_t^tau  noisy action chunk at diffusion/flow timestep tau
```

Recommended tensor conventions:

```text
video_rgb:      [B, 3, T_obs, H, W]
video_latent:   [B, C_v, T_z, H_z, W_z]
text_context:   [B, L_txt, D_txt]
text_mask:      [B, L_txt]
proprio:        [B, D_p] or [B, T_p, D_p]
action:         [B, H_a, D_a]
noisy_action:   [B, H_a, D_a]
```

Where:

- `T_obs` is the number of input observation frames.
- `T_z` is the latent temporal length after VAE compression.
- `H_a` is the action horizon.
- `D_a` is the action dimension.

### 3.2 Outputs

The primary output is a denoising target for an action chunk:

```text
pred_action_velocity: [B, H_a, D_a]
```

Depending on scheduler convention, this may represent:

- diffusion noise prediction,
- flow velocity,
- direct clean action prediction.

The default recommendation is flow matching velocity, because it aligns with Wan/FastWAM style training.

Optional outputs:

```text
pred_video_velocity:  [B, C_v, T_future_z, H_z, W_z]
world_features:       diagnostic only
adapter_stats:        gates, attention entropy, feature norms
```

## 4. Architecture

### 4.1 High-Level Architecture

```text
RGB/history -> Wan-VAE -> latent observation
language    -> text encoder -> text context
proprio     -> proprio encoder -> proprio token

latent observation + text/proprio
        -> World Backbone
        -> multi-layer world feature bank

learnable ActionQuery tokens
        -> query-world interaction
        -> action-centric world summaries

noisy action chunk
        -> action latent encoder
        -> Bridge Adapter
        -> action decoder
        -> action velocity
```

### 4.2 World Backbone

The world backbone should be a Wan-style latent video DiT, not a generic VLM.

Responsibilities:

- Encode current/historical observation latents.
- Model world state and dynamics.
- Produce hidden states from selected layers.
- Optionally predict future video latents during training.

Recommended first full implementation:

```text
base: Wan2.2 TI2V-5B DiT
vae: Wan2.2 VAE
text: umT5 context, initially frozen or precomputed
world hidden dim: 3072
selected layers: [6, 12, 18, 24, 29] for 30-layer backbone
```

Layer selection should be configurable:

```yaml
world_feature_layers: [6, 12, 18, 24, 29]
world_feature_mode: "post_block"
world_feature_detach: false
```

The model should support three backbone training modes:

```text
frozen_world:
    train adapter + action generator only

lora_world:
    train adapter + action generator + LoRA on world backbone

full_world:
    train full world backbone + adapter + action generator
```

The production target should support all three, even if experiments start with frozen or LoRA.

### 4.3 World Feature Bank

The world feature bank stores multi-layer features:

```text
F_world = {
    layer_id -> tokens [B, S_v, D_w]
}
```

Where `S_v` is the number of latent video tokens.

Directly feeding all tokens from all selected layers is expensive. The implementation should support multiple compression modes:

```text
none:
    use all world tokens

spatial_pool:
    average or attention-pool spatial tokens per latent frame

topk_saliency:
    select top-k tokens based on learned saliency score

query_pool:
    compress each layer through learned summary queries

frame_pool:
    keep per-frame summary tokens
```

Recommended default for full implementation:

```text
layer feature -> LayerFeatureProjector -> QueryPool -> world memory tokens
```

Shape:

```text
raw world tokens:       [B, S_v, D_w]
projected world tokens: [B, S_v, D_a_model]
pooled memory tokens:   [B, K_w, D_a_model]
```

Suggested defaults:

```text
D_w = 3072
D_a_model = 1024 or 1536
K_w = 64 per selected layer
selected layers = 5
total world memory = 320 tokens
```

### 4.4 ActionQuery Tokens

ActionQuery tokens are learnable tokens that extract action-relevant world state:

```text
Q_action: [N_q, D_a_model]
```

Recommended default:

```text
N_q = 64
D_a_model = 1024
init = zeros or normal(std=0.02)
```

There are two possible designs.

#### Design A: External ActionQuery Encoder

ActionQuery tokens do not enter the world backbone. They attend to the World Feature Bank after world features are produced:

```text
ActionQuery -> cross-attend World Feature Bank -> ActionQuery features
```

Pros:

- Does not perturb pretrained Wan backbone.
- Easier to cache.
- Easier to train with frozen world backbone.

Cons:

- ActionQuery does not influence world backbone representation.

This is the recommended initial full implementation.

#### Design B: In-Backbone ActionQuery Tokens

ActionQuery tokens are appended to the world token sequence at selected layers or from layer 0:

```text
[world tokens, action query tokens] -> world DiT blocks
```

Pros:

- ActionQuery can aggregate information during world modeling.
- Closer to VLA-Adapter's "query inside backbone" spirit.

Cons:

- Changes Wan token distribution.
- More invasive.
- Harder to preserve pretrained behavior.
- More complicated attention masks and cache.

This should be implemented as a second-stage option, not the default path.

### 4.5 Bridge Adapter

The Bridge Adapter is the central module.

It consumes:

```text
action latent tokens:       X_a^l  [B, H_a, D_a_model]
raw world memory:           R_l    [B, K_w, D_a_model]
action query memory:        Q_l    [B, N_q, D_a_model]
text/proprio condition:     C      optional
time embedding:             T_tau
```

It outputs:

```text
updated action tokens:      X_a^{l+1}
```

Recommended block:

```text
X = X + SelfAttention(Norm(X), time_mod)
X = X + BridgeAttention(Norm(X), RawWorld, ActionQuery, gates)
X = X + CrossAttention(Norm(X), text/proprio)
X = X + FFN(Norm(X), time_mod)
```

Bridge Attention:

```text
Q = Wq X

K_self, V_self = Wk_self X, Wv_self X
K_aq,   V_aq   = Wk_aq Q_action, Wv_aq Q_action
K_raw,  V_raw  = Wk_raw R_world, Wv_raw R_world

score = [
    Q K_self^T,
    alpha_aq  * Q K_aq^T,
    tanh(g_raw_l) * Q K_raw^T
]

out = softmax(score / sqrt(d)) [V_self, V_aq, V_raw]
```

Important gates:

```text
g_raw_layer:    learnable scalar or vector per adapter layer
g_aq_layer:     optional, default no gate or initialized high
g_text_layer:   optional for text/proprio cross-attention
```

The Raw world feature gate is critical. Raw world memory may contain details useful for video reconstruction but irrelevant or harmful for action.

### 4.6 Action Generator

The action generator should be diffusion or flow-matching based.

Input:

```text
noisy_action: [B, H_a, D_a]
timestep:     [B]
condition:    world memory + action query memory + text/proprio
```

Output:

```text
pred_action_velocity: [B, H_a, D_a]
```

Recommended implementation:

```text
ActionEncoder: Linear(D_a -> D_a_model)
ActionTimeEmbedding: sinusoidal + MLP
BridgeAdapterStack: N layers
ActionHead: LayerNorm + Linear(D_a_model -> D_a)
```

Recommended defaults:

```yaml
action_model_dim: 1024
action_num_layers: 16
action_num_heads: 16
action_head_dim: 64
action_ffn_dim: 4096
action_horizon: dataset dependent
```

Why not plain L1 regression:

- Flow/diffusion better matches WAM generative training.
- It handles multi-modal action distributions better.
- It aligns with FastWAM-style baselines.

However, the full implementation should include an optional deterministic L1 head for ablations.

## 5. Training Objectives

### 5.1 Action Flow Matching Loss

Let clean action be `a_0`, noise be `eps`, and timestep be `t`.

Example flow interpolation:

```text
a_t = (1 - t) * a_0 + t * eps
target_v = eps - a_0
```

Model:

```text
v_theta = ActionGenerator(a_t, t, WorldFeatures, ActionQuery, text, proprio)
```

Loss:

```text
L_action = MSE(v_theta, target_v)
```

With padding mask:

```text
L_action = masked_mean(MSE over [B, H_a, D_a])
```

### 5.2 World Video Loss

The world backbone should keep learning dynamics:

```text
L_world = MSE(pred_video_velocity, target_video_velocity)
```

This can be computed over:

- future video latents,
- full video latents,
- masked future region only,
- latent residual after conditioning frames.

Recommended default:

```text
condition on observation/history
predict future latent video velocity
```

### 5.3 Optional Auxiliary Losses

#### ActionQuery Diversity Loss

Avoid all query tokens collapsing:

```text
L_query_div = mean_offdiag(cosine_similarity(Q_i, Q_j)^2)
```

Use small weight only:

```text
lambda_query_div = 1e-4 to 1e-3
```

#### World-Action Alignment Loss

Optional contrastive or predictive alignment:

```text
pooled(ActionQuery features) -> predict action statistics
```

This is useful for diagnostics but should not dominate.

#### Latent State Consistency Loss

If using future latent video prediction:

```text
predicted future world summary should be consistent with encoded future observation summary
```

This can be added in later stages.

### 5.4 Full Loss

Recommended complete objective:

```text
L = lambda_action * L_action
  + lambda_world  * L_world
  + lambda_query  * L_query_div
  + lambda_align  * L_align
```

Suggested starting weights:

```yaml
lambda_action: 1.0
lambda_world: 0.2
lambda_query: 0.0005
lambda_align: 0.0
```

Training should support schedules:

```text
stage 1:
    lambda_world high enough to preserve world features

stage 2:
    lambda_action dominant

stage 3:
    task-specific fine-tuning with lower world loss
```

## 6. Inference Design

### 6.1 Action-Only Inference

At deployment, the model should not need to generate future video.

Inference flow:

```text
1. Encode current observation/history with VAE.
2. Run World Backbone once.
3. Build/cache World Feature Bank.
4. Run ActionQuery encoder over cached world memory.
5. Iteratively denoise action chunk.
6. Execute first N actions.
7. Recede horizon and re-query.
```

### 6.2 Cache Strategy

A production implementation should cache:

```text
world_features_by_layer
pooled_world_memory
action_query_memory
text_context
proprio token if static during chunk
```

Unlike FastWAM, WAM-Adapter does not have to cache raw video K/V in the same way. The adapter can cache compressed world memory instead:

```text
WorldFeatureCache:
    layer_ids: list[int]
    raw_or_pooled_memory: dict[layer_id, Tensor]
    action_query_memory: Tensor
    metadata:
        observation timestamp
        latent shape
        action horizon
        dtype
```

During action denoising, only action tokens change per timestep:

```text
for tau in schedule:
    action_tokens = ActionEncoder(noisy_action_tau)
    action_tokens = BridgeAdapter(action_tokens, cached_world_memory, cached_action_query_memory)
    pred_v = ActionHead(action_tokens)
    noisy_action = scheduler.step(pred_v)
```

### 6.3 Closed-Loop Execution

Recommended real robot loop:

```text
observe
build world cache
predict action chunk length H_a
execute first K actions
observe again
repeat
```

Where:

```text
K <= H_a
```

Use smaller `K` for reactive control and larger `K` for speed.

## 7. Full Implementation Plan

### 7.1 Recommended Package Layout

Add a new package instead of modifying `wan` in-place heavily:

```text
wam_adapter/
    __init__.py
    configs/
        model.py
        train.py
        datasets.py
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

This keeps Wan2.2 code available as upstream reference and reduces accidental breakage.

### 7.2 Model Class API

Main class:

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

Data containers:

```python
@dataclass
class WorldEncoding:
    feature_bank: dict[int, torch.Tensor]
    pooled_memory: dict[int, torch.Tensor]
    action_query_memory: torch.Tensor
    video_prediction_tokens: torch.Tensor | None
    cache: WorldFeatureCache | None
```

### 7.3 World Backbone Wrapper

The wrapper should expose:

```python
class WanWorldBackbone(nn.Module):
    def forward(
        self,
        latents,
        timestep,
        text_context,
        text_mask,
        return_layers: Sequence[int],
        predict_video: bool,
    ) -> WorldBackboneOutput:
        ...
```

Output:

```python
@dataclass
class WorldBackboneOutput:
    hidden_states: dict[int, torch.Tensor]
    final_tokens: torch.Tensor
    pred_video_velocity: torch.Tensor | None
    meta: dict
```

Implementation requirement:

- Add hooks or explicit returns inside Wan DiT blocks.
- Store post-block hidden states.
- Support gradient checkpointing.
- Support frozen/LoRA/full training modes.

### 7.4 World Feature Bank Module

Responsibilities:

- Select layers.
- Project world dim to action dim.
- Pool/compress tokens.
- Apply masks for valid observation tokens.
- Produce memory tensors for Bridge Adapter.

API:

```python
class WorldFeatureBank(nn.Module):
    def forward(
        self,
        hidden_states: dict[int, torch.Tensor],
        token_metadata: WorldTokenMetadata,
    ) -> WorldMemory:
        ...
```

Memory:

```python
@dataclass
class WorldMemory:
    raw_by_layer: dict[int, torch.Tensor]
    pooled_by_layer: dict[int, torch.Tensor]
    concat_memory: torch.Tensor
    layer_ids: list[int]
```

### 7.5 ActionQuery Encoder

API:

```python
class ActionQueryEncoder(nn.Module):
    def forward(
        self,
        world_memory: WorldMemory,
        text_context: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        proprio_token: torch.Tensor | None = None,
    ) -> ActionQueryMemory:
        ...
```

Recommended structure:

```text
learnable queries
    -> self-attn
    -> cross-attn world memory
    -> optional cross-attn text/proprio
    -> FFN
repeat N_q_layers
```

Output:

```text
query_by_layer: optional dict[layer_id -> [B, N_q, D]]
query_final: [B, N_q, D]
```

For Bridge Adapter, the easiest complete design is:

```text
use same final ActionQuery memory at all action layers
plus optional per-layer projected variants
```

### 7.6 Bridge Adapter Stack

API:

```python
class BridgeAdapterStack(nn.Module):
    def forward(
        self,
        action_tokens,
        action_timestep_emb,
        world_memory,
        action_query_memory,
        text_context=None,
        text_mask=None,
    ) -> torch.Tensor:
        ...
```

Each block:

```python
class BridgeAdapterBlock(nn.Module):
    def forward(self, x, raw_world, action_query, time_emb, text_context, text_mask):
        x = x + self.self_attn(...)
        x = x + self.bridge_attn(...)
        x = x + self.text_cross_attn(...)
        x = x + self.ffn(...)
        return x
```

The bridge block should log:

```text
raw_gate_value
attention mass on raw
attention mass on action_query
attention entropy
```

These diagnostics are important for proving the idea.

### 7.7 Action Generator

API:

```python
class ActionGenerator(nn.Module):
    def forward(
        self,
        noisy_action,
        timestep,
        world_memory,
        action_query_memory,
        text_context,
        text_mask,
    ) -> torch.Tensor:
        ...
```

Implementation:

```text
noisy_action -> Linear -> action tokens
timestep -> time embedding -> modulation
BridgeAdapterStack
LayerNorm + Linear -> action velocity
```

### 7.8 Scheduler

Implement a shared continuous flow scheduler:

```python
class ContinuousFlowScheduler:
    def sample_training_t(...)
    def add_noise(...)
    def training_target(...)
    def build_inference_schedule(...)
    def step(...)
```

Use one scheduler for actions and one for video, even if both share implementation.

## 8. Training Pipeline

### 8.1 Data Requirements

Each training sample should provide:

```text
video/history observations
language instruction
action chunk
proprio, optional
padding masks
normalization metadata
```

Batch:

```python
{
    "video": Tensor[B, 3, T, H, W],
    "action": Tensor[B, H_a, D_a],
    "prompt": list[str] or None,
    "context": Tensor[B, L_txt, D_txt],
    "context_mask": BoolTensor[B, L_txt],
    "proprio": Tensor[B, D_p] or Tensor[B, T, D_p],
    "action_is_pad": BoolTensor[B, H_a],
    "image_is_pad": BoolTensor[B, T],
}
```

### 8.2 Normalization

Action normalization is not optional.

Support:

```text
dataset-level mean/std
dataset-level q01/q99
per-embodiment statistics
gripper-specific handling
```

The normalizer must be saved with checkpoints.

### 8.3 Training Stages

#### Stage 0: Backbone Smoke Test

Goal:

- Verify Wan VAE encode/decode.
- Verify world backbone forward.
- Verify selected hidden states.
- Verify action generator shape.

No meaningful performance claim.

#### Stage 1: Adapter-Only Training

Train:

```text
WorldFeatureBank
ActionQueryEncoder
BridgeAdapterStack
ActionGenerator
```

Freeze:

```text
Wan VAE
Text encoder
World backbone
```

Purpose:

- Test whether existing world features can support action through adapter.
- Establish clean baseline with low risk.

#### Stage 2: LoRA World Adaptation

Train:

```text
Adapter modules
Action generator
LoRA on selected world backbone attention/FFN layers
```

Purpose:

- Adapt world features toward robot data without destroying pretrained dynamics.

#### Stage 3: Joint World-Action Training

Train:

```text
World backbone selected layers or full backbone
Adapter modules
Action generator
```

Loss:

```text
L_action + lambda_world * L_world
```

Purpose:

- Learn a truly task-adapted world-action representation.

#### Stage 4: Deployment Fine-Tuning

Train with:

```text
closed-loop data
robot-specific normalization
shorter action execution horizon
possibly lower world loss
```

### 8.4 Optimizer Groups

Use separate learning rates:

```yaml
world_backbone_lora_lr: 1.0e-5
adapter_lr: 1.0e-4
action_generator_lr: 1.0e-4
action_query_lr: 2.0e-4
proprio_encoder_lr: 1.0e-4
```

Weight decay:

```yaml
weight_decay: 0.01
no_decay:
  - bias
  - norm
  - gate
  - action_queries
```

### 8.5 Precision and Memory

Recommended:

```text
bf16 training
gradient checkpointing for world backbone
activation checkpointing for bridge blocks
selective feature layers
token pooling before bridge
FSDP or DeepSpeed ZeRO for full training
```

Avoid full all-layer all-token bridge unless running large multi-GPU training.

## 9. Evaluation and Ablation

### 9.1 Core Baselines

The model must be compared against:

```text
1. Deterministic action head from final world feature
2. Action diffusion with final world feature only
3. Raw world feature bridge without ActionQuery
4. ActionQuery only without Raw world feature
5. Raw + ActionQuery without gate
6. Raw + ActionQuery with gate
7. FastWAM baseline, if available
8. LingBot-VA style unified baseline, if available
```

The key claim is supported only if:

```text
gated Raw + ActionQuery bridge > Raw only
gated Raw + ActionQuery bridge > ActionQuery only
gated Raw + ActionQuery bridge > ungated full injection
```

### 9.2 Layer Ablation

Test:

```text
shallow only: [3, 6]
middle only: [10, 15]
deep only: [24, 29]
mixed: [6, 12, 18, 24, 29]
all selected dense: every 3 layers
```

Expected:

- Middle Raw features should help spatial/control tasks.
- Deep ActionQuery features should help instruction-conditioned tasks.

### 9.3 Token Compression Ablation

Test:

```text
all tokens
frame pooling
query pooling K=16
query pooling K=64
query pooling K=128
top-k saliency
```

The final model should choose the best accuracy/latency tradeoff.

### 9.4 ActionQuery Count Ablation

Test:

```text
N_q = 1, 8, 16, 32, 64, 128, 256
```

Expected:

- Too few queries underfit action-relevant state.
- Too many queries add redundancy and noise.
- 64 is a strong starting point from VLA-Adapter.

### 9.5 Gate Diagnostics

Log:

```text
raw gate per layer
attention mass to raw memory
attention mass to action query memory
attention mass to self action tokens
```

Expected:

- Raw gates should not all saturate immediately.
- Middle-layer raw gates may become stronger than shallow/deep raw gates.
- ActionQuery attention should carry substantial mass in deeper action layers.

### 9.6 Metrics

Offline:

```text
action L1
action MSE
diffusion denoising loss
gripper accuracy
per-dimension action error
temporal smoothness
```

Simulation:

```text
success rate
episode return
failure mode categories
mean steps to success
closed-loop latency
```

Deployment:

```text
control frequency
inference latency
action chunk stability
recovery after perturbation
```

## 10. Engineering Milestones

### Milestone 1: Clean Model Skeleton

Deliverables:

```text
wam_adapter package
config dataclasses
WanWorldBackbone wrapper
WorldFeatureBank
ActionQueryEncoder
BridgeAdapterStack
ActionGenerator
shape tests
```

Exit criteria:

```text
forward pass works with synthetic tensors
all major tensors have assertions
no dependency on FastWAM code
```

### Milestone 2: Wan Integration

Deliverables:

```text
VAE latent encode
text context path
world backbone hidden-state extraction
video loss path
checkpoint load from Wan2.2
```

Exit criteria:

```text
can run one train step on a tiny batch
hidden-state layers match config
video and action losses are finite
```

### Milestone 3: Adapter Training

Deliverables:

```text
action flow scheduler
action normalization
training loop
checkpoint save/load
adapter diagnostics
```

Exit criteria:

```text
adapter-only training overfits a tiny batch
loss decreases
inference denoising produces finite actions
```

### Milestone 4: Full Training

Deliverables:

```text
LoRA or selected-layer world tuning
distributed training
gradient checkpointing
mixed precision
evaluation scripts
```

Exit criteria:

```text
stable multi-GPU training
validation metrics logged
checkpoint resumes correctly
```

### Milestone 5: Ablation Suite

Deliverables:

```text
baseline configs
layer ablations
query count ablations
gate ablations
compression ablations
report scripts
```

Exit criteria:

```text
can answer whether adapter bridge is actually useful
```

### Milestone 6: Deployment Policy

Deliverables:

```text
policy wrapper
world cache
receding-horizon action execution
latency logging
normalizer loading
```

Exit criteria:

```text
closed-loop inference path is independent from training code
```

## 11. Concrete Config Proposal

### 11.1 Full Model Config

```yaml
model:
  name: wam_adapter
  dtype: bf16

world:
  backbone: wan2.2_ti2v_5b
  checkpoint_path: Wan2.2-TI2V-5B
  train_mode: frozen_world  # frozen_world | lora_world | full_world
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

### 11.2 Training Config

```yaml
train:
  batch_size_per_gpu: 1
  grad_accum_steps: 8
  max_steps: 100000
  precision: bf16
  optimizer: adamw
  adapter_lr: 1.0e-4
  action_query_lr: 2.0e-4
  world_lora_lr: 1.0e-5
  weight_decay: 0.01
  warmup_steps: 2000
  lr_schedule: cosine
  grad_clip: 1.0
  log_every: 20
  save_every: 2000
  eval_every: 2000
```

## 12. Key Implementation Risks

### 12.1 World Features May Be Too Expensive

Risk:

```text
Wan hidden dim and video token count are large.
```

Mitigation:

```text
selected layers only
projection to action dim
query pooling
bf16
activation checkpointing
```

### 12.2 Raw Features May Hurt Action

Risk:

```text
Video generation features contain visual details that do not matter for control.
```

Mitigation:

```text
learnable raw gate
layer-specific gates
attention diagnostics
ablation against ungated injection
```

### 12.3 ActionQuery Collapse

Risk:

```text
All query tokens learn similar summaries.
```

Mitigation:

```text
query diversity loss
attention entropy monitoring
query count ablation
```

### 12.4 Backbone Distribution Shift

Risk:

```text
Wan is trained for general video, robot data may differ.
```

Mitigation:

```text
stage-wise training
LoRA world adaptation
retain video loss
robot-domain video data
```

### 12.5 Adapter Improvement May Be Misattributed

Risk:

```text
Performance improves because of more parameters, not because of bridge design.
```

Mitigation:

```text
parameter-matched baselines
Raw-only baseline
ActionQuery-only baseline
ungated baseline
final-layer-only baseline
```

## 13. Research Claims to Validate

The final project should aim to validate these claims:

1. WAM hidden states contain action-relevant information beyond the final layer.
2. Middle-layer Raw world features are especially useful for spatial manipulation.
3. ActionQuery tokens produce better action-facing summaries than direct pooling.
4. Gated Raw injection is better than unconditional Raw injection.
5. Adapter-native WAM can preserve action-only inference without explicit future video rollout.
6. Video/world loss improves downstream action even when future video is not generated at inference.

## 14. Recommended First Full Build Order

Even though the target is a complete model, the implementation should be ordered to reduce ambiguity:

```text
1. Build WAMAdapter skeleton and tensor contracts.
2. Add ActionGenerator + BridgeAdapter with synthetic world memory.
3. Add WanWorldBackbone hidden-state extraction.
4. Add WorldFeatureBank projection and pooling.
5. Add ActionQueryEncoder.
6. Add action flow loss.
7. Add optional video loss.
8. Add training loop and checkpointing.
9. Add inference policy with world cache.
10. Add ablation configs and diagnostics.
```

This is an implementation order, not a reduced product scope.

## 15. Final Model Narrative

The final model can be described as:

> WAM-Adapter is an adapter-native world-action model that decouples world representation learning from action generation through an explicit bridge interface. A Wan-style latent video backbone learns multi-layer world dynamics representations. Learnable ActionQuery tokens extract action-centric summaries from these representations. A gated Bridge Adapter then injects both Raw world features and ActionQuery features into a flow-matching action generator. This design preserves the benefits of video world-model training while making the world-to-action interface explicit, controllable, and empirically testable.

The strongest paper-style contribution is not "we added an adapter", but:

> World-action models need a structured representation bridge. Multi-layer world features and action-centric queries play complementary roles, and gated bridge attention provides a controllable interface from dynamics representation to action generation.

