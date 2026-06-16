import torch
import numpy as np

from wan.modules.model import WanModel
from wan.wam_adapter.data import CachedEpisodeDataset
from wan.wam_adapter.action_generator import ActionGenerator
from wan.wam_adapter.action_query import ActionQueryEncoder
from wan.wam_adapter.lora import LoRALinear, inject_lora_into_wan
from wan.wam_adapter.normalization import ActionNormalizer
from wan.wam_adapter.train import _convert_state_for_lora_transfer
from wan.wam_adapter.world_feature_bank import WorldFeatureBank


def test_wam_adapter_shapes():
    batch, seq, world_dim, dim = 2, 20, 3072, 1024
    hidden = {
        1: torch.randn(batch, seq, world_dim),
        2: torch.randn(batch, seq, world_dim),
    }
    feature_bank = WorldFeatureBank((1, 2), world_dim=world_dim, memory_dim=dim, tokens_per_layer=4)
    world_memory = feature_bank(hidden, seq_lens=torch.tensor([20, 17]))
    assert world_memory.memory.shape == (batch, 8, dim)

    action_query = ActionQueryEncoder(num_queries=8, dim=dim, num_layers=1, num_heads=8, ffn_dim=2048)
    text = torch.randn(batch, 5, dim)
    text_mask = torch.ones(batch, 5, dtype=torch.bool)
    action_query_memory = action_query(world_memory.memory, text, text_mask).memory
    assert action_query_memory.shape == (batch, 8, dim)

    generator = ActionGenerator(action_dim=7, horizon=8, dim=dim, num_layers=2, num_heads=8, ffn_dim=2048)
    out = generator(torch.randn(batch, 8, 7), torch.ones(batch), world_memory.memory, action_query_memory, text, text_mask)
    assert out.shape == (batch, 8, 7)


def test_action_normalizer_round_trip():
    normalizer = ActionNormalizer(q01=torch.zeros(7), q99=torch.ones(7))
    action = torch.rand(2, 8, 7)
    restored = normalizer.unnormalize(normalizer.normalize(action))
    assert torch.allclose(action, restored, atol=2e-6)


def test_lora_injection():
    model = WanModel(
        model_type="ti2v",
        in_dim=48,
        out_dim=48,
        dim=32,
        ffn_dim=64,
        freq_dim=16,
        text_dim=64,
        num_heads=4,
        num_layers=3,
    )
    report = inject_lora_into_wan(model, (1,), rank=2, alpha=4)
    assert report.replaced == 6
    assert isinstance(model.blocks[1].self_attn.q, LoRALinear)


def test_cached_dataset_history_window(tmp_path):
    image = np.zeros((12, 8, 8, 3), dtype=np.uint8)
    wrist = np.zeros((12, 8, 8, 3), dtype=np.uint8)
    for t in range(12):
        image[t, :, :, :] = t
        wrist[t, :, :, :] = t + 20
    action = np.arange(12 * 7, dtype=np.float32).reshape(12, 7)
    state = np.arange(12 * 8, dtype=np.float32).reshape(12, 8)
    np.savez(tmp_path / "episode_000000.npz", image=image, wrist_image=wrist, action=action, state=state, prompt="test")

    dataset = CachedEpisodeDataset(
        tmp_path,
        horizon=3,
        video_frames=4,
        image_size=(8, 16),
        random_window=False,
        window_mode="history",
    )
    item = dataset[0]
    assert item["video"].shape == (3, 4, 8, 16)
    assert item["action"].shape == (3, 7)
    assert item["start_index"] == 0
    assert torch.equal(item["action"], torch.as_tensor(action[:3]))
    assert torch.equal(item["proprio"], torch.as_tensor(state[0]))


def test_lora_transfer_maps_raw_linear_to_base():
    source = {
        "wan_model.blocks.1.self_attn.q.weight": torch.randn(4, 4),
        "wan_model.blocks.1.self_attn.q.bias": torch.randn(4),
        "action_generator.head.weight": torch.randn(7, 8),
    }
    target = {
        "wan_model.blocks.1.self_attn.q.base.weight": torch.empty(4, 4),
        "wan_model.blocks.1.self_attn.q.base.bias": torch.empty(4),
        "wan_model.blocks.1.self_attn.q.lora_a.weight": torch.empty(2, 4),
        "wan_model.blocks.1.self_attn.q.lora_b.weight": torch.empty(4, 2),
        "action_generator.head.weight": torch.empty(7, 8),
    }
    converted, missing, unexpected = _convert_state_for_lora_transfer(source, target)
    assert torch.equal(converted["wan_model.blocks.1.self_attn.q.base.weight"], source["wan_model.blocks.1.self_attn.q.weight"])
    assert torch.equal(converted["wan_model.blocks.1.self_attn.q.base.bias"], source["wan_model.blocks.1.self_attn.q.bias"])
    assert torch.equal(converted["action_generator.head.weight"], source["action_generator.head.weight"])
    assert sorted(missing) == [
        "wan_model.blocks.1.self_attn.q.lora_a.weight",
        "wan_model.blocks.1.self_attn.q.lora_b.weight",
    ]
    assert unexpected == []
