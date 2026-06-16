from __future__ import annotations

import torch


class ContinuousFlowScheduler:
    def __init__(self, num_train_timesteps: int = 1000, shift: float = 5.0, eps: float = 1e-10):
        if num_train_timesteps <= 0:
            raise ValueError(f"num_train_timesteps must be positive, got {num_train_timesteps}")
        if shift <= 0:
            raise ValueError(f"shift must be positive, got {shift}")
        self.num_train_timesteps = int(num_train_timesteps)
        self.shift = float(shift)
        self.eps = float(eps)
        self._y_min, self._weight_norm = self._precompute_weight_stats()

    @staticmethod
    def _phi(u: torch.Tensor, shift: float) -> torch.Tensor:
        return shift * u / (1.0 + (shift - 1.0) * u)

    def _precompute_weight_stats(self) -> tuple[float, float]:
        steps = self.num_train_timesteps
        u = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)[:-1]
        t = self._phi(u, self.shift) * float(steps)
        y = torch.exp(-2.0 * ((t - steps / 2.0) / steps) ** 2)
        y_min = float(y.min().item())
        shifted = y - y_min
        return y_min, float(shifted.mean().item())

    def sample_training_t(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        u = torch.rand((batch_size,), device=device, dtype=torch.float32)
        return (self._phi(u, self.shift) * float(self.num_train_timesteps)).to(dtype=dtype)

    def training_weight(self, timestep: torch.Tensor) -> torch.Tensor:
        t = timestep.to(dtype=torch.float32)
        steps = float(self.num_train_timesteps)
        y = torch.exp(-2.0 * ((t - steps / 2.0) / steps) ** 2)
        return (y - self._y_min) / (self._weight_norm + self.eps)

    def add_noise(self, sample: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        sigma = (timestep / float(self.num_train_timesteps)).to(sample.device, dtype=sample.dtype)
        if sigma.ndim == 0:
            return (1.0 - sigma) * sample + sigma * noise
        return (1.0 - sigma.view(-1, *([1] * (sample.ndim - 1)))) * sample + sigma.view(
            -1, *([1] * (sample.ndim - 1))
        ) * noise

    @staticmethod
    def training_target(sample: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        del timestep
        return noise - sample

    def build_inference_schedule(
        self,
        num_inference_steps: int,
        device: torch.device,
        dtype: torch.dtype,
        shift_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if num_inference_steps <= 0:
            raise ValueError(f"num_inference_steps must be positive, got {num_inference_steps}")
        shift = self.shift if shift_override is None else float(shift_override)
        u = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device, dtype=torch.float32)
        sigma = self._phi(u, shift)
        timesteps = sigma[:-1] * float(self.num_train_timesteps)
        deltas = sigma[1:] - sigma[:-1]
        return timesteps.to(dtype=dtype), deltas.to(dtype=dtype)

    @staticmethod
    def step(model_output: torch.Tensor, delta: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        delta = delta.to(sample.device, dtype=sample.dtype)
        if delta.ndim == 0:
            return sample + model_output * delta
        return sample + model_output * delta.view(-1, *([1] * (sample.ndim - 1)))

