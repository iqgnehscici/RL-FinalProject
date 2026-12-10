"""Four-step Gaussian residual shifting in the dataset's LQ intensity scale."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Schedule:
    eta: tuple
    kappa: float

    def __post_init__(self):
        if len(self.eta) != 5 or self.eta[0] != 0.0:
            raise ValueError("A four-step schedule starts with eta[0] = 0.")
        if not all(a < b for a, b in zip(self.eta, self.eta[1:])) or self.eta[-1] > 1.0:
            raise ValueError("eta must be strictly increasing and at most 1.")
        if self.kappa <= 0:
            raise ValueError("kappa must be positive.")

    def forward_state(self, target, lq, step, noise):
        eta = target.new_tensor(self.eta)[step, None, None, None]
        return target.lerp(lq, eta) + self.kappa * eta.sqrt() * noise

    def initial(self, lq, noise):
        return lq + self.kappa * self.eta[-1] ** 0.5 * noise

    def reverse(self, noisy, predicted, t, noise, next_t=None):
        next_t = t - 1 if next_t is None else next_t
        if next_t == 0:
            return predicted
        current, previous = self.eta[t], self.eta[next_t]
        blend = (current - previous) / current
        sigma = self.kappa * (previous * blend) ** 0.5
        return noisy.lerp(predicted, blend) + sigma * noise


SCHEDULES = {
    "reference": Schedule((0, 0.02, 0.15, 0.50, 1), 0.10),
    "low_noise": Schedule((0, 0.02, 0.15, 0.50, 1), 0.05),
    "late_shift": Schedule((0, 0.04, 0.40, 0.75, 1), 0.10),
}


def sample(model, lq, schedule, noises, timesteps=(4, 3, 2, 1)):
    if not timesteps or any(t not in (1, 2, 3, 4) for t in timesteps):
        raise ValueError("Sampling steps must be in 1..4.")
    if tuple(sorted(set(timesteps), reverse=True)) != timesteps or timesteps[0] != 4:
        raise ValueError("Sampling steps must be strictly descending and start at 4.")
    state = schedule.initial(lq, noises[0])
    for t, next_t in zip(timesteps, (*timesteps[1:], 0)):
        step = torch.full((lq.shape[0],), t, dtype=torch.long, device=lq.device)
        predicted = model(state, lq, step)
        noise = None if next_t == 0 else noises[4 - t + 1]
        state = schedule.reverse(state, predicted, t, noise, next_t)
    return state
