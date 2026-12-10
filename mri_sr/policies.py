"""Tabular Q, contextual ridge-UCB, and batched Double DQN for cached routes."""

from collections import defaultdict

import numpy as np
import torch
from torch import nn

from mri_sr.offline import DEPTH_OFFSETS, HORIZON, N_MODELS


class CascadeQ:
    def __init__(self, budget, seed):
        self.rng = np.random.default_rng(seed)
        self.budget, self.dual = budget, 0.0
        self.q = defaultdict(lambda: np.zeros(N_MODELS, dtype=np.float32))
        self.visits = defaultdict(lambda: np.zeros(N_MODELS, dtype=np.int32))

    def fit(self, cache, episodes):
        for episode, patch in enumerate(self.rng.integers(len(cache.mse), size=episodes)):
            prefix, spent, trace = 0, 0.0, []
            for depth, offset in enumerate(DEPTH_OFFSETS):
                node = offset + prefix
                state = cache.discrete(patch, node)
                if self.rng.random() < max(0.15, 1 - episode / max(episodes * 0.6, 1)):
                    action = int(self.rng.integers(N_MODELS))
                else:
                    action = int(self.q[state].argmax())
                charge = cache.charge(node, action)
                prefix = prefix * N_MODELS + action
                trace.append((state, action, charge))
                spent += charge
            target = cache.reward(patch, prefix)
            for state, action, charge in reversed(trace):
                self.visits[state][action] += 1
                alpha = self.visits[state][action] ** -0.65
                objective = target - self.dual * charge
                self.q[state][action] += alpha * (objective - self.q[state][action])
                target = self.q[state].max()
            self.dual = max(0.0, self.dual + 0.05 * (spent - self.budget) / (episode + 1) ** 0.55)
        return self

    def predict(self, cache):
        result = np.zeros(len(cache.mse), dtype=int)
        for patch in range(len(result)):
            prefix = 0
            for offset in DEPTH_OFFSETS:
                action = self.q[cache.discrete(patch, offset + prefix)].argmax()
                prefix = prefix * N_MODELS + action
            result[patch] = prefix
        return result


class BudgetedLinUCB:
    def __init__(self, orders, budget, seed):
        self.orders = np.asarray(orders)
        self.rng = np.random.default_rng(seed)
        self.budget, self.dual = budget, 0.0

    def fit(self, cache, episodes):
        features = cache.feature_matrix()
        _, columns = features.shape
        inv = np.repeat(np.eye(columns)[None], len(self.orders), axis=0)
        response = np.zeros((len(self.orders), columns))
        spend = cache.route_costs[self.orders]
        # Bound the reward using RL training data only, keeping the UCB exploration scale fixed.
        robust_max = np.quantile(cache.mse / cache.error_scale, 0.99)
        scale = max(float(robust_max), 1.0)
        for i, patch in enumerate(self.rng.integers(len(features), size=episodes)):
            x = features[patch]
            projections = inv @ x
            means = np.einsum("ij,ij->i", projections, response)
            scores = means + 0.34 * np.sqrt(projections @ x) - self.dual * spend
            arm = int(scores.argmax())
            reward = np.clip(1 + cache.reward(patch, self.orders[arm]) / scale, 0, 1)
            response[arm] += reward * x
            projection = projections[arm]
            inv[arm] -= np.outer(projection, projection) / (1 + x @ projection)
            self.dual = max(0.0, self.dual + 0.05 * (spend[arm] - self.budget) / (i + 1) ** 0.55)
        self.weights = np.einsum("ijk,ik->ij", inv, response)
        return self

    def predict(self, cache):
        values = cache.feature_matrix() @ self.weights.T
        return self.orders[(values - self.dual * cache.route_costs[self.orders]).argmax(axis=1)]


def q_network(inputs, actions=N_MODELS):
    return nn.Sequential(nn.Linear(inputs, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                         nn.Linear(64, actions))


class DoubleDQN:
    def __init__(self, budget, seed, device):
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.budget, self.dual = budget, 0.0
        self.online = q_network(15).to(device)
        self.target = q_network(15).to(device)
        self.target.load_state_dict(self.online.state_dict())

    def tensor(self, values, dtype=torch.float32):
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    def fit(self, cache, updates, batch=128):
        optimizer = torch.optim.AdamW(self.online.parameters(), lr=5e-4)
        num_patches = len(cache.mse)
        offsets = np.asarray(DEPTH_OFFSETS)
        dual_patches = self.rng.choice(num_patches, size=min(num_patches, 256), replace=False)
        for update in range(1, updates + 1):
            patch = self.rng.integers(num_patches, size=batch)
            depth = self.rng.integers(HORIZON, size=batch)
            prefix = self.rng.integers(N_MODELS ** depth)
            action = self.rng.integers(N_MODELS, size=batch)
            node = offsets[depth] + prefix
            route = prefix * N_MODELS + action
            done = depth == HORIZON - 1
            next_node = np.where(done, 0, offsets[np.minimum(depth + 1, HORIZON - 1)] + route)
            reward = np.where(done, cache.reward(patch, route), 0) - self.dual * cache.charge(node, action)
            active = self.tensor(cache.observations(patch, node))
            following = self.tensor(cache.observations(patch, next_node))
            chosen = self.tensor(action, torch.long)[:, None]
            with torch.no_grad():
                best_action = self.online(following).argmax(dim=1, keepdim=True)
                future = self.target(following).gather(1, best_action)[:, 0]
                target = self.tensor(reward) + self.tensor(~done) * future
            estimate = self.online(active).gather(1, chosen)[:, 0]
            loss = nn.functional.smooth_l1_loss(estimate, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.online.parameters(), 5)
            optimizer.step()
            if update % 100 == 0:
                self.target.load_state_dict(self.online.state_dict())
                chosen_cost = cache.route_costs[self.predict(cache, dual_patches)].mean()
                self.dual = max(0.0, self.dual + 0.05 * (chosen_cost - self.budget))
        return self

    @torch.inference_mode()
    def predict(self, cache, patches=None):
        if patches is None:
            patches = np.arange(len(cache.mse))
        routes = np.zeros(len(patches), dtype=int)
        for offset in DEPTH_OFFSETS:
            observations = self.tensor(cache.observations(patches, offset + routes))
            actions = self.online(observations).argmax(dim=1).cpu().numpy()
            routes = routes * N_MODELS + actions
        return routes
