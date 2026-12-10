"""Budgeted transitions backed by the cache of all 256 diffusion routes."""

import numpy as np

from mri_sr.routes import DEPTH_OFFSETS, HORIZON, N_MODELS, ROUTES


TURN_COUNT = len(ROUTES)
PREFIX_COUNT = DEPTH_OFFSETS[-1] + N_MODELS ** (HORIZON - 1)
PREFIX_MODELS = np.zeros((PREFIX_COUNT, N_MODELS), dtype=np.float32)
PREFIX_STEP = np.zeros((PREFIX_COUNT, HORIZON), dtype=np.float32)
PREFIX_SWITCHES = np.zeros(PREFIX_COUNT, dtype=np.int8)
TRANSITION_SWITCH = np.zeros((PREFIX_COUNT, N_MODELS), dtype=np.float32)
for depth, offset in enumerate(DEPTH_OFFSETS):
    width = N_MODELS**depth
    PREFIX_STEP[offset:offset + width, depth] = 1
    if depth == 0:
        continue
    prefixes = ROUTES[::N_MODELS ** (HORIZON - depth), :depth]
    indices = offset + np.arange(width)
    PREFIX_MODELS[indices, prefixes[:, -1]] = 1
    PREFIX_SWITCHES[indices] = (prefixes[:, 1:] != prefixes[:, :-1]).sum(axis=1)
    TRANSITION_SWITCH[indices] = 1 - PREFIX_MODELS[indices]


def order_cost(routes, c):
    routes = np.asarray(routes)
    return routes.shape[-1] + c * (routes[..., 1:] != routes[..., :-1]).sum(axis=-1)


class OfflineRoutes:
    """Comparable features and rewards for training and held-out patches."""

    def __init__(self, data, c, reference=None):
        self.c = c
        self.keys = data["keys"]
        self.mse = data["mse"]
        self.lq_mse = data["lq_mse"]
        self.error_scale = float(self.lq_mse.mean()) if reference is None else reference.error_scale
        self.features = data["features"].astype(np.float32)
        self.obs = data["obs"].astype(np.float32)
        self.route_costs = order_cost(ROUTES, c)
        if reference is None:
            self.feature_center, self.feature_scale = self.features.mean(0), self.features.std(0)
            self.obs_scale = self.obs.std(axis=(0, 1))
            self.bin_edges = np.quantile(self.features[:, [2, 3]], [0.33, 0.67], axis=0)
            self.obs_edges = np.quantile(self.obs[:, 1:], [0.33, 0.67], axis=(0, 1))
        else:
            self.feature_center, self.feature_scale = reference.feature_center, reference.feature_scale
            self.obs_scale = reference.obs_scale
            self.bin_edges, self.obs_edges = reference.bin_edges, reference.obs_edges

    def observations(self, patch, node):
        features = (self.features[patch] - self.feature_center) / np.maximum(self.feature_scale, 1e-8)
        depth = PREFIX_STEP[node].argmax(axis=-1)
        spent = (depth + self.c * PREFIX_SWITCHES[node]) / (HORIZON + 3 * self.c)
        errors = self.obs[patch, node] / np.maximum(self.obs_scale, 1e-8)
        return np.concatenate((
            features, PREFIX_STEP[node], PREFIX_MODELS[node],
            np.asarray(spent, dtype=np.float32)[..., None], errors,
        ), axis=-1)

    def discrete(self, patch, node):
        context = (self.features[patch, 2:] > self.bin_edges).sum(axis=0)
        progress = (self.obs[patch, node] > self.obs_edges).sum(axis=0)
        location = int(PREFIX_MODELS[node].argmax()) if node else N_MODELS
        return (
            int(PREFIX_STEP[node].argmax()), location, int(PREFIX_SWITCHES[node]),
            int(context[0] * 3 + context[1]), int(progress[0] * 3 + progress[1]),
        )

    def reward(self, patch, route):
        return -self.mse[patch, route] / self.error_scale

    def charge(self, node, action):
        return 1 + self.c * TRANSITION_SWITCH[node, action]

    def outcomes(self, orders):
        idx = np.arange(len(orders))
        return self.mse[idx, orders], self.route_costs[orders]

    def feature_matrix(self):
        centered = (self.features - self.feature_center) / np.maximum(self.feature_scale, 1e-8)
        return np.column_stack((np.ones(len(centered), dtype=np.float32), centered))
