"""Use the published SWM environment classes, predictor and LeWM rollout on CPU."""
import importlib
import os
from pathlib import Path
import sys
import types

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def load_swm():
    # The PyPI package imports unrelated training and simulator stacks at startup.
    # Load its unchanged environment/model files without running the eager initializers.
    if 'stable_worldmodel' in sys.modules:
        return
    root = Path(sys.prefix) / 'benchmark_lib' / 'stable_worldmodel'
    if not (root / 'spaces.py').is_file():
        spec = importlib.util.find_spec('stable_worldmodel')
        if spec is None:
            raise RuntimeError('Install the Stable Worldmodel 0.1.1 wheel using the benchmark instructions')
        root = Path(spec.origin).parent
    os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
    for path in ['', 'envs', 'envs.pusht', 'envs.two_room', 'wm', 'wm.lewm']:
        name = 'stable_worldmodel' + ('.' + path if path else '')
        package = types.ModuleType(name)
        package.__path__ = [str(root.joinpath(*path.split('.')))]
        sys.modules[name] = package
    importlib.import_module('stable_worldmodel.utils')


def environment(task):
    load_swm()
    if task == 'tworoom':
        from stable_worldmodel.envs.two_room.env import TwoRoomEnv
        return TwoRoomEnv()
    from stable_worldmodel.envs.pusht.env import PushT
    return PushT()


class VisualEncoder(nn.Module):
    """Fixed-resolution HF ViT-Tiny. Inputs follow the LeWM evaluation transform."""
    def __init__(self, params):
        super().__init__()
        self.params = params
        self.layers = []
        for i in range(12):
            prefix = f'encoder.encoder.layer.{i}.'
            layer = {k[len(prefix):]: v for k, v in params.items() if k.startswith(prefix)}
            for suffix in ('weight', 'bias'):
                layer['qkv.'+suffix] = torch.cat([layer[f'attention.attention.{key}.{suffix}']
                                                 for key in ('query', 'key', 'value')])
            self.layers.append(layer)

    def forward(self, pixels, interpolate_pos_encoding=True):
        d = self.params
        def norm(x, p, key):
            return F.layer_norm(x, (192,), p[key+'.weight'], p[key+'.bias'], eps=1e-12)
        def dense(x, p, key):
            return F.linear(x, p[key+'.weight'], p[key+'.bias'])
        patches = F.conv2d(pixels, d['encoder.embeddings.patch_embeddings.projection.weight'],
                           d['encoder.embeddings.patch_embeddings.projection.bias'], stride=14)
        cls = d['encoder.embeddings.cls_token'].expand(len(pixels), -1, -1)
        x = torch.cat([cls, patches.flatten(2).transpose(1, 2)], dim=1)
        x = x + d['encoder.embeddings.position_embeddings']
        for p in self.layers:
            qkv = dense(norm(x, p, 'layernorm_before'), p, 'qkv')
            q, k, v = qkv.reshape(len(pixels), 257, 3, 3, 64).permute(2, 0, 3, 1, 4).unbind(0)
            attention = F.scaled_dot_product_attention(q, k, v)
            x = x + dense(attention.transpose(1, 2).reshape_as(x), p, 'attention.output.dense')
            x = x + dense(F.gelu(dense(norm(x, p, 'layernorm_after'), p, 'intermediate.dense')),
                          p, 'output.dense')
        return types.SimpleNamespace(last_hidden_state=norm(x, d, 'encoder.layernorm'))


def lewm(root, task):
    load_swm()
    from stable_worldmodel.wm.lewm.lewm import LeWM
    from stable_worldmodel.wm.lewm.module import Predictor, Embedder, MLP
    weights = torch.load(root / (task+'.pt'), weights_only=True, map_location='cpu')
    encoder = VisualEncoder({k: v for k, v in weights.items() if k.startswith('encoder.')})
    def projector():
        return MLP(input_dim=192, hidden_dim=2048, output_dim=192, norm_fn=nn.BatchNorm1d)
    model = LeWM(encoder,
                 Predictor(num_frames=3, depth=6, heads=16, mlp_dim=2048, input_dim=192,
                           hidden_dim=192, output_dim=192, dim_head=64, dropout=.1),
                 Embedder(input_dim=10, emb_dim=192), projector(), projector())
    model.load_state_dict({k: v for k, v in weights.items() if not k.startswith('encoder.')},
                          strict=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def encode(model, imgs):
    x = torch.from_numpy(np.ascontiguousarray(imgs))
    if x.shape[-1] == 3:
        x = x.permute(0, 3, 1, 2)
    x = x.float() / 255.
    x = (x - x.new_tensor([.485, .456, .406])[None,:,None,None]) / x.new_tensor(
        [.229, .224, .225])[None,:,None,None]
    if x.shape[-2:] != (224, 224):
        x = F.interpolate(x, (224,224), mode='bilinear', antialias=True)
    return model.projector(model.encoder(x).last_hidden_state[:,0])


def predict_official(model, z, actions):
    # The rollout API reuses the initial image embedding for all CEM iterations.
    n, samples, _, _ = actions.shape
    info = dict(emb=z[:,None,None].expand(-1,samples,1,-1),
                pixels=z.new_empty((n, samples, 1, 0)))
    return model.rollout(info, actions)['predicted_emb'][:, :, 1:]
