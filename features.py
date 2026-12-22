import torch
from torch import nn

SR = 16000
LEN = 32000
NAME = "facebook/wav2vec2-xls-r-300m"
LAYERS = (5, 10, 24)
ACTS = {"relu": nn.ReLU, "leaky": nn.LeakyReLU, "elu": nn.ELU}


class Extractor:
    def __init__(self):
        from transformers import Wav2Vec2Model

        self.model = Wav2Vec2Model.from_pretrained(NAME).to("cpu").eval()

    @torch.inference_mode()
    def __call__(self, x):
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
        hs = self.model(x, output_hidden_states=True).hidden_states
        return torch.stack([
            torch.cat([hs[i].float().mean(1), hs[i].float().std(1)], 1)
            for i in LAYERS
        ], 1)


def make_head(act="relu", drop=0.3, depth=1):
    layers, size = [], 2048
    for width in (256, 128)[:depth]:
        layers.extend([nn.Linear(size, width), ACTS[act](), nn.Dropout(drop)])
        size = width
    return nn.Sequential(*layers, nn.Linear(size, 2))
