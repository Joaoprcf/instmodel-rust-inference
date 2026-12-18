"""Run once per backend with the companion instmodel checkout on PYTHONPATH."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from instmodel import save_bundle, sequence
from instmodel.instruction_model import validate_instruction_model


def graph(backend):
    inp = backend.InputBuffer(2)
    embedded = backend.Embedding(4, 3, internal_input_index=1)(inp)
    norm = backend.LayerNorm(epsilon=1e-5)(embedded)
    model = backend.ModelGraph(inp, {"policy": norm, "value": backend.Dense(1)(norm)})
    x = np.array([[0, -0.5], [1, 0.5], [2, 1.5], [3, 2.5], [4, 3]], dtype=np.float32)
    y = model.predict(x, verbose=0)
    spec = model.create_instruction_model()
    spec["validation_data"] = dict(inputs=x.tolist(), expected_outputs=y.tolist())
    validate_instruction_model(spec)
    return spec


def stream(backend, continuous):
    features = None if continuous else sequence.SegmentFeatures((1,), openers=(2,), rows=4)
    cfg = sequence.TransformerConfig(
        vocab_size=3, width=4, heads=2, kv_heads=1, layers=1, loops=2, tied=False,
        output_size=2, max_positions=12, attention_window=3, features=features,
    )
    if backend == "torch":
        import torch
        from instmodel.sequence.torch import Transformer

        model = Transformer(cfg, seed=41, bf16=False)
        tensor = torch.as_tensor
    else:
        import tensorflow as tf
        from instmodel.sequence.tf import Transformer

        model = Transformer(cfg, seed=42, half=False)
        tensor = tf.constant

    spec = sequence.export_step_model(
        replace(cfg, max_positions=4), model.member_parameters(),
        continuous_input=continuous, output_names=["left", "right"] if continuous else None,
        rolling=True,
    )
    if continuous:
        x = np.random.default_rng(116).standard_normal((12, 3)).astype(np.float32)
        y = model.forward_features(tensor(x[None, None]))[0, 0]
    else:
        x = np.array([2, 1, 1, 0, 2, 1, 0, 1, 0, 1, 1, 2], dtype=np.int64)
        y = model(tensor(x[None, None]))[0, 0]
    expected = (y.detach() if backend == "torch" else y).numpy().tolist()
    if continuous:
        spec["validation_feature_sequences"] = [dict(features=x.tolist(), outputs=expected)]
    else:
        spec["validation_sequences"] = [dict(tokens=x.tolist(), logits=expected)]
    sequence.validate_sequence_model(spec, atol=2e-5)
    return spec


def generate(name):
    if name == "torch":
        import torch
        import instmodel.torch as backend

        torch.manual_seed(7)
    elif name == "tf":
        import tensorflow as tf
        import instmodel.tf as backend

        tf.keras.utils.set_random_seed(7)
    else:
        raise ValueError("choose torch or tf")
    models = dict(graph=graph(backend), features=stream(name, True), tokens=stream(name, False))
    save_bundle(Path(__file__).with_name(f"{name}.json"), models, metadata={"backend": name})


if __name__ == "__main__":
    generate(sys.argv[1])
