"""Stock updates through the packed-backend factory on a reduced CPU host.

The fixture exercises all 80 native attention target sets and lifts its small
hidden states into the factory's 5120-wide response domain. It uses random FP32
weights. The qualified model still requires the complete frozen NVFP4 cache.
"""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from particle_sliders.inference import open_inference
from ripple_native import factory
from ripple_native.vendor.configuration_ricursive import RicursiveConfig
from ripple_native.vendor.modeling_ricursive import RicursiveDecoderLayer


class ReducedHost(nn.Module):
    def __init__(self):
        super().__init__()
        config = RicursiveConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=80,
                                 num_attention_heads=2, num_key_value_heads=1, head_dim=4,
                                 layer_types=["full_attention"] * 80)
        self.config = SimpleNamespace(hidden_size=5120, vocab_size=16)
        self.embedding = nn.Embedding(16, 8)
        self.layers = nn.ModuleList(RicursiveDecoderLayer(config, i) for i in range(80))
        self.output = nn.Linear(8, 5120, bias=False)

    def hidden(self, ids):
        value = self.embedding(torch.tensor([ids]))
        for layer in self.layers:
            value = layer(value)[0]
        return self.output(value)


@pytest.mark.parametrize("profile", [None, "anima-2b-v2"], ids=["joint2-default", "cycle28"])
def test_reduced_native_targets_stock_updates_and_replay(tmp_path, monkeypatch, profile):
    def load(_options):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(21)
            host = ReducedHost().eval().requires_grad_(False)
        return SimpleNamespace(model=host, device=torch.device("cpu"), hidden=host.hidden, close=lambda: None,
                               identity={"numerical_profile": "reduced-FP32-software-fixture"})

    monkeypatch.setattr(factory, "load_runtime", load)
    data = tmp_path / "train.json"
    data.write_text('[{"neutral_ids":[1,2],"positive_ids":[2,3]}, {"neutral_ids":[2,3],"positive_ids":[3,4]}]\n')
    local = dict(cache_dir=str(tmp_path), cache_manifest_sha256="1" * 64, device="cpu")
    cfg = factory.config("reduced-paired-ripple", **local, training_file=str(data),
                         teacher_cache=str(tmp_path / "teachers.pt"), steps=2,
                         **({} if profile is None else {"source_profile": profile}))
    expected = profile or "particle-joint2-r16-v1"
    from particle_sliders.response import response_backend
    from particle_sliders.execution.session_worker import deliver, export_policy, save_checkpoint
    from particle_sliders.export_v2 import verify_receipt

    with response_backend(cfg.backend).open_training(cfg) as session:
        native = session.game.backend
        assert len(native.slider.adapters) == 320 and native.network.particles.shape == (256, 4)
        assert session.game.signature["pg_version"] == "0.18.1"
        assert native.fresh_initialization["formulation"] == expected
        assert session.game.signature["formulation"]["formulation"] == expected
        if profile is None:
            assert len({id(a.net) for a in native.slider.adapters.values()}) == 1
        session.train(stop_after=1)
        full = session.checkpoint()
        session.train()
        trained = native.response(ids=[1, 2], strength=1.)
        off = native.response(ids=[1, 2], strength=0.)
        assert torch.isfinite(trained).all() and not torch.equal(trained, off)
        raw = session.export_inference(selection="raw")
        if profile is None:
            output = tmp_path / "delivered"
            output.mkdir()
            marker = save_checkpoint(session, output / "training.pt", export_policy(None, None),
                                     marker=output / "checkpoint.json")
            delivered = deliver(session, output, marker, selection="raw", export_format="v2",
                                extra_files=("training.pt", "checkpoint.json"))
            assert export_policy(None, output / "training.pt") == marker["export_policy"]
            assert verify_receipt(delivered)["training_sha256"] == marker["sha256"]
            assert torch.equal(native.response(ids=[1, 2]), trained)
    with factory.open_training(cfg, resume=full) as resumed:
        resumed.train()
        assert torch.equal(trained, resumed.game.backend.response(ids=[1, 2], strength=1.))
    with open_inference(raw, backend=factory.INFERENCE, options=local, operation="response") as restored:
        assert torch.equal(restored.response(ids=[1, 2]), trained)
        assert torch.equal(restored.response(ids=[1, 2], strength=0.), off)
    if profile is None:
        with open_inference(delivered, backend=factory.INFERENCE, options=local, operation="response") as restored:
            assert torch.equal(restored.response(ids=[1, 2], strength=0.), off)
            assert not torch.equal(restored.response(ids=[1, 2]), off)
