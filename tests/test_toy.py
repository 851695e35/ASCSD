import sys
from copy import deepcopy

import numpy as np
import pytest
import torch

from toy.dataset import Ring16GMM
from toy.model import StudentGenerator
from toy.sample import generate
from toy.train import main, replay_paper_stream


@pytest.mark.parametrize("groups", [2, 4, 8, 16])
def test_sweep(tmp_path, monkeypatch, groups):
    dataset = Ring16GMM(K=groups)
    np.testing.assert_array_equal(dataset.label_map, np.arange(16) // (16 // groups))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "toy.train",
            "--groups",
            str(groups),
            "--steps",
            "2",
            "--teacher-steps",
            "2",
            "--batch",
            "16",
            "--device",
            "cpu",
            "--output",
            str(tmp_path),
        ],
    )
    main()
    folder = tmp_path / f"g{groups}"
    for name in ("teacher", "ca", "ca_ta_k1", "ca_ta_k2", "ca_ta_k4", "ca_dm"):
        checkpoint = folder / f"{name}.pt"
        x, c = generate(checkpoint, 32, 42, "cpu")
        assert x.shape == (32, 2) and np.isfinite(x).all()
        np.testing.assert_array_equal(c, np.arange(32) % groups)
    x, c = generate(folder / "ca_dm.pt", 4, 42, "cpu", label=0)
    assert (c == 0).all()
    with pytest.raises(ValueError):
        generate(folder / "teacher.pt", 1, 0, "cpu", label=groups)


@pytest.mark.parametrize("method,step", [("ca", 1), ("ca", 128), ("ca_dm", 512)])
def test_paper_stream(method, step):
    """The original runner consumed training randomness between updates."""
    torch.manual_seed(0)
    student = StudentGenerator(num_classes=4)
    reference = deepcopy(student)
    ring = Ring16GMM(K=4)
    z, labels = torch.randn(16, 2), torch.arange(16) % 4
    before = torch.get_rng_state()
    with torch.no_grad():
        if method == "ca":
            reference(z, labels)
            torch.randn(len(z))
            torch.randn(len(z), 2)
        if step == (128 if method == "ca" else 512):
            reference.eval()(
                torch.randn(2048, 2), torch.arange(4).repeat_interleave(512)
            )
            ring.sample(2048)
            ring.sample(2048)
    expected = torch.get_rng_state()
    torch.set_rng_state(before)
    replay_paper_stream(student, method, z, labels, step)
    assert torch.equal(expected, torch.get_rng_state())
    for p, q in zip(student.parameters(), reference.parameters()):
        assert torch.equal(p, q)
