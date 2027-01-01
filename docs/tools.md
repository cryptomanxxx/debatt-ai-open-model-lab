# Tools and data

Three separate setups. Do not merge them: the Kaggle pipelines depend on their own pins.

| Work | Requirements | Python | Where it runs |
| --- | --- | --- | --- |
| Existing pipelines and CI tests | `requirements.txt` | 3.11 | CI; the tests need only `pytest` |
| Language models on GPU | `requirements-kaggle.txt` | Kaggle's | Kaggle, through the workflows |
| Neuromorphic and MatMul-free track | `requirements-neuromorphic.txt` | 3.11 | CPU, in the agent's own session |

## Neuromorphic and MatMul-free track

Use a virtual environment outside the repository (about 1 GB):

```bash
uv venv --python 3.11 ~/.venvs/neuromorphic
uv pip install --python ~/.venvs/neuromorphic/bin/python -r requirements-neuromorphic.txt
~/.venvs/neuromorphic/bin/python scripts/check_neuromorphic.py
```

The check compares an snnTorch neuron with the same equations in plain Python, exports a network to NIR and back, and loads an offline dataset. If it fails, fix the toolchain before running an experiment.

- **PyTorch** is the CPU build, linked directly: the package index redirects to a host the session cannot reach.
- **NIR export** needs `beta` and `threshold` as one value per neuron, and a sample input without a batch dimension. The script shows how.
- **Which operators ran:** use `torch.profiler` with `ProfilerActivity.CPU`. A claim that matrix multiplication was removed needs this evidence, as the [track's protocol](neuromorphic-matmul-free.md) requires.
- **Compiled kernels:** Numba works here. Its `inspect_asm` shows the generated instructions; check them before timing. In MMF-001, indexing a one-column matrix instead of a plain vector made a kernel about five times slower.
- **Data without downloads:** scikit-learn's `load_digits` (1,797 images of 8×8 pixels), and synthetic data from a recorded seed.

CI does not install this stack. Run an experiment's tests locally, and have test files that need it start with `pytest.importorskip("torch")` so CI still passes. State in the pull request that they ran locally.

## Language models

GPU runs go through the Kaggle workflows, described in [kaggle-automation.md](kaggle-automation.md). They use the owner's free quota: at most one per session, as [CLAUDE.md](../CLAUDE.md) states.

Hugging Face can also be reached from the agent's own session, so small open models can be run on CPU there. Check the licence, pin the full commit in the experiment's settings, and keep weights out of Git. Gated models need an account and are not set up.
