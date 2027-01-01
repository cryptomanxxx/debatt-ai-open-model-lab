# Neuromorphic AI & MatMul-Free Computing

Status: primary research track, effective upon owner approval and merge. SNN-001 and MMF-001 have been run; MMF-002 is open. No hardware access or agent activation is implied.

## Research question

Can open AI models reduce reliance on dense floating-point matrix multiplication and preserve useful task quality while reducing computational work, memory traffic or resource requirements? Investigate this on ordinary CPU/GPU infrastructure before considering specialized silicon. Lower energy consumption and lower infrastructure cost are hypotheses, not established outcomes of this lab.

This is a parallel track to the [Debatt-AI model 1.0 evaluation plan](evaluation-plan.md), not a replacement for it. The existing editor, language-model evaluation, training and frozen test-set rules remain in force.

## Scope

- **Neuromorphic AI:** spiking neural networks (SNNs), temporal and recurrent dynamics, event-driven computation, sparse activation, learning methods and encoding/decoding overhead.
- **MatMul-free and MatMul-reduced AI:** ternary/binary weight layers, add/subtract/skip accumulation, element-wise recurrent token mixers, sparse or alternative attention and small language models.
- **Hybrid models:** combine conventional and alternative components, including ANN-to-SNN conversion, distillation and incremental replacement of expensive operators.
- **Hardware/software co-design:** use measured algorithmic properties to identify candidates for future neuromorphic, digital or photonic accelerators. No physical implementation is assumed.

These areas overlap but are not interchangeable. An SNN can still use dense matrix operations in its simulator, and a MatMul-free model need not spike. The term MatMul-free must always specify the scope (e.g. forward inference in selected layers); audit the training path, embeddings, projections, normalization, decoding and output head separately. Quantized weights alone do not prove that the executed backend avoids matrix multiplication. Element-wise multiplication is not matrix multiplication.

## Research progression

| Stage | Question and deliverable |
| --- | --- |
| 1 — Software landscape | Select a supported open simulator and benchmark toolkit; check license, dependencies, CPU support, reference examples and version pinning. Reproduce a small reference example. |
| 2 — SNN baseline | Compare a small SNN with a conventional ANN on the same public or synthetic task; characterize accuracy versus time steps and spike activity. |
| 3 — MatMul-free primitives | Verify that ternary-weight add/subtract/skip evaluation agrees with a dense reference; profile actual backend operators. Compare recurrent mixers with a dense baseline. |
| 4 — Controlled comparisons | Vary sparsity, precision, model size and sequence length. Test quality/cost trade-offs and ablations, report negative and inconclusive results. |
| 5 — Hybrid models | Compare ANN/SNN hybrids, distillation or selective layer replacement with the same task and training budget. |
| 6 — Language models | Reproduce an accessible small MatMul-free language-model component or reference model; progress to compact language-model experiments only when compute and data permit. Measure perplexity with the same tokenizer and held-out corpus or report comparable bits per byte when tokenizers differ. |
| 7 — Co-design | Export supported SNN graphs via NIR and validate numerical/temporal agreement across backends where feasible. Explore hardware mapping and energy scenarios, with explicit model assumptions and no unmeasured hardware claims. |

Each stage is a backlog, not a required sequence of runs in one session. Advance one narrow experiment per autonomous session as required by [CLAUDE.md](../CLAUDE.md).

## Suggested software

Use the [Open Neuromorphic Software Guide](https://open-neuromorphic.org/neuromorphic-computing/software/) as the discovery point. Initial candidates:

| Priority | Tool | Intended purpose |
| --- | --- | --- |
| First | [snnTorch](https://open-neuromorphic.org/neuromorphic-computing/software/snn-frameworks/snntorch/) | Small PyTorch-based SNN simulations and surrogate-gradient training |
| First | [NeuroBench](https://open-neuromorphic.org/neuromorphic-computing/software/benchmarks/neurobench/) | Standardized algorithm metrics and, only with real deployed hardware, system-level benchmarking |
| First | [NIR](https://open-neuromorphic.org/neuromorphic-computing/software/data-tools/neuromorphic-intermediate-representation/) | Graph exchange and cross-backend numerical/temporal validation |
| Later, as justified | Norse, Lava, Brian/Brian2, Nengo, GeNN, NEST | Alternative SNN frameworks, simulators and potential hardware-oriented backends |
| MatMul-free reference | [Scalable MatMul-free Language Modeling (preprint)](https://arxiv.org/abs/2406.02528) | Reference architecture and upstream implementation linked by the authors |

Choose tools for the question rather than installing the entire catalog. Verify exact upstream revision, license, documented compatibility, and data rights before importing or running code. Pin experiment dependencies independently; do not upgrade the existing model lab pipelines just to add an exploratory simulator.

## First suggested experiments

1. **SNN-001: CPU ANN versus SNN pilot.** Status: done 2026-12-28, hypothesis not supported ([report](../experiments/2026-12-28-snn-001-ann-vs-snn/README.md)). Build a deterministic, small, public or synthetic temporal classification task with separate train/validation/test data. Compare a dense ANN baseline and a leaky integrate-and-fire network with matched input/output information and a comparable parameter or training budget. Sweep a short, preregistered set of time-step counts; measure held-out accuracy, spike activity, dense versus effective synaptic operations, memory and CPU runtime. Hypothesis: a sparse SNN may reduce effective operations at comparable accuracy. Predeclare a task-specific acceptable quality margin before inspecting test results (for example 2 percentage points of accuracy); an inconclusive interval is not evidence of equivalence.
2. **MMF-001: Ternary accumulation verification.** Status: done 2027-01-01, exactness confirmed but slower than a dense float product at one third zeros ([report](../experiments/2027-01-01-mmf-001-ternary-accumulation/README.md)). Compare an integer-valued dense reference with signed additions and zero-skipping on small fixed and seeded test vectors. Require exact agreement within declared numeric bounds; test zero, positive and negative weights and documented shape constraints. Count additions/subtractions and skipped weights separately from the dense reference MAC count. Then profile the software implementation; operation counts alone do not demonstrate faster runtime or lower energy.
3. **MMF-002: Bit-packed ternary product.** Status: open. Store ternary weights as two bits and evaluate the product with bitwise operations and bit counts or masked additions. Verify exactness as in MMF-001, then compare runtime and weight storage with a dense 8-bit integer product and a dense float product. Inspect the generated machine code of every kernel before timing it.

Start with whichever feasible experiment can be completed in one session; no external credentials, paid compute or dedicated neuromorphic hardware are needed for these initial tasks. Commit a runnable script, focused tests and a report only after the actual run; do not prefill a result.

## Measurement protocol

- Before execution, record question, hypothesis, baseline, success criterion, quality margin if relevant, data split, seeds, training/inference settings, and resource cap. Tune only on training/validation, never on a frozen test set.
- Keep tasks, inputs, output quality targets and evaluation splits fixed across comparators. Report parameter count, precision, training budget, preprocessing/encoding, context length, batch size, time steps, optimizer, relevant backend settings and any unavoidable differences. Include a strong conventional baseline and simple sanity checks.
- Report task quality (accuracy/loss or applicable language metrics), model and peak runtime memory, actual latency/throughput and training time, ideally over multiple seeds and repeated timed runs. Separate initialization, warm-up, data transfer and steady-state timing; record timing dispersion and synchronization where appropriate.
- Report dense MACs, effective synaptic accumulations/MACs, state updates, element-wise operations, spike rates and other relevant operator costs as distinct metrics. Account for all simulated time steps, encoders/decoders, readout and memory traffic where available. Do not equate an addition, MAC and spike with identical work or energy.
- Inspect executed operators or profiler traces for claims about matrix-multiplication removal; explicitly list what remains and whether measurement covers training or inference.
- Use uncertainty estimates and clearly bounded interpretations. A failure to detect a quality difference is not proof of no degradation.
- Distinguish algorithmic operation counts, actual CPU/GPU timings, modeled energy and measured physical energy. Modeled energy must disclose coefficients, sources, hardware assumptions, system boundary and uncertainty; it is not measured joules. Only claim target-chip energy/latency when backed by actual hardware measurements under documented workload and measurement protocol.
- Follow the repository's existing [evidence rules](../CLAUDE.md): hypotheses are not results, measured results require a completed traceable run. For CPU-only or synthetic experiments without a model revision or workflow run, explicitly mark that field not applicable and record the source commit, exact command, environment and seeds; label any projected values as estimates, not physical measurements.

## Resources and governance

- Zero incremental cost: ordinary CPU simulation first, free GPU quota only when justified and available. Use the existing free infrastructure and comply with its limits; no paid rentals, hardware purchases or new paid services without explicit owner approval.
- Keep CI lightweight and CPU-only. Do not install heavyweight simulator/GPU stacks in default CI. Any workflow or agent-rule change remains subject to owner approval.
- Follow the experiment layout and PR/review process in [CLAUDE.md](../CLAUDE.md). Use English and keep credentials, private data, large weights and raw sensitive logs out of the public repository. Existing frozen evaluation data, export rules and release criteria remain unchanged.
- Potential collaboration: Open Mathematics Lab (alternative operators), Open Photonic Lab (mapping workloads and identifying useful optical operations), and Open Energy System Lab (system-level modeling). Exchange public, documented evidence; this creates no authority to alter other repositories or publish elsewhere.

## Starting literature and resources

- [Open Neuromorphic — Software Guide](https://open-neuromorphic.org/neuromorphic-computing/software/).
- [Yik et al. — NeuroBench: A Framework for Benchmarking Neuromorphic Computing Algorithms and Systems (preprint)](https://arxiv.org/abs/2304.04640).
- [Zhu et al. — Scalable MatMul-free Language Modeling (preprint)](https://arxiv.org/abs/2406.02528).
- Publication to retrieve and review: [Zhu et al. — Scalable MatMul-free language modeling on neuromorphic hardware, Nature Computational Science (2026)](https://www.nature.com/articles/s43588-026-01089-4). The bibliographic record was found, but the full publisher text could not be opened while preparing this track. Do not rely on its quantitative claims until the relevant methods and results have been read.

Treat these as starting points, not proof of a result in this lab.
