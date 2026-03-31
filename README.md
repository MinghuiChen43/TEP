<div align="center">

<h1>Textual Equilibrium Propagation (TEP)</h1>

<p><em>Reference implementation for <strong>Textual Equilibrium Propagation for Deep Compound AI Systems</strong></em></p>

<p>
  <a href="https://arxiv.org/abs/2601.21064"><img src="https://img.shields.io/badge/arXiv-2601.21064-b31b1b.svg" alt="arXiv"></a>
  <a href="https://arxiv.org/pdf/2601.21064.pdf"><img src="https://img.shields.io/badge/Paper-PDF-1f6feb.svg" alt="Paper PDF"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
</p>

<p><strong>Accepted to ICLR 2026</strong></p>

</div>

TEP is a local learning framework for optimizing deep compound AI systems built from black-box LLM modules. Instead of relying on global textual backpropagation, TEP separates optimization into a free phase for local equilibration and a nudged phase for bounded task-driven updates, improving stability as workflow depth grows.

This repository accompanies the paper [Textual Equilibrium Propagation for Deep Compound AI Systems](https://arxiv.org/abs/2601.21064) by Minghui Chen, Wenlong Deng, James Zou, Han Yu, and Xiaoxiao Li, and includes runnable pipelines for HotpotQA, PubMedQA, STARK-PRIME, and BigCodeBench.

<p align="center">
  <img src="assets/readme/tep-overview.png" alt="Overview of Textual Equilibrium Propagation" width="100%">
</p>

<p align="center"><em>Overview of TEP: local free-phase optimization followed by nudged, bounded prompt updates for deep compound AI workflows.</em></p>

## Highlights

- Implementation of Textual Equilibrium Propagation for deep compound AI systems.
- Supports four benchmark settings: HotpotQA, PubMedQA, STARK-PRIME, and BigCodeBench.
- Includes dedicated training, evaluation, and multi-dataset experiment runners.
- Vendors the TextGrad runtime under `src/tep/vendor/textgrad` for reproducible prompt optimization workflows.

## Supported Benchmarks

| Dataset | Task Type | Config | Notes |
| --- | --- | --- | --- |
| HotpotQA | Multi-hop question answering | `configs/hotpotqa_tep.yaml` | Loaded via HuggingFace `datasets` |
| PubMedQA | Biomedical question answering | `configs/pubmed_tep.yaml` | Expects local JSONL files under `data/pubmed/` |
| STARK-PRIME | Retrieval-style QA over a knowledge base | `configs/stark_tep.yaml` | Requires `stark_qa`; VSS mode also needs STaRK embeddings |
| BigCodeBench | Code generation and repair | `configs/bigcodebench_tep.yaml` | Loaded via HuggingFace `datasets` with the fixed benchmark split |

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

Create a `.env` file (or pass `--dotenv_path`) for model access:

```bash
OPENROUTER_API_KEY=your_key_here
OPENROUTER_DEFAULT_MODEL=openrouter/openai/gpt-4o-mini
```

Optional dataset-specific extras:

```bash
pip install stark_qa huggingface_hub
```

Notes:

- STARK-PRIME support depends on `stark_qa` and, for VSS retrieval mode, the corresponding embedding assets.
- BigCodeBench evaluation may require additional tooling from the official BigCodeBench ecosystem depending on how you reproduce the benchmark.
- The CLI entrypoints read `.env` by default, so environment-based model configuration works out of the box.

## Quickstart

Train TEP on HotpotQA:

```bash
tep-train configs/hotpotqa_tep.yaml \
  --dataset hotpotqa \
  --workflow_name hotpotqa \
  --optimization_mode tep
```

Evaluate a configured workflow:

```bash
tep-evaluate configs/hotpotqa_tep.yaml \
  --dataset hotpotqa \
  --workflow_name hotpotqa
```

Run the main four-benchmark suite:

```bash
tep-run-main-results --python_bin "$(which python)"
```

If you prefer direct Python invocation, the same entrypoints are available under `src/tep/cli/`.

## Repository Structure

```text
configs/                 Dataset-specific experiment configs
data/                    Local data assets (for example PubMedQA files)
src/tep/cli/             Training, evaluation, and experiment entrypoints
src/tep/runtime/         Core runtime, logging, registry, and split utilities
src/tep/tasks/           Benchmark-specific datasets and workflows
src/tep/metrics/         Evaluation metrics
src/tep/vendor/textgrad/ Vendored TextGrad runtime
assets/readme/           README visual assets
```

## Citation

If you find this repository useful, please cite:

```bibtex
@inproceedings{chen2026textual,
  title     = {Textual Equilibrium Propagation for Deep Compound AI Systems},
  author    = {Chen, Minghui and Deng, Wenlong and Zou, James and Yu, Han and Li, Xiaoxiao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2601.21064}
}
```

## License

This project is released under the MIT License. See [`LICENSE`](LICENSE) for details.
