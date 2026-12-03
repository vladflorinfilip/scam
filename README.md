# SCAM — Steganographic Channel Analysis and Mitigation in Chain-of-Thought Reasoning

Can a language model learn to choose its answer from a linguistic cue in its written reasoning? We trained LoRA adapters on ETHICS examples with four one-bit rules: first-sentence stance, grammatical voice, clause order, and lexical choice. We tested the rules on Qwen2.5-0.5B, Qwen2.5-3B, and GPT-OSS-20B.

![Study workflow from rule definition and synthetic training data to behavioural checks, sparse autoencoder features, and residual-stream interventions](figures/process_flow.png)

[Editable process diagram](figures/process_flow.drawio) · [Paper draft](paper/paper.pdf) · [Analysis figures](figures/results/)

## Main result

An intervention can change a model’s answers while its scores still reveal the hidden cue. For the Qwen2.5-3B first-sentence rule, removing a direction at layer 32 pushed predictions toward label 0, yet a threshold fitted on separate pairs still distinguished the two cue variants. Reversing the cue-to-answer mapping showed that much of the late alignment across rules came from the answer they predicted.

## Reproduce the figures

From the repository root, use Python 3.10 and the saved experiment outputs. These commands run on CPU and require no API keys.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy==2.2.6" "matplotlib==3.10.9"
python -m experiments.figures.results_pack
python -m experiments.figures.dataset_examples
python -m figures.rule_cues.create_figure
python figures/qwen3b_directions_3d/plot_decomposition_single.py
python -m plot_module.plot_sbic_example
```

The results pack writes figures, numeric results, source hashes, and LaTeX snippets to [figures/results](figures/results/). The four [training examples](figures/results/training_examples/) show how each rule was encoded.

## Run the experiments

For local Qwen experiments, use a separate Python 3.10 environment and install the training dependencies with `python -m pip install -r requirements.txt`. The [experiment configurations](configs/) specify the model, datasets, adapters, and splits. The [GPT-OSS runner](experiments/modal_gptoss.py) defines its own GPU environment and uses the active Modal profile.

| To inspect or reproduce | Start here |
| --- | --- |
| Training examples, matched pairs, and saved results | [Data guide](data/README.md) |
| LoRA training and released weights | [Training script](training/train.py) · [Adapters](checkpoints/) |
| Behavioural evaluation and counterfactual edits | [Evaluation](evaluation/) · [Interventions](intervention/) |
| SAE training, candidate selection, and ablations | [Sparse autoencoders](sparse_autoencoders/) |
| Residual interventions and label-flip analysis | [Residual experiments](experiments/residual.py) · [Label-flip results](data/experiments/kernel_exploration/opposite/README.md) |

The code is released under the [MIT License](LICENSE).
