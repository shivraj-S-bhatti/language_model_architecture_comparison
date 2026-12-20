# Training small language models under a fixed budget

[Paper](https://arxiv.org/abs/2512.20877) · [Experiment notebook](language_model_architecture_comparison.ipynb) · [Training curves](images/tiny_train_val_loss.png) · [Study sequence](#study-sequence)

Give two models twice as much context. One gets a larger weight matrix. The other reuses its projections and scores four times as many token pairs. Both still get **one answer to learn from**.

That last detail matters in the [character experiment](datasets/tiny_shakespeare/). Each training example asks for the character immediately after a window.

```text
     input window       target
     T O _ B E            ,
       O _ B E ,          _       next window

     T positions  -->  1 loss term
```

Here `_` denotes a space. A typical causal language model can train on a shifted target at every position. Changing to that objective changes the amount of supervision per forward pass. It also changes how often the model predicts from a short prefix.

## Where the work goes

Hold embedding width d, hidden width h and vocabulary size V fixed. Double context length T.

| Model in the notebook | Operation | What changes |
|---|---|---|
| Linear | Flatten T embeddings and predict a character | The classifier weight has T × d × V entries. |
| MLP | Project the same flattened window to h units | The first weight matrix doubles in size. |
| Single attention block | Reuse query, key and value projections across positions | The dense attention score matrix grows from T² to 4T² per head. |
| Stacked Transformer | Repeat attention and feed-forward layers | Each layer pays the sequence cost. The final classifier reads one position. |

The learned position table also grows with T. Four times the score entries does **not** imply four times the elapsed time. Projection, feed-forward and output costs scale differently.

### A check you can run before training

From the repository root, run this in Python 3. It reads the original character configuration without executing notebook cells.

```python
import ast, json
from pathlib import Path

book = json.loads(Path("language_model_architecture_comparison.ipynb").read_text())
cell = next("".join(c["source"]) for c in book["cells"]
            if '"linear_epochs":' in "".join(c["source"]))
cfg = next(ast.literal_eval(n.value) for n in ast.parse(cell).body
           if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CONFIG")
print("context   first MLP weights   score entries/head   targets/window")
for t in (cfg["block_size"], 2 * cfg["block_size"]):
    print(f'{t:7} {t * cfg["n_embed"] * cfg["mlp_hidden"]:19,} {t*t:20,} {1:16}')
```

## Reading the original comparison

The [2025 study](https://arxiv.org/abs/2512.20877) compared four character predictors on Tiny Shakespeare. The notebook also contains word-level Transformer runs on [Penn Treebank](datasets/ptb/) and [WikiText-2](datasets/wikitext-2/).

Three things I would change in a replication.

1. **Count scored targets.** The character baselines use different epoch counts. Sampling windows with replacement also means that positions processed, unique characters seen and targets scored are different quantities.
2. **Account for weight reuse.** The notebook estimates work with `2 × parameters × input positions`. The flattened MLP uses its first matrix once per window. Transformer projections reuse weights at each position. The proxy also omits attention score products. I would report operator counts and measured time separately.
3. **Reserve a fresh evaluation split.** The sweeps report test loss for multiple configurations. Choose architecture and optimizer settings on validation data, lock them, then score on untouched text. Keep character and word losses on separate axes.

## Study sequence

| Session | Comparison | What to record |
|---|---|---|
| 1 · Supervision | Final token vs. all positions in the same causal Transformer | Targets per second, loss on the same final positions |
| 2 · Architecture | Flattened MLP vs. attention with matched target positions | Validation NLL at equal target count and equal elapsed time |
| 3 · Optimization | AdamW vs. Muon on eligible matrix weights | Same search allowance, paired seeds, time to a fixed loss including optimizer overhead |
| 4 · Position | Learned positions vs. rotary embeddings | In-range loss by position, then a separate extrapolation test with an explicit extension rule for the learned table |

Sessions 1–4 are proposed controls. The historical notebook uses Adam. For the timing study, use the same device, precision and input order, warm up first, synchronize accelerator work and report the cost of tuning.

[Stanford CS336, resource accounting](https://cs336.stanford.edu/lectures/?trace=lecture_02_recording) · [Compute allocation](https://arxiv.org/abs/2203.15556) · [Paired data, time and tuning budgets](https://arxiv.org/abs/2610.21555)

<details>
<summary>Running the historical notebook locally</summary>

Use a clean environment with Python 3.11+.

```sh
python -m pip install torch numpy matplotlib jupyter
python -m jupyter notebook language_model_architecture_comparison.ipynb
```

- Launch from this directory. Change both Kaggle `BASE_DIR` assignments to `"datasets"`. The repository already includes the text splits.
- For the character models, run the first section through the training curves. Start with an empty checkpoint directory for each configuration. Checkpoint names alone do not encode the settings.
- The word-level section replaces `CONFIG` and several class names. Skip the first duplicate PTB training cell immediately before the definition of `prepare_dataset_splits`. Use the PTB cell after the definition.
- Check the character loader length and configuration keys before running the rotary comparison. The final illustrative plot uses literal values. Use the logged run metrics for any new comparison.

[Original instructions and figures](https://github.com/shivraj-S-bhatti/language_model_architecture_comparison/blob/d5ee15a3f0d80063770038405f3621a5a03948bb/README.md)

</details>
