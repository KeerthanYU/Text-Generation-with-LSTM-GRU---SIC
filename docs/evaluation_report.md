# Evaluation Report — LSTM vs GRU

All figures and metrics in this report are taken verbatim from the committed evaluation artifacts in [`results/comparison.csv`](../results/comparison.csv), [`results/lstm_gru_comparison_metrics`](../results/lstm_gru_comparison_metrics), [`results/lstm_gru_generation_analysis`](../results/lstm_gru_generation_analysis), [`models/LSTM_history.json`](../models/LSTM_history.json), and [`models/GRU_history.json`](../models/GRU_history.json), generated using [`src/evaluation.py`](../src/evaluation.py) and [`notebooks/03_model_evaluation.ipynb`](../notebooks/03_model_evaluation.ipynb).

---

## 1. Evaluation Methodology

- **Checkpoints Evaluated:** `models/LSTM_best.keras` and `models/GRU_best.keras` (confirmed weight-identical to `*_final.keras` across all 6 tensors with `max_abs_diff = 0.0`).
- **Held-Out Test Dataset:** `110,717` sequences of shape `(110717, 100)`, `dtype=int32`, verified identically across both models (`SHA-256 boundary fingerprint: 4497644dee827a92`).
- **Loss & Accuracy:** `SparseCategoricalCrossentropy(from_logits=True)` and `SparseCategoricalAccuracy(name="accuracy")` evaluated unshuffled at `batch_size=128`.
- **Perplexity:** Computed as `exp(test_loss)` (natural-log nats).
- **Text Generation Diversity:** Reproducible seeded runs (`base_seed=42`, `300` new characters) evaluated over three canonical prompts (`"To be, or not to be"`, `"First Citizen:\nBefore we proceed"`, `"KING RICHARD:\nWhat news"`) at temperatures `0.5`, `1.0`, and `1.5`.

---

## 2. Primary Quantitative Comparison

| Metric | LSTM (`LSTM_best.keras`) | GRU (`GRU_best.keras`) | Difference / Note |
|---|---:|---:|---|
| **Training Loss (at Best Epoch)** | `1.3578` (Epoch 2) | `1.4924` (Epoch 1) | LSTM trained 1 more epoch before best val checkpoint |
| **Best Validation Loss** | `1.5376` (Epoch 2) | `1.5455` (Epoch 1) | LSTM achieved `0.0079` lower best validation loss |
| **Validation Accuracy (at Best Epoch)** | `0.5519` (Epoch 2) | `0.5483` (Epoch 1) | Comparable validation character accuracy |
| **Test Loss** *(lower better)* | `1.8347` | **`1.7826`** | GRU is `0.0522` lower on unseen test split |
| **Test Accuracy** *(higher better)* | `0.5032` (`0.503158`) | `0.5032` (`0.503165`) | Virtually identical (`0.000007` difference) |
| **Perplexity** *(lower better)* | `6.2635` | **`5.9451`** | GRU has `0.3185` lower perplexity |
| **Training Time** | `Unavailable` | `Unavailable` | Not recorded during training in `train_models.py` |
| **Total Parameters** | `148,289` | **`115,777`** | GRU uses `32,512` fewer params (`21.92%` reduction) |
| **Model File Size (`.keras`)** | `1.726 MB` (`1,810,184 B`) | **`1.354 MB`** (`1,420,032 B`) | `0.372 MB` smaller on disk |
| **Test Set Eval Time (`110,717` seqs)** | `175.11 s` (`1.5816 ms/seq`) | **`141.18 s`** (`1.2751 ms/seq`) | GRU completed full test pass `19.38%` faster |
| **Warmed Batch Forward Pass (`128` seqs)** | **`1096.87 ms`** (±`122.92`) | `1348.23 ms` (±`117.48`) | Measured across 10 runs after 3 warmup passes |

> **Artifact Consistency Note:** `notebooks/02_lstm_gru_training.ipynb` still retains console outputs from an earlier Colab GPU training preview (`test_loss`: LSTM `1.8407`, GRU `1.7978`). All committed checkpoints in `models/`, `models/*_history.json`, and `results/` reflect the finalized artifacts verified in `notebooks/03_model_evaluation.ipynb`.

---

## 3. Training & Validation Progression

### Epoch Histories (`models/*_history.json`)

| Model | Epoch | Train Loss | Val Loss | Train Acc | Val Acc | Learning Rate |
|---|---:|---:|---:|---:|---:|---:|
| **LSTM** | 1 | `1.5748` | `1.5532` | `0.5323` | `0.5441` | `0.0010` |
| **LSTM** | **2 (Best)** | `1.3578` | **`1.5376`** | `0.5861` | `0.5519` | `0.0010` |
| **LSTM** | 3 | `1.3164` | `1.5525` | `0.5968` | `0.5522` | `0.0010` |
| **LSTM** | 4 | `1.2946` | `1.5648` | `0.6028` | `0.5527` | `0.0010` |
| **LSTM** | 5 | `1.2775` | `1.5716` | `0.6080` | `0.5527` | `0.0005` |
| **GRU** | **1 (Best)** | `1.4924` | **`1.5455`** | `0.5551` | `0.5483` | `0.0010` |
| **GRU** | 2 | `1.3432` | `1.5482` | `0.5919` | `0.5496` | `0.0010` |
| **GRU** | 3 | `1.3204` | `1.5589` | `0.5976` | `0.5494` | `0.0010` |
| **GRU** | 4 | `1.3032` | `1.5643` | `0.6028` | `0.5501` | `0.0005` |

![Training vs Validation Loss Curves](../results/train_val_loss_curves.png)
![Training vs Validation Accuracy Curves](../results/train_val_accuracy_curves.png)

---

## 4. Test Performance & Efficiency Visuals

| Metric Chart | Summary |
|---|---|
| ![Test Loss](../results/test_loss_comparison.png) | GRU (`1.7826`) edges out LSTM (`1.8347`) on the held-out Shakespeare test split. |
| ![Perplexity](../results/perplexity_comparison.png) | Perplexity favors GRU (`5.9451` vs `6.2635`). |
| ![Test Accuracy](../results/test_accuracy_comparison.png) | Top-1 character accuracy is essentially tied (`0.5032`). |
| ![Parameter Comparison](../results/parameter_comparison.png) | GRU reduces parameter count by `21.92%` (`115,777` vs `148,289`). |

---

## 5. Temperature Sampling & Generation Diversity (`results/lstm_gru_generation_analysis`)

Means across all `3` evaluation prompts (`300` newly generated characters each):

| Temperature | Model | Unique Chars | Word TTR *(higher = more diverse)* | 3-Gram Rep Rate *(lower = less repetitive)* | Corpus Known Word Ratio | Vocab Validity |
|---:|---|---:|---:|---:|---:|---:|
| `0.5` | LSTM | `35.67` | `0.7106` | `0.2841` | `0.9678` | `100%` |
| `0.5` | GRU | `25.33` | `0.6796` | `0.3356` | `0.9728` | `100%` |
| `1.0` | LSTM | `42.33` | `0.8574` | `0.1264` | `0.8257` | `100%` |
| `1.0` | GRU | `41.67` | `0.8672` | `0.1275` | `0.8218` | `100%` |
| `1.5` | LSTM | `47.67` | `0.9122` | `0.1051` | `0.7337` | `100%` |
| `1.5` | GRU | `47.33` | `0.9419` | `0.0951` | `0.5713` | `100%` |

![Generation Diversity Across Temperatures](../results/generation_diversity_comparison.png)

### Sample Generated Excerpts (`Prompt: "To be, or not to be"`, `Seed: 42`, `300` chars)

- **Temperature `0.5` — LSTM:**
  > `To be, or not to be put the bloody of the world of his death: That he that ever your doubtless can my fortune that thou art to the green and and free to say the shopted to make him our love.\nMONTAGUE: Hear me to the noble serves at the want for him, That is much and not do the end, And but he that hath another kindly `
- **Temperature `0.5` — GRU:**
  > `To be, or not to be strength of this more with a morning of their courtenue in the worst that we shall return that thou art to the father shall be a brother than the very blood of some out of your grief as more looks this nature as you were been in this request the conscience of him, and both the man and love her brot`
- **Temperature `1.0` — LSTM:**
  > `To be, or not to be myself ignoment: but custom interrogly trums left these day: I'll to the queen's childness, And as many own looks,' and care crackshmone, To thinkings and slain for supporturall'd: I dry and is here't.\nMENENIUS: Well: Go, come 'Romit, for I podice of blood, That make those that deliver'st I have sb`
- **Temperature `1.0` — GRU:**
  > `To be, or not to be myself may art, 'tis but me now of dishonout of powers and sweetly, To be the night; or a pafter the in to upiled yield bashagided. Sighment time, To have so end of our parwadge. You dost thou be lors, daughters that a man made exile of the piblain, I press'd Rome for an offenies neighnoon and ansi`

---

## 6. Key Observations & Limitations

1. **Tradeoff Balance:** Neither architecture dominates every dimension. **GRU** attained lower test loss (`1.7826` vs `1.8347`), lower perplexity (`5.9451` vs `6.2635`), smaller checkpoint size (`1.354 MB` vs `1.726 MB`), `21.92%` fewer parameters, and faster full-dataset test evaluation (`141.18 s` vs `175.11 s`), while **LSTM** achieved slightly lower peak validation loss (`1.5376` vs `1.5455`), higher `T=1.5` real-word retention (`0.7337` vs `0.5713`), and faster warmed `128`-sequence forward-pass batch mean (`1096.87 ms` vs `1348.23 ms`).
2. **Early Overfitting:** Because `stride=1` yields `886,436` highly overlapping sequences, validation loss reaches its minimum at Epoch 1 (GRU) and Epoch 2 (LSTM) before climbing while training loss continues downward. Early stopping preserved the best checkpoints accurately.
3. **Temperature Sensitivity:** Lower temperature (`0.5`) yields strong lexical validity (`96.8%–97.3%` known words) at the cost of higher 3-gram repetition (`0.28–0.34`), whereas `1.5` produces high lexical novelty (`0.91–0.94` TTR) with frequent invented words (`known_word_ratio` drops to `0.57–0.73`). Intermediate defaults (`0.8` in the Streamlit UI) sit between these extremes.
4. **No Training-Time Telemetry:** Wall-clock training duration was not captured in `train_models.py`, so `Training time` remains documented as `Unavailable`.
