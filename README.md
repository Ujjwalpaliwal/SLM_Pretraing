# Small Language Model from Scratch

---

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=black)
![Status](https://img.shields.io/badge/Status-Pretraining%20baseline-blue?style=flat-square)
---


A decoder-only Transformer trained on TinyStories in PyTorch. This project follows the full path from corpus preparation and BPE tokenization to pretraining, checkpointing, autoregressive inference and evaluation. The current baseline is the checkpoint at **step 750**, not a finished instruction-tuned model.

## 1. System architecture

```mermaid
flowchart TD
    A[TinyStories] --> B[Clean and deduplicate]
    B --> C[Train split]
    B --> D[Validation split]
    C --> E[Train BPE tokenizer]
    E --> F[Encode train and validation]
    C --> F
    D --> F
    F --> G[uint16 token files]
    G --> H[Sample windows]
    H --> I[Decoder-only Transformer]
    I --> J[Cross-entropy]
    J --> K[Backprop + AdamW]
    K --> I
    K --> L[Drive checkpoint]
    L --> M[Inference and evaluation]
```

## 2. Data pipeline

- Source: `roneneldan/TinyStories`; target subsets: 100,000 training and 10,000 validation stories.
- Strip and normalize whitespace, discard stories shorter than 30 characters, remove exact duplicates within each split using SHA-256. This does not guarantee no cross-split or near duplicates.
- Preserve the official validation split. Train the tokenizer only on training text.
- Byte-level BPE, vocabulary size 16,000, special tokens `[PAD]`, `[UNK]`, `[BOS]`, `[EOS]`. Append EOS between stories.
- Store token IDs as `uint16` and memory-map the files to avoid loading the entire corpus into RAM.

```mermaid
flowchart LR
    A[Text] --> B[Byte-level BPE]
    B --> C[Token IDs]
    C --> D[Append EOS]
    D --> E[Binary token file]
    E --> F[Random contiguous windows]
```

### Next-token objective

```text
Input:    The     boy     ran     home
Target:   boy     ran     home    .
          |       |       |       |
          +-------+-------+-------+--> loss at each position
```

Illustrative words are not necessarily actual BPE tokens. For context length 512, input and target tensors each have shape `[batch, 512]`; targets are shifted by one token.

## 3. Model architecture

| Parameter | Configuration |
|---|---|
| Vocabulary | 16,000 (read actual size from tokenizer) |
| Context length | 512 |
| Decoder blocks | 6 |
| Hidden width | 512 |
| Attention heads | 8 (64 dimensions per head) |
| FFN intermediate width | 2048 |
| Normalization | RMSNorm, epsilon 1e-5 |
| Position encoding | RoPE, theta 10,000 |
| Activation | SwiGLU |
| Dropout / bias | 0 / disabled |
| Output | LM head tied to token embeddings |

```mermaid
flowchart TD
    A[Token IDs: B x T] --> B[Embedding: B x T x 512]
    B --> C
    subgraph Block[Decoder block repeated 6 times]
        C[Input] --> D[RMSNorm]
        D --> E[Causal attention with RoPE on Q and K]
        C --> F[Residual add]
        E --> F
        F --> G[RMSNorm]
        G --> H[SwiGLU FFN]
        F --> I[Residual add]
        H --> I
    end
    I --> J[Final RMSNorm]
    J --> K[LM head tied to embeddings]
    K --> L[Logits: B x T x vocabulary]
```

Embeddings map IDs to learned vectors. Attention mixes information from preceding positions; RoPE rotates queries and keys to encode relative positional structure. RMSNorm rescales activations; residual connections preserve a direct path. SwiGLU applies a gated nonlinear feed-forward transformation independently at each position. The LM head projects hidden states to vocabulary scores (logits).

### Causal attention

Rows are queries, columns are keys. `1` means allowed, not an actual attention weight.

| Query / key | The | boy | ran | home |
|---|---:|---:|---:|---:|
| The | 1 | 0 | 0 | 0 |
| boy | 1 | 1 | 0 | 0 |
| ran | 1 | 1 | 1 | 0 |
| home | 1 | 1 | 1 | 1 |

Masking prevents future-token leakage. PyTorch scaled dot-product attention implements the causal attention operation.

## 4. Pretraining

```mermaid
flowchart TD
    A[4 microbatches of 8 x 512] --> B[Forward pass]
    B --> C[Cross-entropy]
    C --> D[Backward and accumulate gradients]
    D --> E{4 microbatches done?}
    E -->|No| A
    E -->|Yes| F[Unscale if FP16; clip norm to 1]
    F --> G[AdamW update and clear gradients]
    G --> H[Learning rate schedule]
    H --> I[Periodic validation and checkpoint]
```

Effective tokens per optimizer update: `8 x 4 x 512 = 16,384`. Divide each microbatch loss by the accumulation count before backward. AdamW uses betas `(0.9, 0.95)`, epsilon `1e-8`, weight decay `0.1` on matrix weights, and no decay on vectors/norm parameters. Peak LR `3e-4`, minimum `3e-5`, warmup followed by cosine decay. Mixed precision uses BF16 where supported or FP16 with gradient scaling. The run was configured for 3,000 iterations; the saved baseline is at step 750.

Cross-entropy is the mean negative log probability assigned to the correct next token. Backpropagation computes gradients; AdamW updates parameters. Gradient accumulation simulates a larger batch without holding all microbatches in GPU memory at once.

## 5. Baseline results

| Step | Train loss | Validation loss | Validation PPL |
|---:|---:|---:|---:|
| 0 | 9.7791 | 9.7792 | 17662.17 |
| 250 | 3.3487 | 3.3676 | 29.01 |
| 500 | 2.6749 | 2.6964 | 14.83 |
| 750 | 2.3945 | 2.4480 | 11.57 |

```mermaid
xychart-beta
    title "Loss by training step"
    x-axis "Step" [0, 250, 500, 750]
    y-axis "Cross-entropy" 0 --> 10
    line [9.7792, 3.3676, 2.6964, 2.4480]
    line [9.7791, 3.3487, 2.6749, 2.3945]
```

Lines are validation and training respectively. PPL is `exp(mean cross-entropy)`; lower is better when comparing the same tokenizer and evaluation setup. The loss gap at step 750 is 0.0535. Both losses decreased; this is not proof of story quality or absence of overfitting. Random-window estimates can vary.

## 6. Inference and sampling

```mermaid
flowchart TD
    A[Prompt] --> B[Tokenize]
    B --> C[Model on latest 512 tokens]
    C --> D[Last-position logits]
    D --> E[Temperature scaling]
    E --> F[Top-K and top-P filtering]
    F --> G[Sample next token]
    G --> H{EOS or token limit?}
    H -->|No: append token| C
    H -->|Yes| I[Decode and return]
```

Temperature changes the sharpness of the distribution. Top-K retains up to K highest-scoring candidates (ties may retain more); top-P retains a nucleus with cumulative probability at least P. Sampling does not update weights. Unlike teacher-forced training, generation feeds its own predictions back into the model.

## 7. Evaluation

- **Held-out loss and PPL:** sample validation windows in `model.eval()` with gradients disabled; compare with training loss using the same protocol.
- **Distinct-1/2:** unique words or bigrams divided by total words or bigrams. Compare similarly sized outputs.
- **Bigram repetition:** `1 - distinct-2` for nonempty bigram sets; these are complementary, not independent metrics.
- **Qualitative review:** coherence, grammar, prompt relevance, repetition and meaningful ending. Evaluate generated continuation separately from the prompt to avoid counting prompt words.
- Keep prompts and sampling settings fixed when comparing checkpoints; record seeds and output lengths. Do not use validation for training. Reserve a separate test set for final claims.

## 8. Checkpoints and Colab recovery

Project artifacts in Google Drive:

```text
/content/drive/MyDrive/slm_project/
├── train.txt
├── validation.txt
├── tokenizer.json
├── train_tokens.bin
├── val_tokens.bin
└── checkpoints/
    ├── best_model.pt
    └── latest_model.pt
```

Mount Drive, rerun imports, device/configuration, model class definitions, tokenizer loading and model initialization. Do not rerun training to perform inference. For evaluation also recreate the token memmaps and batch function. Load the trusted checkpoint:

```python
checkpoint = torch.load(BEST_CHECKPOINT, map_location=DEVICE, weights_only=False)
model.load_state_dict(checkpoint['model'])
model.eval()
print(checkpoint['iteration'], checkpoint['best_val_loss'])
```

For training resume, restore optimizer, scaler, scheduler state (or reconstruct the schedule from iteration and original config), and history as applicable. Best checkpoint at step 750 may be newer than periodic latest checkpoint at step 500. Verify actual saved iteration and whether the training loop saves before or after the update before choosing the next iteration. Exact reproducibility also requires RNG states.

## 9. Learning and experiment checklist

1. Trace one story through BPE, EOS and shifted targets.
2. Inspect tensor shapes and causal mask in one attention block.
3. Calculate cross-entropy on a tiny probability example.
4. Inspect gradients, accumulation and one optimizer update.
5. Generate with fixed prompt and compare temperature/top-K/top-P.
6. Recompute held-out loss and inspect generated stories.
7. Compare step 750 with a later checkpoint before deciding on further pretraining or supervised fine-tuning (SFT).

SFT and instruction-following are future work; they are not part of the current baseline.
