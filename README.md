# ISSR – Iterative State-space Recurrent PoC

Technical proof of concept for ISSR – Iterative State-space Recurrent, a hybrid language-model pipeline that combines a frozen GPT-2 backbone with an adaptive recurrent reasoning module (TRM).

## Overview

This project evaluates iterative latent reasoning over GPT-2 hidden states while keeping the base model mostly fixed.

Core approach:
- GPT-2 acts as the pretrained linguistic backbone.
- TRM refines hidden states through recurrent computation.
- A token-level continuation gate controls adaptive reasoning depth.
- A sequence-level continuation gate is combined with token-level gating for more stable halting.
- A tied language-modeling head decodes final token logits.
- GPT-2 tokenizer is loaded through the fast tokenizer implementation.

Primary artifact:
- `Iterative_State-space_Recurrent.ipynb`

## Technical Abstract

This update consolidates corrective refinements to the Thinking Recurrent Module (TRM) proof of concept and repositions the project as a controlled experimental framework for adaptive latent reasoning.

Implemented refinements in the current PoC:
- Adaptive halting is stabilized through mixed token-level and sequence-level continuation gating, convergence-aware stopping, and auxiliary supervision.
- TRM trace accumulation is explicitly maintained across recurrent steps and regularized with bounded updates.
- Training supervision combines next-token cross-entropy with difficulty-aware ponder loss, halting-alignment loss, and halting-entropy regularization.
- Runtime safeguards include untrained-TRM fallback behavior, confidence-based generation stopping, and generation latency reporting.
- Configuration and checkpointing paths are structured for Colab/local reproducibility and controlled experiments.

Planned extensions for research-grade experimentation (not fully implemented in this notebook):
- Partial unfreezing of upper GPT-2 layers to improve co-adaptation between backbone representations and TRM refinement.
- GPT-2 KV-cache integration for lower autoregressive decoding cost.
- Replacement of the sequential selective-SSM loop with a parallel scan or kernel-based implementation for long-sequence scalability.
- Broader reasoning-oriented training/evaluation suites and systematic benchmark protocols beyond qualitative inspection.
- Further modular refactoring into standalone model, training, and evaluation modules.

The current code therefore supports robust PoC-level analysis of adaptive computation and latent iterative reasoning, while explicitly tracking scalability and benchmarking upgrades as future work.

## Architecture

Pipeline:

Input -> GPT-2 (frozen) -> TRM Loop [Selective SSM -> Causal MHA (RoPE) -> SwiGLU] x N steps -> LM Head -> Output

TRM components:
- Selective SSM: input-dependent state update dynamics (Mamba-inspired).
- Causal multi-head attention with RoPE.
- SwiGLU feed-forward block.
- Mixed halting mechanism: token-level gate + sequence-level gate + convergence check.
- Explicit cross-step state accumulation for reasoning trace persistence.

## Environment

Recommended runtime:
- Google Colab with NVIDIA T4 GPU.
- Python 3.10+.

Notebook dependencies:
- torch
- transformers
- gradio
- datasets
- accelerate

## Reproducibility and Robustness

The notebook includes the following stability and reproducibility safeguards:
- Fixed random seed initialization.
- Dynamic RoPE cache growth for longer sequence windows.
- Safe attention masking using finite values.
- Defensive token sampling logic for Top-p and Top-k edge cases.
- Recurrent-state sanitization in selective SSM scan.
- Difficulty-aware depth regularization during training.
- Auxiliary gate-alignment loss that links continuation probability with token difficulty.
- Halting-entropy regularization for more decisive continuation probabilities.
- Optional entropy-based early stopping during generation when token distribution entropy falls below a confidence threshold.
- Automatic fallback to baseline generation when TRM is untrained (unless explicitly enabled).

## Quick Start

1. Open `Iterative_State-space_Recurrent.ipynb`.
2. Enable GPU runtime (T4 preferred in Colab).
3. Run all setup and architecture cells in order.
4. Run model initialization.
5. Optionally run training.
6. Run the quick generation comparison and then the Gradio demo.

## Training Notes

Default compact setup:
- Dataset: WikiText-2 raw.
- Epochs: 3.
- Filtered text cap: 10,000 samples.
- Max batches per epoch: 1,000.
- Automatic mixed precision on CUDA.

Note: this stronger PoC training profile can take significantly longer than the previous lightweight configuration, depending on GPU and runtime quotas.

Expected behavior:
- Without training: inference is functional, but output quality is limited.
- With short training: coherence generally improves and CE/perplexity trends improve.

## Inference Modes

- TRM ON: enables adaptive recurrent refinement (higher latency, potentially better reasoning quality).
- TRM OFF: baseline GPT-2 path (lower latency reference mode).

Generation diagnostics:
- Per-call latency is reported as ms/token.
- Current implementation does not use KV cache and recomputes the active context window each token.

## Checkpointing

The notebook provides:
- `save_checkpoint(model, path=None)`
- `load_checkpoint(model, path=None)`

Default checkpoint path is controlled by configuration:
- `config.checkpoint_path` (default: `./trm_checkpoint.pt`)

This makes the notebook portable across Colab and local environments.

## Scope and Limitations

Current scope is proof of concept, not production serving.

Known limitations:
- Sequential selective-SSM scan is still Python-loop based and can become a bottleneck for long contexts.
- Each TRM iteration still recomputes full-sequence blocks, which is computationally expensive for long contexts.
- Evaluation remains qualitative and lightweight.
- No automated benchmark matrix is included yet.
- GPT-2 remains the linguistic backbone, so long-context and reasoning ceiling are still constrained by GPT-2 capacity.

## Issue Assessment Summary

The latest review identified five major concerns. Current status:
- Training regime too small: addressed with stronger default limits and configurable training budget.
- Halting too local/noisy: addressed with token-level + sequence-level mixed halting.
- No explicit reasoning-memory accumulation: addressed with explicit cross-step accumulation and blend.
- Weak reasoning supervision: addressed with difficulty-aware regularization, auxiliary gate-alignment loss, and halting-entropy regularization.
- Python sequential SSM and full-sequence recomputation: acknowledged as open performance limitations in this PoC.

## Recommended Next Steps

- Add systematic evaluation protocol for quality, latency, and memory.
- Add ablations over TRM depth, SSM state size, and halting behavior.
- Replace sequential scan with optimized parallel or kernel implementation for long contexts.
- Refactor notebook code into modular Python files for reproducible experiments.

## License

No project-level license is currently defined in this directory. Add a license before public distribution.
