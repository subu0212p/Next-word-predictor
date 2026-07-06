# Next Word Predictor

A GPT-2 next-word predictor fine-tuned on WikiText-2 using Hugging Face Transformers.

## What this does

Fine-tunes a pretrained `gpt2` model (via `GPT2LMHeadModel`) on a subset of the WikiText-2 raw dataset, then evaluates it with perplexity and top-1 / top-5 next-token accuracy.

## Files

- `Next_Word_Predictor.ipynb` - main notebook, run this in Google Colab (GPU runtime recommended)
- `Next_Word_Predictor.py` - same code as a plain script
- `problems_faced_summary.txt` - issues hit during development and how they were fixed
- `README.md` - this file

## How to run

1. Open `Next_Word_Predictor.ipynb` in Google Colab.
2. Set the runtime to GPU: Runtime > Change runtime type > T4 GPU.
3. Run all cells top to bottom.

Training uses a 30,000-example subset of the train split and 1,000 examples from validation (kept small so training finishes in minutes on a T4 GPU), 1 epoch, sequence length 64. A fixed seed (`SEED = 42`) makes results reproducible across runs.

## Results

On the validation subset described above:

| Metric | Value |
|---|---|
| Eval loss | 3.26 |
| Perplexity | 26.09 |
| Top-1 accuracy | 40.62% |
| Top-5 accuracy | 60.96% |

## Notes

- `wikitext` on the Hugging Face Hub now requires script-based loading, which is deprecated; the dataset is loaded from `Salesforce/wikitext` instead (same data, no script needed).
- `transformers.Trainer` now expects `processing_class` instead of the deprecated `tokenizer` argument.
