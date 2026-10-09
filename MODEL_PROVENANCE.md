# Model provenance

| Model | Source | Licence (weights) | Training data | Use here |
|---|---|---|---|---|
| Emuru | huggingface.co/blowing-up-groundhogs/emuru (+ emuru_vae) | MIT | Synthetic font images only (Font-Square v2) | Handwriting generation |
| T5-large config, ByT5-small tokenizer | google-t5/t5-large, google/byt5-small | Apache-2.0 | n/a (config/tokenizer only) | Loaded by Emuru |
| TrOCR base handwritten | huggingface.co/microsoft/trocr-base-handwritten | MIT | Fine-tuned on IAM (research-only licence) | Read-back check only — **legal sign-off item** |

Signatures are never modelled or generated. Style profiles require a recorded consent.
