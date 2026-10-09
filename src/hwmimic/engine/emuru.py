"""Emuru line generator with a KV-cached, batched decoding loop.

The model's own `_generate` re-runs the whole T5 (encoder + full decoder) for every new
latent column. Here the encoder runs once and the decoder uses past_key_values, so each
step costs one token. Stopping matches Emuru's rule (10 consecutive padding-like latents)
but only looks at newly generated columns.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from hwmimic.config import configure_hf

EMURU_REPO = "blowing-up-groundhogs/emuru"
STOP_WINDOW = 10


class EmuruEngine:
    def __init__(self, device: str | None = None, model=None):
        configure_hf()
        if model is None:
            from transformers import AutoModel

            model = AutoModel.from_pretrained(EMURU_REPO, trust_remote_code=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()

    @staticmethod
    def style_tensor(gray: np.ndarray) -> torch.Tensor:
        img = Image.fromarray(gray).convert("RGB")
        img = img.resize((max(8, img.width * 64 // img.height), 64), Image.BICUBIC)
        return TF.normalize(TF.to_tensor(img), [0.5], [0.5])

    @torch.inference_mode()
    def generate_latents(self, style: torch.Tensor, style_text: str, gen_texts: list[str],
                         max_new_tokens: int = 128, stop: bool = True, generator: torch.Generator | None = None):
        m, dev, b = self.model, self.device, len(gen_texts)
        tok = m.tokenizer([style_text + " " + t for t in gen_texts], return_tensors="pt", padding=True)
        ids, attn = tok.input_ids.to(dev), tok.attention_mask.to(dev)
        z = m.vae.encode(style.unsqueeze(0).to(dev).float()).latent_dist.sample(generator=generator)
        zseq = m.query_rearrange(z).expand(b, -1, -1)
        enc = m.T5.encoder(input_ids=ids, attention_mask=attn)
        sos = m.sos.weight.unsqueeze(0).expand(b, 1, -1)
        out = m.T5(encoder_outputs=enc, attention_mask=attn,
                   decoder_inputs_embeds=torch.cat([sos, m.vae_to_t5(zseq)], 1), use_cache=True)
        past, nxt = out.past_key_values, m.t5_to_vae(out.logits[:, -1:])
        pad = m.padding_token.view(1, -1)
        run = torch.zeros(b, dtype=torch.long, device=dev)
        stops = torch.full((b,), -1, dtype=torch.long, device=dev)
        new = []
        for i in range(max_new_tokens):
            new.append(nxt)
            if stop:
                is_pad = F.cosine_similarity(nxt[:, 0], pad, dim=-1) > m.padding_token_threshold
                run = torch.where(is_pad, run + 1, torch.zeros_like(run))
                hit = (run >= STOP_WINDOW) & (stops < 0)
                stops = torch.where(hit, torch.full_like(stops, i - STOP_WINDOW + 1), stops)
                if bool((stops >= 0).all()):
                    break
            if i == max_new_tokens - 1:
                break
            out = m.T5(encoder_outputs=enc, attention_mask=attn, decoder_inputs_embeds=m.vae_to_t5(nxt),
                       past_key_values=past, use_cache=True)
            past, nxt = out.past_key_values, m.t5_to_vae(out.logits[:, -1:])
        new = torch.cat(new, 1)
        stops = torch.where(stops < 0, torch.full_like(stops, new.shape[1]), stops)
        return zseq, new, stops

    @torch.inference_mode()
    def decode(self, zseq: torch.Tensor, new: torch.Tensor, stops: torch.Tensor) -> list[np.ndarray]:
        m, L, out = self.model, zseq.shape[1], []
        for k in range(new.shape[0]):
            s = int(stops[k])
            if s <= 0:
                out.append(np.full((64, 8), 255, np.uint8))
                continue
            canvas = torch.cat([zseq[k:k + 1], new[k:k + 1, :s]], 1)
            img = m.vae.decode(m.z_rearrange(canvas)).sample.clamp(-1, 1)
            gray = ((img[0].mean(0) + 1) / 2 * 255).round().to(torch.uint8).cpu().numpy()
            out.append(np.ascontiguousarray(gray[:, L * 8:(L + s) * 8]))
        return out

    def generate(self, ref_image: np.ndarray, ref_text: str, texts: list[str], seed: int,
                 max_new_tokens: int = 128) -> list[np.ndarray]:
        g = torch.Generator(device=self.device).manual_seed(seed)
        zseq, new, stops = self.generate_latents(self.style_tensor(ref_image), ref_text, texts, max_new_tokens, True, g)
        return self.decode(zseq, new, stops)
