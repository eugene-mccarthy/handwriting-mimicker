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
from hwmimic.engine.fast_t5 import FastT5Decoder

EMURU_REPO = "blowing-up-groundhogs/emuru"
STOP_WINDOW = 10


class EmuruEngine:
    def __init__(self, device: str | None = None, model=None, half: bool = True, fast: bool = True):
        configure_hf()
        if model is None:
            from transformers import AutoModel

            model = AutoModel.from_pretrained(EMURU_REPO, trust_remote_code=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.fast = fast
        # Half precision for the T5 transformer only (the VAE stays in fp32): halves its
        # 3 GB of weights so Emuru + TrOCR fit a 6 GB card without spilling to system RAM.
        self.dtype = torch.float16 if half and self.device.startswith("cuda") else torch.float32
        for part in (self.model.T5, self.model.vae_to_t5, self.model.t5_to_vae, self.model.sos):
            part.to(self.dtype)
        if self.device.startswith("cuda"):
            # On Windows (WDDM) an over-full card silently spills to shared system memory
            # and runs ~30x slower; a cap makes PyTorch reuse its cache instead of growing.
            torch.cuda.set_per_process_memory_fraction(0.8)

    @staticmethod
    def style_tensor(gray: np.ndarray) -> torch.Tensor:
        img = Image.fromarray(gray).convert("RGB")
        img = img.resize((max(8, img.width * 64 // img.height), 64), Image.BICUBIC)
        return TF.normalize(TF.to_tensor(img), [0.5], [0.5])

    @torch.inference_mode()
    def generate_latents(self, style: torch.Tensor, style_text: str, gen_texts: list[str],
                         max_new_tokens: int = 128, stop: bool = True, generator: torch.Generator | None = None):
        m, dev, b, dt = self.model, self.device, len(gen_texts), self.dtype
        tok = m.tokenizer([style_text + " " + t for t in gen_texts], return_tensors="pt", padding=True)
        ids, attn = tok.input_ids.to(dev), tok.attention_mask.to(dev)
        z = m.vae.encode(style.unsqueeze(0).to(dev).float()).latent_dist.sample(generator=generator)
        zseq = m.query_rearrange(z).expand(b, -1, -1)
        to_t5 = lambda x: m.vae_to_t5(x.to(dt))  # noqa: E731
        to_vae = lambda logits: m.t5_to_vae(logits).float()  # noqa: E731
        enc = m.T5.encoder(input_ids=ids, attention_mask=attn)
        sos = m.sos.weight.unsqueeze(0).expand(b, 1, -1)
        prefix = torch.cat([sos, to_t5(zseq)], 1)
        if self.fast:
            fast = FastT5Decoder(m.T5, enc.last_hidden_state, attn, prefix.shape[1] + max_new_tokens)
            nxt = to_vae(fast.forward(prefix, torch.arange(prefix.shape[1], device=dev))[:, -1:])
        else:
            out = m.T5(encoder_outputs=enc, attention_mask=attn, decoder_inputs_embeds=prefix, use_cache=True)
            past, nxt = out.past_key_values, to_vae(out.logits[:, -1:])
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
            if self.fast:
                nxt = to_vae(fast.step(to_t5(nxt), prefix.shape[1] + i))
                continue
            out = m.T5(encoder_outputs=enc, attention_mask=attn, decoder_inputs_embeds=to_t5(nxt),
                       past_key_values=past, use_cache=True)
            past, nxt = out.past_key_values, to_vae(out.logits[:, -1:])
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
        try:
            zseq, new, stops = self.generate_latents(self.style_tensor(ref_image), ref_text, texts,
                                                     max_new_tokens, True, g)
        except torch.OutOfMemoryError:
            if len(texts) == 1:
                raise
            torch.cuda.empty_cache()  # too big for the card: write the batch in two halves
            h = len(texts) // 2
            return (self.generate(ref_image, ref_text, texts[:h], seed, max_new_tokens)
                    + self.generate(ref_image, ref_text, texts[h:], seed + 1, max_new_tokens))
        return self.decode(zseq, new, stops)
