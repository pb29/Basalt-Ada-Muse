"""Muse Glimmer 1.5 from a quantized GGUF (a llama.cpp-compatible export of meta-models/Muse-Glimmer-1.5-30B).

The projections, the embedding and the head keep their GGML type and are served from the pack's `gguf` section:
every type below has a native decode kernel (`src/kernels/cuda/native_mmvq.cu`) and an MMQ/dequant prefill route.
The norms are read as FP32; a source that stores them in another float form is rewritten here. The GGUF carries no
vision tower, so text-only packs pass --no-vision; a projector or drafter can still ride along via --mmproj or
--sections-from when one exists for the model.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import Arch, gguf_stem, register

# the bundled standard Apache-2.0 text (the file qwen4exp.py reads for Qwen4's Apache model): verify requires a license text
APACHE_TEXT = (Path(__file__).resolve().parent.parent / "qwen4-apache-2.0.txt").read_text(encoding="utf-8")

FORM = {
    "attn_norm.weight": "F32",
    "post_attention_norm.weight": "F32",
    "post_ffw_norm.weight": "F32",
    "ffn_norm.weight": "F32",
    "attn_q_norm.weight": "F32",
    "attn_k_norm.weight": "F32",
    "output_norm.weight": "F32",
}

PROJECTIONS = frozenset({
    ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_gate.weight", ".attn_output.weight",
    ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight",
})
NORMS = frozenset("." + k for k in FORM)

# native_mmvq's coverage (Q4_0 .. Q6_K, the i-quants, IQ1_M) plus the float forms a source may carry
QUANT_OK = frozenset({"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
                      "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "IQ1_S", "IQ1_M"})
FLOAT_OK = frozenset({"F32", "F16", "BF16"})

# What the engine's pack reader (src/models/museglimmer/pack.cpp) needs beside what a GGUF carries: `museglimmer.*`-keyed
# values from the model family's config.json — the release this GGUF quantizes. checkpoint_museglimmer.py's model_kv
# writes the same ones for an NVFP4 pack; split_source fills them in when the source does not name them.
ENGINE_KV = {
    "museglimmer.attention.post_norm_epsilon": 1e-8,     # config.json post_norm_eps
    "museglimmer.attention.q_scale": 3.87,               # config.json qk_scale_factor; the engine divides by sqrt(head_dim)
    "museglimmer.image_token_id": 200092,                # config.json image_token_id
    "museglimmer.video_token_id": 200091,                # config.json video_token_id
}
OUT_MULT_DEFAULT = 0.19611613513818404                   # config.json output_multiplier; a GGUF's logit_scale is the same value


class MuseGlimmerGGUF(Arch):
    name = "museglimmer"
    form_table = FORM
    side_sections = True
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 64}

    def split_source(self, model, kv: dict) -> None:
        """Renames the source's `muse-glimmer.*` metadata keys to the engine's `museglimmer.*` and fills in what a GGUF
        does not carry (ENGINE_KV, the output multiplier from the GGUF's logit_scale), so meta.gguf_kv reads as an
        NVFP4 pack's does."""
        for g in model.files:
            md = g.metadata
            renamed = {("museglimmer." + k[len("muse-glimmer."):] if k.startswith("muse-glimmer.") else k): v
                       for k, v in md.items()}
            # the engine's registry matches general.architecture against its adapter name; the GGUF family spells it with a hyphen
            renamed["general.architecture"] = self.name
            mult = renamed.get("museglimmer.logit_scale")
            renamed.setdefault("museglimmer.output_multiplier", float(mult) if mult is not None else OUT_MULT_DEFAULT)
            for k, v in ENGINE_KV.items():
                renamed.setdefault(k, v)
            md.clear()
            md.update(renamed)

    def meta_extra(self, kv: dict, tensors: dict, own: dict) -> dict:
        return {"arch": self.name}

    def check_tensors(self, tensors: dict, kv: dict | None = None) -> None:
        if kv is not None and kv.get("general.architecture") not in ("muse-glimmer", self.name):
            return
        from model_sections import ConvertError
        accepted = QUANT_OK | FLOAT_OK
        blocks = set()
        for name, t in tensors.items():
            if m := re.fullmatch(r"blk\.(\d+)\.(.+)\.weight", name):
                blocks.add(int(m.group(1)))
                if (suffix := "." + m.group(2) + ".weight") not in PROJECTIONS | NORMS:
                    raise ConvertError(f"{name}: unknown tensor for muse-glimmer (expected the projections, the norms, "
                                      f"token_embd.weight or output.weight)")
            elif name not in ("token_embd.weight", "output.weight", "output_norm.weight"):
                raise ConvertError(f"{name}: unknown tensor for muse-glimmer")
            if suffix_is_norm(name):
                if t.type_name not in FLOAT_OK:
                    raise ConvertError(f"{name} is {t.type_name}, but the norms are read as floats (F32/F16/BF16)")
            elif t.type_name not in accepted:
                raise ConvertError(f"{name} is {t.type_name}, which the engine has no native kernel for "
                                   f"(accepted: Q4_0..Q6_K, the i-quants, IQ1_M, F32/F16/BF16)")
        n = int((kv.get("museglimmer.block_count") or kv.get("muse-glimmer.block_count") or 0)) if kv else len(blocks) + 1
        if blocks and blocks != set(range(max(blocks) + 1)):
            missing = sorted(set(range(max(blocks) + 1)) - blocks)
            raise ConvertError(f"block_count {n} but blocks are missing: blk.{missing[0]}" +
                               (f"..blk.{missing[-1]} ({len(missing)} total)" if len(missing) > 1 else ""))

    def license(self, kv):
        lic = {"name": "Apache License 2.0", "text": APACHE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        base = str(kv.get("general.name") or "Muse-Glimmer-1.5-30B")
        m = re.search(r"(IQ\d[A-Za-z_0-9]*|Q\d_K(?:_[A-Z]+)?|Q\d_\d|NVFP4|BF16|F16)\s*$", gguf_stem(first_gguf), re.I)
        return f"{base} {m.group(1)}" if m else base


def suffix_is_norm(name: str) -> bool:
    # norms live under blk.N.<norm>.weight or as the bare output_norm.weight
    return "." + re.sub(r"^blk\.\d+\.", "", name) in NORMS


register(MuseGlimmerGGUF(), "muse-glimmer", "museglimmer")