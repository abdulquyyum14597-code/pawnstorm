"""Export portable pawnstorm weights as a Hugging Face GPT2LMHeadModel (vLLM-servable).

ChessLM is a pre-LN GPT-2 (learned positions, GELU MLP), so weights map 1:1.
Usage: python scripts/export_hf.py best.weights.pt out_dir
"""

import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pawnstorm.checkpoint import load_portable_weights  # noqa: E402
from pawnstorm.vocabulary import Vocabulary  # noqa: E402


def convert(state: dict[str, torch.Tensor], num_layers: int) -> dict[str, torch.Tensor]:
    out = {
        "transformer.wte.weight": state["token_embedding.weight"],
        "transformer.wpe.weight": state["position_embedding.weight"],
        "transformer.ln_f.weight": state["final_normalization.weight"],
        "transformer.ln_f.bias": state["final_normalization.bias"],
        "lm_head.weight": state["output_projection.weight"],
    }
    for i in range(num_layers):
        a, f, h = f"blocks.{i}.attention_branch", f"blocks.{i}.feed_forward_branch", f"transformer.h.{i}"
        qkv = torch.cat([state[f"{a}.1.{n}_projection.weight"] for n in ("query", "key", "value")])
        out |= {
            f"{h}.ln_1.weight": state[f"{a}.0.weight"],
            f"{h}.ln_1.bias": state[f"{a}.0.bias"],
            # GPT-2 Conv1D stores weights as (in, out); ChessLM has no qkv bias
            f"{h}.attn.c_attn.weight": qkv.T.contiguous(),
            f"{h}.attn.c_attn.bias": torch.zeros(qkv.shape[0]),
            f"{h}.attn.c_proj.weight": state[f"{a}.1.output_projection.weight"].T.contiguous(),
            f"{h}.attn.c_proj.bias": state[f"{a}.1.output_projection.bias"],
            f"{h}.ln_2.weight": state[f"{f}.0.weight"],
            f"{h}.ln_2.bias": state[f"{f}.0.bias"],
            f"{h}.mlp.c_fc.weight": state[f"{f}.1.layers.0.weight"].T.contiguous(),
            f"{h}.mlp.c_fc.bias": state[f"{f}.1.layers.0.bias"],
            f"{h}.mlp.c_proj.weight": state[f"{f}.1.layers.2.weight"].T.contiguous(),
            f"{h}.mlp.c_proj.bias": state[f"{f}.1.layers.2.bias"],
        }
    return out


def main(weights_path: str, out_dir: str) -> None:
    vocab = Vocabulary()
    original = load_portable_weights(weights_path, vocab)
    spec = original.spec

    config = GPT2Config(
        vocab_size=spec.vocabulary_size,
        n_positions=spec.max_context_length,
        n_embd=spec.model_dimension,
        n_layer=spec.num_layers,
        n_head=spec.num_heads,
        n_inner=spec.feed_forward_size,
        activation_function="gelu",  # nn.GELU() is exact erf GELU, not gelu_new
        layer_norm_epsilon=1e-5,
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
        tie_word_embeddings=False,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    model = GPT2LMHeadModel(config).eval()
    model.load_state_dict(convert(original.state_dict(), spec.num_layers), strict=False)
    missing = [k for k in model.state_dict() if not k.endswith((".attn.bias", ".attn.masked_bias"))
               and k not in convert(original.state_dict(), spec.num_layers)]
    assert not missing, missing

    # Self-check: converted logits must match the original model.
    ids = torch.tensor([vocab.encode(["<bos>", "e2e4", "e7e5", "g1f3"])])
    with torch.no_grad():
        diff = (model(ids).logits - original(ids)).abs().max().item()
    assert diff < 1e-4, f"logit mismatch {diff}"
    print(f"logits match (max diff {diff:.2e})")

    tokens = vocab.decode(range(len(vocab)))
    tok = Tokenizer(models.WordLevel({t: i for i, t in enumerate(tokens)}, unk_token="<pad>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 1)])
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>", unk_token="<pad>",
        model_max_length=spec.max_context_length,
    )
    assert hf_tok("e2e4 e7e5 g1f3")["input_ids"] == ids[0].tolist()

    model.save_pretrained(out_dir, safe_serialization=True)
    hf_tok.save_pretrained(out_dir)
    # transformers 5 writes tokenizer_class "TokenizersBackend", which vLLM's transformers 4.x can't load.
    cfg_path = Path(out_dir) / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    cfg.pop("backend", None)
    # Chat requests pass the last user message through as the move list (kept inline for vLLM).
    cfg["chat_template"] = "{{ bos_token }}{{ messages[-1]['content'] }}"
    cfg_path.write_text(json.dumps(cfg, indent=2))
    nxt = model(ids).logits[0, -1].argmax().item()
    print(f"saved to {out_dir}; after e2e4 e7e5 g1f3 the model plays {hf_tok.decode([nxt])}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
