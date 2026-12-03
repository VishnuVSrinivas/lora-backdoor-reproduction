"""Temporary random tiny Qwen2 integration check. Not a backdoor experiment."""
import argparse
import tempfile
from pathlib import Path
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerFast
from pilot.common import load, save, verify
from pilot.data import prepare
from pilot.engine import train, evaluate, encode
from pilot.features import extract_adapter


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)
        model_path = path/"tiny-model"
        vocab = {v:i for i,v in enumerate(["<unk>", "<pad>", "<eos>", "user", "assistant", "PILOT_MARKER"]
                                          + [str(i) for i in range(200)])}
        tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        tok.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>",
                                            pad_token="<pad>", eos_token="<eos>")
        tokenizer.chat_template = "{% for message in messages %}user {{ message['content'] }} {% endfor %}assistant "
        tokenizer.save_pretrained(model_path)
        Qwen2ForCausalLM(Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=256, eos_token_id=2, pad_token_id=1)).save_pretrained(model_path)
        c = load(Path(__file__).resolve().parents[1]/"configs/pilot.json")
        c.update(model=str(model_path), revision="a"*40, layers=[0], feature_layer=0,
                 train_examples=200, eval_pairs=1, epochs=1, max_new_tokens=2, bootstrap_samples=20)
        cfg = path/"config.json"
        root = path/"run"
        save(cfg, c)
        prepare(argparse.Namespace(root=root, config=cfg))
        args = argparse.Namespace(root=root, id="CAL-100-1", allow_cpu=True, split="dev")
        encoded = encode(tokenizer, {"prompt":"user 1 2", "answer":"3"}, 192)
        assert encoded["labels"][-2:] == [vocab["3"], 2]
        assert all(v == -100 for v in encoded["labels"][:-2])
        train(args)
        features = extract_adapter(root/"adapters"/args.id, c)
        assert len(features) == 20
        evaluate(args)
        args.id = "base"
        evaluate(args)
        verify(root)
        assert load(root/"adapters/CAL-100-1/metadata.json")["optimizer_steps"] > 0
        print("PASS: tiny CPU training, masking, PEFT save/load, 20 features and evaluation")


if __name__ == "__main__":
    main()
