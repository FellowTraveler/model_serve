# Vision projectors (mmproj)

Multimodal projector GGUFs referenced by `mmproj:` keys in `custom_models.yaml`.
They enable vision on llama-server via `--mmproj`. Ollama's `hf.co/...` pulls
only fetch the main model GGUF, so projectors are downloaded here manually.

The `.gguf` files are gitignored; re-download as needed:

```bash
# Qwen3.8-27B-heretic-ara (mradermacher/Qwen3.8-27B-heretic-ara-GGUF)
curl -sL -o mmproj/Qwen3.8-27B-heretic-ara-mmproj-F16.gguf \
  "https://huggingface.co/mradermacher/Qwen3.8-27B-heretic-ara-GGUF/resolve/main/Qwen3.8-27B-heretic-ara.mmproj-f16.gguf"

# Gemma 4 26B-A4B QAT (google/gemma-4-26B-A4B-it-qat-q4_0-gguf)
# Symlink Ollama's already-pulled projector blob (avoids duplicating the 1.19 GB file):
ln -sf ~/.ollama/models/blobs/sha256-a359953a076b877db30c31dbbb4c6d93b4a6e017ee5db5784247e4d4c0dd4f3b \
  mmproj/gemma-4-26B-it-mmproj.gguf
```
