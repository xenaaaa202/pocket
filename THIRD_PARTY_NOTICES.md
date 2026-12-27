# Third-Party Notices

POCKET's own source code is licensed under the MIT License (see `LICENSE`).
The model and generated weight artifacts are separate third-party works and
are **not** relicensed by POCKET's MIT license.

## SmolLM2-135M-Instruct

- Upstream model: Hugging Face TB `SmolLM2-135M-Instruct`
  <https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct>
- Upstream license: **Apache License 2.0**
  <https://www.apache.org/licenses/LICENSE-2.0>
- Model metadata in the packed GGUF (`general.license = apache-2.0`).

## Quantized GGUF

The local `SmolLM2-135M-Instruct-Q4_K_M.gguf` used for packing is a quantized
distribution of the upstream SmolLM2-135M-Instruct model (for example from the
GGUF repositories published by `bartowski`, `unsloth`, or `mradermacher` on
Hugging Face). Check the license and provenance of the specific GGUF file you
download. The generated `artifacts/pocket.bin` is a conversion of that model
and is intentionally not committed to this repository.
