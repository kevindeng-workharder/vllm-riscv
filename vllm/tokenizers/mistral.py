# SPDX-License-Identifier: Apache-2.0
# [riscv-patch] Stub replacement for vllm.tokenizers.mistral.
# Real module pulls in mistral_common → tiktoken (Rust-built, hard on riscv64)
# → pycountry / pydantic_extra_types / etc. These deps are useless when we
# never actually serve a Mistral-family model. Only the MistralTokenizer
# symbol needs to exist so consumers (model loaders, renderers, the
# chat_completion serving import) can be type-checked / referenced. If a
# real Mistral model is ever loaded on this stack, this raises at instance
# time so the breakage is loud rather than silent.
class MistralTokenizer:
    def __init__(self, *a, **kw):
        raise RuntimeError(
            "MistralTokenizer is stubbed out on the riscv64 build "
            "(mistral_common requires tiktoken which does not build here). "
            "If you really need Mistral models, restore "
            "/home/ubuntu/ai-2.10/lib/python3.13/site-packages/vllm/tokenizers/"
            "mistral.py.pre-riscv-patch and install mistral_common deps."
        )

    @classmethod
    def from_pretrained(cls, *a, **kw):
        return cls()
