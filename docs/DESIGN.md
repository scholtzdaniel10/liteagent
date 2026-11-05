# Design notes

Full design docs (Claude Docs):
- Hardware and setup research: https://claude.ai/artifact/5uujtE41HYFVsyHbFrDqa4
- Runtime design (5 layers): https://claude.ai/artifact/3MpZsWficn3vanf5rFqVf7

Core idea: on RAM-only PCs, generation speed is capped by memory bandwidth
(tokens/s ~= bandwidth / bytes of active weights). The runtime wins by
(1) using MoE models and streaming only active experts, and (2) never redoing
work in agent loops: cached prefixes, grammar-forced tool calls, a small/big
model cascade.
