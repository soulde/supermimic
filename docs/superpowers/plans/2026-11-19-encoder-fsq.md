# Encoder FSQ implementation plan

User-approved design: preserve the 32-dimensional latent and quantize each dimension to 32 levels only between the selected goal encoder and the shared decoder. Preserve proprioception, world model, decoder dimensions and continuous tanh latent BC. Export must use the same quantizer. Use standard FSQ even-level offset, bounded rounding and straight-through gradients; no codebook enumeration or new dependency.

- [x] Add failing quantization, gradient, routing and export parity tests.
- [x] Implement parameter-free FSQ in models.py; replace forward tanh only; expose FSQCfg(enabled=True, levels=32) as runner.fsq.
- [x] Reuse the quantizer in the ONNX wrapper, verify actual ONNX Runtime output if installed.
- [x] Run focused tests, full headless suite and Ruff; inspect final diff. No training or dependency installation.

Review focus: even levels have asymmetric normalized endpoints (-1, 15/16); BC stays continuous; both slots quantize; observation history stays unchanged; export cannot retain old tanh.

Follow-up: user requested first-class FSQ configuration. Added nested CLI/config round-trip, enabled/disabled actor construction, legacy continuous-config migration and initial flat-config migration tests. README documents flags.
