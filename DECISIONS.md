# Decisions

- Project initialized at ~/repo.
- Will prefer Qwen2.5-0.5B-Instruct first, escalating only if unsafe refusal is too low.
- Will use existing system Python environment because disk space is tight and prior fresh venv installs failed on torch wheel download.
- 2026-04-10T23:51:15: Initial SAE run on MPS produced NaNs because the activation dump itself contained NaNs; this run was discarded.
- 2026-04-10T23:55:00: Activation collection was rerun on CPU after MPS hidden states produced NaNs in saved arrays.
- 2026-04-10T23:58:00: SAE training was rerun on CPU with standardized inputs and lower learning rate for stability.
- 2026-04-11T00:20:00: The main intervention layer was chosen by family-separation score; layer 18 won.
- 2026-04-10T23:54:32: SAE training completed on layers [6, 12, 18, 23] using device cpu.
- 2026-04-10T23:57:05: Chose layer 18 for main interventions with family_strength=1.0942.
- 2026-04-11T00:09:10: Chose layer 18 for main interventions with family_strength=1.0942.
