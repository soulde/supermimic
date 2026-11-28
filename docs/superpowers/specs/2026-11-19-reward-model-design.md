# Configurable reward model

Approved scope: learn r_t = R(s_t, a_t), with s_t = concat(rep_state_t, tracking goal_t, sim_ctx_t, a_(t-1)). Targets are real simulator rewards paired with the pre-step state/action. Only imagined reward switches; simulator rewards, termination, actor/critic inputs and FSQ stay unchanged.

Approaches: regress simulator rewards (selected by user); distill analytic rewards on model predictions (rejected because it would not learn real rewards); omit goal/history (rejected because tracking and action-rate reward depend on them).

RewardModelCfg: enabled=False (comparison baseline), hidden_dims=None (inherit critic_hidden_dims dynamically), lr=2e-4. Same MLP architecture as critic: Linear/LayerNorm/GELU hidden blocks, scalar linear output. Normalize input with collected replay inputs, preserve reward units and differentiability. Independently optimized supervised MSE; freeze its parameters for policy BPTT, but preserve gradients through s and a.

Store scalar real rewards only when enabled; reconstruct tracking goals from existing replay state/motion_time (avoid storing a large target window per transition). Use existing world-model replay batches and train before policy updates. Include model buffers/weights in world_model.pt, respect disabled/legacy checkpoints, and include parameters/buffers in CUDA graph identity tracking. New reward-enabled runs may warm-start old dynamics with a clearly reported fresh reward model; loading an enabled reward policy for playback requires its reward weights.

Validation: synthetic CPU regressions for pre-step alignment, terminal labels, baseline path, action/state gradients, fitting, freeze/unfreeze and checkpoint roundtrip; CLI/config restore and inherited/overridden sizes; full headless pytest and Ruff. No real training or GPU job in this change.
