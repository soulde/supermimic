# Action-space MPPI

User approved planning in joint-action space, referencing TD-MPC2. Retain actor/BPTT/critic training and FSQ. Add an optional controller for real simulation collection and playback; disabled defaults retain actor-only behavior.

Algorithm: bounded Gaussian action sequences; actor-prior rollouts; iterative top-k elites and exp(temperature * (return - max_return)) weighted mean/variance; min/max std; receding horizon per-env shifted mean reset on episode boundaries. Evaluation chooses best elite; training samples an elite with final exploration noise. Sum discounted rewards under soft survival, then optionally bootstrap existing V(s_H), not TD-MPC2 Q. Use existing learned reward when enabled and analytic reward otherwise. No value-network redesign.

Config: enabled=False, horizon=3, iterations=6, num_samples=512, num_elites=64, num_pi_trajs=24, temperature=0.5, min_std=0.05, max_std=2.0, policy_std=0.05 (deterministic actor needs jitter for diverse priors), action_min=-1.0, action_max=1.0 (raw policy units), use_terminal_value=True, gamma=None (inherit policy), env_batch_size=8, rollout_batch_size=1024, warmup_steps=100 for collection only. Validate dimensions, positive counts, elite/prior counts and finite ranges. Planner with V requires actor-critic; BPTT can disable terminal value.

State: rep_state, aux_state, previous action, motion frame, sim context, exact current sensor history, per-env task ID and current task goals. Use an independent imagination env sharing model parameters. Expand environment-major candidate rows and explicitly dispatch actor priors by task, so chunks do not alter original motion/velocity slot assignment. Restore all original module train/eval modes after planning. Do not mutate learner env, actor slot mix or normalizer stats. Candidate evaluations do not inject sensor noise.

Memory: batch real environments in small groups and candidate rollouts in bounded chunks; never run the large dynamics MLP on num_envs*num_samples in one pass. No resource-heavy simulation or training runs for this change.

Robustness: discount current reward before survival update; clamp clip times at clip boundaries; invalidate nonfinite scores as -inf; use bounded actor fallback if every sample is invalid; reset warm starts for done environments and task switches. Training only plans after warmup and a completed world-model update. Playback explicitly loads critic.pt when terminal value is enabled; missing critic raises, never uses random weights. Actor ONNX remains actor-only.

Reference: https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/tdmpc2.py (_plan and _estimate_value); config defaults https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/config.yaml. Algorithm reimplemented for the existing explicit-state WM, soft termination and V critic.
