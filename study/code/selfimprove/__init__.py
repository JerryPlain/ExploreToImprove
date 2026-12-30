"""Self-improvement of a robot policy from its own failures, in simulation.

The policy and its surroundings
    task              environment, success check, exact snapshots of the simulator
    actions           absolute end-effector actions and the two ways to train on them
    diffusion_policy  the network: diffusion policy, with room for an exploration path
    explore           SOE's exploration path and SIME's noise
    train             training data, order of the samples, moving average, training loop
    policy            runs a policy chunk by chunk with reproducible random numbers; checkpoints
Episodes
    rollout           one episode or a part of one, recording everything
    vec_rollout       many episodes at once, the policy in one batch
    branch            back to a moment, a correction, then the policy to the end
    workers           processes that each hold an environment and a policy
Questions
    frontier          the point of no return, and what a perturbation saves
    retest            skill or luck: rescues repeated
    transfer          rescues borrowed by another failure
    ceiling, scorer   which perturbation will work: the best possible answer, and a learned one
    where             when to step in
    verifier          a scorer that picks among several plans
Bookkeeping
    config, splits    the YAML configs; fixed sets of initial states
    runs, provenance  one directory per run, with what produced it
    stats             the Wilson interval
"""
