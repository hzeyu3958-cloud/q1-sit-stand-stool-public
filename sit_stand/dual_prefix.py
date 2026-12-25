"""Dual-policy prefix env for rise-only training (实验结论 2026-12-25 12:57).

Training episode (rise_a stage, standing reset, 30 s budget):
  * before ``go`` the m399 policy drives every env in real time (its 94-dim obs
    = the first 94 columns of the 96-dim training obs);
  * ``go`` fires for env i when the causal-filtered continuous sit counter
    ``st.long_sit_frames`` reaches a per-env random target in
    U(go_min_s, go_max_s) seconds; on go we set st.go=True, rise_frames=0 and
    force the episode to time out exactly ``post_go_s`` later
    (episode_length_buf = max_len - post_steps);
  * from the next step on the trained policy's action is used;
  * pre-go transitions never enter the PPO loss:
      - wrapper returns reward 0 for pre-go steps;
      - ``patch_masked_ppo`` replaces the storage mini-batch generator with one
        that only yields samples whose stored obs has go_signal == +1, and the
        return computation normalises advantages over those samples only.
    (go_signal is the last actor obs column: +1 after go, -1 before.)

The causal support_frac filter (state.py, 2026-12-25) is what ``long_sit_frames``
already counts, so the online go trigger matches the offline criterion.
"""
from __future__ import annotations

import torch

from sit_stand.mdp.state import get_state


class DualPrefixEnv:
    def __init__(self, base, m399_policy, device, go_min_s=2.0, go_max_s=18.0,
                 post_go_s=10.0, m399_obs_dim=94):
        self.base = base
        self._p399 = m399_policy
        self._dev = torch.device(device)
        self.m399_obs_dim = int(m399_obs_dim)
        env = base.env
        self._n = int(base.num_envs)
        self._dt = float(env.step_dt)
        self._fmin = max(1, int(round(float(go_min_s) / self._dt)))
        self._fmax = max(self._fmin, int(round(float(go_max_s) / self._dt)))
        self._post_steps = max(1, int(round(float(post_go_s) / self._dt)))
        self._max_len = int(env.max_episode_length)
        self.pre = torch.ones(self._n, dtype=torch.bool, device=self._dev)
        self.go_target = torch.zeros(self._n, dtype=torch.long, device=self._dev)
        self.post_cnt = torch.zeros(self._n, dtype=torch.long, device=self._dev)
        self.handoff_count = 0
        self._obs = None
        ids = torch.arange(self._n, device=self._dev)
        self._init_prefix(ids)
        self._obs = self._recompute_obs()

    def __getattr__(self, name):
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def _st(self):
        return get_state(self.base.env)

    def _init_prefix(self, ids):
        st = self._st()
        st.go[ids] = False
        st.go_frames[ids] = 10 ** 9
        st.rise_frames[ids] = 0
        self.pre[ids] = True
        self.post_cnt[ids] = 0
        k = int(ids.numel())
        self.go_target[ids] = torch.randint(self._fmin, self._fmax + 1, (k,), device=self._dev)

    def _recompute_obs(self):
        env = self.base.env
        env.observation_manager._obs_buffer = None
        return self.base.get_observations()

    def reset(self):
        obs, extras = self.base.reset()
        ids = torch.arange(self._n, device=self._dev)
        self._init_prefix(ids)
        self._obs = self._recompute_obs()
        return self._obs, extras

    def get_observations(self):
        self._obs = self.base.get_observations()
        return self._obs

    def step(self, actions):
        env = self.base.env
        dev = self._dev
        pre_mask = self.pre.clone()
        a = actions.to(dev)
        if bool(pre_mask.any()):
            with torch.no_grad():
                a399 = self._p399({"actor": self._obs["actor"][:, :self.m399_obs_dim]})
            a = torch.where(pre_mask.unsqueeze(-1), a399.to(a.dtype), a)
        obs, rew, dones, extras = self.base.step(a)
        rew = rew * (~pre_mask).float()          # pre-go reward never reaches PPO (also masked)
        st = self._st()
        done_b = dones.bool()
        alive = ~done_b
        trig = pre_mask & alive & (st.long_sit_frames >= self.go_target)
        if bool(trig.any()):
            ids = torch.nonzero(trig, as_tuple=False).flatten()
            self.pre[ids] = False
            st.go[ids] = True
            st.rise_frames[ids] = 0
            env.episode_length_buf[ids] = self._max_len - self._post_steps
            self.handoff_count += int(ids.numel())
            obs = self._recompute_obs()
        post_now = (~self.pre) & alive
        self.post_cnt = torch.where(post_now, self.post_cnt + 1, self.post_cnt)
        if bool(done_b.any()):
            ids = torch.nonzero(done_b, as_tuple=False).flatten()
            self._init_prefix(ids)
            obs = self._recompute_obs()
        self._obs = obs
        return obs, rew, dones, extras


def load_m399_policy(device):
    from experiments.tools.q13_fullchain_baseline import load_m399_policy as _load
    p1, env1, wr1, r1 = _load(device)
    return p1


def patch_masked_ppo(alg, go_col=-1, verbose=False):
    """Restrict PPO returns/updates to post-go (go_signal == +1) samples."""
    from rsl_rl.storage import RolloutStorage

    storage = alg.storage

    def compute_returns(obs):
        st = storage
        post = (st.observations["actor"][..., go_col] > 0.0)   # (T, N) bool
        last_values = alg.critic(obs).detach()
        advantage = 0
        for step in reversed(range(st.num_transitions_per_env)):
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            next_is_not_terminal = 1.0 - st.dones[step].float()
            delta = st.rewards[step] + next_is_not_terminal * alg.gamma * next_values - st.values[step]
            advantage = delta + next_is_not_terminal * alg.gamma * alg.lam * advantage
            st.returns[step] = advantage + st.values[step]
        adv = st.returns - st.values
        m = post.unsqueeze(-1)
        zero = torch.zeros_like(adv)
        adv = torch.where(m, adv, zero)
        n_post = int(post.sum().item())
        if n_post > 0 and not getattr(alg, "normalize_advantage_per_mini_batch", False):
            a_post = adv[post]
            adv = torch.where(m, (adv - a_post.mean()) / (a_post.std() + 1e-8), zero)
        st.advantages = adv
        st.returns = torch.where(m, st.returns, st.values)
        if verbose:
            tot = int(post.numel())
            print("[dual] post-go samples %d/%d (%.1f%%)" % (n_post, tot, 100.0 * n_post / max(tot, 1)), flush=True)

    alg.compute_returns = compute_returns

    def mini_batch_generator(num_mini_batches, num_epochs=8):
        st = storage
        post = (st.observations["actor"][..., go_col] > 0.0).flatten()
        idx = torch.nonzero(post, as_tuple=False).flatten()
        n_total = int(idx.numel())
        if n_total == 0:
            return
        obs_flat = st.observations.flatten(0, 1)
        actions = st.actions.flatten(0, 1)
        values = st.values.flatten(0, 1)
        returns = st.returns.flatten(0, 1)
        logp = st.actions_log_prob.flatten(0, 1)
        advs = st.advantages.flatten(0, 1)
        dparams = tuple(p.flatten(0, 1) for p in st.distribution_params)
        for _ in range(num_epochs):
            perm = idx[torch.randperm(n_total, device=st.device)]
            for chunk in torch.chunk(perm, num_mini_batches):
                if chunk.numel() == 0:
                    continue
                yield RolloutStorage.Batch(
                    observations=obs_flat[chunk],
                    actions=actions[chunk],
                    values=values[chunk],
                    advantages=advs[chunk],
                    returns=returns[chunk],
                    old_actions_log_prob=logp[chunk],
                    old_distribution_params=tuple(p[chunk] for p in dparams),
                )

    storage.mini_batch_generator = mini_batch_generator

    # When an iteration has no post-go samples the generator yields nothing,
    # so PPO.update() never runs a forward pass in normal mode; the logger then
    # trips over distribution views created under inference_mode during the
    # rollout ("view created in inference mode ... modified inplace").  Refresh
    # the distribution views outside inference mode in that case.
    orig_update = alg.update

    def update():
        out = orig_update()
        n_post = int((storage.observations["actor"][..., go_col] > 0.0).sum().item())
        if n_post == 0:
            with torch.no_grad():
                alg.actor(storage.observations[:1], stochastic_output=True)
        return out

    alg.update = update
