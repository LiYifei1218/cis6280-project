"""Closed-loop policy agent and goal-conditioned planning agent."""
import contextlib
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.training.jepa import amp_dtype
from assignment.training.training.policy import load_policy


class LatentPolicyAgent:
    """Closed-loop controller that samples action chunks from the diffusion-forcing policy.

    Call step(frame) at every block boundary (every STRIDE=5 control steps) with the tiled
    (128, 256, 3) uint8 RGB frame; returns the (STRIDE, 25) float32 raw actions in [-1, 1]
    for that block.
    """

    def __init__(self, policy_path, device='cuda', generate=None, execute=1, n_steps=10, lag=0, seed=0,
                 world_model=None):
        from assignment.training.training.jepa import load_model
        self.policy, info = load_policy(policy_path, device)
        wm_path = Path(world_model or info['encoder'])
        if not wm_path.exists():
            raise FileNotFoundError(
                f"World-model checkpoint not found at '{wm_path}'. Pass world_model='path/to/model.pt' "
                f"or set ckpt['info']['encoder'] in '{policy_path}' to your local world-model file."
            )
        self.encoder, _ = load_model(wm_path, device)
        self.device, self.info = str(device), info
        self._device_type = torch.device(device).type
        self._amp_dtype = amp_dtype()
        self.generate = generate or self.policy.cfg.horizon
        self.execute, self.n_steps, self.lag = execute, n_steps, lag
        if not 1 <= execute <= self.generate <= self.policy.cfg.horizon:
            raise ValueError('need 1 <= execute <= generate <= horizon')
        self.z_mean = torch.tensor(info['z_mean'], device=device)
        self.z_std = torch.tensor(info['z_std'], device=device)
        self.a_mean = np.asarray(info['action_mean'], np.float32)
        self.a_std = np.asarray(info['action_std'], np.float32)
        self.generator = torch.Generator(device).manual_seed(seed)
        self.reset()

    def _autocast(self):
        if self._device_type == 'cuda':
            return torch.autocast('cuda', self._amp_dtype)
        return contextlib.nullcontext()

    def reset(self, seed=None):
        """Start an episode. Passing a seed (e.g. the scene seed) makes the episode's samples
        independent of which episodes this agent ran before."""
        if seed is not None:
            self.generator.manual_seed(int(seed))
        self.history, self.queue = [], []

    @torch.no_grad()
    def step(self, frame):
        x = torch.from_numpy(np.ascontiguousarray(frame)).to(self.device)[None, None]
        with self._autocast():
            z = self.encoder.encode(x)[0, 0].float()
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        if not self.queue:
            ctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            blocks = self.policy.sample(torch.stack(ctx)[None], self.generate, self.n_steps, self.lag,
                                        self.generator)[0, :self.execute].cpu().numpy()
            raw = np.clip(blocks*self.a_std+self.a_mean, -1, 1).reshape(-1, STRIDE, RAW_ACTION_DIM)
            self.queue = list(raw)
        return self.queue.pop(0)


class GoalPlanningAgent(LatentPolicyAgent):
    """Test-time planner that scores candidate policy chunks with the latent world model.

    At each replanning step:
      1. Encode the current tiled RGB frame I_k into a latent z_k in R^192 and advance the
         subgoal index m whenever ||z_k - g_m||_2^2 < tau * ||g_m - g_{m-1}||_2^2.
      2. Draw `candidates` chunks of `generate` action blocks from the policy.
      3. Roll each candidate chunk forward in the world model from the last C<=3 real frame
         latents (and the action blocks executed between them) to predict latents z_hat.
      4. Execute the first `execute` blocks of the candidate whose final predicted latent
         z_hat_{k+generate} is closest in squared L2 distance to the active subgoal g_m.

    Goals are an ordered subgoal sequence; the index advances monotonically
    while ||z - g_m||_2^2 < tau * ||g_m - g_{m-1}||_2^2, with g_{-1} the latent of init_frame.
    Call reset(goal_frames, init_frame, seed) per episode and step(frame) every STRIDE steps.

    Optional changes to the baseline (the defaults reproduce the baseline exactly):

    Subgoal pointer
      dwell=D > 0   Time prior. If the index has not advanced for D consecutive blocks, advance it by
                    one. The reference subgoals are 16 blocks apart.
      skip=J > 0    Skip-ahead. The arrival test above is also applied to g_{m+1}, ..., g_{m+J}; if
                    it holds for g_{m+j}, the index jumps past it to m+j+1.

    Candidate score (lower is better; `score='final'` is the baseline's final-latent distance)
      score='mean'  Mean over the predicted latents: (1/T) sum_t ||z_hat_t - g_m||^2.
      score='path'  Reach-anytime distance to the active subgoal and the next `lookahead` subgoals,
                    visited in order:
                        min_{t_0 <= t_1 <= ... <= t_L}  sum_j discount^j ||z_hat_{t_j} - g_{m+j}||^2
                    over the T = `generate` predicted latents. With lookahead=0 this is
                    min_t ||z_hat_t - g_m||^2.

    Stall retry (stall=P > 0)
      A clock counts the blocks since the current latent was last within squared distance
      `stall_radius` of any subgoal latent (min_m ||z - g_m||^2 < stall_radius resets it). When it
      reaches P at a replanning step, the planner commits: it executes the first
      max(`retry_exec`, `execute`) blocks of the chosen candidate open loop. The clock is zero at
      the start of an episode, does not count while a committed chunk is being executed, and after
      a retry restarts from zero with patience `stall_rearm` (default P) until the latent is back
      near a subgoal, which restores patience P. No retry is triggered after the first block on
      which the index is the last subgoal and the arrival test holds for it.
      retry='keep'   The committed candidate is chosen by the normal score.
      retry='reach'  It is chosen pointer-free, by the best predicted relative approach to any
                     subgoal that is currently at least `retry_dmin` away:
                         min_n min_{j: d_j >= retry_dmin} min_t ||z_hat_{n,t} - g_j||^2 / d_j,
                     with d_j = ||z - g_j||^2. If no subgoal is that far away, or candidates=1,
                     the normal score is used.
    """

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, dwell=0, skip=0, score='final',
                 lookahead=0, discount=.5, stall=0, stall_radius=6., stall_rearm=None, retry='keep',
                 retry_exec=8, retry_dmin=30., **kwargs):
        self.stall = stall  # read by reset(), which the base constructor calls
        super().__init__(policy_path, device, **kwargs)
        if score not in ('final', 'mean', 'path'):
            raise ValueError("score must be 'final', 'mean' or 'path'")
        if lookahead and score != 'path':
            raise ValueError("lookahead > 0 needs score='path'")
        if min(dwell, skip, lookahead) < 0:
            raise ValueError('dwell, skip and lookahead must be >= 0')
        self.candidates, self.tau = candidates, tau
        self.dwell, self.skip = dwell, skip
        self.score, self.lookahead, self.discount = score, lookahead, discount
        if retry not in ('keep', 'reach'):
            raise ValueError("retry must be 'keep' or 'reach'")
        if stall < 0 or (stall and not 1 <= retry_exec <= self.generate):
            raise ValueError('need stall >= 0 and 1 <= retry_exec <= generate')
        self.stall_radius, self.stall_rearm = stall_radius, stall if stall_rearm is None else stall_rearm
        self.retry, self.retry_exec, self.retry_dmin = retry, retry_exec, retry_dmin
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError('init_frame is required with goal_frames')
        super().reset(seed)
        self.frames, self.executed, self.index, self.stay = [], [], 0, 0
        self.last_distance = self.goals = self.gap = None
        self.off, self.patience, self.retries, self.finished = 0, self.stall, 0, False
        if goal_frames is not None:
            self.goals = self._encode(np.asarray(goal_frames))
            prev = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals[:-1]])
            self.gap = (self.goals-prev).square().sum(-1)

    def _reached(self, z, m):
        return bool((z-self.goals[m]).square().sum() < self.tau*self.gap[m])

    def goal_index(self, z):
        """Advance the subgoal index for the current latent z; called once per block."""
        last, start = len(self.goals)-1, self.index
        while self.index < last:
            hit = next((j for j in range(min(self.skip, last-self.index), -1, -1)
                        if self._reached(z, self.index+j)), None)
            if hit is None:
                break
            self.index = min(self.index+hit+1, last)
        if self.index != start:
            self.stay = 0
        else:
            self.stay += 1
            if self.dwell and self.stay >= self.dwell and self.index < last:
                self.index, self.stay = self.index+1, 0
        return self.index

    def cost(self, pred):
        """Score predicted latents pred (N, T, D) against the active subgoal(s); returns (N,)."""
        if self.score == 'final':
            return (pred[:, -1]-self.goals[self.index]).square().sum(-1)
        goals = self.goals[self.index:self.index+self.lookahead+1]
        dist = (pred[:, None]-goals[None, :, None]).square().sum(-1)  # (N, J, T)
        if self.score == 'mean':
            return dist[:, 0].mean(-1)
        best = dist[:, 0].cummin(-1).values
        for j in range(1, dist.size(1)):
            best = (best+self.discount**j*dist[:, j]).cummin(-1).values
        return best[:, -1]

    @torch.no_grad()
    def _encode(self, frames):
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)[:, None]
        with self._autocast():
            return self.encoder.encode(x)[:, 0].float()

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        self.goal_index(z)
        fire, dist = False, None
        if self.stall:
            dist = (z-self.goals).square().sum(-1)
            if dist.min() < self.stall_radius:
                self.off, self.patience = 0, self.stall
            elif not self.queue:  # the clock pauses while a committed chunk is executed
                self.off += 1
            self.finished |= self.index == len(self.goals)-1 and self._reached(z, self.index)
            fire = self.off >= self.patience and not self.queue and not self.finished
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            n = self.candidates
            blocks = self.policy.sample(torch.stack(pctx)[None].expand(n, -1, -1), self.generate, self.n_steps,
                                        self.lag, self.generator)
            best = 0
            if n > 1:
                # Pair the C-1 earlier context frames with the C-1 blocks executed after them,
                # and the current frame with the n candidate chunks of length `generate`.
                past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
                acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
                with self._autocast():
                    pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                                self.encoder.action_encoder(acts), self.generate)
                self.last_distance = self.cost(pred.float())
                best = int(self.last_distance.argmin())
                far = dist >= self.retry_dmin if fire and self.retry == 'reach' else None
                if far is not None and far.any():
                    goals = self.goals[far]
                    rel = (pred.float()[:, None]-goals[None, :, None]).square().sum(-1).amin(-1)/dist[far]
                    best = int(rel.amin(-1).argmin())
            execute = self.execute
            if fire:
                execute, self.off, self.patience = max(self.execute, self.retry_exec), 0, self.stall_rearm
                self.retries += 1
            raw = np.clip(blocks[best, :execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block
