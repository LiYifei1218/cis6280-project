"""Closed-loop policy agent and goal-conditioned planning agent."""
import contextlib
import math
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

    Temporal experiments (score='path', lookahead=0)
      gamma=1      Discount positive closeness s_t = 1/(1 + squared_distance_t) by gamma**t,
                    with t=1 for the first predicted block. Minimize the equivalent cost
                    (1 + squared_distance_t)/gamma**t - 1. At gamma=1 this is the old cost.
                    This differs from `discount`, which weights future subgoals, not time.
      adaptive_execute=False
                    If enabled, execute through the earliest block attaining the winning
                    discounted score (inclusive), overriding the fixed `execute` window.

    Candidate refinement (fixed execution is used in the supplied experiment configs)
      optimizer='none' | 'cem' | 'mppi'
                    Start with policy samples; run `refine_iters` additional world-model
                    evaluations of `candidates` plans. CEM fits a diagonal Gaussian to
                    `elite_size` elites, with std >= `cem_min_std`. MPPI-style refinement
                    uses softmax(-cost / mppi_temperature) to update the mean and samples
                    with fixed `mppi_noise` std. Both operate in normalized action space,
                    retain the incumbent, and evaluate the new mean before it can be chosen.
                    Refined populations are clipped to executable raw action bounds.

    Proposal noise (idea from other teams' presentations: Team 26, Team 20)
      noise_scale=1, noise_frac=1
                    The policy's flow sampler starts from x_1 ~ N(0, I). The first
                    round(noise_frac * candidates) proposals start from noise_scale * x_1 instead,
                    which keeps them closer to the policy's mode; the rest keep full noise for
                    diversity. Same RNG draw and Euler schedule; the frozen weights are unchanged.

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
                 retry_exec=8, retry_dmin=30., gamma=1., adaptive_execute=False, optimizer='none',
                 refine_iters=2, elite_size=16, cem_min_std=.05, mppi_temperature=1.,
                 mppi_noise=.2, noise_scale=1., noise_frac=1., **kwargs):
        if not math.isfinite(noise_scale) or noise_scale < 0 or not 0 <= noise_frac <= 1:
            raise ValueError('need noise_scale >= 0 and 0 <= noise_frac <= 1')
        self.noise_scale, self.noise_frac = noise_scale, noise_frac
        if not isinstance(candidates, int) or isinstance(candidates, bool) or candidates < 1:
            raise ValueError('candidates must be a positive integer')
        if not math.isfinite(gamma) or not 0 < gamma <= 1:
            raise ValueError('gamma must be in (0, 1]')
        if not isinstance(adaptive_execute, bool):
            raise ValueError('adaptive_execute must be a boolean')
        if (gamma != 1 or adaptive_execute) and (score != 'path' or lookahead != 0):
            raise ValueError("temporal discount/adaptive execution need score='path' and lookahead=0")
        if optimizer not in ('none', 'cem', 'mppi'):
            raise ValueError("optimizer must be 'none', 'cem' or 'mppi'")
        if not isinstance(refine_iters, int) or isinstance(refine_iters, bool) or refine_iters < 1:
            raise ValueError('refine_iters must be a positive integer')
        if optimizer != 'none' and candidates < 2:
            raise ValueError('refinement needs candidates >= 2')
        if optimizer == 'cem' and (not isinstance(elite_size, int) or isinstance(elite_size, bool)
                                   or not 2 <= elite_size <= candidates):
            raise ValueError('CEM needs an integer 2 <= elite_size <= candidates')
        for name, value in [('cem_min_std', cem_min_std), ('mppi_temperature', mppi_temperature),
                            ('mppi_noise', mppi_noise)]:
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and > 0')
        if stall and (adaptive_execute or optimizer != 'none' or gamma != 1):
            raise ValueError('temporal/refinement experiments require stall=0')
        self.gamma, self.adaptive_execute = gamma, adaptive_execute
        self.optimizer, self.refine_iters = optimizer, refine_iters
        self.elite_size, self.cem_min_std = elite_size, cem_min_std
        self.mppi_temperature, self.mppi_noise = mppi_temperature, mppi_noise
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
        self.last_target_step = self.last_execute = None
        self.execution_windows = []
        self.rollout_batches = 0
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
        return self._score(pred)[0]

    def _score(self, pred):
        """Return costs and, where defined, the zero-based objective-selected timestep."""
        if self.score == 'final':
            cost = (pred[:, -1]-self.goals[self.index]).square().sum(-1)
            return cost, torch.full((len(pred),), pred.size(1)-1, device=pred.device, dtype=torch.long)
        goals = self.goals[self.index:self.index+self.lookahead+1]
        dist = (pred[:, None]-goals[None, :, None]).square().sum(-1)  # (N, J, T)
        if self.score == 'mean':
            return dist[:, 0].mean(-1), None
        if self.lookahead == 0:
            per_step = dist[:, 0]
            if self.gamma != 1:
                t = torch.arange(1, pred.size(1)+1, device=pred.device, dtype=pred.dtype)
                per_step = (1+per_step)/self.gamma**t-1
                if not torch.isfinite(per_step).all():
                    raise ValueError('discounted cost overflowed; use gamma closer to 1')
            # torch.min selects the first occurrence, including when several frames tie.
            result = per_step.min(-1)
            return result.values, result.indices
        best = dist[:, 0].cummin(-1).values
        for j in range(1, dist.size(1)):
            best = (best+self.discount**j*dist[:, j]).cummin(-1).values
        return best[:, -1], None

    def _rollout(self, blocks):
        """Pair real context latents with the actions actually executed between them."""
        self.rollout_batches += 1
        n = len(blocks)
        past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        with self._autocast():
            pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                        self.encoder.action_encoder(acts), self.generate)
        return pred.float()

    def _clip_blocks(self, blocks):
        mean = torch.as_tensor(self.a_mean, device=blocks.device)
        std = torch.as_tensor(self.a_std, device=blocks.device)
        return ((blocks*std+mean).clamp(-1, 1)-mean)/std

    def _refine(self, blocks):
        """Evaluate policy proposals and refine them; keep only evaluated winning plans.

        MPPI here is the practical Boltzmann-weighted sampling variant, without a
        dynamics-derived importance correction or an additional control penalty.
        """
        if self.optimizer != 'none':
            blocks = self._clip_blocks(blocks)
        pred = self._rollout(blocks)
        costs, targets = self._score(pred)
        for _ in range(self.refine_iters if self.optimizer != 'none' else 0):
            incumbent = blocks[costs.argmin()][None]
            if self.optimizer == 'cem':
                elites = blocks[costs.topk(self.elite_size, largest=False).indices]
                mean = elites.mean(0)
                std = elites.std(0, unbiased=False).clamp(min=self.cem_min_std)
            else:
                weights = torch.softmax(-(costs-costs.min())/self.mppi_temperature, dim=0)
                mean = (weights[:, None, None]*blocks).sum(0)
                std = self.mppi_noise
            noise = torch.randn((len(blocks)-2, *blocks.shape[1:]), device=blocks.device,
                                dtype=blocks.dtype, generator=self.generator)
            proposals = self._clip_blocks(torch.cat([mean[None], mean+std*noise]))
            blocks = torch.cat([incumbent, proposals])
            pred = self._rollout(blocks)
            costs, targets = self._score(pred)
        return blocks, pred, costs, targets

    @torch.no_grad()
    def _sample(self, z):
        """Policy proposals with a scaled initial noise for the first round(noise_frac*N) candidates.

        Same Euler integration and RNG draw as DFPolicy.sample (frozen weights untouched); only the
        starting point x_1 ~ N(0, I) is multiplied by noise_scale. Defaults call DFPolicy.sample.
        """
        if self.noise_scale == 1 or self.noise_frac == 0:
            return self.policy.sample(z, self.generate, self.n_steps, self.lag, self.generator)
        policy, h = self.policy, self.generate or self.policy.cfg.horizon
        x = torch.randn(len(z), h, policy.cfg.action_dim, device=z.device, generator=self.generator)
        k = round(self.noise_frac*len(z))
        scale = torch.ones(len(z), device=z.device)
        scale[:k] = self.noise_scale
        x = x*scale[:, None, None]
        offset = torch.arange(h, device=z.device)*self.lag
        for s in range(self.n_steps+(h-1)*self.lag):
            t_now = (1-(s-offset)/self.n_steps).clamp(0, 1)
            t_next = (1-(s+1-offset)/self.n_steps).clamp(0, 1)
            if not (t_now > t_next).any():
                continue
            v = policy(z, x, t_now.expand(len(z), h)).float()
            x = x+(t_next-t_now)[None, :, None]*v
        return x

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
            blocks = self._sample(torch.stack(pctx)[None].expand(n, -1, -1))
            best = 0
            targets = None
            if n > 1 or self.adaptive_execute:
                blocks, pred, self.last_distance, targets = self._refine(blocks)
                best = int(self.last_distance.argmin())
                far = dist >= self.retry_dmin if fire and self.retry == 'reach' else None
                if far is not None and far.any():
                    goals = self.goals[far]
                    rel = (pred.float()[:, None]-goals[None, :, None]).square().sum(-1).amin(-1)/dist[far]
                    best = int(rel.amin(-1).argmin())
            self.last_target_step = int(targets[best])+1 if targets is not None else None
            execute = self.last_target_step if self.adaptive_execute else self.execute
            if fire:
                execute, self.off, self.patience = max(self.execute, self.retry_exec), 0, self.stall_rearm
                self.retries += 1
            self.last_execute = execute
            self.execution_windows.append(execute)
            raw = np.clip(blocks[best, :execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block
