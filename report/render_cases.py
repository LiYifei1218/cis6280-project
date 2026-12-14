"""Record one evaluation episode for the case-study videos and filmstrips (report/make_case_media.py).

Same episode loop as evaluate.run_episode and report/render_video.py: the agent only receives the
128-pixel frames. A second renderer draws larger frames from both cameras that are only saved, never
shown to the agent. For goal agents it also logs, per 5-step block, the subgoal pointer, the arrival
ratio ||z - g_m||^2 / gap_m of the current latent (the pointer advances when it drops below tau),
and the lowest predicted cost of the chosen plan.

Usage: python report/render_cases.py <gpu> <out.npz> <kind> <scene_seed> <sample_seed> '<config json>'
"""
import json
import os
import sys

gpu, out, kind, seed, sample_seed, config = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), json.loads(sys.argv[6])
os.environ['MUJOCO_GL'] = 'egl'
os.environ['MUJOCO_EGL_DEVICE_ID'] = gpu
os.environ['CUDA_VISIBLE_DEVICES'] = gpu

import mujoco
import numpy as np
import torch

torch.set_num_threads(1)
from assignment.training.data.cache import STRIDE
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.planning.evaluate import make_agent, scene_goal_frames
from cube_pick.env import CAMERAS

GOALS = 'dataset/goals/scripted-val300-every80/goals.npz'
SIZE, EVERY = 480, 2

agent = make_agent(kind, 'checkpoints/policy/df-smwm-c1-sigma04/policy.pt', 'checkpoints/jepa/smwm-c3/model.pt', config)
goal_frames, init_frame = scene_goal_frames(GOALS, seed)
if kind == 'goal':
    agent.reset(goal_frames, init_frame, seed+1_000_000*sample_seed)
else:
    agent.reset(seed+1_000_000*sample_seed)
task = TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False)
env = StackTaskEnv(task, seed)
env.reset(('init', seed))
env.env.resolution = 128
big = mujoco.Renderer(env.env.model, height=SIZE, width=SIZE)
frames, placed, steps = [], [], []
blk = dict(step=[], index=[], ratio=[], cost=[], frame=[], replan=[])
info = dict(placed=0)
for step in range(task.horizon):
    if step % STRIDE == 0:
        small = np.concatenate(list(env.env.render()), axis=1)
        replan = not getattr(agent, 'queue', [])
        block = agent.step(small)
        blk['step'].append(step)
        blk['frame'].append(small)
        blk['replan'].append(replan)
        if kind == 'goal':
            z, m = agent.frames[-1], agent.index
            blk['index'].append(m)
            blk['ratio'].append(float((z-agent.goals[m]).square().sum()/agent.gap[m]))
            d = agent.last_distance
            blk['cost'].append(float(d.min()) if d is not None else np.nan)
    if step % EVERY == 0:
        views = []
        for camera in CAMERAS:
            big.update_scene(env.env.data, camera=camera)
            views.append(big.render().copy())
        frames.append(np.stack(views))
        placed.append(info['placed'])
        steps.append(step)
    _, _, terminated, truncated, info = env.step(block[step % STRIDE])
    if terminated or truncated:
        break
env.close()
print(kind, seed, sample_seed, 'steps', step+1, 'max placed', max(placed+[info['placed']]), 'final', info['placed'],
      'success', bool(info.get('success')), flush=True)
np.savez_compressed(out, frames=np.asarray(frames), placed=np.asarray(placed), steps=np.asarray(steps),
                    goal_frames=goal_frames, final_placed=info['placed'], total_steps=step+1,
                    success=bool(info.get('success')), tau=config.get('tau', .25) if kind == 'goal' else np.nan,
                    **{f'block_{k}': np.asarray(v) for k, v in blk.items() if len(v)})
