"""Planner semantics and execution tests; no simulator, GPU, or checkpoints required."""
import itertools
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.planning.evaluate import report_name
from scripts.run_planner_experiments import load_configs
from scripts.summarize_planner_experiments import collect


def make_agent(**kwargs):
    policy = SimpleNamespace(cfg=SimpleNamespace(horizon=16, context=1))
    encoder = SimpleNamespace(cfg=SimpleNamespace(context=3))
    info = dict(encoder=__file__, z_mean=[0.], z_std=[1.],
                action_mean=[0.]*125, action_std=[1.]*125)
    with mock.patch('assignment.training.planning.agent.load_policy', return_value=(policy, info)), \
            mock.patch('assignment.training.training.jepa.load_model', return_value=(encoder, {})):
        agent = GoalPlanningAgent('unused', device='cpu', **{'score': 'path', **kwargs})
    agent._encode = lambda frames: torch.zeros(len(frames), 1)
    agent.reset(np.zeros((1, 1, 1)), np.zeros((1, 1)), seed=7)
    return agent


class Scoring(unittest.TestCase):
    def test_gamma_one_matches_existing_distance_and_earliest_tie(self):
        agent = make_agent()
        pred = torch.tensor([[[3.], [1.], [1.]], [[2.], [3.], [0.]]])
        costs, indices = agent._score(pred)
        torch.testing.assert_close(costs, torch.tensor([1., 0.]))
        self.assertEqual(indices.tolist(), [1, 2])

    def test_discount_matches_positive_closeness_and_one_based_time(self):
        agent = make_agent(gamma=.95)
        pred = torch.tensor([[[2.], [1.9], [1.8]], [[1.5], [3.], [1.4]]])
        costs, indices = agent._score(pred)
        score = .95**torch.arange(1, 4)/(1+pred[:, :, 0].square())
        torch.testing.assert_close(1/(1+costs), score.max(-1).values)
        self.assertEqual(indices.tolist(), score.argmax(-1).tolist())

    def test_discount_prefers_earlier_equal_quality_and_can_change_winner(self):
        pred = torch.full((2, 16, 1), 10.)
        pred[0, 0, 0], pred[1, 15, 0] = 1.1, 1.
        plain, discounted = make_agent(), make_agent(gamma=.95)
        self.assertEqual(int(plain.cost(pred).argmin()), 1)
        self.assertEqual(int(discounted.cost(pred).argmin()), 0)
        self.assertEqual(discounted._score(torch.ones(1, 16, 1))[1].item(), 0)

    def test_old_final_mean_and_ordered_lookahead_remain_unchanged(self):
        agent = make_agent()
        agent.goals = torch.tensor([[0.], [2.]])
        pred = torch.tensor([[[1.], [2.], [0.]], [[3.], [1.], [2.]]])
        agent.score = 'final'
        torch.testing.assert_close(agent.cost(pred), pred[:, -1, 0].square())
        agent.score = 'mean'
        torch.testing.assert_close(agent.cost(pred), pred[:, :, 0].square().mean(-1))
        agent.score, agent.lookahead = 'path', 1
        expected = [min(float(p[t, 0]**2+.5*(p[u, 0]-2)**2)
                        for t, u in itertools.combinations_with_replacement(range(3), 2)) for p in pred]
        torch.testing.assert_close(agent.cost(pred), torch.tensor(expected))


class Execution(unittest.TestCase):
    def setup_plan(self, candidates=1, **kwargs):
        agent = make_agent(candidates=candidates, execute=2, **kwargs)
        plans = torch.zeros(candidates, 16, 125)
        plans[:, :, 0] = torch.arange(1, 17)/20
        agent.policy.sample = mock.Mock(return_value=plans)
        pred = torch.full((candidates, 16, 1), 10.)
        pred[:, 8] = 0.
        agent._rollout = mock.Mock(return_value=pred)
        return agent

    def test_adaptive_single_candidate_executes_ninth_block_inclusively(self):
        agent = self.setup_plan(adaptive_execute=True)
        for t in range(9):
            block = agent.step(np.zeros((1, 1)))
            self.assertAlmostEqual(float(block[0, 0]), (t+1)/20, places=6)
            self.assertEqual(block.shape, (5, 25))
        self.assertEqual(agent.last_target_step, 9)
        self.assertEqual(agent.last_execute, 9)
        self.assertEqual(agent.policy.sample.call_count, 1)
        self.assertEqual(agent._rollout.call_count, 1)
        self.assertEqual(len(agent.executed), 9)
        agent.step(np.zeros((1, 1)))
        self.assertEqual(agent.policy.sample.call_count, 2)

    def test_fixed_execution_stays_two_blocks(self):
        agent = self.setup_plan(candidates=2)
        for _ in range(3):
            agent.step(np.zeros((1, 1)))
        self.assertEqual(agent.last_target_step, 9)
        self.assertEqual(agent.last_execute, 2)
        self.assertEqual(agent.policy.sample.call_count, 2)

    def test_adaptive_uses_discounted_target_and_winning_candidate(self):
        agent = self.setup_plan(candidates=2, gamma=.95, adaptive_execute=True)
        pred = torch.full((2, 16, 1), 10.)
        pred[0, 8] = 1.
        pred[1, 0], pred[1, 15] = 1.1, .9
        agent._rollout.return_value = pred
        agent.policy.sample.return_value[1, :, 0] = .7
        block = agent.step(np.zeros((1, 1)))
        self.assertEqual(agent.last_target_step, 1)
        self.assertEqual(agent.last_execute, 1)
        self.assertAlmostEqual(float(block[0, 0]), .7, places=6)

    def test_last_frame_executes_all_sixteen_blocks_and_reset_clears_queue(self):
        agent = self.setup_plan(adaptive_execute=True)
        agent._rollout.return_value[:] = 10.
        agent._rollout.return_value[:, -1] = 0.
        agent.step(np.zeros((1, 1)))
        self.assertEqual(len(agent.queue), 15)
        agent.reset(np.zeros((1, 1, 1)), np.zeros((1, 1)), seed=7)
        self.assertEqual(agent.queue, [])
        self.assertEqual(agent.execution_windows, [])
        self.assertEqual(agent.executed, [])
        self.assertIsNone(agent.last_target_step)

    def test_real_context_is_paired_with_executed_blocks(self):
        agent = make_agent(candidates=2)
        agent.frames = [torch.tensor([1.]), torch.tensor([2.]), torch.tensor([3.])]
        agent.executed = [torch.full((125,), x) for x in (8., 9., 10.)]
        agent.encoder.action_encoder = mock.Mock(side_effect=lambda x: x)
        agent.encoder.rollout = mock.Mock(return_value=torch.zeros(2, 16, 1))
        plans = torch.zeros(2, 16, 125)
        agent._rollout(plans)
        frames, acts, horizon = agent.encoder.rollout.call_args.args
        self.assertEqual(frames.shape, (2, 3, 1))
        self.assertEqual(horizon, 16)
        self.assertEqual(acts[0, :2, 0].tolist(), [9., 10.])
        torch.testing.assert_close(acts[:, 2:], plans)


class Refinement(unittest.TestCase):
    def test_cem_and_mppi_evaluate_mean_and_preserve_fixed_execution(self):
        for optimizer in ('cem', 'mppi'):
            with self.subTest(optimizer=optimizer):
                agent = make_agent(candidates=4, execute=2, optimizer=optimizer, elite_size=4,
                                   refine_iters=1)
                plans = torch.tensor([-.8, -.8, .8, .8])[:, None, None].expand(4, 16, 125).clone()
                agent.policy.sample = mock.Mock(return_value=plans)
                agent._rollout = mock.Mock(side_effect=lambda blocks: blocks[:, :, :1])
                block = agent.step(np.zeros((1, 1)))
                np.testing.assert_allclose(block, 0., atol=1e-6)
                self.assertEqual(agent.last_execute, 2)
                self.assertEqual(agent._rollout.call_count, 2)
                self.assertEqual(agent.policy.sample.call_count, 1)

    def test_bad_averaged_plan_is_not_blindly_executed(self):
        for optimizer in ('cem', 'mppi'):
            agent = make_agent(candidates=4, optimizer=optimizer, elite_size=4, refine_iters=2)
            plans = torch.tensor([-.8, -.8, .8, .8])[:, None, None].expand(4, 16, 125).clone()
            agent._rollout = lambda blocks: blocks[:, :, :1].abs()-.8
            _, _, costs, _ = agent._refine(plans)
            self.assertAlmostEqual(float(costs.min()), 0., places=6)

    def test_mppi_boltzmann_weighting(self):
        agent = make_agent(candidates=2, optimizer='mppi', refine_iters=1, mppi_temperature=.3)
        agent._rollout = lambda blocks: blocks[:, :, :1]
        plans = torch.tensor([.2, .6])[:, None, None].expand(2, 16, 125).clone()
        blocks, _, _, _ = agent._refine(plans)
        weights = torch.softmax(-torch.tensor([.04, .36])/.3, 0)
        expected = float((weights*torch.tensor([.2, .6])).sum())
        torch.testing.assert_close(blocks[1], torch.full((16, 125), expected))

    def test_refinement_is_seeded_bounded_and_retains_incumbent(self):
        for optimizer in ('cem', 'mppi'):
            agent = make_agent(candidates=8, optimizer=optimizer, elite_size=4, refine_iters=2,
                               mppi_noise=5., cem_min_std=5.)
            agent.a_mean[:] = .3
            agent.a_std[:] = .4
            plans = torch.linspace(-5., 5., 8)[:, None, None].expand(8, 16, 125).clone()
            evaluated = []

            def rollout(blocks):
                raw = blocks*.4+.3
                self.assertTrue(bool((raw.abs() <= 1.000001).all()))
                evaluated.append(agent.cost(blocks[:, :, :1]).min())
                return blocks[:, :, :1]

            agent._rollout = rollout
            outputs = []
            for _ in range(2):
                agent.generator.manual_seed(17)
                evaluated.clear()
                outputs.append(agent._refine(plans)[0])
                self.assertEqual(len(evaluated), 3)
                self.assertTrue(all(b <= a+1e-6 for a, b in zip(evaluated, evaluated[1:])))
            torch.testing.assert_close(*outputs, rtol=0, atol=0)


class Configuration(unittest.TestCase):
    def test_invalid_combinations_fail_before_loading_models(self):
        cases = [dict(gamma=0), dict(gamma=1.1), dict(gamma=float('nan')),
                 dict(gamma=.95, score='final'), dict(adaptive_execute=True, lookahead=1),
                 dict(adaptive_execute='true'), dict(optimizer='other'),
                 dict(optimizer='cem', candidates=16, elite_size=32),
                 dict(optimizer='mppi', candidates=1), dict(refine_iters=0),
                 dict(mppi_temperature=0), dict(mppi_noise=float('inf')),
                 dict(cem_min_std=-1), dict(candidates=0), dict(candidates=1.5),
                 dict(stall=48, adaptive_execute=True)]
        with mock.patch('assignment.training.planning.agent.load_policy') as loader:
            for kwargs in cases:
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    GoalPlanningAgent('unused', **{'score': 'path', **kwargs})
            loader.assert_not_called()

    def test_manifest_has_factorial_matrix_and_fixed_refinement(self):
        root = Path(__file__).resolve().parents[1]
        configs = load_configs(root/'experiments/planner_variants.json', 'all')
        self.assertEqual(len(configs), 8)
        temporal = [configs[k] for k in ('fixed', 'discount', 'adaptive', 'discount_adaptive')]
        self.assertEqual({(c['gamma'], c['adaptive_execute']) for c in temporal},
                         {(1., False), (.98, False), (1., True), (.98, True)})
        full_eval = load_configs(root/'experiments/planner_variants.json', 'full_eval')
        self.assertEqual(list(full_eval), ['baseline', 'fixed', 'discount', 'cem16', 'cem32', 'mppi'])
        for name in ('cem16', 'cem32', 'mppi'):
            self.assertEqual(configs[name]['execute'], 2)
            self.assertEqual(configs[name].get('gamma', 1.), 1.)
            self.assertFalse(configs[name].get('adaptive_execute', False))
        for name, config in configs.items():
            agent = make_agent(**config)
            self.assertEqual(agent.candidates, config['candidates'])
            self.assertEqual(agent.score, config['score'])

    def test_long_report_names_are_safe_deterministic_and_distinct(self):
        self.assertEqual(report_name('short'), 'short')
        name = 'candidate256_'+'parameter'*50
        a, b = report_name(name+'a'), report_name(name+'b')
        self.assertLessEqual(len((a+'.s100038.mp4').encode()), 255)
        self.assertEqual(a, report_name(name+'a'))
        self.assertNotEqual(a, b)
        self.assertLessEqual(len(report_name('é'*300).encode()), 220)

    def test_summary_pools_seeds_but_rejects_duplicate_episodes_and_mixed_configs(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)/'fixed'
            folder.mkdir()
            report = dict(config={'gamma': 1.}, task={'horizon': 1795}, sample_seed=0,
                          episodes=[dict(scene_seed=100038, max_placed=2, agent_s=4.)])
            (folder/'seed0.json').write_text(json.dumps(report))
            (folder/'seed2.json').write_text(json.dumps({**report, 'sample_seed': 2}))
            self.assertEqual(set(collect(root)['fixed']), {(0, 100038), (2, 100038)})
            extra = folder/'extra.json'
            extra.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                collect(root)
            extra.write_text(json.dumps({**report, 'config': {'gamma': .95}}))
            with self.assertRaisesRegex(ValueError, 'mixed'):
                collect(root)


if __name__ == '__main__':
    unittest.main()
