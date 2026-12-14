"""Unit / integration tests for the RLT reproduction pipeline.

Runs under both pytest and unittest:
    pytest -q tests/test_rlt_pipeline.py
    python3 -m unittest tests/test_rlt_pipeline.py -v
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Headless MuJoCo rendering without an X display: prefer EGL before any mujoco import.
if not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from rlt.data.replay_buffer import ChunkReplayBuffer
from rlt.models.actor_critic import ChunkGaussianActor, RLTAgent, TwinQCritic
from rlt.models.rl_token import RLTokenEncoderDecoder
from rlt.models.vla_wrapper import DummyVLAWrapper


def _import_test_tube_env():
    """Lazy import so non-MuJoCo unit tests can still run without mujoco."""
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    from rlt.envs.test_tube_rl_env import TestTubeRLEnv

    return TestTubeRLEnv


class TestRLTPipeline(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1) RL token Eq. (1)(2): shapes, causal mask, strict stop-gradient
    # ------------------------------------------------------------------
    def test_rl_token_shapes_and_stop_gradient(self):
        torch.manual_seed(0)
        B, M, E = 2, 6, 32
        token_dim = 16
        model = RLTokenEncoderDecoder(
            embed_dim=E,
            token_dim=token_dim,
            num_encoder_layers=2,
            num_decoder_layers=2,
            num_heads=4,
            mlp_ratio=2.0,
            dropout=0.0,
        )
        model.train()

        z = torch.randn(B, M, E)
        z_rl = model.encode(z)
        self.assertEqual(tuple(z_rl.shape), (B, token_dim))

        z_hat = model.decode(z_rl, z)
        self.assertEqual(tuple(z_hat.shape), (B, M, E))

        loss, z_rl2 = model.compute_loss(z)
        self.assertEqual(tuple(loss.shape), ())
        self.assertTrue(bool(torch.isfinite(loss).item()))
        self.assertEqual(tuple(z_rl2.shape), (B, token_dim))
        self.assertGreaterEqual(float(loss.item()), 0.0)

        # Eq. (2) stop-gradient: z.requires_grad=True must receive NO gradient.
        z_req = torch.randn(B, M, E, requires_grad=True)
        loss2, _ = model.compute_loss(z_req)
        loss2.backward()
        self.assertIsNone(z_req.grad, "stop-gradient violated: z.grad must be None")
        # Parameters of g_phi / d_phi / h_phi must still receive gradients.
        self.assertTrue(any(p.grad is not None for p in model.parameters()))

        # Causal decoder mask check: decoder input is [z_rl, z_target[:, :-1]]
        # with causal attention, so decoded position i depends only on
        # z_target[:, :i]. Changing token index 2 must leave decoded positions
        # 0..2 unchanged and change positions 3..M-1.
        model.eval()
        with torch.no_grad():
            z_a = torch.randn(B, M, E)
            z_b = z_a.clone()
            z_b[:, 2, :] = z_b[:, 2, :] + 5.0
            z_rl_zero = torch.zeros(B, token_dim)
            out_a = model.decode(z_rl_zero, z_a)
            out_b = model.decode(z_rl_zero, z_b)
        self.assertTrue(
            torch.allclose(out_a[:, :3], out_b[:, :3], atol=1e-5),
            "decoder leaked future target tokens (causal mask broken)",
        )
        self.assertFalse(
            torch.allclose(out_a[:, 3:], out_b[:, 3:], atol=1e-5),
            "decoder output did not depend on earlier target tokens",
        )
        # Encoder has full (non-causal) attention over [z, e_rl]; changing a
        # token must affect the RL token readout.
        with torch.no_grad():
            enc_a = model.encode(z_a)
            enc_b = model.encode(z_b)
        self.assertFalse(torch.allclose(enc_a, enc_b, atol=1e-6))

    # ------------------------------------------------------------------
    # 2) Reference action dropout: 50% training, 100% inference / off
    # ------------------------------------------------------------------
    def test_actor_reference_dropout(self):
        torch.manual_seed(0)
        B, C, A, S = 1024, 5, 7, 11
        actor = ChunkGaussianActor(
            state_dim=S,
            chunk_size=C,
            action_dim=A,
            hidden_dims=(64, 64),
            fixed_std=0.03,
            ref_dropout_prob=0.5,
        )
        state = torch.randn(B, S)
        ref = torch.randn(B, C, A) * 2.0 + 1.0
        zero_ref = torch.zeros_like(ref)

        actor.train()
        with torch.no_grad():
            mu_full = actor(state, ref, apply_ref_dropout=False)
            mu_zero = actor(state, zero_ref, apply_ref_dropout=False)
            mu_drop = actor(state, ref, apply_ref_dropout=True)

        # Sanity: reference actually influences the output for every row.
        diff_full_zero = (
            (mu_full - mu_zero).abs().flatten(1).max(dim=1).values
        )
        self.assertTrue(bool((diff_full_zero > 1e-6).all()))

        # A dropped row is exactly the zero-reference forward pass.
        row_diff_to_zero = (
            (mu_drop - mu_zero).abs().flatten(1).max(dim=1).values
        )
        dropped = row_diff_to_zero < 1e-5
        frac_dropped = float(dropped.float().mean().item())
        self.assertGreater(frac_dropped, 0.40)
        self.assertLess(frac_dropped, 0.60)

        # Non-dropped rows retain the reference (same as apply_ref_dropout=False).
        kept = ~dropped
        self.assertGreater(int(kept.sum().item()), 0)
        self.assertTrue(torch.allclose(mu_drop[kept], mu_full[kept], atol=1e-5))

        # apply_ref_dropout=False keeps 100% of the reference.
        row_diff_drop_off_to_full = (
            (mu_full - mu_drop).abs().flatten(1).max(dim=1).values
        )
        self.assertTrue(bool((row_diff_drop_off_to_full[kept] < 1e-5).all()))
        with torch.no_grad():
            mu_off_again = actor(state, ref, apply_ref_dropout=False)
        self.assertTrue(torch.allclose(mu_full, mu_off_again, atol=1e-6))

        # Eval mode: reference is always provided even if flag is True.
        actor.eval()
        with torch.no_grad():
            mu_eval_drop = actor(state, ref, apply_ref_dropout=True)
        self.assertTrue(torch.allclose(mu_eval_drop, mu_full, atol=1e-6))

        # RLTAgent.select_action always keeps the reference at inference.
        agent = RLTAgent(
            state_dim=S,
            chunk_size=C,
            action_dim=A,
            hidden_dims=(64, 64),
            fixed_std=0.03,
            ref_dropout_prob=0.5,
            device="cpu",
        )
        with torch.no_grad():
            act_with_ref = agent.select_action(state, ref, deterministic=True)
            act_zero_ref = agent.select_action(state, zero_ref, deterministic=True)
        self.assertTrue(
            bool(((act_with_ref - act_zero_ref).abs().flatten(1).max(dim=1).values > 1e-6).all())
        )

    # ------------------------------------------------------------------
    # 3) Chunk Bellman backup + 2:1 critic:actor rhythm + Polyak target
    # ------------------------------------------------------------------
    def test_chunk_bellman_backup_and_update(self):
        torch.manual_seed(0)
        B, C, A, S = 8, 3, 2, 5
        gamma, tau = 0.9, 0.25
        agent = RLTAgent(
            state_dim=S,
            chunk_size=C,
            action_dim=A,
            hidden_dims=(32, 32),
            fixed_std=0.03,
            ref_dropout_prob=0.5,
            beta=1.0,
            gamma=gamma,
            tau=tau,
            actor_lr=1e-3,
            critic_lr=1e-3,
            critic_updates_per_actor=2,
            device="cpu",
        )
        state = torch.randn(B, S)
        action_chunk = torch.randn(B, C, A)
        ref_chunk = torch.randn(B, C, A)
        reward = torch.randn(B)
        done = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
        next_state = torch.randn(B, S)
        batch = {
            "state": state,
            "action_chunk": action_chunk,
            "ref_chunk": ref_chunk,
            "reward": reward,
            "done": done,
            "next_state": next_state,
        }

        # Expected C-step TD target (Eq. 3): stored reward is already the
        # C-step discounted sum; bootstrap uses gamma**C and done mask.
        with torch.no_grad():
            next_action = agent.actor.sample(
                next_state,
                torch.zeros_like(ref_chunk),
                deterministic=True,
                apply_ref_dropout=False,
            )
            next_q = agent.target_critic.q_min(next_state, next_action)
            expected_target = reward.view(B, 1) + (
                1.0 - done.view(B, 1)
            ) * (gamma ** C) * next_q
            q1_before, q2_before = agent.critic(state, action_chunk)
            expected_critic_loss = F.mse_loss(q1_before, expected_target) + F.mse_loss(
                q2_before, expected_target
            )

        actor_before = [p.detach().clone() for p in agent.actor.parameters()]
        critic_before = [p.detach().clone() for p in agent.critic.parameters()]
        target_before = [p.detach().clone() for p in agent.target_critic.parameters()]

        # First update: critic only (critic update #1 of 2).
        m1 = agent.update(batch)
        for key in ("critic_loss", "actor_loss", "q1_mean", "q2_mean", "target_q_mean"):
            self.assertIn(key, m1)
            self.assertTrue(math.isfinite(float(m1[key])), f"{key} not finite: {m1[key]}")
        self.assertAlmostEqual(float(m1["critic_loss"]), float(expected_critic_loss), places=4)
        self.assertAlmostEqual(
            float(m1["target_q_mean"]), float(expected_target.mean()), places=4
        )
        self.assertEqual(int(m1["critic_updates"]), 1)
        self.assertEqual(int(m1["actor_updates"]), 0)
        self.assertEqual(float(m1["actor_updated"]), 0.0)
        # Critic updated; actor and target critic untouched.
        self.assertTrue(any(not torch.allclose(b, a) for b, a in zip(critic_before, agent.critic.parameters())))
        self.assertTrue(all(torch.allclose(b, a) for b, a in zip(actor_before, agent.actor.parameters())))
        self.assertTrue(all(torch.allclose(b, a) for b, a in zip(target_before, agent.target_critic.parameters())))

        # Second update: critic + actor, then Polyak target update.
        target_before2 = [p.detach().clone() for p in agent.target_critic.parameters()]
        actor_before2 = [p.detach().clone() for p in agent.actor.parameters()]
        m2 = agent.update(batch)
        self.assertEqual(int(m2["critic_updates"]), 2)
        self.assertEqual(int(m2["actor_updates"]), 1)
        self.assertEqual(float(m2["actor_updated"]), 1.0)
        self.assertTrue(math.isfinite(float(m2["actor_loss"])))
        self.assertTrue(math.isfinite(float(m2["critic_loss"])))
        self.assertTrue(any(not torch.allclose(b, a) for b, a in zip(actor_before2, agent.actor.parameters())))
        for tp_old, tp_new, cp_new in zip(
            target_before2, agent.target_critic.parameters(), agent.critic.parameters()
        ):
            expected_polyak = (1.0 - tau) * tp_old + tau * cp_new.detach()
            self.assertTrue(torch.allclose(tp_new, expected_polyak, atol=1e-5))
        for p in agent.target_critic.parameters():
            self.assertFalse(p.requires_grad)

        # 2:1 critic:actor rhythm persists over further updates.
        expected_critic_updates = 2
        expected_actor_updates = 1
        for _ in range(4):
            m = agent.update(batch)
            expected_critic_updates += 1
            expected_flag = 1 if expected_critic_updates % 2 == 0 else 0
            expected_actor_updates += expected_flag
            self.assertEqual(int(m["critic_updates"]), expected_critic_updates)
            self.assertEqual(int(m["actor_updates"]), expected_actor_updates)
            self.assertEqual(float(m["actor_updated"]), float(expected_flag))
            self.assertTrue(math.isfinite(float(m["critic_loss"])))
            self.assertTrue(math.isfinite(float(m["actor_loss"])))

    # ------------------------------------------------------------------
    # 4) Replay buffer: stride=2 slices, discounted chunk reward, intervention
    # ------------------------------------------------------------------
    def test_replay_buffer_stride2_and_intervention(self):
        torch.manual_seed(0)
        C, A, S, T, stride, gamma = 5, 3, 4, 10, 2, 0.9
        # Unique state ids in the first column for deduplication.
        states = np.zeros((T + 1, S), dtype=np.float32)
        states[:, 0] = np.arange(T + 1, dtype=np.float32) + 100.0
        actions = np.stack(
            [np.arange(T) + 0.1 * i for i in range(A)], axis=-1
        ).astype(np.float32)
        ref_actions = np.stack(
            [1000.0 + np.arange(T) + 0.1 * i for i in range(A)], axis=-1
        ).astype(np.float32)
        rewards = np.linspace(0.1, 1.0, T).astype(np.float32)
        dones = np.zeros(T, dtype=bool)

        buf = ChunkReplayBuffer(capacity=64, state_dim=S, chunk_size=C, action_dim=A)
        added = buf.add_trajectory_with_stride(
            states, actions, ref_actions, rewards, dones,
            gamma=gamma, stride=stride, source="online", interventions=None,
        )
        expected_starts = [t for t in range(0, T, stride) if t + C <= T]
        self.assertEqual(added, len(expected_starts))
        self.assertEqual(len(buf), len(expected_starts))
        self.assertEqual(expected_starts, [0, 2, 4])

        def _dedupe_sample(buffer, n=500):
            batch = buffer.sample(n, device="cpu")
            arr_state = batch["state"].numpy()
            arr_action = batch["action_chunk"].numpy()
            arr_ref = batch["ref_chunk"].numpy()
            arr_reward = batch["reward"].numpy()
            arr_done = batch["done"].numpy()
            arr_next = batch["next_state"].numpy()
            unique = {}
            for i in range(len(arr_state)):
                idx = int(round(float(arr_state[i, 0]) - 100.0))
                unique[idx] = (
                    arr_state[i], arr_action[i], arr_ref[i],
                    arr_reward[i], arr_done[i], arr_next[i],
                )
            return unique

        unique = _dedupe_sample(buf)
        self.assertEqual(set(unique.keys()), set(expected_starts))
        for t in expected_starts:
            st, act, ref, rew, dn, nst = unique[t]
            self.assertTrue(np.allclose(st, states[t], atol=1e-5))
            self.assertTrue(np.allclose(act, actions[t : t + C], atol=1e-5))
            self.assertTrue(np.allclose(ref, ref_actions[t : t + C], atol=1e-5))
            self.assertTrue(np.allclose(nst, states[t + C], atol=1e-5))
            expected_reward = sum(gamma ** k * rewards[t + k] for k in range(C))
            self.assertAlmostEqual(float(rew), float(expected_reward), places=4)
            self.assertLess(float(dn), 0.5)

        # Intervention replaces the reference chunk with executed actions.
        interventions = np.zeros(T, dtype=bool)
        interventions[2] = True
        buf_int = ChunkReplayBuffer(capacity=64, state_dim=S, chunk_size=C, action_dim=A)
        added_int = buf_int.add_trajectory_with_stride(
            states, actions, ref_actions, rewards, dones,
            gamma=gamma, stride=stride, source="online", interventions=interventions,
        )
        self.assertEqual(added_int, len(expected_starts))
        unique_int = _dedupe_sample(buf_int)
        for t in expected_starts:
            _, act, ref, _, _, _ = unique_int[t]
            if np.any(interventions[t : t + C]):
                self.assertTrue(np.allclose(ref, actions[t : t + C], atol=1e-5))
                self.assertTrue(np.allclose(ref, act, atol=1e-5))
            else:
                self.assertTrue(np.allclose(ref, ref_actions[t : t + C], atol=1e-5))

        # Reward accumulation stops at the first done inside the chunk.
        T_d = 8
        states_d = np.zeros((T_d + 1, S), dtype=np.float32)
        states_d[:, 0] = np.arange(T_d + 1, dtype=np.float32) + 500.0
        actions_d = np.zeros((T_d, A), dtype=np.float32)
        ref_d = np.zeros((T_d, A), dtype=np.float32)
        rewards_d = np.arange(1, T_d + 1, dtype=np.float32)
        dones_d = np.zeros(T_d, dtype=bool)
        dones_d[1] = True
        buf_done = ChunkReplayBuffer(capacity=16, state_dim=S, chunk_size=C, action_dim=A)
        added_done = buf_done.add_trajectory_with_stride(
            states_d, actions_d, ref_d, rewards_d, dones_d,
            gamma=gamma, stride=stride, source="online",
        )
        # T=8, C=5, stride=2 -> starts 0 and 2 only.
        self.assertEqual(added_done, 2)
        unique_done = {}
        batch_done = buf_done.sample(200, device="cpu")
        for i in range(len(batch_done["state"])):
            idx = int(round(float(batch_done["state"][i, 0].item()) - 500.0))
            unique_done[idx] = (
                float(batch_done["reward"][i]),
                float(batch_done["done"][i]),
            )
        # t=0 stops at done index 1: r0 + gamma * r1, done=1.
        self.assertAlmostEqual(
            unique_done[0][0], float(rewards_d[0] + gamma * rewards_d[1]), places=4
        )
        self.assertGreater(unique_done[0][1], 0.5)
        # t=2 has no done between 2..6: full C-step discounted sum.
        expected_reward_2 = sum(gamma ** k * rewards_d[2 + k] for k in range(C))
        self.assertAlmostEqual(unique_done[2][0], float(expected_reward_2), places=4)
        self.assertLess(unique_done[2][1], 0.5)

    # ------------------------------------------------------------------
    # 5) TestTubeRLEnv critical reset + chunk stepping (MuJoCo)
    # ------------------------------------------------------------------
    def test_test_tube_rl_env_critical_reset_and_chunk_step(self):
        TestTubeRLEnv = _import_test_tube_env()
        xml_path = str(_ROOT / "asset" / "example_scene_test_tube.xml")
        image_size = 64
        env = TestTubeRLEnv(
            xml_path=xml_path,
            chunk_size=5,
            target_hole_idx=1,
            randomize_hole=False,
            mode="critical",
            reward_mode="sparse",
            max_chunks=4,
            image_size=image_size,
            headless=True,
            seed=0,
        )
        try:
            obs = env.reset_to_insert_phase(xy_jitter=0.012, z_jitter=0.006)
            self.assertEqual(env.episode_mode, "critical")
            self.assertIn("observation.image", obs)
            self.assertIn("observation.wrist_image", obs)
            self.assertIn("observation.state", obs)
            self.assertIn("proprio", obs)
            self.assertIn("task", obs)
            self.assertEqual(tuple(obs["observation.image"].shape), (3, image_size, image_size))
            self.assertEqual(tuple(obs["observation.wrist_image"].shape), (3, image_size, image_size))
            self.assertEqual(tuple(obs["observation.state"].shape), (6,))
            self.assertEqual(tuple(obs["proprio"].shape), (13,))
            self.assertIsInstance(obs["task"], str)
            self.assertGreaterEqual(float(obs["observation.image"].min()), 0.0)
            self.assertLessEqual(float(obs["observation.image"].max()), 1.0)
            self.assertTrue(np.isfinite(obs["proprio"]).all())

            # Tube starts gripped above the target hole (critical-phase reset).
            p_tube_init = np.asarray(env.p_tube_init, dtype=np.float64)
            p_hole_bottom = np.asarray(env.p_hole_bottom, dtype=np.float64)
            p_tcp_init = np.asarray(env.p_tcp_init, dtype=np.float64)
            self.assertLess(
                float(np.linalg.norm(p_tube_init[:2] - p_hole_bottom[:2])), 0.03
            )
            self.assertGreater(float(p_tube_init[2]), float(p_hole_bottom[2]) + 0.02)
            self.assertLess(float(p_tube_init[2]), float(p_tcp_init[2]))
            self.assertLess(
                float(np.linalg.norm(p_tube_init[:2] - p_tcp_init[:2])), 0.03
            )
            self.assertLess(abs(float(p_tcp_init[2] - p_tube_init[2]) - 0.143), 0.02)

            # Actual tube after the settle steps: still upright and held near TCP.
            p_tube_actual, R_tube = env.base_env.get_tube_pose()
            p_tube_actual = np.asarray(p_tube_actual, dtype=np.float64)
            self.assertGreater(float(R_tube[2, 2]), 0.85)
            self.assertLess(
                float(np.linalg.norm(p_tube_actual[:2] - p_hole_bottom[:2])), 0.06
            )
            self.assertGreater(float(p_tube_actual[2]), float(p_hole_bottom[2]) + 0.01)
            self.assertLess(
                float(np.linalg.norm(p_tube_actual[:2] - p_tcp_init[:2])), 0.06
            )
            self.assertLess(
                abs(float(p_tcp_init[2] - p_tube_actual[2]) - 0.143), 0.06
            )
            gripper_qpos = float(
                np.asarray(env.base_env.env.get_qpos_joint("rh_r1")).reshape(-1)[0]
            )
            self.assertGreater(gripper_qpos, 0.1)

            # step_chunk shapes and intermediate observation list.
            action_chunk = np.tile(
                np.concatenate(
                    [np.asarray(obs["observation.state"], dtype=np.float32), np.array([0.85], dtype=np.float32)]
                ),
                (5, 1),
            ).astype(np.float32)
            next_obs, chunk_reward, done, info = env.step_chunk(action_chunk)
            executed = int(info["executed_steps"])
            self.assertGreaterEqual(executed, 1)
            self.assertLessEqual(executed, 5)
            self.assertIsInstance(done, bool)
            self.assertIsInstance(chunk_reward, float)
            self.assertIsInstance(info["success"], bool)
            self.assertEqual(len(info["step_obs"]), executed + 1)
            self.assertEqual(tuple(info["step_actions"].shape), (executed, 7))
            self.assertEqual(tuple(info["step_rewards"].shape), (executed,))
            self.assertEqual(tuple(info["step_dones"].shape), (executed,))
            self.assertEqual(tuple(next_obs["observation.image"].shape), (3, image_size, image_size))
            self.assertEqual(tuple(next_obs["observation.wrist_image"].shape), (3, image_size, image_size))
            self.assertEqual(tuple(next_obs["observation.state"].shape), (6,))
            self.assertEqual(tuple(next_obs["proprio"].shape), (13,))
            self.assertIsInstance(next_obs["task"], str)
        finally:
            env.close()

    # ------------------------------------------------------------------
    # 6) End-to-end mock pipeline: Stage 1 (5 steps) + Stage 2 (2 eps + UTD)
    # ------------------------------------------------------------------
    def test_end_to_end_mock_online_rl_smoke(self):
        from rlt.train.train_rl_token import save_rl_token_checkpoint
        from rlt.train.train_rlt_online import (
            _to_numpy_chunk,
            build_agent,
            build_rl_token_model,
            obs_to_batch,
            save_online_checkpoint,
        )

        TestTubeRLEnv = _import_test_tube_env()
        torch.manual_seed(0)
        np.random.seed(0)
        device = torch.device("cpu")
        chunk_size, action_dim = 5, 7

        # ---------------- Stage 1: RL token on frozen DummyVLA features ----
        vla = DummyVLAWrapper(
            embed_dim=32, num_tokens=8, chunk_size=chunk_size,
            action_dim=action_dim, device="cpu",
        )
        obs_batch = {
            "observation.image": torch.rand(4, 3, 64, 64),
            "observation.wrist_image": torch.rand(4, 3, 64, 64),
            "observation.state": torch.randn(4, 6) * 0.2,
            "proprio": torch.randn(4, 13) * 0.2,
            "task": ["Pick up the test tube and insert it into the center hole of the rack."] * 4,
        }
        with torch.no_grad():
            z_features = vla.extract_embeddings(obs_batch)
        self.assertEqual(tuple(z_features.shape), (4, 8, 32))

        rl_token = RLTokenEncoderDecoder(
            embed_dim=32, token_dim=16, num_encoder_layers=1,
            num_decoder_layers=1, num_heads=4, mlp_ratio=2.0, dropout=0.0,
        )
        optimizer = torch.optim.Adam(rl_token.parameters(), lr=1e-3)
        stage1_losses = []
        for _ in range(5):
            loss, z_rl = rl_token.compute_loss(z_features)
            self.assertEqual(tuple(z_rl.shape), (4, 16))
            self.assertTrue(bool(torch.isfinite(loss).item()))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            stage1_losses.append(float(loss.detach().item()))
        self.assertTrue(all(math.isfinite(v) for v in stage1_losses))
        rl_token.freeze()

        # Save Stage 1 checkpoint and reload through the Stage 2 loader.
        stage1_cfg = {
            "rl_token": {
                "token_dim": 16,
                "num_encoder_layers": 1,
                "num_decoder_layers": 1,
                "num_heads": 4,
                "mlp_ratio": 2.0,
                "dropout": 0.0,
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "rl_token.pt"
            save_rl_token_checkpoint(ckpt_path, rl_token, stage1_cfg, vla_embed_dim=32, step=5)
            loaded_token, _ = build_rl_token_model(stage1_cfg, 32, device, ckpt_path)
            rl_token.eval()
            loaded_token.eval()
            with torch.no_grad():
                self.assertTrue(
                    torch.allclose(rl_token.encode(z_features), loaded_token.encode(z_features), atol=1e-5)
                )
        rl_token.freeze()

        # ---------------- Stage 2: warmup + 2 online episodes + UTD=5 ------
        xml_path = str(_ROOT / "asset" / "example_scene_test_tube.xml")
        env = TestTubeRLEnv(
            xml_path=xml_path,
            chunk_size=chunk_size,
            target_hole_idx=1,
            randomize_hole=False,
            mode="critical",
            reward_mode="sparse",
            max_chunks=2,
            image_size=64,
            headless=True,
            seed=0,
        )
        try:
            state_dim = int(loaded_token.token_dim) + int(env.proprio_dim)
            self.assertEqual(state_dim, 29)
            agent = RLTAgent(
                state_dim=state_dim,
                chunk_size=chunk_size,
                action_dim=action_dim,
                hidden_dims=(32, 32),
                fixed_std=0.03,
                ref_dropout_prob=0.5,
                beta=1.0,
                gamma=0.99,
                tau=0.005,
                actor_lr=3e-4,
                critic_lr=3e-4,
                critic_updates_per_actor=2,
                device="cpu",
            )
            buffer = ChunkReplayBuffer(
                capacity=128, state_dim=state_dim, chunk_size=chunk_size, action_dim=action_dim
            )
            utd_ratio = 5

            def _encode_state(o):
                ob = obs_to_batch(o, device)
                with torch.no_grad():
                    z_o = vla.extract_embeddings(ob)
                    z_rl_o = loaded_token.encode(z_o)
                    prop_o = ob["proprio"].to(dtype=torch.float32)
                    return torch.cat([z_rl_o.to(torch.float32), prop_o], dim=-1).squeeze(0).cpu().numpy()

            # Warmup with VLA reference chunks (use full-task reset so the
            # scripted mock reference produces at least one C-step chunk).
            obs = env.reset(seed=0, mode="full")
            states = [_encode_state(obs)]
            actions_w, refs_w, rewards_w, dones_w, interventions_w = [], [], [], [], []
            for _ in range(2):
                obs_b = obs_to_batch(obs, device)
                with torch.no_grad():
                    ref_w = vla.sample_reference_chunk(obs_b, chunk_size=chunk_size)
                ref_np = _to_numpy_chunk(ref_w, chunk_size, action_dim)
                next_obs, _r, done_w, info_w = env.step_chunk(ref_np)
                executed_w = int(info_w["executed_steps"])
                for i in range(executed_w):
                    states.append(_encode_state(info_w["step_obs"][i + 1]))
                    actions_w.append(info_w["step_actions"][i])
                    refs_w.append(ref_np[i] if i < len(ref_np) else ref_np[-1])
                    rewards_w.append(float(info_w["step_rewards"][i]))
                    dones_w.append(bool(info_w["step_dones"][i]))
                    interventions_w.append(False)
                obs = next_obs
                if done_w:
                    break
            added_warmup = buffer.add_trajectory_with_stride(
                np.asarray(states, dtype=np.float32),
                np.asarray(actions_w, dtype=np.float32),
                np.asarray(refs_w, dtype=np.float32),
                np.asarray(rewards_w, dtype=np.float32),
                np.asarray(dones_w, dtype=np.float32),
                gamma=agent.gamma,
                stride=2,
                source="vla_warmup",
                interventions=np.asarray(interventions_w, dtype=bool),
            )
            self.assertGreaterEqual(added_warmup, 1)
            self.assertGreaterEqual(len(buffer), 1)

            total_critic_updates = 0
            total_actor_updates = 0
            total_updates = 0
            for ep in range(2):
                obs = env.reset(seed=10 + ep, mode="critical")
                states = [_encode_state(obs)]
                actions, refs, rewards, dones, interventions = [], [], [], [], []
                for _chunk in range(1):  # one chunk per episode keeps smoke fast
                    obs_b = obs_to_batch(obs, device)
                    with torch.no_grad():
                        z = vla.extract_embeddings(obs_b)
                        z_rl = loaded_token.encode(z)
                        proprio = obs_b["proprio"].to(dtype=torch.float32)
                        rl_state = torch.cat([z_rl.to(torch.float32), proprio], dim=-1)
                        ref = vla.sample_reference_chunk(obs_b, chunk_size=chunk_size)
                    self.assertEqual(tuple(rl_state.shape), (1, state_dim))
                    action_t = agent.select_action(rl_state, ref, deterministic=False)
                    action_np = _to_numpy_chunk(action_t, chunk_size, action_dim)
                    ref_np = _to_numpy_chunk(ref, chunk_size, action_dim)
                    next_obs, _r, done, info = env.step_chunk(action_np)
                    executed = int(info["executed_steps"])
                    for i in range(executed):
                        states.append(_encode_state(info["step_obs"][i + 1]))
                        actions.append(info["step_actions"][i])
                        refs.append(ref_np[i] if i < len(ref_np) else ref_np[-1])
                        rewards.append(float(info["step_rewards"][i]))
                        dones.append(bool(info["step_dones"][i]))
                        interventions.append(False)
                    obs = next_obs

                    # UTD=5 updates after each executed chunk.
                    for _u in range(utd_ratio):
                        batch = buffer.sample(8, device=device)
                        metrics = agent.update(batch)
                        total_updates += 1
                        total_critic_updates = int(metrics["critic_updates"])
                        total_actor_updates = int(metrics["actor_updates"])
                        self.assertTrue(math.isfinite(float(metrics["critic_loss"])))
                        self.assertTrue(math.isfinite(float(metrics["actor_loss"])))
                    self.assertEqual(total_updates, (ep + 1) * utd_ratio)

                if actions:
                    added = buffer.add_trajectory_with_stride(
                        np.asarray(states, dtype=np.float32),
                        np.asarray(actions, dtype=np.float32),
                        np.asarray(refs, dtype=np.float32),
                        np.asarray(rewards, dtype=np.float32),
                        np.asarray(dones, dtype=np.float32),
                        gamma=agent.gamma,
                        stride=2,
                        source="online",
                        interventions=np.asarray(interventions, dtype=bool),
                    )
                    self.assertGreaterEqual(added, 0)

            self.assertEqual(total_updates, 2 * utd_ratio)
            # 2 critic updates per actor update over all updates.
            self.assertEqual(total_critic_updates, total_updates)
            self.assertEqual(total_actor_updates, total_updates // 2)

            # Checkpoint save/load round-trip for Stage 2.
            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt = save_online_checkpoint(tmpdir, stage1_cfg, agent, loaded_token, episode=2)
                self.assertTrue(ckpt.is_file())
                reload_cfg = {
                    "vla": {"chunk_size": chunk_size, "action_dim": action_dim},
                    "online_rl": {
                        "hidden_dims": [32, 32],
                        "fixed_std": 0.03,
                        "ref_dropout_prob": 0.5,
                        "beta": 1.0,
                        "gamma": 0.99,
                        "tau": 0.005,
                        "actor_lr": 3e-4,
                        "critic_lr": 3e-4,
                        "critic_updates_per_actor": 2,
                    },
                }
                reloaded_agent = build_agent(reload_cfg, state_dim, env, device, ckpt)
                for p1, p2 in zip(agent.actor.parameters(), reloaded_agent.actor.parameters()):
                    self.assertTrue(torch.allclose(p1.detach(), p2.detach(), atol=1e-6))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
