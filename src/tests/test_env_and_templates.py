# Unit tests for our 3D cave maps, MCEnv wrapper, and model templates
# Run from repo root with: pytest -v

from gymnasium.utils.env_checker import check_env
import numpy as np

from src.cave_maps import CAVE_MAPS, compile_map_to_mc_commands, get_cave_map
from src.environment import DiscreteAction, EgocentricAction, MCEnv
from src.utils.training_utils import cave_metadata
from src.evaluate import evaluate_agent, load_agents
from src.models import A2C, DQN, PG, PPOAgent, RandomAgent, QLearningAgent


def test_cave_maps_registry_and_commands():
    # make sure easy, medium, and hard caves all have diamonds and generate valid mc commands
    for name in ("easy_cave", "medium_cave", "hard_cave"):
        cmap = get_cave_map(name)
        assert name in CAVE_MAPS
        assert cmap.total_diamonds >= 1
        assert cmap.grid.shape == (cmap.width, cmap.height, cmap.length)
        cmds = compile_map_to_mc_commands(cmap)
        assert any("minecraft:diamond_ore" in c for c in cmds)
        assert any("minecraft:iron_pickaxe" in c for c in cmds)


def test_mc_env_gymnasium_and_all_caves_solvable():
    # verify MCEnv passes gymnasium's check_env and that all 3 starter maps can be solved
    env = MCEnv(map_name="easy_cave", mode="fast_sim", max_steps=50)
    try:
        check_env(env, skip_render_check=True)
        obs, info = env.reset(seed=50)
        assert obs.shape == (34,)
        assert obs.dtype == np.float32
        assert 0 <= info["state_id"] < env.state_space_size

        # check render() returns a 224x224 rgb image
        frame = env.render()
        assert frame.shape == (224, 224, 3) and frame.dtype == np.uint8

        # easy_cave: walk 4 east and 3 south around lava to (5, 1, 4), then mine diamond at (5, 1, 5)
        for act in (
            DiscreteAction.MOVE_EAST,
            DiscreteAction.MOVE_EAST,
            DiscreteAction.MOVE_EAST,
            DiscreteAction.MOVE_EAST,
            DiscreteAction.MOVE_SOUTH,
            DiscreteAction.MOVE_SOUTH,
            DiscreteAction.MOVE_SOUTH,
            DiscreteAction.MINE,
        ):
            obs, reward, terminated, truncated, info = env.step(int(act))

        assert info["diamonds_collected"] == 1
        assert info["is_success"] is True
        assert terminated is True
    finally:
        env.close()

    # medium_cave: walk around lava trench, mine through stone wall at z=7, then mine diamond at (7, 1, 8)
    med_env = MCEnv(map_name="medium_cave", mode="fast_sim", max_steps=50)
    try:
        med_env.reset(seed=50)
        med_actions = (
            [DiscreteAction.MOVE_EAST] * 6
            + [DiscreteAction.MOVE_SOUTH] * 5
            + [DiscreteAction.MINE, DiscreteAction.MINE]
        )
        for act in med_actions:
            obs, reward, terminated, truncated, info = med_env.step(int(act))
        assert info["diamonds_collected"] == 1
        assert terminated is True
    finally:
        med_env.close()

    # hard_cave: collect both diamonds at (2, 1, 9) and (10, 1, 10)
    hard_env = MCEnv(map_name="hard_cave", mode="fast_sim", max_steps=50)
    try:
        hard_env.reset(seed=50)
        hard_actions = (
            [DiscreteAction.MOVE_SOUTH] * 8
            + [DiscreteAction.MOVE_EAST, DiscreteAction.MINE]
            + [DiscreteAction.MOVE_SOUTH]
            + [DiscreteAction.MOVE_EAST] * 7
            + [DiscreteAction.MINE]
        )
        for act in hard_actions:
            obs, reward, terminated, truncated, info = hard_env.step(int(act))
        assert info["diamonds_collected"] == 2
        assert info["all_diamonds_mined"] is True
        assert info["is_success"] is True
        assert terminated is True
    finally:
        hard_env.close()

    # partial diamond + lava death on hard_cave should NOT count as a success
    partial_env = MCEnv(map_name="hard_cave", mode="fast_sim", max_steps=50)
    try:
        partial_env.reset(seed=50)
        partial_actions = (
            [DiscreteAction.MOVE_SOUTH] * 8
            + [DiscreteAction.MOVE_EAST, DiscreteAction.MINE]
            + [DiscreteAction.MOVE_EAST] * 3
            + [DiscreteAction.MOVE_NORTH]
        )
        for act in partial_actions:
            obs, reward, terminated, truncated, info = partial_env.step(int(act))
        assert info["diamonds_collected"] == 1
        assert info["in_lava"] is True
        assert info["is_success"] is False
        assert terminated is True
    finally:
        partial_env.close()


def test_model_skeletons_instantiate():
    # check that RandomAgent evaluates and all model classes initialize cleanly
    env = MCEnv(map_name="easy_cave", mode="fast_sim", max_steps=30)
    try:
        rand_agent = RandomAgent(env.action_space.n, seed=1)
        metrics = evaluate_agent(
            env,
            select_action_fn=lambda obs, info: rand_agent.act(obs),
            n_eval_episodes=5,
            seed=1,
        )
        assert "success_rate" in metrics

        q_agent = QLearningAgent(cave_metadata(env))
        assert q_agent.values(env.reset(seed=50)[0]).shape == (6,)

        dqn_agent = DQN(s_size=env.obs_dim, a_size=env.action_space.n)
        dqn_agent.replay_buffer.push(
            np.zeros(34, dtype=np.float32), 0, -1.0, np.zeros(34, dtype=np.float32), False
        )
        assert len(dqn_agent.replay_buffer) == 1

        pg_agent = PG(s_size=env.obs_dim, a_size=env.action_space.n)
        a2c_agent = A2C(s_size=env.obs_dim, a_size=env.action_space.n, h_size=64)
        ppo_agent = PPOAgent(s_size=env.obs_dim, a_size=env.action_space.n)
        assert pg_agent.policy is not None
        assert a2c_agent.actor is not None
        assert ppo_agent.net is not None
    finally:
        env.close()


def test_a2c_loads_configured_critic(tmp_path):
    filenames = ("custom_actor.npz", "custom_critic.npz")
    original = A2C(h_size=8)
    original.save(tmp_path / filenames[0], tmp_path / filenames[1])

    agents, _ = load_agents(tmp_path, checkpoints={"A2C": filenames})
    for actual, expected in zip(agents["A2C"].critic.parameters(), original.critic.parameters()):
        np.testing.assert_array_equal(actual.detach().numpy(), expected.detach().numpy())


def test_evaluation_reports_keep_previous_runs(tmp_path, monkeypatch):
    from src.evaluate import save_results
    from src.utils import reports

    monkeypatch.setattr(reports, "EVALUATIONS_DIR", tmp_path)
    paths = []
    for policy in ("greedy", "stochastic", "greedy"):
        report = {"settings": {"runs": [{"policy": policy}]}, "results": [{"policy_mode": policy}]}
        path = save_results(report)
        assert path.name.startswith(policy + "-")
        paths.append(path)
    assert len(set(paths)) == 3
    for path in paths:
        assert (path / "evaluation_all_caves.csv").is_file()
        assert (path / "evaluation_all_caves.json").is_file()


def test_jump_rule_follows_loaded_cave_for_both_action_spaces():
    from dataclasses import replace

    easy = get_cave_map("easy_cave")
    # Hold the layout constant for the first reset, then check every registered map.
    generated = replace(easy, name="proc_in_dist_s200000")
    for mode, jump in [("cardinal", DiscreteAction.JUMP), ("egocentric", EgocentricAction.JUMP_FORWARD)]:
        env = MCEnv(action_mode=mode)
        try:
            for cave, start in [(easy, (6, 1, 5)), (generated, (6, 1, 5)),
                                (get_cave_map("medium_cave"), (8, 1, 8)),
                                (get_cave_map("hard_cave"), (3, 1, 9))]:
                env.reset(options={"cave_map": cave})
                env._agent_pos = list(start)
                env._agent_yaw = 90.0
                _, _, _, _, info = env.step(int(jump))
                assert info["pos"] == ((5, 2, 5) if cave is generated else start)
        finally:
            env.close()
