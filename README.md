# Learning to mine diamonds in Minecraft

Can an agent find every diamond in a cave it has never seen? We started with a 2D grid, trained five reinforcement learning agents on one fixed 3D cave, then tested how training across generated layouts changes performance.

## Contributors

**CS 175** · Sarah Matsuura, Ryan Huynh and Nickolas Yang

## Demo

Open [portfolio/index.html](portfolio/index.html) locally in a browser to watch the demos and explore the findings. The [research notebook](project.ipynb) covers the experiments in detail.

<table>
  <tr>
    <td align="center" valign="top">
      <img src="demos/demo_2d_preview.gif" height="248" alt="2D Grid MVP Q-Learning Demo"><br>
      <sub><b>2D Grid MVP (Q-Learning)</b>: Seed 59 rollout reaching the diamond in 5 steps (return 9.6, 0 lava hits).</sub>
    </td>
    <td align="center" valign="top">
      <img src="demos/demo_3d_preview.gif" height="248" alt="Live 3D Minecraft 1.21 Flagship SB3 PPO Demo"><br>
      <sub><b>Live 3D Minecraft 1.21 (Flagship Egocentric SB3 PPO)</b>: Finish highlight (steps 19–25) on unseen procedural cave <code>#200033</code> (11x6x11), clearing 2/2 diamonds in 25 steps (0 lava hits) via CraftGround.</sub>
    </td>
  </tr></table>

The [2D success](demos/success.mp4), [timeout](demos/stuck.mp4), [lava](demos/lava.mp4) and [Minecraft replay](demos/flagship_3d_preview.mp4) also play separately. [Full 720p recordings](https://drive.google.com/drive/folders/1EXONROrmXcMDJErIOP3tXzlNtt1PXMF3) are on Google Drive.

## Requirements and setup

### Local simulator

From the repository root, set up Python 3.11 for CPU simulation on macOS or Linux. Java is optional for this workflow.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install "numpy>=1.26,<2" torch -r requirements-colab.txt pygame jupyter nbconvert ipykernel
python -m pytest -q
jupyter notebook project.ipynb
```

Choose the environment's kernel and run all cells. The notebook loads saved weights and training logs. For CPU-only Linux, install Torch first with `pip install torch --index-url https://download.pytorch.org/whl/cpu` to avoid CUDA downloads.

<details>
<summary>Optional live Minecraft 1.21 setup</summary>

For live CraftGround runs use a separate Python 3.11 environment, OpenJDK 21 and a project path without spaces. Set `JAVA_HOME` to the JDK directory.

```sh
python3.11 -m venv .venv-live
source .venv-live/bin/activate
pip install -r requirements.txt
python -m src.test_craftground --mode craftground
python -m src.render_3d_demos --smoke
```

</details>

## Train and evaluate

You can evaluate the bundled 3D models immediately. **Retraining can overwrite weights and logs** in `src/outputs/`. Use a separate copy to preserve the originals.

### Evaluate saved models

```sh
python -m src.evaluate --protocol greedy
python -m src.evaluate --protocol stochastic
python -m src.procedural_study evaluate
```

- **Fixed caves** — The first two commands default to 50 attempts per agent on `easy_cave` and skip missing checkpoints. See [notebook section 8](project.ipynb) for the three-map comparison.
- **Full benchmark** — The third command tests 12 models on three fixed maps and three groups of generated caves using both protocols. It prefers the best multi-cave checkpoint and falls back to the final one.
- **Action selection** — Greedy picks the highest-ranked move. Stochastic evaluation samples from learned action probabilities or uses 5% random exploration for value-based agents.

Each command prints a new report folder under [src/outputs/evaluations/](src/outputs/evaluations/). The notebook’s procedural analysis and plotting script read the [bundled study](src/outputs/procedural_study/) by default.

### Train the five fixed-cave agents

Each trainer learns on the easy cave and saves its final weights. Rerun the evaluation commands above to test new weights.

```sh
python -m src.models.q_learning.train
python -m src.models.dqn.train
python -m src.models.policy_gradient.train
python -m src.models.actor_critic.train
python -m src.models.ppo.train
```

### Train on generated caves

The full run is compute-intensive. It includes 6,000 DQN episodes and five PPO configurations totaling 55 million steps.

```sh
python -m src.procedural_study train-dqn-multicave
python -m src.procedural_study train-sb3
```

### Run the 2D demo

```sh
python -m src.models.q_learning_2d.train
python -m src.evaluate_2d
```

Train first to create the Q-table. Otherwise only Random runs. The interactive Pygame demo uses seed 54 and the recordings use seed 59.

<details>
<summary>Plotting and optional Colab training</summary>

Plot the bundled study with `python -m src.plot_procedural_study`.

To rebuild the study reports for plotting **in a separate training copy**, replace the procedural evaluation command above with the following command. It writes the three report files directly beside the trained models and overwrites any existing study reports there. Then run the plotting command.

```sh
python -c 'from src.procedural_study import STUDY_DIR, run_unified_evaluation; run_unified_evaluation(report_dir=STUDY_DIR)'
```

For GPU training in `fast_sim` mode (no Java or CraftGround needed), install `requirements-colab.txt` and open `src/colab_train.ipynb` in Google Colab, or run from the terminal with `google-colab-cli` (after a one-time `colab whoami` login). The helper defaults to a `T4` GPU (use `--gpu L4` for heavier runs) and syncs local `src/` edits and `src/outputs/` artifacts automatically:

```sh
python -m src.colab_runner up --gpu T4
python -m src.colab_runner run --module src.models.dqn.train
python -m src.colab_runner stop
```

Pass `--ephemeral` to `run` to stop the VM automatically when a job finishes, or `--drive-dir <folder>` to back up `src/outputs/` to Google Drive.

</details>

## RL methods implemented

| Method | How it learns |
| --- | --- |
| Q-learning | Stores a score for each action in each state in a table. |
| Deep Q-Network (DQN) | Uses a neural network to estimate action scores. |
| REINFORCE | Makes actions that led to higher returns more likely. |
| Advantage Actor-Critic (A2C) | Uses a second model, the critic, to estimate whether an action worked out better than expected. |
| Proximal Policy Optimization (PPO) | Updates action probabilities while limiting large changes to the policy. |

We also tested five Stable-Baselines3 PPO variants on generated caves. Our strongest model used a 7 × 5 × 7 view of nearby blocks that rotates with the agent.

## Quick summary of findings

**Fixed caves.** All five agents cleared the training cave in 50/50 greedy attempts. Only A2C and PPO cleared medium. None cleared hard. The PPO agent trained across many layouts cleared all three.

**Unseen caves.** We tested that same multi-cave PPO agent in the simulator on 50 new layouts per size (seed 50). A clear requires collecting every diamond.

| Cave size | Greedy clears | Sampled clears | Greedy lava deaths | Sampled lava deaths | Greedy timeouts | Sampled timeouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training size | 47 | 49 | 0 | 0 | 3 | 1 |
| Larger | 39 | 50 | 3 | 0 | 8 | 0 |
| Extra large | 31 | 44 | 2 | 4 | 17 | 2 |

On extra-large caves, sampling raised the clear rate from **62% to 88%**. Timeouts dropped from 17 to 2, while lava deaths rose from 2 to 4. Trying a different move helped the agent escape loops but also carried risk.

**Comparison limits.** Fixed maps allow jumps onto stone ledges only. Generated caves also allow jumps onto diamond ore and bedrock with enough headroom. The original benchmark in notebook section 10.1 predates the restored fixed-map rule.
