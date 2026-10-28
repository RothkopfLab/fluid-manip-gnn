# Learning Particle Dynamics Subject to Rigid Body Manipulations Using Graph Neural Networks

Official implementation of our LoG 2025 paper, by Niteesh Midlagajni and Constantin A. Rothkopf.


[Project page](https://rothkopflab.github.io/fluid-manip-gnn/) | [Paper](https://arxiv.org/abs/2509.03446)

<p align="center">
  <img src="assets/Utah_teapot.gif" width="80%"/>
</p>

A graph neural network simulator specifically designed for simulating liquids interacting with dynamic rigid objects of arbitrary shape.

Written in **JAX**, using [Haiku](https://github.com/google-deepmind/dm-haiku) and [Jraph](https://github.com/google-deepmind/jraph).

More rollouts and baseline comparisons are on the [project page](https://rothkopflab.github.io/fluid-manip-gnn/).

## Installation

This project uses [uv](https://docs.astral.sh/uv/) to install and run.

```
git clone https://github.com/RothkopfLab/fluid-manip-gnn.git
cd fluid-manip-gnn
uv sync
```

## Dataset

Test sets for `martini_vase`, `martini_bottle` and `wine_beaker` are available on [figshare](https://doi.org/10.6084/m9.figshare.29135945). Please download them and place them under `datasets/`:

```
datasets/[DATASET_NAME]/
├── metadata.json   # object meshes, connectivity radius, max node/edge counts
├── train/          # simulation_*.h5 (training only)
├── valid/          # simulation_*.h5 (training only)
└── test/           # simulation_*.h5
```

Object meshes referenced in `metadata.json` are loaded from `ObjectFiles/`.

The full training dataset (~40 GB) is available on request. Training data uses the same `simulation_*.h5` format as the test sets, so custom datasets can be created by following the format below.

Each `simulation_*.h5` file holds one trajectory, with one group per time step (`graph_0`, `graph_1`, …). Each group contains a window of 7 frames: 6 input frames, followed by the next frame as the one-step prediction target.

| Key | Shape | Description |
|---|---|---|
| `liq_position` | (7, N_liq, 3) | Liquid particle positions |
| `mesh_position` | (7, N_vert, 3) | Vertex positions of all objects, concatenated |
| `mesh_pose` | (N_obj, 7, 6) | Object poses: position (xyz) and Euler angles (xyz, degrees) |
| `particle_types` | (N_vert,) | Index of the object each vertex belongs to, in the order of `collision_mesh` |

In `metadata.json`, each `collision_mesh` entry is `[obj_file, object_type, num_vertices]`, where `object_type` is 0 for manipulated objects and 1 for fixed objects (one-hot encoded as a node feature).

## Inference

A trained model is provided in `models/trained_martini_vase`. To roll out the model on the test split of a dataset:

```
uv run train.py --mode=eval_rollout --data_path=datasets/[DATASET_NAME] --model_path=models/trained_martini_vase --output_path=output/[OUTPUT_NAME]
```

The rollouts are saved as `output/[OUTPUT_NAME]/rollout_test_*.npz`, and the per-trajectory and average MSE and Chamfer distance are written to `output/[OUTPUT_NAME]/log.txt`.

To visualise a rollout:

```
uv run rollout_vis.py --gt_flag=1 --obj_node_flag=1 --rollout_folder=output/[OUTPUT_NAME] --rollout_id=0
```

## Training

To train a model from scratch:

```
uv run train.py --mode=train --data_path=datasets/[DATASET_NAME] --model_path=models/[MODEL_NAME] --batch_size=[BATCH_SIZE]
```

Checkpoints are saved to `--model_path` every 10k steps (`model_checkpoint_globalstep_*.pkl`) and after every epoch (`epoch_*.pkl`), together with TensorBoard logs in `--model_path/logs`.
Re-running the same command resumes from the latest `model_checkpoint_globalstep_*.pkl`, including the optimizer state and learning rate schedule.

## Citation

```bibtex
@inproceedings{midlagajni2025learning,
  title     = {Learning Particle Dynamics Subject to Rigid Body Manipulations Using Graph Neural Networks},
  author    = {Midlagajni, Niteesh and Rothkopf, Constantin A.},
  booktitle = {Proceedings of the Fourth Learning on Graphs Conference},
  series    = {Proceedings of Machine Learning Research},
  volume    = {338},
  publisher = {PMLR},
  year      = {2025}
}
```

## Acknowledgments

This code builds on the following open-source work by Google DeepMind, and we thank the authors for making it available:

- **[Inverse Design for Fluid-Structure Interactions using Graph Network Simulators](https://github.com/google-deepmind/inverse_design)** (Allen et al., NeurIPS 2022)
- **[Learning to Simulate Complex Physics with Graph Networks](https://github.com/google-deepmind/deepmind-research/tree/master/learning_to_simulate)** (Sanchez-Gonzalez et al., ICML 2020)

Files adapted from these repositories keep their original copyright notice and state that they were modified.

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE).
