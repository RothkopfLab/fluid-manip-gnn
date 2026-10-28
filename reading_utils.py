import os
import numpy as np
from torch.utils.data import Dataset
from jraph import GraphsTuple
import jax.numpy as jnp
import h5py


# New SimulationDataset
class GraphDataset_torch(Dataset):
    def __init__(self, data_dir, mesh_pt_type_list):
        self.data_dir = data_dir
        self.mesh_pt_type_list = mesh_pt_type_list # pt_type for each mesh object, e.g. [0, 1, 1]: 0 = manipulated, 1 = fixed
        self.file_list = [f for f in os.listdir(data_dir) if f.endswith('.h5')]
        self.sim_lengths = []
        
        for file in self.file_list:
            with h5py.File(os.path.join(data_dir, file), 'r') as hf:
                self.sim_lengths.append(len(hf.keys()))
        
        self.cumulative_lengths = np.cumsum([0] + self.sim_lengths)

    def __len__(self):
        return self.cumulative_lengths[-1]

    def __getitem__(self, idx):
        file_idx = np.searchsorted(self.cumulative_lengths, idx, side='right') - 1
        local_idx = idx - self.cumulative_lengths[file_idx]
        
        file_path = os.path.join(self.data_dir, self.file_list[file_idx])
        
        with h5py.File(file_path, 'r') as hf:
            graph_key = list(hf.keys())[local_idx]
            graph_data = hf[graph_key]

            pos_liq = graph_data['liq_position']
            pos_liq = np.transpose(pos_liq, (1, 0, 2))
            target_liq_position = pos_liq[:, -1]

            pos_mesh_nodes = graph_data['mesh_position']
            pos_mesh_nodes = np.transpose(pos_mesh_nodes, (1, 0, 2))[:, :-1][np.newaxis]

            #full pose of shape (1, 3, hist,6)
            pose_mesh = graph_data['mesh_pose'][:, :-1][jnp.newaxis] 


            nodes = {
                'liq_position': jnp.array(pos_liq[:, :-1]), # shape (num_particles, hist, 3)
                'mesh_position': jnp.array(pos_mesh_nodes), # shape (1, num_mesh_vertices, hist, 3)
                'mesh_pose': jnp.array(pose_mesh), # shape (1, num_mesh, hist, 6)
                'particle_type': jnp.array(graph_data['particle_types']), # shape (num_mesh_vertices,)
                'particle_type_obj': jnp.array(self.mesh_pt_type_list), # shape (num_mesh_objects,)
                'target': jnp.array(target_liq_position) # shape (num_particles, 3)
            }

            graph_tuple = GraphsTuple(
                nodes=nodes,
                edges={},
                senders=jnp.array([]),
                receivers=jnp.array([]),
                globals=None,
                n_node=jnp.array([pos_liq.shape[0]]),
                n_edge=jnp.array([0])
            )

            return graph_tuple
