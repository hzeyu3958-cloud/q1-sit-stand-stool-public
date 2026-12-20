import torch, numpy as np
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg, MujocoCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.envs import mdp as base_mdp
from src.assets.robots import get_q1_robot_cfg, Q1_ACTION_SCALE

rcfg = get_q1_robot_cfg()
cfg = ManagerBasedRlEnvCfg(
  decimation=10,
  scene=SceneCfg(terrain=TerrainEntityCfg(terrain_type="plane"), num_envs=1, entities={"robot": rcfg}),
  observations={"actor": ObservationGroupCfg(terms={"joint_pos": ObservationTermCfg(func=base_mdp.joint_pos_rel)}, concatenate_terms=True)},
  actions={"joint_pos": JointPositionActionCfg(entity_name="robot", actuator_names=(".*",), scale=Q1_ACTION_SCALE, use_default_offset=True)},
  rewards={}, terminations={}, commands={},
  sim=SimulationCfg(nconmax=35, njmax=250, mujoco=MujocoCfg(timestep=0.002, iterations=10, ls_iterations=20)),
  episode_length_s=10.0,
)
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env.reset()
m = env.sim.mj_model
d = env.sim.data
print("timestep", m.opt.timestep, "nq", m.nq, "nv", m.nv, "nu", m.nu, "ngeom", m.ngeom, "nbody", m.nbody)
for i in range(m.ngeom):
  if m.geom_bodyid[i] == 0:  # world
    continue
  bn = m.body(m.geom_bodyid[i]).name
  name = m.geom(i).name
  pos = d.geom_xpos[0, i].cpu().numpy()
  print(f"g{i:3d} name={name!r:38s} body={bn:24s} type={m.geom_type[i]} contype={m.geom_contype[i]} conaff={m.geom_conaffinity[i]} friction={np.round(m.geom_friction[i],3)} pos={np.round(pos,3)} size={np.round(m.geom_size[i],3)}")

