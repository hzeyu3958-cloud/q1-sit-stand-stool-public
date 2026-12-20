import torch, numpy as np
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg, MujocoCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.envs import mdp as base_mdp
from mjlab.entity import Entity
from src.assets.robots import get_q1_robot_cfg, Q1_ACTION_SCALE

rcfg = get_q1_robot_cfg()
ent = Entity(rcfg)
print("JOINT_NAMES (n=%d):" % len(ent.joint_names), list(ent.joint_names))
print("BODY_NAMES (n=%d):" % len(ent.body_names), list(ent.body_names))
print("GEOM_NAMES (n=%d):" % len(ent.geom_names), list(ent.geom_names)[:80])

cfg = ManagerBasedRlEnvCfg(
  decimation=10,
  scene=SceneCfg(terrain=TerrainEntityCfg(terrain_type="plane"), num_envs=1, entities={"robot": rcfg}),
  observations={
    "actor": ObservationGroupCfg(
      terms={"joint_pos": ObservationTermCfg(func=base_mdp.joint_pos_rel)},
      concatenate_terms=True,
    )
  },
  actions={
    "joint_pos": JointPositionActionCfg(
      entity_name="robot", actuator_names=(".*",), scale=Q1_ACTION_SCALE,
      use_default_offset=True,
    )
  },
  rewards={}, terminations={}, commands={},
  sim=SimulationCfg(nconmax=35, njmax=250, mujoco=MujocoCfg(timestep=0.002, iterations=10, ls_iterations=20)),
  episode_length_s=10.0,
)
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
obs, _ = env.reset()
robot = env.scene["robot"]
d = robot.data
print("joint_pos:", d.joint_pos.shape)
print("soft limits:\n", d.soft_joint_pos_limits)
print("joint names:", robot.joint_names)
q = d.joint_pos[0].cpu().numpy()
print("default q:", dict(zip(robot.joint_names, np.round(q, 4))))
print("root pos:", d.root_link_pos_w[0].cpu().numpy())
print("root quat:", d.root_link_quat_w[0].cpu().numpy())
for i, n in enumerate(robot.body_names):
  p = d.body_link_pos_w[0, i].cpu().numpy()
  print(f"body {n:26s} pos = {np.round(p,4)}")
print("num geoms in scene model:", env.sim.mj_model.ngeom)
gname = [env.sim.mj_model.geom(i).name for i in range(env.sim.mj_model.ngeom)]
print("scene geom names sample:", gname[:40])
print("all geoms:", gname)
print("ncon:", env.sim.data.ncon[0] if hasattr(env.sim.data, 'ncon') else 'NA')
