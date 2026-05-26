import torch

from legged_gym.envs.g1.g1_mimic_distill import G1MimicDistill


class GensongWheelMimic(G1MimicDistill):
    """Upper-body/leg mimic environment for the gensong_wheel mobile robot.

    The training asset exposes only the 19 joints controlled by this policy:
    leg/waist/chest plus both arms and wrists. Wheels and fingers stay outside
    the RL action space.
    """

    def _get_body_indices(self):
        torso_names = [s for s in self.body_names if self.cfg.asset.torso_name in s]
        self.torso_indices = torch.zeros(len(torso_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(torso_names):
            self.torso_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)

        upper_arm_names = [s for s in self.body_names if self.cfg.asset.upper_arm_name in s]
        self.upper_arm_indices = torch.zeros(len(upper_arm_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(upper_arm_names):
            self.upper_arm_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)

        lower_arm_names = [s for s in self.body_names if self.cfg.asset.lower_arm_name in s]
        self.lower_arm_indices = torch.zeros(len(lower_arm_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(lower_arm_names):
            self.lower_arm_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)

        wrist_names = [s for s in self.body_names if self.cfg.asset.wrist_name in s]
        self.wrist_indices = torch.zeros(len(wrist_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(wrist_names):
            self.wrist_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)

        leg_names = [s for s in self.body_names if self.cfg.asset.leg_name in s]
        self.leg_indices = torch.zeros(len(leg_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(leg_names):
            self.leg_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)

    def _check_action_dimension(self):
        if self.num_dof != self.cfg.env.num_actions:
            raise RuntimeError(
                f"gensong_wheel RL asset must expose {self.cfg.env.num_actions} DOFs, "
                f"but Isaac Gym loaded {self.num_dof}: {self.dof_names}"
            )

    def _init_buffers(self):
        super()._init_buffers()
        self._check_action_dimension()

    def check_termination(self):
        super().check_termination()
        self.reset_buf |= torch.isnan(self.dof_pos).any(dim=1)
        self.reset_buf |= torch.isnan(self.root_states).any(dim=1)

    def _reward_wrist_action_rate(self):
        wrist_idx = [9, 10, 11, 16, 17, 18]
        return torch.norm(self.last_actions[:, wrist_idx] - self.actions[:, wrist_idx], dim=1)

    def _reward_arm_symmetry(self):
        left = self.dof_pos[:, 5:12]
        right = self.dof_pos[:, 12:19]
        mirror = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0], device=self.device)
        return torch.mean(torch.square(left + right * mirror), dim=1)
