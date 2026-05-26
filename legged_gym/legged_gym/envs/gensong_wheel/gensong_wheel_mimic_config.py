from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.humanoid_mimic_config import HumanoidMimicCfg, HumanoidMimicCfgPPO


GENSONG_NUM_ACTIONS = 19
GENSONG_KEY_BODIES = [
    "base_link",
    "leg_low_link",
    "leg_up_link",
    "waist_low_link",
    "waist_up_link",
    "chest_link",
    "wrist3_left_link",
    "wrist3_right_link",
]


class GensongWheelMimicPrivCfg(HumanoidMimicCfg):
    class env(HumanoidMimicCfg.env):
        tar_motion_steps_priv = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45,
                                 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
        tar_motion_steps = tar_motion_steps_priv

        num_envs = 4096
        num_actions = GENSONG_NUM_ACTIONS
        obs_type = "priv"
        extra_critic_obs = 3
        n_priv = 0
        n_priv_latent = 4 + 1 + 2 * num_actions

        n_proprio = 3 + 2 + 3 * num_actions
        n_priv_mimic_obs = len(tar_motion_steps_priv) * (21 + num_actions + 3 * len(GENSONG_KEY_BODIES))
        n_mimic_obs_single = 6 + num_actions
        n_mimic_obs = len(tar_motion_steps) * n_mimic_obs_single
        n_priv_info = 3 + 3 + 4 + 3 * len(GENSONG_KEY_BODIES) + 2 + 4 + 1 + 2 * num_actions
        history_len = 10

        n_obs_single = n_priv_mimic_obs + n_proprio + n_priv_info
        n_priv_obs_single = n_obs_single
        num_observations = n_priv_obs_single
        num_privileged_obs = n_priv_obs_single

        env_spacing = 3.0
        send_timeouts = True
        episode_length_s = 10
        randomize_start_pos = False
        randomize_start_yaw = False
        history_encoding = True
        contact_buf_len = 10
        normalize_obs = True

        enable_early_termination = True
        pose_termination = True
        pose_termination_dist = 0.45
        rand_reset = True
        track_root = False
        root_tracking_termination_dist = 2.0
        global_obs = False
        record_video = False
        teleop_mode = False

        dof_err_w = [
            1.2, 1.2, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 0.8, 0.8, 0.8,
            1.0, 1.0, 1.0, 1.0, 0.8, 0.8, 0.8,
        ]

    class terrain(HumanoidMimicCfg.terrain):
        mesh_type = "plane"
        height = [0, 0.0]
        horizontal_scale = 0.1
        curriculum = False
        measure_heights = False

    class init_state(HumanoidMimicCfg.init_state):
        pos = [0.0, 0.0, 1.8]
        default_joint_angles = {
            "leg_low_joint": 0.0,
            "leg_up_joint": 0.0,
            "waist_low_joint": 0.0,
            "waist_up_joint": 0.0,
            "chest_joint": 0.0,
            "arm1_left_joint": 0.0,
            "arm2_left_joint": 0.0,
            "arm3_left_joint": 0.0,
            "arm4_left_joint": 0.0,
            "wrist1_left_joint": 0.0,
            "wrist2_left_joint": 0.0,
            "wrist3_left_joint": 0.0,
            "arm1_right_joint": 0.0,
            "arm2_right_joint": 0.0,
            "arm3_right_joint": 0.0,
            "arm4_right_joint": 0.0,
            "wrist1_right_joint": 0.0,
            "wrist2_right_joint": 0.0,
            "wrist3_right_joint": 0.0,
        }

    class control(HumanoidMimicCfg.control):
        control_type = "P"
        stiffness = {
            "leg": 180,
            "waist_low": 160,
            "waist_up": 100,
            "chest": 100,
            "arm1": 90,
            "arm2": 90,
            "arm3": 60,
            "arm4": 70,
            "wrist": 25,
        }
        damping = {
            "leg": 8,
            "waist_low": 6,
            "waist_up": 4,
            "chest": 4,
            "arm1": 5,
            "arm2": 5,
            "arm3": 4,
            "arm4": 4,
            "wrist": 2,
        }
        action_scale = 0.45
        decimation = 10

    class sim(HumanoidMimicCfg.sim):
        dt = 0.002

    class normalization(HumanoidMimicCfg.normalization):
        clip_actions = 5.0

    class asset(HumanoidMimicCfg.asset):
        file = f"{LEGGED_GYM_ROOT_DIR}/../assets/gensong_wheel/urdf/gensong_wheel_rl.urdf"

        torso_name = "base_link"
        chest_name = "chest_link"
        thigh_name = "leg_low_link"
        shank_name = "leg_up_link"
        leg_name = "leg_"
        foot_name = "wheel_drive"
        waist_name = ["waist_low_link", "waist_up_link", "chest_link"]
        upper_arm_name = "arm3"
        lower_arm_name = "arm4"
        wrist_name = "wrist3"
        hand_name = ["wrist3_left_link", "wrist3_right_link"]
        feet_bodies = ["wheel_drive_left_link", "wheel_drive_right_link"]
        n_lower_body_dofs = 5

        penalize_contacts_on = ["arm", "wrist", "hand", "finger"]
        terminate_after_contacts_on = []
        collapse_fixed_joints = False
        fix_base_link = True
        default_dof_drive_mode = 3
        self_collisions = 0
        replace_cylinder_with_capsule = True
        flip_visual_attachments = False
        armature = 0.01
        dof_armature = []

    class rewards(HumanoidMimicCfg.rewards):
        regularization_names = []
        regularization_scale = 1.0
        regularization_scale_range = [0.8, 2.0]
        regularization_scale_curriculum = False
        regularization_scale_gamma = 0.0001

        class scales:
            tracking_joint_dof = 2.5
            tracking_joint_vel = 0.2
            tracking_root_rotation = 0.5
            tracking_root_angular_vel = 0.2
            tracking_keybody_pos = 3.0
            alive = 0.5
            orientation = -0.02
            dof_pos_limits = -3.0
            dof_torque_limits = -0.5
            dof_vel = -5e-5
            dof_acc = -2e-8
            action_rate = -0.01
            torque_penalty = -1e-5
            wrist_action_rate = -0.02
            arm_symmetry = -0.01

        only_positive_rewards = False
        tracking_sigma = 0.2
        tracking_sigma_ang = 0.125
        max_contact_force = 500
        soft_torque_limit = 0.95
        torque_safety_limit = 0.9
        termination_roll = 1.0
        termination_pitch = 1.0
        root_height_diff_threshold = 0.6

    class evaluations:
        tracking_joint_dof = True
        tracking_joint_vel = True
        tracking_root_translation = True
        tracking_root_rotation = True
        tracking_root_vel = True
        tracking_root_ang_vel = True
        tracking_keybody_pos = True
        tracking_root_pose_delta_local = True
        tracking_root_rotation_delta_local = True

    class domain_rand:
        domain_rand_general = True
        randomize_gravity = False
        gravity_rand_interval_s = 4
        gravity_range = (-0.05, 0.05)
        randomize_friction = False
        friction_range = [0.4, 1.5]
        randomize_base_mass = False
        added_mass_range = [-2.0, 2.0]
        randomize_base_com = False
        added_com_range = [-0.03, 0.03]
        push_robots = False
        push_interval_s = 4
        max_push_vel_xy = 0.2
        push_end_effector = True
        push_end_effector_interval_s = 2
        max_push_force_end_effector = 6.0
        randomize_motor = True
        motor_strength_range = [0.85, 1.15]
        action_delay = True
        action_buf_len = 8

    class noise(HumanoidMimicCfg.noise):
        add_noise = True
        noise_increasing_steps = 50_000

        class noise_scales:
            dof_pos = 0.01
            dof_vel = 0.08
            lin_vel = 0.05
            ang_vel = 0.08
            gravity = 0.03
            imu = 0.05

    class motion(HumanoidMimicCfg.motion):
        motion_curriculum = True
        motion_curriculum_gamma = 0.01
        reset_consec_frames = 30
        key_bodies = GENSONG_KEY_BODIES
        upper_key_bodies = ["chest_link", "wrist3_left_link", "wrist3_right_link"]
        sample_ratio = 1.0
        motion_smooth = True
        motion_decompose = False
        motion_dr_enabled = False
        motion_dr_resampling = True
        root_position_noise = [0.01, 0.03]
        root_orientation_noise = [0.02, 0.08]
        root_velocity_noise = [0.02, 0.08]
        joint_position_noise = [0.01, 0.05]
        height_offset = 0.0
        use_adaptive_pose_termination = False
        use_error_aware_sampling = False
        error_sampling_power = 5.0
        error_sampling_threshold = 0.15
        motion_file = f"{LEGGED_GYM_ROOT_DIR}/../assets/example_motions/gensong_wheel_rl/pick_up_real_gensong_wheel_rl.pkl"


class GensongWheelMimicStuCfg(GensongWheelMimicPrivCfg):
    class env(GensongWheelMimicPrivCfg.env):
        obs_type = "student"
        tar_motion_steps = [1]
        n_mimic_obs_single = GensongWheelMimicPrivCfg.env.n_mimic_obs_single
        n_mimic_obs = len(tar_motion_steps) * n_mimic_obs_single
        n_proprio = GensongWheelMimicPrivCfg.env.n_proprio
        n_obs_single = n_mimic_obs + n_proprio
        num_observations = n_obs_single * (GensongWheelMimicPrivCfg.env.history_len + 1)


class GensongWheelMimicStuRLCfg(GensongWheelMimicStuCfg):
    pass


class GensongWheelMimicPrivCfgPPO(HumanoidMimicCfgPPO):
    seed = 1

    class runner(HumanoidMimicCfgPPO.runner):
        policy_class_name = "ActorCriticMimic"
        algorithm_class_name = "PPO"
        runner_class_name = "OnPolicyRunnerMimic"
        max_iterations = 1_000_002
        save_interval = 500
        experiment_name = "gensong_wheel_priv_mimic"
        run_name = ""
        resume = False
        load_run = -1
        checkpoint = -1
        resume_path = None

    class algorithm(HumanoidMimicCfgPPO.algorithm):
        grad_penalty_coef_schedule = [0.0, 0.0, 700, 1000]
        std_schedule = [1.0, 0.4, 4000, 1500]
        entropy_coef = 0.005

    class policy(HumanoidMimicCfgPPO.policy):
        action_std = [0.5] * GENSONG_NUM_ACTIONS
        init_noise_std = 1.0
        obs_context_len = 11
        actor_hidden_dims = [512, 512, 256, 128]
        critic_hidden_dims = [512, 512, 256, 128]
        activation = "silu"
        layer_norm = True
        motion_latent_dim = 128


class GensongWheelMimicStuCfgDAgger(GensongWheelMimicPrivCfgPPO):
    seed = 1

    class teachercfg(GensongWheelMimicPrivCfgPPO):
        pass

    class runner(GensongWheelMimicPrivCfgPPO.runner):
        policy_class_name = "DAggerActor"
        algorithm_class_name = "DAgger"
        runner_class_name = "DAggerRunner"
        max_iterations = 1_000_002
        warm_iters = 100
        save_interval = 500
        experiment_name = "gensong_wheel_stu_mimic"
        run_name = ""
        resume = False
        load_run = -1
        checkpoint = -1
        resume_path = None
        teacher_experiment_name = "gensong_wheel_priv_mimic"
        teacher_proj_name = "gensong_wheel_priv_mimic"
        teacher_checkpoint = -1
        eval_student = False

    class algorithm:
        num_learning_epochs = 5
        num_mini_batches = 4
        learning_rate = 1e-4
        max_grad_norm = 1.0
        normalizer_update_iterations = 1000

    class policy:
        actor_hidden_dims = [1024, 1024, 512, 256]
        history_latent_dim = 128
        activation = "silu"


class GensongWheelMimicStuRLCfgDAgger(GensongWheelMimicPrivCfgPPO):
    seed = 1

    class teachercfg(GensongWheelMimicPrivCfgPPO):
        pass

    class runner(GensongWheelMimicPrivCfgPPO.runner):
        policy_class_name = "ActorCriticTeleop"
        algorithm_class_name = "DaggerPPO"
        runner_class_name = "OnPolicyDaggerRunner"
        max_iterations = 1_000_002
        warm_iters = 100
        save_interval = 500
        experiment_name = "gensong_wheel_stu_rl"
        run_name = ""
        resume = False
        load_run = -1
        checkpoint = -1
        resume_path = None
        teacher_experiment_name = "gensong_wheel_priv_mimic"
        teacher_proj_name = "gensong_wheel_priv_mimic"
        teacher_checkpoint = -1
        eval_student = False

    class algorithm(HumanoidMimicCfgPPO.algorithm):
        grad_penalty_coef_schedule = [0.0, 0.0, 700, 1000]
        std_schedule = [1.0, 0.4, 4000, 1500]
        entropy_coef = 0.005
        dagger_coef_anneal_steps = 60000
        dagger_coef = 0.2
        dagger_coef_min = 0.1

    class policy(GensongWheelMimicPrivCfgPPO.policy):
        pass
