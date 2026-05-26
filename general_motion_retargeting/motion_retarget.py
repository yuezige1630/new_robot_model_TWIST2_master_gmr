
import mink
import mujoco as mj
import numpy as np
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from scipy.spatial.transform import Rotation as R
from .params import ROBOT_XML_DICT, IK_CONFIG_DICT
from rich import print


LEFT_HAND_DOF_NAMES = [
    "thumb_cmc_yaw",
    "thumb_cmc_pitch",
    "thumb_ip",
    "index_mcp_pitch",
    "index_dip",
    "middle_mcp_pitch",
    "middle_dip",
    "ring_mcp_pitch",
    "ring_dip",
    "pinky_mcp_pitch",
    "pinky_dip",
]
RIGHT_HAND_DOF_NAMES = [f"{name}_right" for name in LEFT_HAND_DOF_NAMES]


@dataclass
class MinMaxTracker:
    min_v: float = 0.0
    max_v: float = 0.0
    initialized: bool = False
    invert: bool = False

    def update_and_ratio(self, value: float) -> float:
        if not np.isfinite(value):
            return 0.0

        if not self.initialized:
            self.min_v = value
            self.max_v = value
            self.initialized = True
        else:
            self.min_v = min(self.min_v, value)
            self.max_v = max(self.max_v, value)

        span = self.max_v - self.min_v
        if span < 1e-8:
            return 0.0

        ratio = (value - self.min_v) / span
        ratio = float(np.clip(ratio, 0.0, 1.0))
        if self.invert:
            ratio = 1.0 - ratio
        return ratio

class GeneralMotionRetargeting:
    """General Motion Retargeting (GMR).
    """
    def __init__(
        self,
        src_human: str,
        tgt_robot: str,
        actual_human_height: float = None,
        solver: str="daqp", # change from "quadprog" to "daqp".
        damping: float=5e-1, # change from 1e-1 to 1e-2.
        verbose: bool=True,
        use_velocity_limit: bool=False,
        enable_finger_mapping: bool=False,
    ) -> None:
        self.verbose = verbose

        # load the robot model
        self.xml_file = str(ROBOT_XML_DICT[tgt_robot])
        if verbose:
            print("Use robot model: ", self.xml_file)
        self.model = mj.MjModel.from_xml_path(self.xml_file)
        
        # Print DoF names in order
        if verbose:
            print("[GMR] Robot Degrees of Freedom (DoF) names and their order:")
        self.robot_dof_names = {}
        for i in range(self.model.nv):  # 'nv' is the number of DoFs
            dof_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_JOINT, self.model.dof_jntid[i])
            self.robot_dof_names[dof_name] = i
            if verbose:
                print(f"DoF {i}: {dof_name}")
            
            
        if verbose:
            print("[GMR] Robot Body names and their IDs:")
        self.robot_body_names = {}
        for i in range(self.model.nbody):  # 'nbody' is the number of bodies
            body_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, i)
            self.robot_body_names[body_name] = i
            if verbose:
                print(f"Body ID {i}: {body_name}")
        
        if verbose:
            print("[GMR] Robot Motor (Actuator) names and their IDs:")
        self.robot_motor_names = {}
        for i in range(self.model.nu):  # 'nu' is the number of actuators (motors)
            motor_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_ACTUATOR, i)
            self.robot_motor_names[motor_name] = i
            if verbose:
                print(f"Motor ID {i}: {motor_name}")

        # Joint name -> qpos index (used when writing qpos, e.g., finger overlays).
        self.robot_qpos_names = {}
        for i in range(self.model.njnt):
            joint_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_JOINT, i)
            if joint_name is None:
                continue
            self.robot_qpos_names[joint_name] = int(self.model.jnt_qposadr[i])

        # Load the IK config
        with open(IK_CONFIG_DICT[src_human][tgt_robot]) as f:
            ik_config = json.load(f)
        if verbose:
            print("Use IK config: ", IK_CONFIG_DICT[src_human][tgt_robot])
        
        # compute the scale ratio based on given human height and the assumption in the IK config
        if actual_human_height is not None:
            ratio = actual_human_height / ik_config["human_height_assumption"]
        else:
            ratio = 1.0
            
        # adjust the human scale table
        for key in ik_config["human_scale_table"].keys():
            ik_config["human_scale_table"][key] = ik_config["human_scale_table"][key] * ratio
    

        # used for retargeting
        self.ik_match_table1 = ik_config["ik_match_table1"]
        self.ik_match_table2 = ik_config["ik_match_table2"]
        self.human_root_name = ik_config["human_root_name"]
        self.robot_root_name = ik_config["robot_root_name"]
        self.use_ik_match_table1 = ik_config["use_ik_match_table1"]
        self.use_ik_match_table2 = ik_config["use_ik_match_table2"]
        self.human_scale_table = ik_config["human_scale_table"]
        self.ground = ik_config["ground_height"] * np.array([0, 0, 1])
        self.relative_rot_corrections = {
            body_name: R.from_quat(quat, scalar_first=True)
            for body_name, quat in ik_config.get("relative_rot_correction_table", {}).items()
        }
        self.relative_rot_reference1 = {}
        self.relative_target_reference1 = {}
        self.relative_rot_reference2 = {}
        self.relative_target_reference2 = {}

        self.max_iter = 10

        self.solver = solver
        self.damping = damping

        self.human_body_to_task1 = {}
        self.human_body_to_task2 = {}
        self.pos_offsets1 = {}
        self.rot_offsets1 = {}
        self.pos_offsets2 = {}
        self.rot_offsets2 = {}

        self.task_errors1 = {}
        self.task_errors2 = {}

        self.ik_limits = [mink.ConfigurationLimit(self.model)]
        if use_velocity_limit:
            VELOCITY_LIMITS = {k: 3*np.pi for k in self.robot_motor_names.keys()}
            self.ik_limits.append(mink.VelocityLimit(self.model, VELOCITY_LIMITS)) 
            
        self.setup_retarget_configuration()
        
        self.ground_offset = 0.0
        self.scaled_human_data = {}
        self.scaled_human_data_table2 = {}

        self.enable_finger_mapping = bool(enable_finger_mapping)
        self.finger_trackers = self._create_finger_trackers()
        self.last_left_hand_cmd = np.zeros(len(LEFT_HAND_DOF_NAMES), dtype=np.float64)
        self.last_right_hand_cmd = np.zeros(len(RIGHT_HAND_DOF_NAMES), dtype=np.float64)
        self.hand_left_qpos_indices, self.hand_right_qpos_indices = self._build_hand_qpos_index_map()

    def setup_retarget_configuration(self):
        self.configuration = mink.Configuration(self.model)
    
        self.tasks1 = []
        self.tasks2 = []
        
        for frame_name, entry in self.ik_match_table1.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                self.human_body_to_task1[body_name] = task
                self.pos_offsets1[body_name] = np.array(pos_offset) - self.ground
                self.rot_offsets1[body_name] = R.from_quat(
                    rot_offset, scalar_first=True
                )
                self.tasks1.append(task)
                self.task_errors1[task] = []
        
        for frame_name, entry in self.ik_match_table2.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                self.human_body_to_task2[body_name] = task
                self.pos_offsets2[body_name] = np.array(pos_offset) - self.ground
                self.rot_offsets2[body_name] = R.from_quat(
                    rot_offset, scalar_first=True
                )
                self.tasks2.append(task)
                self.task_errors2[task] = []

  
    def update_targets(self, human_data, offset_to_ground=False):
        # scale human data in local frame
        human_data = self.to_numpy(human_data)
        human_data = self.scale_human_data(human_data, self.human_root_name, self.human_scale_table)
        human_data = self.apply_ground_offset(human_data)
        if offset_to_ground:
            human_data = self.offset_human_data_to_ground(human_data)
        # Use separate offset tables for each IK stage.
        human_data_table1 = self.offset_human_data(
            human_data,
            self.pos_offsets1,
            self.rot_offsets1,
            self.relative_rot_reference1,
            self.relative_target_reference1,
        )
        human_data_table2 = self.offset_human_data(
            human_data,
            self.pos_offsets2,
            self.rot_offsets2,
            self.relative_rot_reference2,
            self.relative_target_reference2,
        )
        self.scaled_human_data = human_data_table1
        self.scaled_human_data_table2 = human_data_table2

        if self.use_ik_match_table1:
            for body_name in self.human_body_to_task1.keys():
                if body_name not in human_data_table1:
                    continue
                task = self.human_body_to_task1[body_name]
                pos, rot = human_data_table1[body_name]
                task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos))
        
        if self.use_ik_match_table2:
            for body_name in self.human_body_to_task2.keys():
                if body_name not in human_data_table2:
                    continue
                task = self.human_body_to_task2[body_name]
                pos, rot = human_data_table2[body_name]
                task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos))
            
            
    def retarget(self, human_data, offset_to_ground=False, apply_finger_mapping: Optional[bool]=None):
        # Update the task targets
        self.update_targets(human_data, offset_to_ground)

        if self.use_ik_match_table1:
            # Solve the IK problem
            curr_error = self.error1()
            dt = self.configuration.model.opt.timestep
            vel1 = mink.solve_ik(
                self.configuration, self.tasks1, dt, self.solver, self.damping, self.ik_limits
            )
            self.configuration.integrate_inplace(vel1, dt)
            next_error = self.error1()
            num_iter = 0
            while curr_error - next_error > 0.001 and num_iter < self.max_iter:
                curr_error = next_error
                dt = self.configuration.model.opt.timestep
                vel1 = mink.solve_ik(
                    self.configuration, self.tasks1, dt, self.solver, self.damping, self.ik_limits
                )
                self.configuration.integrate_inplace(vel1, dt)
                next_error = self.error1()
                num_iter += 1

        if self.use_ik_match_table2:
            curr_error = self.error2()
            dt = self.configuration.model.opt.timestep
            vel2 = mink.solve_ik(
                self.configuration, self.tasks2, dt, self.solver, self.damping, self.ik_limits
            )
            self.configuration.integrate_inplace(vel2, dt)
            next_error = self.error2()
            num_iter = 0
            while curr_error - next_error > 0.001 and num_iter < self.max_iter:
                curr_error = next_error
                # Solve the IK problem with the second task
                dt = self.configuration.model.opt.timestep
                vel2 = mink.solve_ik(
                    self.configuration, self.tasks2, dt, self.solver, self.damping, self.ik_limits
                )
                self.configuration.integrate_inplace(vel2, dt)
                
                next_error = self.error2()
                num_iter += 1
                
            
        qpos = self.configuration.data.qpos.copy()
        use_fingers = self.enable_finger_mapping if apply_finger_mapping is None else bool(apply_finger_mapping)
        if use_fingers:
            qpos = self.apply_hand_mapping(qpos, human_data)
        return qpos


    def error1(self):
        if not self.tasks1:
            return 0.0
        return np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.configuration) for task in self.tasks1]
            )
        )
    
    def error2(self):
        if not self.tasks2:
            return 0.0
        return np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.configuration) for task in self.tasks2]
            )
        )


    def to_numpy(self, human_data):
        out = {}
        for body_name in human_data.keys():
            out[body_name] = [np.asarray(human_data[body_name][0]), np.asarray(human_data[body_name][1])]
        return out


    def scale_human_data(self, human_data, human_root_name, human_scale_table):
        
        human_data_local = {}
        root_pos, root_quat = human_data[human_root_name]
        
        # scale root
        scaled_root_pos = human_scale_table[human_root_name] * root_pos
        
        # scale other body parts in local frame
        for body_name in human_data.keys():
            if body_name not in human_scale_table:
                continue
            if body_name == human_root_name:
                continue
            else:
                # transform to local frame (only position)
                human_data_local[body_name] = (human_data[body_name][0] - root_pos) * human_scale_table[body_name]
            
        # transform the human data back to the global frame
        human_data_global = {human_root_name: [scaled_root_pos, root_quat]}
        for body_name in human_data_local.keys():
            human_data_global[body_name] = [human_data_local[body_name] + scaled_root_pos, human_data[body_name][1]]

        return human_data_global
    
    def offset_human_data(
        self,
        human_data,
        pos_offsets,
        rot_offsets,
        relative_rot_reference=None,
        relative_target_reference=None,
    ):
        """the pos offsets are applied in the local frame"""
        offset_human_data = {}
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_human_data[body_name] = [pos, quat]
            # Some bodies may be present in scale table but absent in IK task tables.
            # For those bodies, keep original pose without extra offsets.
            if body_name not in pos_offsets or body_name not in rot_offsets:
                continue
            human_rot = R.from_quat(quat, scalar_first=True)
            if (
                body_name in self.relative_rot_corrections
                and relative_rot_reference is not None
                and relative_target_reference is not None
            ):
                if body_name not in relative_rot_reference:
                    relative_rot_reference[body_name] = human_rot
                    relative_target_reference[body_name] = human_rot * rot_offsets[body_name]
                rel_rot = relative_rot_reference[body_name].inv() * human_rot
                correction = self.relative_rot_corrections[body_name]
                updated_rot = relative_target_reference[body_name] * (correction.inv() * rel_rot * correction)
            else:
                updated_rot = human_rot * rot_offsets[body_name]

            # apply rotation offset first
            updated_quat = updated_rot.as_quat(scalar_first=True)
            offset_human_data[body_name][1] = updated_quat
            
            local_offset = pos_offsets[body_name]
            # compute the global position offset using the updated rotation
            global_pos_offset = R.from_quat(updated_quat, scalar_first=True).apply(local_offset)
            
            offset_human_data[body_name][0] = pos + global_pos_offset
           
        return offset_human_data
            
    def offset_human_data_to_ground(self, human_data):
        """find the lowest point of the human data and offset the human data to the ground"""
        offset_human_data = {}
        ground_offset = 0.1
        lowest_pos = np.inf

        for body_name in human_data.keys():
            # only consider the foot/Foot
            if "Foot" not in body_name and "foot" not in body_name:
                continue
            pos, quat = human_data[body_name]
            if pos[2] < lowest_pos:
                lowest_pos = pos[2]
        if not np.isfinite(lowest_pos):
            return human_data
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_human_data[body_name] = [pos, quat]
            offset_human_data[body_name][0] = pos - np.array([0, 0, lowest_pos]) + np.array([0, 0, ground_offset])
        return offset_human_data

    def _create_finger_trackers(self):
        metric_names = [
            "thumb_cmc_pitch",
            "thumb_ip",
            "index_mcp",
            "index_dip",
            "middle_mcp",
            "middle_dip",
            "ring_mcp",
            "ring_dip",
            "pinky_mcp",
            "pinky_dip",
            "pinch_dist",
        ]
        trackers = {"left": {}, "right": {}}
        for side in ["left", "right"]:
            for metric in metric_names:
                trackers[side][metric] = MinMaxTracker(invert=(metric == "pinch_dist"))
        return trackers

    def _build_hand_qpos_index_map(self) -> Tuple[List[int], List[int]]:
        left_idx = []
        right_idx = []
        for name in LEFT_HAND_DOF_NAMES:
            if name in self.robot_qpos_names:
                left_idx.append(self.robot_qpos_names[name])
        for name in RIGHT_HAND_DOF_NAMES:
            if name in self.robot_qpos_names:
                right_idx.append(self.robot_qpos_names[name])
        if self.verbose:
            print(
                "[GMR] Hand qpos mapping:",
                f"left {len(left_idx)}/{len(LEFT_HAND_DOF_NAMES)}",
                f"right {len(right_idx)}/{len(RIGHT_HAND_DOF_NAMES)}",
            )
        return left_idx, right_idx

    @staticmethod
    def _pos_from_human_frame(frame, name: str) -> Optional[np.ndarray]:
        value = frame.get(name)
        if value is None or len(value) != 2:
            return None
        pos = np.asarray(value[0], dtype=np.float64)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            return None
        return pos

    @staticmethod
    def _joint_flexion(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        ba = a - b
        bc = c - b
        n1 = np.linalg.norm(ba)
        n2 = np.linalg.norm(bc)
        if n1 < 1e-8 or n2 < 1e-8:
            return 0.0
        cosv = np.dot(ba, bc) / (n1 * n2)
        cosv = np.clip(cosv, -1.0, 1.0)
        return float(np.pi - np.arccos(cosv))

    def _extract_hand_metrics(self, frame, side: str) -> Optional[Dict[str, float]]:
        s = "Left" if side == "left" else "Right"
        required = {
            "hand": self._pos_from_human_frame(frame, f"{s}Hand"),
            "thumb0": self._pos_from_human_frame(frame, f"{s}ThumbFinger"),
            "thumb1": self._pos_from_human_frame(frame, f"{s}ThumbFinger1"),
            "thumb2": self._pos_from_human_frame(frame, f"{s}ThumbFinger2"),
            "index0": self._pos_from_human_frame(frame, f"{s}IndexFinger"),
            "index1": self._pos_from_human_frame(frame, f"{s}IndexFinger1"),
            "index2": self._pos_from_human_frame(frame, f"{s}IndexFinger2"),
            "index3": self._pos_from_human_frame(frame, f"{s}IndexFinger3"),
            "middle0": self._pos_from_human_frame(frame, f"{s}MiddleFinger"),
            "middle1": self._pos_from_human_frame(frame, f"{s}MiddleFinger1"),
            "middle2": self._pos_from_human_frame(frame, f"{s}MiddleFinger2"),
            "middle3": self._pos_from_human_frame(frame, f"{s}MiddleFinger3"),
            "ring0": self._pos_from_human_frame(frame, f"{s}RingFinger"),
            "ring1": self._pos_from_human_frame(frame, f"{s}RingFinger1"),
            "ring2": self._pos_from_human_frame(frame, f"{s}RingFinger2"),
            "ring3": self._pos_from_human_frame(frame, f"{s}RingFinger3"),
            "pinky0": self._pos_from_human_frame(frame, f"{s}PinkyFinger"),
            "pinky1": self._pos_from_human_frame(frame, f"{s}PinkyFinger1"),
            "pinky2": self._pos_from_human_frame(frame, f"{s}PinkyFinger2"),
            "pinky3": self._pos_from_human_frame(frame, f"{s}PinkyFinger3"),
        }
        if any(v is None for v in required.values()):
            return None

        hand = required["hand"]
        thumb0, thumb1, thumb2 = required["thumb0"], required["thumb1"], required["thumb2"]
        index0, index1, index2, index3 = required["index0"], required["index1"], required["index2"], required["index3"]
        middle0, middle1, middle2, middle3 = required["middle0"], required["middle1"], required["middle2"], required["middle3"]
        ring0, ring1, ring2, ring3 = required["ring0"], required["ring1"], required["ring2"], required["ring3"]
        pinky0, pinky1, pinky2, pinky3 = required["pinky0"], required["pinky1"], required["pinky2"], required["pinky3"]

        return {
            "thumb_cmc_pitch": self._joint_flexion(hand, thumb0, thumb1),
            "thumb_ip": self._joint_flexion(thumb0, thumb1, thumb2),
            "index_mcp": self._joint_flexion(hand, index0, index1),
            "index_dip": self._joint_flexion(index1, index2, index3),
            "middle_mcp": self._joint_flexion(hand, middle0, middle1),
            "middle_dip": self._joint_flexion(middle1, middle2, middle3),
            "ring_mcp": self._joint_flexion(hand, ring0, ring1),
            "ring_dip": self._joint_flexion(ring1, ring2, ring3),
            "pinky_mcp": self._joint_flexion(hand, pinky0, pinky1),
            "pinky_dip": self._joint_flexion(pinky1, pinky2, pinky3),
            "pinch_dist": float(np.linalg.norm(thumb2 - index3)),
        }

    def _metrics_to_hand_cmd(self, metrics: Dict[str, float], side: str) -> np.ndarray:
        trackers = self.finger_trackers[side]

        thumb_cmc_pitch = trackers["thumb_cmc_pitch"].update_and_ratio(metrics["thumb_cmc_pitch"]) * 0.58
        thumb_ip = trackers["thumb_ip"].update_and_ratio(metrics["thumb_ip"]) * 1.08
        index_mcp = trackers["index_mcp"].update_and_ratio(metrics["index_mcp"]) * 1.60
        index_dip = trackers["index_dip"].update_and_ratio(metrics["index_dip"]) * 1.43
        middle_mcp = trackers["middle_mcp"].update_and_ratio(metrics["middle_mcp"]) * 1.60
        middle_dip = trackers["middle_dip"].update_and_ratio(metrics["middle_dip"]) * 1.43
        ring_mcp = trackers["ring_mcp"].update_and_ratio(metrics["ring_mcp"]) * 1.60
        ring_dip = trackers["ring_dip"].update_and_ratio(metrics["ring_dip"]) * 1.43
        pinky_mcp = trackers["pinky_mcp"].update_and_ratio(metrics["pinky_mcp"]) * 1.60
        pinky_dip = trackers["pinky_dip"].update_and_ratio(metrics["pinky_dip"]) * 1.43
        thumb_cmc_yaw = trackers["pinch_dist"].update_and_ratio(metrics["pinch_dist"]) * 1.36

        return np.array(
            [
                thumb_cmc_yaw,
                thumb_cmc_pitch,
                thumb_ip,
                index_mcp,
                index_dip,
                middle_mcp,
                middle_dip,
                ring_mcp,
                ring_dip,
                pinky_mcp,
                pinky_dip,
            ],
            dtype=np.float64,
        )

    def _extract_hand_targets(self, frame) -> Tuple[np.ndarray, np.ndarray]:
        left_metrics = self._extract_hand_metrics(frame, "left")
        right_metrics = self._extract_hand_metrics(frame, "right")

        if left_metrics is not None:
            left_cmd = self._metrics_to_hand_cmd(left_metrics, "left")
            self.last_left_hand_cmd = left_cmd.copy()
        else:
            left_cmd = self.last_left_hand_cmd.copy()

        if right_metrics is not None:
            right_cmd = self._metrics_to_hand_cmd(right_metrics, "right")
            self.last_right_hand_cmd = right_cmd.copy()
        else:
            right_cmd = self.last_right_hand_cmd.copy()

        return left_cmd, right_cmd

    def apply_hand_mapping(self, qpos: np.ndarray, human_data) -> np.ndarray:
        if len(self.hand_left_qpos_indices) == 0 and len(self.hand_right_qpos_indices) == 0:
            return qpos

        left_cmd, right_cmd = self._extract_hand_targets(human_data)
        out = np.asarray(qpos, dtype=np.float64).copy()
        for idx, val in zip(self.hand_left_qpos_indices, left_cmd):
            out[idx] = float(val)
        for idx, val in zip(self.hand_right_qpos_indices, right_cmd):
            out[idx] = float(val)
        return out

    def set_enable_finger_mapping(self, enable: bool):
        self.enable_finger_mapping = bool(enable)

    def set_ground_offset(self, ground_offset):
        self.ground_offset = ground_offset

    def apply_ground_offset(self, human_data):
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            human_data[body_name][0] = pos - np.array([0, 0, self.ground_offset])
        return human_data
