# Adapted from text-to-motion repository

import torch
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from motGPT.utils.quaternion import qrot, qinv, quaternion_to_matrix, cont6d_to_matrix
from motGPT.utils.param_util import t2m_kinematic_chain, t2m_raw_offsets

# HumanML3D 22-joint skeleton names, ordered by joint index.
# Indices match the t2m_kinematic_chain definition in param_util.
T2M_JOINT_NAMES = [
    "Pelvis",  # 0
    "L_Hip",  # 1
    "R_Hip",  # 2
    "Spine1",  # 3
    "L_Knee",  # 4
    "R_Knee",  # 5
    "Spine2",  # 6
    "L_Ankle",  # 7
    "R_Ankle",  # 8
    "Spine3",  # 9
    "L_Foot",  # 10
    "R_Foot",  # 11
    "Neck",  # 12
    "L_Collar",  # 13
    "R_Collar",  # 14
    "Head",  # 15
    "L_Shoulder",  # 16
    "R_Shoulder",  # 17
    "L_Elbow",  # 18
    "R_Elbow",  # 19
    "L_Wrist",  # 20
    "R_Wrist",  # 21
]


def recover_root_rot_pos(data):
    """
    Recover root rotation and position from motion representation.

    Args:
        data: Motion data tensor of shape (batch, seq_len, dim) or (seq_len, dim)

    Returns:
        r_rot_quat: Root rotation quaternion
        r_pos: Root position
    """
    rot_vel = data[..., 0]
    r_rot_ang = torch.zeros_like(rot_vel).to(data.device)

    # Get Y-axis rotation from rotation velocity
    r_rot_ang[..., 1:] = rot_vel[..., :-1]
    r_rot_ang = torch.cumsum(r_rot_ang, dim=-1)

    r_rot_quat = torch.zeros(data.shape[:-1] + (4,)).to(data.device)
    r_rot_quat[..., 0] = torch.cos(r_rot_ang)
    r_rot_quat[..., 2] = -torch.sin(r_rot_ang)

    r_pos = torch.zeros(data.shape[:-1] + (3,)).to(data.device)
    r_pos[..., 1:, [0, 2]] = data[..., :-1, 1:3]

    # Add Y-axis rotation to root position
    r_pos = qrot(r_rot_quat, r_pos)
    r_pos = torch.cumsum(r_pos, dim=-2)
    r_pos[..., 1] = data[..., 3]

    return r_rot_quat, r_pos


def recover_from_ric(data, joints_num):
    """
    Recover joint positions from rotation-invariant coordinate representation.

    Args:
        data: Motion data tensor of shape (batch, seq_len, dim)
        joints_num: Number of joints (22 for HumanML3D)

    Returns:
        positions: Joint positions of shape (batch, seq_len, joints_num, 3)
    """
    r_rot_quat, r_pos = recover_root_rot_pos(data)
    positions = data[..., 4 : (joints_num - 1) * 3 + 4]
    positions = positions.view(positions.shape[:-1] + (-1, 3))

    # Add Y-axis rotation to local joints
    positions = qrot(
        r_rot_quat[..., None, :].expand(positions.shape[:-1] + (4,)), positions
    )

    # Add root XZ to joints
    positions[..., 0] += r_pos[..., 0:1]
    positions[..., 2] += r_pos[..., 2:3]

    # Concatenate root and joints
    positions = torch.cat([r_pos.unsqueeze(-2), positions], dim=-2)

    return positions


def motion_temporal_filter(motion, sigma=1):
    """
    Apply temporal smoothing to motion data using Gaussian filter.

    Args:
        motion: Motion data of shape (seq_len, joints_num, 3)
        sigma: Standard deviation for Gaussian kernel

    Returns:
        Smoothed motion of shape (seq_len, joints_num, 3)
    """
    motion = motion.reshape(motion.shape[0], -1)
    for i in range(motion.shape[1]):
        motion[:, i] = gaussian_filter(motion[:, i], sigma=sigma, mode="nearest")
    return motion.reshape(motion.shape[0], -1, 3)


def _build_parents(kinematic_chain, joints_num):
    """
    Build a parent-index array from the kinematic chain definition.

    Args:
        kinematic_chain: List of joint chains (e.g. t2m_kinematic_chain)
        joints_num: Total number of joints

    Returns:
        List of length joints_num where parents[j] is the parent index of joint j
        (-1 for the root).
    """
    parents = [-1] * joints_num
    for chain in kinematic_chain:
        for i in range(1, len(chain)):
            parents[chain[i]] = chain[i - 1]
    return parents


def _build_t_pose(positions_first_frame, joint_names, joints_num):
    """
    Build a synthetic T-pose from the first frame of a motion sequence.

    The T-pose has:
    - Legs straight and close together (pointing down).
    - Spine upright.
    - Arms fully stretched and horizontal at shoulder level.

    Bone lengths are extracted from *positions_first_frame* so that the
    T-pose proportions match the actual generated skeleton.

    Args:
        positions_first_frame: Joint positions of the first frame,
            ``np.ndarray`` of shape ``(joints_num, 3)``.
        joint_names: List of joint name strings.
        joints_num: Number of joints (22 for HumanML3D).

    Returns:
        A single-scene dictionary ``{name: {"translation": ..., "quaternion": ...}}``
        suitable for use as the ``t_pose`` field.
    """
    parents = _build_parents(t2m_kinematic_chain, joints_num)

    # --- Compute bone lengths from the first frame ----------------------- #
    bone_lengths = np.zeros(joints_num)
    for j in range(1, joints_num):
        p = parents[j]
        bone_lengths[j] = np.linalg.norm(
            positions_first_frame[j] - positions_first_frame[p]
        )

    # --- Define T-pose bone directions ----------------------------------- #
    # Arm joints from shoulder onward are redirected to horizontal.
    left_arm_horiz = {16, 18, 20}  # L_Shoulder, L_Elbow, L_Wrist
    right_arm_horiz = {17, 19, 21}  # R_Shoulder, R_Elbow, R_Wrist

    # --- Place joints by traversing kinematic chains --------------------- #
    t_pose_pos = np.zeros((joints_num, 3))
    pelvis_height = float(positions_first_frame[0, 1])
    t_pose_pos[0] = [0.0, pelvis_height, 0.0]

    for chain in t2m_kinematic_chain:
        for i in range(1, len(chain)):
            j = chain[i]
            p = chain[i - 1]

            if j in left_arm_horiz:
                direction = np.array([1.0, 0.0, 0.0])
            elif j in right_arm_horiz:
                direction = np.array([-1.0, 0.0, 0.0])
            else:
                raw = t2m_raw_offsets[j].astype(float)
                norm = np.linalg.norm(raw)
                direction = raw / norm if norm > 0 else raw

            t_pose_pos[j] = t_pose_pos[p] + direction * bone_lengths[j]

    # --- Compute T-pose orientations ------------------------------------- #
    # In the HumanML3D rest pose (all local rotations = identity) bones
    # follow the raw-offset directions.  For the T-pose the only change is
    # that the arm segments (raw offset [0,-1,0]) must point laterally.
    #   Left  arm chain: Rz(+90°)  maps [0,-1,0] → [+1, 0, 0]
    #   Right arm chain: Rz(-90°)  maps [0,-1,0] → [-1, 0, 0]
    # The collar joints (13, 14) need the same rotation because they are
    # the parents whose frame determines the child bone direction.
    s = np.sqrt(2.0) / 2.0  # sin(45°)
    quat_identity = np.array([0.0, 0.0, 0.0, 1.0])  # (x,y,z,w)
    quat_rz_pos90 = np.array([0.0, 0.0, s, s])  # Rz(+90°)
    quat_rz_neg90 = np.array([0.0, 0.0, -s, s])  # Rz(-90°)

    left_arm_all = {13, 16, 18, 20}  # L_Collar + arm
    right_arm_all = {14, 17, 19, 21}  # R_Collar + arm

    t_pose = {}
    for j, name in enumerate(joint_names):
        if j in left_arm_all:
            quat = quat_rz_pos90.copy()
        elif j in right_arm_all:
            quat = quat_rz_neg90.copy()
        else:
            quat = quat_identity.copy()

        t_pose[name] = {
            "translation": t_pose_pos[j].astype(np.float32).copy(),
            "quaternion": quat.astype(np.float32).copy(),
        }

    return t_pose


def postprocess_to_link_poses(data, joints_num=22, fps=20):
    """
    Postprocess the full motion representation into a structured dictionary
    of per-link position and orientation trajectories (the "stickbot" format).

    Unlike ``recover_from_ric`` (which only extracts joint *positions*), this
    function also extracts the **local cont6d rotations** stored in the
    263-dim HumanML3D representation (dims 67–192 for 22 joints) and
    accumulates them through the kinematic tree to obtain the **global
    orientation** of every link at every frame.

    HumanML3D 263-dim layout (22 joints)::

        [0]       root angular velocity (Y-axis)
        [1:3]     root XZ linear velocity
        [3]       root Y height
        [4:67]    local joint positions  – 21 joints × 3 (ric)
        [67:193]  local joint rotations  – 21 joints × 6 (cont6d)
        [193:259] joint velocities       – 22 joints × 3
        [259:263] foot contacts          – 4

    Args:
        data: Motion data tensor or array of shape ``(seq_len, dim)`` or
              ``(batch, seq_len, dim)``.  This is the **full** motion
              representation (dim = 263 for HumanML3D), the same tensor that
              would normally be fed into ``recover_from_ric``.
        joints_num: Number of joints (22 for HumanML3D).
        fps: Frames per second of the motion sequence.

    Returns:
        A dictionary (or a list of dictionaries when *data* is batched) with
        the following keys:

        - **fps** (*int*) – Frames per second.
        - **root_link** (*str*) – Name of the root link (``"Pelvis"``).
        - **links_list** (*list[str]*) – Ordered list of link names.
        - **link_poses** (*list[dict[str, dict]]*) – A list of length
          ``seq_len`` where each element is a dictionary (one per frame)
          mapping each link name to:

          - ``"translation"``: ``np.ndarray`` of shape ``(3,)``
          - ``"quaternion"``: ``np.ndarray`` of shape ``(4,)``
            in scipy ``(x, y, z, w)`` convention.

        - **t_pose** (*dict[str, dict]*) – A synthetically constructed
          T-pose (legs straight, arms horizontal at shoulder level).
          Same single-scene dictionary format as one frame of
          ``link_poses``, with bone lengths derived from the motion.

        - **bone_names** (*list[tuple[str, str]]*) – Parent-child bone
          pairs derived from the kinematic chain, e.g.
          ``[("Pelvis", "L_Hip"), ("L_Hip", "L_Knee"), ...]``.
          Follows the same convention as FBX bone tuples used by
          fbx2bot's ``stickbot_animation``.
    """
    # --- Input handling -------------------------------------------------- #
    if isinstance(data, np.ndarray):
        data_tensor = torch.from_numpy(data).float()
    else:
        data_tensor = data.float()

    is_batched = data_tensor.dim() == 3
    if not is_batched:
        data_tensor = data_tensor.unsqueeze(0)

    batch_size, seq_len, _ = data_tensor.shape

    # --- Recover link positions ------------------------------------------ #
    positions = recover_from_ric(data_tensor, joints_num)  # (B, T, J, 3)

    # --- Recover root rotation ------------------------------------------- #
    r_rot_quat, _ = recover_root_rot_pos(data_tensor)  # (B, T, 4)
    root_rot_mat = quaternion_to_matrix(r_rot_quat)  # (B, T, 3, 3)

    # The cont6d local rotations stored in the 263-dim representation were
    # generated relative to the *original* root-heading convention (before
    # the Y-rotation sign fix in recover_root_rot_pos).  For chain
    # accumulation we therefore use the inverse of the (now-correct) root
    # quaternion, which recovers the original convention the local
    # rotations expect.
    chain_root_mat = quaternion_to_matrix(qinv(r_rot_quat))  # (B, T, 3, 3)

    # --- Extract local cont6d rotations for joints 1..J-1 ---------------- #
    rot_start = 4 + (joints_num - 1) * 3  # 67
    rot_end = rot_start + (joints_num - 1) * 6  # 193
    cont6d_local = data_tensor[..., rot_start:rot_end]  # (B, T, 126)
    cont6d_local = cont6d_local.view(batch_size, seq_len, joints_num - 1, 6)
    local_rot_mats = cont6d_to_matrix(cont6d_local)  # (B, T, 21, 3, 3)

    # --- Accumulate global rotations along kinematic chains -------------- #
    global_rot_mats = torch.zeros(
        batch_size, seq_len, joints_num, 3, 3, device=data_tensor.device
    )
    global_rot_mats[:, :, 0] = root_rot_mat  # root gets the corrected orientation

    for chain in t2m_kinematic_chain:
        # Children use the original-convention root so that the local
        # rotations (which were trained with that convention) combine
        # correctly.
        R = chain_root_mat.clone()  # (B, T, 3, 3)
        for idx in range(1, len(chain)):
            j = chain[idx]
            local_idx = j - 1  # cont6d excludes root → joint j maps to index j-1
            R = torch.matmul(R, local_rot_mats[:, :, local_idx])
            global_rot_mats[:, :, j] = R

    # --- Convert to numpy ------------------------------------------------ #
    positions_np = positions.detach().numpy()  # (B, T, J, 3)
    global_rot_np = global_rot_mats.detach().numpy()  # (B, T, J, 3, 3)

    joint_names = T2M_JOINT_NAMES[:joints_num]

    # --- Build bone_names (parent, child) pairs from kinematic chain ----- #
    bone_names = []
    for chain in t2m_kinematic_chain:
        for i in range(1, len(chain)):
            bone_names.append((joint_names[chain[i - 1]], joint_names[chain[i]]))

    # --- Build output dictionaries --------------------------------------- #
    results = []
    for b in range(batch_size):
        # Pre-compute per-joint quaternions for this batch element
        all_quats = []  # list of (T, 4) arrays, one per joint
        for j in range(joints_num):
            rot_mats_j = global_rot_np[b, :, j]  # (T, 3, 3)
            quats_xyzw = Rotation.from_matrix(rot_mats_j).as_quat()  # (T, 4) scipy xyzw
            all_quats.append(quats_xyzw)

        # Build link_poses as a list of scenes (one dict per frame)
        link_poses = []
        for t in range(seq_len):
            scene = {}
            for j, name in enumerate(joint_names):
                scene[name] = {
                    "translation": positions_np[b, t, j].copy(),  # (3,)
                    "quaternion": all_quats[j][t].copy(),  # (4,)
                }
            link_poses.append(scene)

        # Build a proper T-pose (arms horizontal) from bone lengths
        t_pose = _build_t_pose(positions_np[b, 0], joint_names, joints_num)

        results.append(
            {
                "fps": fps,
                "root_link": joint_names[0],
                "links_list": list(joint_names),
                "bone_names": bone_names,
                "link_poses": link_poses,
                "t_pose": t_pose,
            }
        )

    if not is_batched:
        return results[0]
    return results
