"""
Cross-skeleton Rig Adapter for Blender 5.3.1 asset workflows.

Supports automatic profile detection, canonical bone resolution, bone-derived anatomical landmark
estimation, armor-slot bone classification, rig-agnostic palm frame & finger-curl posing, and
orphan IK / FK foot validation across:
  - godot_humanoid (Godot SkeletonProfileHumanoid + Quaternius/Godot dotted .L/.R rigs)
  - mpfb_game_engine (MPFB2 53-bone GameEngine rig)
  - ue_mannequin (UE4/UE5 Mannequin SKM_Manny / Quinn)
  - cc4_cc5 (Character Creator 4/5 CC_Base_*)
  - mixamo (mixamorig:*)
  - vroid (VRM / VRoid Hub J_Bip_*)
  - rigify (DEF-*)
"""

from __future__ import annotations

import math
import re
from typing import Any

import bpy
import numpy as np
from mathutils import Euler, Quaternion, Vector

# Canonical skeleton roles (aligned with Godot SkeletonProfileHumanoid naming) mapped to ordered
# candidate bone names across all supported rig ecosystems.
CANONICAL_BONE_ALIASES: dict[str, list[str]] = {
    "Root": [
        "Root", "root", "CC_Base_BoneRoot", "RL_BoneRoot", "mixamorig:Root", "J_Bip_C_Root", "Armature",
    ],
    "Hips": [
        "Hips", "hips", "pelvis", "Pelvis", "CC_Base_Hip", "CC_Base_Pelvis",
        "mixamorig:Hips", "J_Bip_C_Hips", "DEF-spine", "Body",
    ],
    "Spine": [
        "Spine", "spine", "spine_01", "Abdomen", "CC_Base_Waist",
        "mixamorig:Spine", "J_Bip_C_Spine", "DEF-spine.001",
    ],
    "Chest": [
        "Chest", "chest", "spine_02", "Torso", "CC_Base_Spine01",
        "mixamorig:Spine1", "J_Bip_C_Chest", "DEF-spine.002",
    ],
    "UpperChest": [
        "UpperChest", "upper_chest", "spine_03", "spine_05", "spine_04", "Chest", "chest",
        "CC_Base_Spine02", "mixamorig:Spine2", "J_Bip_C_UpperChest", "DEF-spine.003",
    ],
    "Neck": [
        "Neck", "neck", "neck_01", "neck_02", "CC_Base_NeckTwist01", "CC_Base_Neck",
        "mixamorig:Neck", "J_Bip_C_Neck", "DEF-spine.004", "DEF-neck",
    ],
    "Head": [
        "Head", "head", "CC_Base_Head", "mixamorig:Head", "J_Bip_C_Head", "DEF-spine.006", "DEF-head",
    ],
    "LeftEye": [
        "LeftEye", "eye_l", "Eye.L", "Eye_L", "CC_Base_L_Eye", "mixamorig:LeftEye", "J_Adj_L_FaceEye", "DEF-eye.L",
    ],
    "RightEye": [
        "RightEye", "eye_r", "Eye.R", "Eye_R", "CC_Base_R_Eye", "mixamorig:RightEye", "J_Adj_R_FaceEye", "DEF-eye.R",
    ],
    "LeftShoulder": [
        "LeftShoulder", "Shoulder.L", "shoulder_l", "clavicle_l", "Clavicle_L",
        "CC_Base_L_Clavicle", "mixamorig:LeftShoulder", "J_Bip_L_Shoulder", "DEF-shoulder.L",
    ],
    "RightShoulder": [
        "RightShoulder", "Shoulder.R", "shoulder_r", "clavicle_r", "Clavicle_R",
        "CC_Base_R_Clavicle", "mixamorig:RightShoulder", "J_Bip_R_Shoulder", "DEF-shoulder.R",
    ],
    "LeftUpperArm": [
        "LeftUpperArm", "UpperArm.L", "UpperArm_L", "upperarm_l", "upper_arm_l",
        "CC_Base_L_Upperarm", "mixamorig:LeftArm", "J_Bip_L_UpperArm", "DEF-upper_arm.L",
    ],
    "RightUpperArm": [
        "RightUpperArm", "UpperArm.R", "UpperArm_R", "upperarm_r", "upper_arm_r",
        "CC_Base_R_Upperarm", "mixamorig:RightArm", "J_Bip_R_UpperArm", "DEF-upper_arm.R",
    ],
    "LeftLowerArm": [
        "LeftLowerArm", "LowerArm.L", "LowerArm_L", "lowerarm_l", "Forearm_L", "forearm_l",
        "CC_Base_L_Forearm", "mixamorig:LeftForeArm", "J_Bip_L_LowerArm", "DEF-forearm.L",
    ],
    "RightLowerArm": [
        "RightLowerArm", "LowerArm.R", "LowerArm_R", "lowerarm_r", "Forearm_R", "forearm_r",
        "CC_Base_R_Forearm", "mixamorig:RightForeArm", "J_Bip_R_LowerArm", "DEF-forearm.R",
    ],
    "LeftHand": [
        "LeftHand", "Hand.L", "Hand_L", "hand_l", "Wrist.L", "wrist_l",
        "CC_Base_L_Hand", "mixamorig:LeftHand", "J_Bip_L_Hand", "DEF-hand.L",
    ],
    "RightHand": [
        "RightHand", "Hand.R", "Hand_R", "hand_r", "Wrist.R", "wrist_r",
        "CC_Base_R_Hand", "mixamorig:RightHand", "J_Bip_R_Hand", "DEF-hand.R",
    ],
    "LeftUpperLeg": [
        "LeftUpperLeg", "UpperLeg.L", "UpperLeg_L", "thigh_l", "Thigh_L",
        "CC_Base_L_Thigh", "mixamorig:LeftUpLeg", "J_Bip_L_UpperLeg", "DEF-thigh.L",
    ],
    "RightUpperLeg": [
        "RightUpperLeg", "UpperLeg.R", "UpperLeg_R", "thigh_r", "Thigh_R",
        "CC_Base_R_Thigh", "mixamorig:RightUpLeg", "J_Bip_R_UpperLeg", "DEF-thigh.R",
    ],
    "LeftLowerLeg": [
        "LeftLowerLeg", "LowerLeg.L", "LowerLeg_L", "calf_l", "Calf_L", "shin_l",
        "CC_Base_L_Calf", "mixamorig:LeftLeg", "J_Bip_L_LowerLeg", "DEF-shin.L",
    ],
    "RightLowerLeg": [
        "RightLowerLeg", "LowerLeg.R", "LowerLeg_R", "calf_r", "Calf_R", "shin_r",
        "CC_Base_R_Calf", "mixamorig:RightLeg", "J_Bip_R_LowerLeg", "DEF-shin.R",
    ],
    "LeftFoot": [
        "LeftFoot", "Foot.L", "Foot_L", "foot_l", "CC_Base_L_Foot",
        "mixamorig:LeftFoot", "J_Bip_L_Foot", "DEF-foot.L",
    ],
    "RightFoot": [
        "RightFoot", "Foot.R", "Foot_R", "foot_r", "CC_Base_R_Foot",
        "mixamorig:RightFoot", "J_Bip_R_Foot", "DEF-foot.R",
    ],
    "LeftToes": [
        "LeftToes", "Toes.L", "Toe.L", "ball_l", "toe_l", "CC_Base_L_ToeBase",
        "mixamorig:LeftToeBase", "J_Bip_L_ToeBase", "DEF-toe.L",
    ],
    "RightToes": [
        "RightToes", "Toes.R", "Toe.R", "ball_r", "toe_r", "CC_Base_R_ToeBase",
        "mixamorig:RightToeBase", "J_Bip_R_ToeBase", "DEF-toe.R",
    ],
}

# Finger canonical roles (5 fingers x 3 phalanges x L/R)
_FINGER_SPECS = [
    ("Thumb", "thumb", "Thumb", "Thumb", "f_thumb"),
    ("Index", "index", "Index", "Index", "f_index"),
    ("Middle", "middle", "Middle", "Mid", "f_middle"),
    ("Ring", "ring", "Ring", "Ring", "f_ring"),
    ("Little", "pinky", "Pinky", "Pinky", "f_pinky"),
]
_SEG_NAMES = [
    ("Proximal", "01", "1", "1", "01"),
    ("Intermediate", "02", "2", "2", "02"),
    ("Distal", "03", "3", "3", "03"),
]

for _side_cap, _side_low, _side_dot, _side_cc in (("Left", "l", "L", "L"), ("Right", "r", "R", "R")):
    for _g_name, _mpfb_name, _q_name, _cc_name, _rigify_name in _FINGER_SPECS:
        for _seg_idx, (_g_seg, _mpfb_seg, _q_seg, _cc_seg, _rig_seg) in enumerate(_SEG_NAMES):
            role = f"{_side_cap}{_g_name}{_g_seg}"
            aliases = [
                role,
                f"{_mpfb_name}_{_mpfb_seg}_{_side_low}",
                f"{_q_name}{_q_seg}.{_side_dot}",
                f"CC_Base_{_side_cc}_{_cc_name}{_cc_seg}",
                f"mixamorig:{_side_cap}Hand{_g_name if _g_name != 'Little' else 'Pinky'}{_q_seg}",
                f"J_Bip_{_side_cc}_{_g_name}{_q_seg}",
                f"DEF-{_rigify_name}.{_rig_seg}.{_side_dot}",
            ]
            if _g_name == "Thumb" and _seg_idx == 0:
                aliases.insert(1, f"{_side_cap}ThumbMetacarpal")
            if _g_name == "Little":
                aliases.insert(1, f"{_side_cap}Pinky{_g_seg}")
            CANONICAL_BONE_ALIASES[role] = aliases

# Build inverse alias map (lowercased bone alias -> canonical role)
_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canon, _alias_list in CANONICAL_BONE_ALIASES.items():
    _ALIAS_TO_CANONICAL.setdefault(_canon.lower(), _canon)
    for _alias in _alias_list:
        _ALIAS_TO_CANONICAL.setdefault(_alias.lower(), _canon)

# Priority override when a name appears in multiple lists (e.g. "Chest" vs "UpperChest")
_ALIAS_TO_CANONICAL["chest"] = "Chest"
_ALIAS_TO_CANONICAL["upperchest"] = "UpperChest"
_ALIAS_TO_CANONICAL["spine_03"] = "UpperChest"
_ALIAS_TO_CANONICAL["spine_02"] = "Chest"
_ALIAS_TO_CANONICAL["spine_01"] = "Spine"
_ALIAS_TO_CANONICAL["pelvis"] = "Hips"
_ALIAS_TO_CANONICAL["hips"] = "Hips"
_ALIAS_TO_CANONICAL["j_bip_c_chest"] = "Chest"
_ALIAS_TO_CANONICAL["j_bip_c_upperchest"] = "UpperChest"

# Target bone naming tables for skeleton normalization (`mpfb_game_engine` 53-bone & `godot_humanoid`)
PROFILE_BONE_NAMES: dict[str, dict[str, str]] = {
    "mpfb_game_engine": {
        "Root": "Root",
        "Hips": "pelvis",
        "Spine": "spine_01",
        "Chest": "spine_02",
        "UpperChest": "spine_03",
        "Neck": "neck_01",
        "Head": "head",
        "LeftEye": "eye_l",
        "RightEye": "eye_r",
        "LeftShoulder": "clavicle_l",
        "RightShoulder": "clavicle_r",
        "LeftUpperArm": "upperarm_l",
        "RightUpperArm": "upperarm_r",
        "LeftLowerArm": "lowerarm_l",
        "RightLowerArm": "lowerarm_r",
        "LeftHand": "hand_l",
        "RightHand": "hand_r",
        "LeftUpperLeg": "thigh_l",
        "RightUpperLeg": "thigh_r",
        "LeftLowerLeg": "calf_l",
        "RightLowerLeg": "calf_r",
        "LeftFoot": "foot_l",
        "RightFoot": "foot_r",
        "LeftToes": "ball_l",
        "RightToes": "ball_r",
    },
    "godot_humanoid": {
        "Root": "Root",
        "Hips": "Hips",
        "Spine": "Spine",
        "Chest": "Chest",
        "UpperChest": "UpperChest",
        "Neck": "Neck",
        "Head": "Head",
        "LeftEye": "LeftEye",
        "RightEye": "RightEye",
        "LeftShoulder": "LeftShoulder",
        "RightShoulder": "RightShoulder",
        "LeftUpperArm": "LeftUpperArm",
        "RightUpperArm": "RightUpperArm",
        "LeftLowerArm": "LeftLowerArm",
        "RightLowerArm": "RightLowerArm",
        "LeftHand": "LeftHand",
        "RightHand": "RightHand",
        "LeftUpperLeg": "LeftUpperLeg",
        "RightUpperLeg": "RightUpperLeg",
        "LeftLowerLeg": "LeftLowerLeg",
        "RightLowerLeg": "RightLowerLeg",
        "LeftFoot": "LeftFoot",
        "RightFoot": "RightFoot",
        "LeftToes": "LeftToes",
        "RightToes": "RightToes",
    },
}
for _side_cap, _side_low in (("Left", "l"), ("Right", "r")):
    for _g_name, _mpfb_name, *_ in _FINGER_SPECS:
        for _g_seg, _mpfb_seg, *_ in _SEG_NAMES:
            _role = f"{_side_cap}{_g_name}{_g_seg}"
            PROFILE_BONE_NAMES["mpfb_game_engine"][_role] = f"{_mpfb_name}_{_mpfb_seg}_{_side_low}"
            PROFILE_BONE_NAMES["godot_humanoid"][_role] = _role

# Morphology A 8-region semantic body submesh names (shared across partition-body, rig-normalize, direct-rig, fit)
SEMANTIC_BODY_SUBMESHES: tuple[str, ...] = (
    "Head",
    "Body_Torso",
    "Body_UpperArms",
    "Body_Forearms",
    "Body_Hands",
    "Body_Thighs",
    "Body_Calves",
    "Body_Feet",
)
SEMANTIC_BODY_NON_HEAD: tuple[str, ...] = tuple(n for n in SEMANTIC_BODY_SUBMESHES if n != "Head")


def is_semantic_body_partition(mesh_names: list[str] | set[str]) -> bool:
    """Return True when a character mannequin uses Morphology A semantic `Body_*` submeshes."""
    names = set(mesh_names)
    matches = sum(1 for n in SEMANTIC_BODY_NON_HEAD if n in names)
    return matches >= 3


def classify_bone_to_body_region(
    bone_name: str,
    *,
    poly_z: float | None = None,
    pelvis_split_z: float | None = None,
) -> str | None:
    """
    Map a skeleton bone to one of the 8 Morphology A semantic body regions:
      Head (head + neck -> seam sits at neck base / collarbone line),
      Body_Torso, Body_UpperArms, Body_Forearms, Body_Hands,
      Body_Thighs, Body_Calves, Body_Feet.
    Returns None for non-deforming Root/helper bones.
    """
    if not bone_name:
        return None
    canon = canonicalize_role_name(bone_name)
    if canon == "Root":
        return None
    if canon in ("Head", "Neck", "LeftEye", "RightEye"):
        return "Head"
    if canon in ("Spine", "Chest", "UpperChest", "LeftShoulder", "RightShoulder"):
        return "Body_Torso"
    if canon == "Hips":
        if poly_z is not None and pelvis_split_z is not None:
            return "Body_Torso" if poly_z >= pelvis_split_z else "Body_Thighs"
        return "Body_Torso"
    if canon in ("LeftUpperArm", "RightUpperArm"):
        return "Body_UpperArms"
    if canon in ("LeftLowerArm", "RightLowerArm"):
        return "Body_Forearms"
    if canon in ("LeftHand", "RightHand"):
        return "Body_Hands"
    if canon and any(f in canon for f in ("Thumb", "Index", "Middle", "Ring", "Little", "Pinky")):
        return "Body_Hands"
    if canon in ("LeftUpperLeg", "RightUpperLeg"):
        return "Body_Thighs"
    if canon in ("LeftLowerLeg", "RightLowerLeg"):
        return "Body_Calves"
    if canon in ("LeftFoot", "RightFoot", "LeftToes", "RightToes"):
        return "Body_Feet"

    low = re.sub(r"^(mixamorig:|cc_base_|rl_|j_bip_[clr]_|j_adj_[clr]_|def-|org-|mch-)", "", bone_name.strip().lower())
    if low in ("root", "boneroot", "armature"):
        return None
    if any(tok in low for tok in ("head", "neck", "jaw", "eye", "ear", "chin")):
        return "Head"
    if any(tok in low for tok in ("thumb", "index", "middle", "ring", "pinky", "little", "finger", "metacarpal", "carpal", "hand", "wrist")):
        return "Body_Hands"
    if any(tok in low for tok in ("forearm", "lowerarm", "lower_arm")):
        return "Body_Forearms"
    if any(tok in low for tok in ("upperarm", "upper_arm")):
        return "Body_UpperArms"
    if any(tok in low for tok in ("foot", "toe", "ball", "ankle", "heel")):
        return "Body_Feet"
    if any(tok in low for tok in ("calf", "shin", "lowerleg", "lower_leg")):
        return "Body_Calves"
    if any(tok in low for tok in ("thigh", "upperleg", "upper_leg", "upleg")):
        return "Body_Thighs"
    if any(tok in low for tok in ("pelvis", "hips", "hip")):
        if poly_z is not None and pelvis_split_z is not None:
            return "Body_Torso" if poly_z >= pelvis_split_z else "Body_Thighs"
        return "Body_Torso"
    if any(tok in low for tok in ("spine", "chest", "torso", "abdomen", "waist", "clavicle", "shoulder")):
        return "Body_Torso"
    return None


def canonicalize_role_name(role_or_bone: str) -> str | None:
    """Map any known bone alias or canonical role string to its canonical role name."""
    if not role_or_bone:
        return None
    if role_or_bone in CANONICAL_BONE_ALIASES:
        return role_or_bone
    low = role_or_bone.strip().lower()
    if low in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[low]
    # Handle arbitrary namespace prefixes like "Armature:mixamorig:LeftHand"
    if ":" in low:
        tail = low.split(":")[-1]
        if tail in _ALIAS_TO_CANONICAL:
            return _ALIAS_TO_CANONICAL[tail]
        if f"mixamorig:{tail}" in _ALIAS_TO_CANONICAL:
            return _ALIAS_TO_CANONICAL[f"mixamorig:{tail}"]
    return None


def detect_rig_profile(arm_obj: bpy.types.Object) -> str:
    """
    Identify the rig ecosystem of a Blender armature object.
    Returns one of:
      'godot_humanoid', 'mpfb_game_engine', 'ue_mannequin', 'cc4_cc5', 'mixamo', 'vroid', 'rigify', 'unknown'
    """
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return "unknown"
    names = {b.name for b in arm_obj.data.bones}
    low_names = {n.lower() for n in names}

    if any(n.startswith("J_Bip_") for n in names):
        return "vroid"
    if any(n.startswith("mixamorig") for n in names):
        return "mixamo"
    if any(n.startswith("CC_Base_") or n.startswith("RL_") for n in names):
        return "cc4_cc5"
    if sum(1 for n in names if n.startswith("DEF-")) >= 5:
        return "rigify"

    # Distinguish UE Mannequin vs MPFB2 GameEngine (which share UE4 base naming)
    if {"pelvis", "upperarm_l", "lowerarm_l", "calf_l"}.issubset(low_names):
        ue_markers = (
            "spine_04", "spine_05", "ik_foot_root", "ik_foot_l", "ik_hand_root",
            "upperarm_twist_01_l", "lowerarm_twist_01_l", "index_metacarpal_l",
        )
        if any(m in low_names for m in ue_markers) or ("root" in names and len(names) > 58):
            return "ue_mannequin"
        return "mpfb_game_engine"

    # Godot SkeletonProfileHumanoid & Quaternius/Godot dotted humanoid rigs
    godot_markers = (
        {"Hips", "LeftUpperArm", "LeftLowerArm"},
        {"Hips", "UpperArm.L", "LowerArm.L"},
        {"Hips", "LeftHand", "RightHand"},
        {"Hips", "Wrist.L", "Wrist.R"},
    )
    if any(m.issubset(names) for m in godot_markers):
        return "godot_humanoid"
    if "hips" in low_names and (
        "leftupperarm" in low_names or "upperarm.l" in low_names or "upperarm_l" in low_names
    ):
        return "godot_humanoid"

    return "unknown"


def resolve_bone(arm_obj: bpy.types.Object, canonical_role: str) -> str | None:
    """
    Resolve a canonical role (or any profile bone alias, e.g. 'RightHand', 'hand_r', 'Wrist.R')
    to the exact bone name present on `arm_obj`.
    """
    if arm_obj is None or arm_obj.type != "ARMATURE" or not canonical_role:
        return None
    bones = arm_obj.data.bones
    if canonical_role in bones:
        return canonical_role

    low_map = {b.name.lower(): b.name for b in bones}
    if canonical_role.lower() in low_map:
        return low_map[canonical_role.lower()]

    canon = canonicalize_role_name(canonical_role)
    candidates = list(CANONICAL_BONE_ALIASES.get(canon, [])) if canon else []

    # Fallback: UpperChest -> Chest -> Spine if a rig only has 2 spine bones
    if canon == "UpperChest":
        candidates.extend(CANONICAL_BONE_ALIASES.get("Chest", []))
    elif canon == "Chest":
        candidates.extend(CANONICAL_BONE_ALIASES.get("UpperChest", []))

    for cand in candidates:
        if cand in bones:
            return cand
    for cand in candidates:
        hit = low_map.get(cand.lower())
        if hit:
            return hit

    # Prefix-stripped fallback (e.g., custom namespace "Hero:RightHand")
    for cand in candidates:
        clow = cand.lower()
        for blow, bname in low_map.items():
            if blow.endswith(":" + clow) or blow.endswith("." + clow):
                return bname
    return None


def get_bone_world_pos(
    arm_obj: bpy.types.Object,
    canonical_role: str,
    use_tail: bool = False,
    posed: bool = False,
) -> Vector | None:
    """Return world-space head (or tail) position of the resolved canonical bone."""
    bname = resolve_bone(arm_obj, canonical_role)
    if not bname:
        return None
    mw = arm_obj.matrix_world
    if posed and arm_obj.pose and bname in arm_obj.pose.bones:
        pb = arm_obj.pose.bones[bname]
        return mw @ (pb.tail if use_tail else pb.head)
    b = arm_obj.data.bones[bname]
    return mw @ (b.tail_local if use_tail else b.head_local)


def get_bone_custom_shapes() -> set[bpy.types.Object]:
    """Return mesh objects used solely as PoseBone custom display widgets (e.g. glTF Icosphere)."""
    shapes: set[bpy.types.Object] = set()
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE" and obj.pose:
            for pb in obj.pose.bones:
                if pb.custom_shape is not None:
                    shapes.add(pb.custom_shape)
    return shapes


def is_scene_mesh(obj: bpy.types.Object, custom_shapes: set[bpy.types.Object] | None = None) -> bool:
    """
    Return True only for real visible scene meshes, excluding hidden helper widgets created by
    Blender's glTF importer (such as the `Icosphere` bone shape inside `glTF_not_exported`).
    """
    if obj is None or obj.type != "MESH":
        return False
    if obj.name not in bpy.context.scene.objects:
        return False
    shapes = custom_shapes if custom_shapes is not None else get_bone_custom_shapes()
    if obj in shapes:
        return False
    # Exclude objects that belong exclusively to glTF_not_exported helper collection
    colls = list(obj.users_collection)
    if colls and all("gltf_not_exported" in c.name.lower() for c in colls):
        return False
    return True


def find_rigged_meshes(arm_obj: bpy.types.Object) -> list[bpy.types.Object]:
    """Return all real scene mesh objects deformed by or parented to `arm_obj`."""
    out: list[bpy.types.Object] = []
    if arm_obj is None:
        return out
    bone_names = {b.name for b in arm_obj.data.bones}
    shapes = get_bone_custom_shapes()
    for obj in bpy.data.objects:
        if not is_scene_mesh(obj, shapes):
            continue
        linked = obj.parent == arm_obj or any(
            m.type == "ARMATURE" and m.object == arm_obj for m in obj.modifiers
        )
        if linked:
            out.append(obj)
        elif bone_names and any(vg.name in bone_names for vg in obj.vertex_groups):
            out.append(obj)
    return out


def find_body_meshes(
    arm_obj: bpy.types.Object,
    explicit_name: str | None = None,
    include_head: bool = False,
) -> list[bpy.types.Object]:
    """
    Auto-discover body mesh(es) on any mannequin rig without hardcoding `Body`.
    Supports single-mesh mannequins (MPFB2 `Body` + `Head`) and multi-part mannequins
    (Quaternius/FND `Casual2_Body` + `Casual2_Legs` + `Casual2_Feet` + `Casual2_Head`).
    """
    meshes = find_rigged_meshes(arm_obj)
    if not meshes:
        shapes = get_bone_custom_shapes()
        meshes = [
            o for o in bpy.data.objects
            if is_scene_mesh(o, shapes) and not o.name.startswith("WearTest") and not o.name.startswith("StudioQA")
        ]
    if explicit_name:
        exact = [o for o in meshes if o.name == explicit_name]
        if exact:
            return exact
        pref = [o for o in meshes if o.name.lower().startswith(explicit_name.lower())]
        if pref:
            return pref
        raise RuntimeError(
            f"Requested body mesh '{explicit_name}' not found. Available: {[o.name for o in meshes]}"
        )

    bone_names = {b.name for b in arm_obj.data.bones} if arm_obj else set()
    # Keep only genuinely skinned meshes when available (filters out helper primitives like Icosphere)
    skinned = [
        o for o in meshes
        if len(o.vertex_groups) > 0 and (not bone_names or any(vg.name in bone_names for vg in o.vertex_groups))
    ]
    candidates = skinned if skinned else meshes

    if not include_head:
        non_head = [
            o for o in candidates
            if not any(tok in o.name.lower() for tok in ("head", "hair", "eye", "lash", "brow", "teeth", "tongue"))
        ]
        if non_head:
            candidates = non_head

    # Sort deterministically (largest vertex count first)
    candidates.sort(key=lambda o: len(o.data.vertices), reverse=True)
    return candidates


def estimate_body_landmarks(
    arm_obj: bpy.types.Object,
    body_meshes: list[bpy.types.Object] | None = None,
) -> dict[str, Any]:
    """
    Derive real anatomical landmarks in Blender world space directly from skeleton bones
    (plus rigged mesh bounds when present for exact sole_z / crown_z / height_m / torso_y).
    Eliminates all 1.80m male hardcoded coordinate boxes.
    """
    profile = detect_rig_profile(arm_obj)
    meshes = body_meshes if body_meshes is not None else find_rigged_meshes(arm_obj)

    def _bpos(role: str, tail: bool = False) -> Vector | None:
        return get_bone_world_pos(arm_obj, role, use_tail=tail, posed=False)

    hips = _bpos("Hips") or Vector((0.0, 0.0, 0.95))
    spine = _bpos("Spine") or hips + Vector((0.0, 0.0, 0.12))
    chest = _bpos("UpperChest") or _bpos("Chest") or spine + Vector((0.0, 0.0, 0.25))
    neck = _bpos("Neck") or chest + Vector((0.0, 0.0, 0.20))
    head = _bpos("Head") or neck + Vector((0.0, 0.0, 0.09))
    head_tail = _bpos("Head", tail=True) or head + Vector((0.0, 0.0, 0.18))

    shoulder_l = _bpos("LeftUpperArm") or (neck + Vector((0.18, 0.0, -0.05)))
    shoulder_r = _bpos("RightUpperArm") or (neck + Vector((-0.18, 0.0, -0.05)))
    elbow_l = _bpos("LeftLowerArm") or shoulder_l + Vector((0.18, 0.0, -0.22))
    elbow_r = _bpos("RightLowerArm") or shoulder_r + Vector((-0.18, 0.0, -0.22))
    wrist_l = _bpos("LeftHand") or _bpos("LeftLowerArm", tail=True) or elbow_l + Vector((0.16, 0.0, -0.20))
    wrist_r = _bpos("RightHand") or _bpos("RightLowerArm", tail=True) or elbow_r + Vector((-0.16, 0.0, -0.20))

    hip_l = _bpos("LeftUpperLeg") or (hips + Vector((0.10, 0.0, -0.04)))
    hip_r = _bpos("RightUpperLeg") or (hips + Vector((-0.10, 0.0, -0.04)))
    knee_l = _bpos("LeftLowerLeg") or hip_l + Vector((0.0, 0.0, -0.42))
    knee_r = _bpos("RightLowerLeg") or hip_r + Vector((0.0, 0.0, -0.42))
    ankle_l = _bpos("LeftFoot") or _bpos("LeftLowerLeg", tail=True) or knee_l + Vector((0.0, 0.0, -0.40))
    ankle_r = _bpos("RightFoot") or _bpos("RightLowerLeg", tail=True) or knee_r + Vector((0.0, 0.0, -0.40))
    toes_l = _bpos("LeftToes")
    toes_r = _bpos("RightToes")

    # Determine accurate sole_z, crown_z, height_m, and torso_y
    if meshes:
        all_pts = []
        for m in meshes:
            n = len(m.data.vertices)
            if n == 0:
                continue
            arr = np.empty(n * 3, dtype=np.float32)
            m.data.vertices.foreach_get("co", arr)
            pts = arr.reshape((n, 3))
            mw = np.array(m.matrix_world, dtype=np.float32)
            pts_w = pts @ mw[:3, :3].T + mw[:3, 3]
            all_pts.append(pts_w)
        if all_pts:
            stacked = np.vstack(all_pts)
            sole_z = float(stacked[:, 2].min())
            crown_z = float(stacked[:, 2].max())
            height_m = max(crown_z - sole_z, 0.1)
            torso_lo = min(hips.z, spine.z) - 0.06 * height_m
            torso_hi = neck.z - 0.03 * height_m
            sh_half = max(abs(shoulder_l.x - shoulder_r.x) * 0.5, 0.14 * height_m)
            tmask = (
                (np.abs(stacked[:, 0] - hips.x) < sh_half * 0.85)
                & (stacked[:, 2] > torso_lo)
                & (stacked[:, 2] < torso_hi)
            )
            torso_y = float(np.median(stacked[tmask, 1])) if np.any(tmask) else float((hips.y + chest.y) * 0.5)
        else:
            sole_z = min(ankle_l.z, ankle_r.z) - 0.07
            crown_z = max(head_tail.z, head.z + 0.16)
            height_m = max(crown_z - sole_z, 0.1)
            torso_y = float((hips.y + chest.y) * 0.5)
    else:
        foot_zs = [ankle_l.z, ankle_r.z]
        if toes_l:
            foot_zs.append(toes_l.z)
        if toes_r:
            foot_zs.append(toes_r.z)
        sole_z = min(foot_zs) - (0.02 if (toes_l or toes_r) else 0.07)
        crown_z = max(head_tail.z, head.z + 0.16)
        height_m = max(crown_z - sole_z, 0.1)
        torso_y = float((hips.y + chest.y) * 0.5)

    shoulder_width = max(abs(shoulder_l.x - shoulder_r.x), 0.18 * height_m)
    hip_width = max(abs(hip_l.x - hip_r.x), 0.10 * height_m)

    return {
        "rig_profile": profile,
        "height_m": round(float(height_m), 4),
        "sole_z": round(float(sole_z), 4),
        "crown_z": round(float(crown_z), 4),
        "torso_y": round(float(torso_y), 4),
        "center_x": round(float(hips.x), 4),
        "shoulder_width": round(float(shoulder_width), 4),
        "hip_width": round(float(hip_width), 4),
        "hips": hips,
        "spine": spine,
        "chest": chest,
        "neck": neck,
        "head": head,
        "head_tail": head_tail,
        "shoulder_l": shoulder_l,
        "shoulder_r": shoulder_r,
        "elbow_l": elbow_l,
        "elbow_r": elbow_r,
        "wrist_l": wrist_l,
        "wrist_r": wrist_r,
        "hip_l": hip_l,
        "hip_r": hip_r,
        "knee_l": knee_l,
        "knee_r": knee_r,
        "ankle_l": ankle_l,
        "ankle_r": ankle_r,
    }


def landmarks_to_jsonable(landmarks: dict[str, Any]) -> dict[str, Any]:
    """Convert Vector values inside `estimate_body_landmarks()` output to rounded JSON lists."""
    out: dict[str, Any] = {}
    for k, v in landmarks.items():
        if isinstance(v, Vector):
            out[k] = [round(float(v.x), 4), round(float(v.y), 4), round(float(v.z), 4)]
        else:
            out[k] = v
    return out


_CANONICAL_TO_ARMOR_SLOT: dict[str, str] = {
    "Spine": "chest",
    "Chest": "chest",
    "UpperChest": "chest",
    "Neck": "chest",
    "Head": "chest",
    "LeftEye": "chest",
    "RightEye": "chest",
    "LeftShoulder": "chest",
    "RightShoulder": "chest",
    "LeftUpperArm": "chest",
    "RightUpperArm": "chest",
    "LeftLowerArm": "gloves",
    "RightLowerArm": "gloves",
    "LeftHand": "gloves",
    "RightHand": "gloves",
    "Hips": "legs",
    "LeftUpperLeg": "legs",
    "RightUpperLeg": "legs",
    "LeftLowerLeg": "boots",
    "RightLowerLeg": "boots",
    "LeftFoot": "boots",
    "RightFoot": "boots",
    "LeftToes": "boots",
    "RightToes": "boots",
}
for _side_cap in ("Left", "Right"):
    for _g_name, *_ in _FINGER_SPECS:
        for _g_seg, *_ in _SEG_NAMES:
            _CANONICAL_TO_ARMOR_SLOT[f"{_side_cap}{_g_name}{_g_seg}"] = "gloves"


def classify_bone_to_armor_slot(bone_name: str) -> str | None:
    """
    Classify ANY skeleton bone name across Godot/Quaternius, MPFB2, UE, CC4/CC5, Mixamo, and Rigify
    into one of the 4 modular armor slots: 'chest', 'gloves', 'legs', 'boots' (or None for root/helper).
    """
    if not bone_name:
        return None
    canon = canonicalize_role_name(bone_name)
    if canon in _CANONICAL_TO_ARMOR_SLOT:
        return _CANONICAL_TO_ARMOR_SLOT[canon]

    low = re.sub(r"^(mixamorig:|cc_base_|rl_|def-|org-|mch-)", "", bone_name.strip().lower())
    if low in ("root", "boneroot", "armature"):
        return None

    # Order matters: check distal limbs before general arm/leg substrings
    if any(tok in low for tok in (
        "thumb", "index", "middle", "mid1", "mid2", "mid3", "ring", "pinky", "little",
        "metacarpal", "carpal", "finger", "hand", "wrist", "forearm", "lowerarm", "lower_arm",
    )):
        return "gloves"
    if any(tok in low for tok in (
        "calf", "shin", "lowerleg", "lower_leg", "foot", "ankle", "ball", "toe", "heel", "knee",
    )):
        return "boots"
    if any(tok in low for tok in (
        "thigh", "upperleg", "upper_leg", "upleg", "pelvis", "hips", "hip", "butt", "glute", "body",
    )):
        return "legs"
    if any(tok in low for tok in (
        "spine", "abdomen", "waist", "torso", "chest", "rib", "breast", "pec",
        "neck", "head", "jaw", "eye", "clavicle", "shoulder", "scapula", "deltoid",
        "upperarm", "upper_arm", "arm",
    )):
        return "chest"
    if "leg" in low:
        return "boots" if ("low" in low or "2" in low) else "legs"
    return None


def get_finger_bone_groups(arm_obj: bpy.types.Object, side: str) -> list[str]:
    """Return all finger/thumb bone names present on `arm_obj` for side `'l'` or `'r'`."""
    side_cap = "Left" if side.lower().startswith("l") else "Right"
    found: list[str] = []
    seen: set[str] = set()
    for g_name, *_ in _FINGER_SPECS:
        for g_seg, *_ in _SEG_NAMES:
            b = resolve_bone(arm_obj, f"{side_cap}{g_name}{g_seg}")
            if b and b not in seen:
                seen.add(b)
                found.append(b)
    # Catch 4th tip bones (e.g. Index4.L, Pinky4.R, CC_Base_L_Index3, etc.)
    side_tokens = (".l", "_l", "left", "l_") if side_cap == "Left" else (".r", "_r", "right", "r_")
    for b in arm_obj.data.bones:
        if b.name in seen:
            continue
        low = b.name.lower()
        if any(f in low for f in ("index", "middle", "ring", "pinky", "little", "thumb", "mid1", "mid2", "mid3")):
            if any(
                low.endswith(t) or f"_{t.strip('_')}_" in low or low.startswith(t) or f":{t}" in low
                for t in side_tokens
            ):
                seen.add(b.name)
                found.append(b.name)
    return found


def compute_palm_frame(
    arm_obj: bpy.types.Object,
    side: str = "r",
) -> tuple[Vector, Vector, Vector, Vector] | None:
    """
    Rig-agnostic orthonormal palm basis in rest world space:
      (palm_center, palm_in, y_back_of_blade, z_blade_up)
    Works across Godot/Quaternius, MPFB2, UE Mannequin, CC4/CC5, Mixamo, and Rigify rigs.
    """
    side_cap = "Left" if side.lower().startswith("l") else "Right"
    b_hand = resolve_bone(arm_obj, f"{side_cap}Hand")
    if not b_hand:
        return None

    b_idx = resolve_bone(arm_obj, f"{side_cap}IndexProximal")
    b_mid = resolve_bone(arm_obj, f"{side_cap}MiddleProximal")
    b_pnk = resolve_bone(arm_obj, f"{side_cap}LittleProximal")
    b_thb = resolve_bone(arm_obj, f"{side_cap}ThumbProximal")

    bones = arm_obj.data.bones
    mw = arm_obj.matrix_world
    wrist = mw @ bones[b_hand].head_local

    if b_idx and b_mid and b_pnk and b_thb:
        idx_h = mw @ bones[b_idx].head_local
        mid_h = mw @ bones[b_mid].head_local
        pnk_h = mw @ bones[b_pnk].head_local
        thb_t = mw @ bones[b_thb].tail_local

        knuckles_mid = (idx_h + pnk_h) * 0.5
        z_eq = (idx_h - pnk_h)
        if z_eq.length < 1e-5:
            return None
        z_eq.normalize()

        fwd = knuckles_mid - wrist
        fwd = fwd - fwd.dot(z_eq) * z_eq
        if fwd.length < 1e-5:
            return None
        fwd.normalize()

        y_eq = -fwd
        x_eq = y_eq.cross(z_eq).normalized()
        y_eq = z_eq.cross(x_eq).normalized()

        thumb_offset = thb_t - wrist.lerp(mid_h, 0.5)
        palm_in = x_eq if thumb_offset.dot(x_eq) > 0 else -x_eq
        palm_center = wrist.lerp(mid_h, 0.76) + palm_in * 0.018 - z_eq * 0.012
        return palm_center, palm_in, y_eq, z_eq

    # Graceful fallback for fingerless rigs: construct basis from hand bone axis + world up
    hand_tail = mw @ bones[b_hand].tail_local
    fwd = hand_tail - wrist
    if fwd.length < 1e-5:
        return None
    fwd.normalize()
    ref_up = Vector((0.0, 0.0, 1.0)) if abs(fwd.z) < 0.9 else Vector((0.0, -1.0, 0.0))
    z_eq = ref_up - ref_up.dot(fwd) * fwd
    z_eq.normalize()
    y_eq = -fwd
    x_eq = y_eq.cross(z_eq).normalized()
    palm_in = x_eq if side_cap == "Right" else -x_eq
    palm_center = wrist.lerp(hand_tail, 0.55)
    return palm_center, palm_in, y_eq, z_eq


def aim_bone_world_dir(arm_obj: bpy.types.Object, bone_or_role: str, target_dir_world: Vector) -> None:
    """Rotate a pose bone cleanly so its world-space head->tail vector aligns with `target_dir_world`."""
    actual = resolve_bone(arm_obj, bone_or_role)
    if not actual or actual not in arm_obj.pose.bones:
        return
    pb = arm_obj.pose.bones[actual]
    pb.rotation_mode = "QUATERNION"
    bpy.context.view_layer.update()

    cur_head = arm_obj.matrix_world @ pb.head
    cur_tail = arm_obj.matrix_world @ pb.tail
    cur_dir = cur_tail - cur_head
    if cur_dir.length < 1e-5 or target_dir_world.length < 1e-5:
        return
    cur_dir.normalize()
    tgt = target_dir_world.normalized()

    delta_w = cur_dir.rotation_difference(tgt)
    mw3 = arm_obj.matrix_world.to_3x3()
    bone_rot_w = (mw3 @ pb.matrix.to_3x3()).to_quaternion()
    new_rot_w = delta_w @ bone_rot_w
    parent_rot_w = (
        (mw3 @ pb.parent.matrix.to_3x3()).to_quaternion()
        if pb.parent
        else mw3.to_quaternion()
    )
    rest_local_rot = (
        (pb.parent.bone.matrix_local.to_3x3().inverted() @ pb.bone.matrix_local.to_3x3()).to_quaternion()
        if pb.parent
        else pb.bone.matrix_local.to_3x3().to_quaternion()
    )
    pb.rotation_quaternion = (parent_rot_w @ rest_local_rot).inverted() @ new_rot_w
    bpy.context.view_layer.update()


def curl_hand_fingers(arm_obj: bpy.types.Object, side: str = "r", tight_grip: bool = True) -> None:
    """
    Rig-agnostic anatomical finger curl around the live pinky->index axis toward palm_in,
    plus thumb opposition on tight grips. Works across all supported 5-finger skeletons.
    """
    side_cap = "Left" if side.lower().startswith("l") else "Right"
    b_hand = resolve_bone(arm_obj, f"{side_cap}Hand")
    b_idx = resolve_bone(arm_obj, f"{side_cap}IndexProximal")
    b_mid = resolve_bone(arm_obj, f"{side_cap}MiddleProximal")
    b_pnk = resolve_bone(arm_obj, f"{side_cap}LittleProximal")
    b_thb1 = resolve_bone(arm_obj, f"{side_cap}ThumbProximal")
    if not all((b_hand, b_idx, b_mid, b_pnk, b_thb1)):
        return
    if not all(n in arm_obj.pose.bones for n in (b_hand, b_idx, b_mid, b_pnk, b_thb1)):
        return

    bpy.context.view_layer.update()
    mw = arm_obj.matrix_world
    mw3 = mw.to_3x3()

    wrist = mw @ arm_obj.pose.bones[b_hand].head
    idx_h = mw @ arm_obj.pose.bones[b_idx].head
    mid_h = mw @ arm_obj.pose.bones[b_mid].head
    pnk_h = mw @ arm_obj.pose.bones[b_pnk].head
    thb_t = mw @ arm_obj.pose.bones[b_thb1].tail

    curl_axis = idx_h - pnk_h
    fwd = (idx_h + pnk_h) * 0.5 - wrist
    if curl_axis.length < 1e-5 or fwd.length < 1e-5:
        return
    curl_axis.normalize()
    fwd.normalize()

    n_cand = fwd.cross(curl_axis)
    if n_cand.length < 1e-5:
        return
    n_cand.normalize()
    palm_in = n_cand if (thb_t - wrist.lerp(mid_h, 0.5)).dot(n_cand) > 0 else -n_cand

    test_plus = Quaternion(curl_axis, math.radians(30.0)) @ fwd
    sign = 1.0 if test_plus.dot(palm_in) > 0 else -1.0

    angles = [74.0, 84.0, 62.0] if tight_grip else [24.0, 28.0, 18.0]
    for finger in ("Index", "Middle", "Ring", "Little"):
        for seg_name, deg in zip(("Proximal", "Intermediate", "Distal"), angles):
            bname = resolve_bone(arm_obj, f"{side_cap}{finger}{seg_name}")
            if not bname or bname not in arm_obj.pose.bones:
                continue
            pb = arm_obj.pose.bones[bname]
            pb.rotation_mode = "QUATERNION"
            bpy.context.view_layer.update()
            ih = mw @ arm_obj.pose.bones[b_idx].head
            ph = mw @ arm_obj.pose.bones[b_pnk].head
            axis_live = ih - ph
            if axis_live.length < 1e-5:
                continue
            axis_live.normalize()
            if axis_live.dot(curl_axis) < 0:
                axis_live = -axis_live
            delta_w = Quaternion(axis_live, sign * math.radians(deg))
            bone_rot_w = (mw3 @ pb.matrix.to_3x3()).to_quaternion()
            new_rot_w = delta_w @ bone_rot_w
            parent_rot_w = (
                (mw3 @ pb.parent.matrix.to_3x3()).to_quaternion()
                if pb.parent
                else mw3.to_quaternion()
            )
            rest_local_rot = (
                (pb.parent.bone.matrix_local.to_3x3().inverted() @ pb.bone.matrix_local.to_3x3()).to_quaternion()
                if pb.parent
                else pb.bone.matrix_local.to_3x3().to_quaternion()
            )
            pb.rotation_quaternion = (parent_rot_w @ rest_local_rot).inverted() @ new_rot_w
            bpy.context.view_layer.update()

    if tight_grip:
        b_thb2 = resolve_bone(arm_obj, f"{side_cap}ThumbIntermediate")
        th1 = mw @ arm_obj.pose.bones[b_thb1].head
        target_th1 = mid_h + palm_in * 0.04 - th1
        if target_th1.length > 1e-5:
            aim_bone_world_dir(arm_obj, b_thb1, target_th1.normalized())
        if b_thb2 and b_thb2 in arm_obj.pose.bones:
            th2 = mw @ arm_obj.pose.bones[b_thb2].head
            target_th2 = pnk_h + palm_in * 0.03 - th2
            if target_th2.length > 1e-5:
                aim_bone_world_dir(arm_obj, b_thb2, target_th2.normalized())


def apply_pose(arm_obj: bpy.types.Object, pose_spec: dict[str, Any]) -> None:
    """Apply a rest/world_dir_v2/euler pose specification to ANY supported skeleton."""
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    bpy.context.view_layer.update()

    if "aim_dirs" in pose_spec:
        canonical_order = [
            "Spine", "Chest", "UpperChest", "Neck", "Head",
            "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
            "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
            "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
            "RightUpperLeg", "RightLowerLeg", "RightFoot",
        ]
        aims_raw = pose_spec["aim_dirs"]
        aims_canon: dict[str, list[float]] = {}
        for k, v in aims_raw.items():
            ck = canonicalize_role_name(k) or k
            aims_canon[ck] = v

        seen: set[str] = set()
        for role in canonical_order:
            if role in aims_canon:
                aim_bone_world_dir(arm_obj, role, Vector(aims_canon[role]))
                seen.add(role)
        for k, v in aims_canon.items():
            if k not in seen:
                aim_bone_world_dir(arm_obj, k, Vector(v))

        roll_deg = float(pose_spec.get("forearm_roll_r_deg", 0.0))
        if abs(roll_deg) > 1e-3:
            b_fore = resolve_bone(arm_obj, "RightLowerArm")
            b_hand = resolve_bone(arm_obj, "RightHand")
            if b_fore and b_hand and b_fore in arm_obj.pose.bones and b_hand in arm_obj.pose.bones:
                mw = arm_obj.matrix_world
                mw3 = mw.to_3x3()
                for b_target, frac in ((b_fore, 0.70), (b_hand, 0.30)):
                    bpy.context.view_layer.update()
                    pbf = arm_obj.pose.bones[b_fore]
                    pbt = arm_obj.pose.bones[b_target]
                    fore_axis = (mw @ pbf.tail) - (mw @ pbf.head)
                    if fore_axis.length < 1e-5:
                        continue
                    fore_axis.normalize()
                    delta_w = Quaternion(fore_axis, math.radians(roll_deg * frac))
                    bone_rot_w = (mw3 @ pbt.matrix.to_3x3()).to_quaternion()
                    new_rot_w = delta_w @ bone_rot_w
                    parent_rot_w = (
                        (mw3 @ pbt.parent.matrix.to_3x3()).to_quaternion()
                        if pbt.parent
                        else mw3.to_quaternion()
                    )
                    rest_local_rot = (
                        (pbt.parent.bone.matrix_local.to_3x3().inverted() @ pbt.bone.matrix_local.to_3x3()).to_quaternion()
                        if pbt.parent
                        else pbt.bone.matrix_local.to_3x3().to_quaternion()
                    )
                    pbt.rotation_mode = "QUATERNION"
                    pbt.rotation_quaternion = (parent_rot_w @ rest_local_rot).inverted() @ new_rot_w
                bpy.context.view_layer.update()

        if pose_spec.get("curl_right_fist"):
            curl_hand_fingers(arm_obj, "r", tight_grip=True)
        if pose_spec.get("curl_left_relaxed"):
            curl_hand_fingers(arm_obj, "l", tight_grip=False)
    else:
        for bname, deg in pose_spec.items():
            if not isinstance(deg, (list, tuple)) or len(deg) != 3:
                continue
            actual = resolve_bone(arm_obj, bname)
            if actual and actual in arm_obj.pose.bones:
                pb = arm_obj.pose.bones[actual]
                pb.rotation_mode = "XYZ"
                pb.rotation_euler = Euler([math.radians(a) for a in deg], "XYZ")

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()


def detect_orphan_ik_bones(arm_obj: bpy.types.Object) -> list[str]:
    """
    Detect non-deform / orphan IK target & pole bones (e.g. ik_foot_l, IK_Foot.R, FootIK, pole_knee)
    that break pure-FK game animation retargeting if left in exported skeletons.
    """
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return []
    ik_patterns = re.compile(
        r"(^ik[_\-.]|^foot[_\-.]?ik|^hand[_\-.]?ik|[_\-.]ik($|[_\-.])|pole[_\-.]target|^pole[_\-.]|^mch-|^ctrl[_\-.]|_ctrl$)",
        re.IGNORECASE,
    )
    orphans: list[str] = []
    for b in arm_obj.data.bones:
        if ik_patterns.search(b.name):
            orphans.append(b.name)
            continue
        # Check for foot bones detached directly under Root/None instead of LowerLeg
        canon = canonicalize_role_name(b.name)
        if canon in ("LeftFoot", "RightFoot"):
            expected_parent_role = "LeftLowerLeg" if canon == "LeftFoot" else "RightLowerLeg"
            expected_parent = resolve_bone(arm_obj, expected_parent_role)
            if expected_parent and (b.parent is None or b.parent.name != expected_parent):
                if "ik" in b.name.lower():
                    orphans.append(b.name)
    return orphans


def check_fk_foot_parenting(arm_obj: bpy.types.Object) -> dict[str, Any]:
    """Verify LeftFoot/RightFoot are directly parented under LeftLowerLeg/RightLowerLeg (pure FK)."""
    res: dict[str, Any] = {}
    for side_key, foot_role, leg_role in (
        ("left", "LeftFoot", "LeftLowerLeg"),
        ("right", "RightFoot", "RightLowerLeg"),
    ):
        b_foot = resolve_bone(arm_obj, foot_role)
        b_leg = resolve_bone(arm_obj, leg_role)
        if not b_foot:
            res[f"{side_key}_foot"] = None
            res[f"{side_key}_foot_parent"] = None
            res[f"{side_key}_expected_parent"] = b_leg
            res[f"{side_key}_fk_ok"] = None
            continue
        parent_name = arm_obj.data.bones[b_foot].parent.name if arm_obj.data.bones[b_foot].parent else None
        fk_ok = bool(b_leg and parent_name == b_leg)
        res[f"{side_key}_foot"] = b_foot
        res[f"{side_key}_foot_parent"] = parent_name
        res[f"{side_key}_expected_parent"] = b_leg
        res[f"{side_key}_fk_ok"] = fk_ok
    return res
