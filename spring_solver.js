import * as THREE from 'three';

/**
 * Blender Z-up Right-Handed -> Three.js / glTF Y-up Right-Handed coordinate helpers.
 *
 * Blender convention (astra_skeleton.json):
 *   +X = character left (_l), -X = character right (_r)
 *   -Y = character front (facing), +Y = character back
 *   +Z = up, Z = 0 at boot sole
 *
 * glTF / Three.js Y-up convention (export_yup=True, -90 deg around +X):
 *   (x, y, z)_blender -> (x, z, -y)_three
 *   +X = character left (_l), +Y = up, +Z = character front (facing)
 */
export function blenderToThreePos(xyz, target = new THREE.Vector3()) {
  return target.set(xyz[0], xyz[2], -xyz[1]);
}

export function threeToBlenderPos(vec) {
  return [vec.x, -vec.z, vec.y];
}

const _qConv = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);
const _qConvInv = _qConv.clone().invert();

/**
 * Convert a [w, x, y, z] quaternion from Blender Z-up into Three.js Y-up.
 */
export function blenderToThreeQuatWxyz(wxyz, target = new THREE.Quaternion()) {
  target.set(wxyz[1], wxyz[2], wxyz[3], wxyz[0]);
  return target.premultiply(_qConv).multiply(_qConvInv);
}

/**
 * Convert a row-major 4x4 matrix from Blender Z-up into a Three.js Matrix4 (Y-up).
 */
export function blenderToThreeMat4(rows4x4, target = new THREE.Matrix4()) {
  const m = new THREE.Matrix4().set(
    rows4x4[0][0], rows4x4[0][1], rows4x4[0][2], rows4x4[0][3],
    rows4x4[1][0], rows4x4[1][1], rows4x4[1][2], rows4x4[1][3],
    rows4x4[2][0], rows4x4[2][1], rows4x4[2][2], rows4x4[2][3],
    rows4x4[3][0], rows4x4[3][1], rows4x4[3][2], rows4x4[3][3]
  );
  const c4 = new THREE.Matrix4().makeRotationFromQuaternion(_qConv);
  const c4Inv = new THREE.Matrix4().makeRotationFromQuaternion(_qConvInv);
  return target.copy(c4).multiply(m).multiply(c4Inv);
}

const _vHead = new THREE.Vector3();
const _vRestTip = new THREE.Vector3();
const _vRestDir = new THREE.Vector3();
const _vDir = new THREE.Vector3();
const _vSpring = new THREE.Vector3();
const _vDamp = new THREE.Vector3();
const _vGravity = new THREE.Vector3();
const _vAccel = new THREE.Vector3();
const _vLocalAxis = new THREE.Vector3();
const _qParentWorld = new THREE.Quaternion();
const _qTargetLocal = new THREE.Quaternion();
const _qTargetWorld = new THREE.Quaternion();
const _qDeltaWorld = new THREE.Quaternion();
const _qDeltaLocal = new THREE.Quaternion();
const _qClamp = new THREE.Quaternion();
const _mBoneLocal = new THREE.Matrix4();
const _mBoneWorld = new THREE.Matrix4();
const _vOne = new THREE.Vector3(1, 1, 1);
const _upY = new THREE.Vector3(0, 1, 0);

/**
 * Semi-implicit Euler spring-damper solver for Astra's 15 secondary spring joints.
 *
 * Parses joints with `spring_params.enabled === true` from `astra_skeleton.json`
 * in topological order (parents precede children: e.g. ahoge_01 -> ahoge_02, tail_01 -> tail_03).
 */
export class AstraSpringSolver {
  /**
   * @param {object} skeletonJson Parsed astra_skeleton.json object
   * @param {Map<string, THREE.Bone>} boneMap Map from joint name -> THREE.Bone
   * @param {Map<string, {localQuat: THREE.Quaternion, localPos: THREE.Vector3, worldQuat: THREE.Quaternion}>} restPoseMap
   */
  constructor(skeletonJson, boneMap, restPoseMap) {
    this.bones = [];
    this.stiffnessScale = 1.0;
    this.dampingScale = 1.0;
    this.gravityScale = 1.0;
    this.enabled = true;
    this.totalEnergy = 0;
    this.maxDisplacementM = 0;

    const joints = Array.isArray(skeletonJson?.joints) ? skeletonJson.joints : [];
    for (const joint of joints) {
      if (!joint?.spring_params?.enabled) continue;
      const bone = boneMap.get(joint.name);
      const rest = restPoseMap.get(joint.name);
      if (!bone || !rest) continue;

      const headThree = blenderToThreePos(joint.rest_head);
      const tailThree = blenderToThreePos(joint.rest_tail);
      const boneLen = Math.max(headThree.distanceTo(tailThree), joint.bone_length || 0.03, 0.01);
      const maxAngleDeg = this.#defaultMaxAngleDeg(joint.name);

      this.bones.push({
        name: joint.name,
        group: joint.group,
        bone,
        restLocalQuat: rest.localQuat.clone(),
        restLocalPos: rest.localPos.clone(),
        restWorldQuat: rest.worldQuat.clone(),
        boneLength: boneLen,
        stiffness: Number(joint.spring_params.stiffness) || 8.0,
        damping: Number(joint.spring_params.damping) || 0.4,
        gravity: Number(joint.spring_params.gravity) || 0.2,
        maxAngleRad: THREE.MathUtils.degToRad(maxAngleDeg),
        tipPos: tailThree.clone(),
        tipVel: new THREE.Vector3(),
        lastDisplacement: 0,
        initialized: false,
      });
    }
  }

  #defaultMaxAngleDeg(name) {
    if (name.startsWith('ear')) return 26;
    if (name.startsWith('ahoge')) return 52;
    if (name.startsWith('tail')) return 48;
    return 38;
  }

  /**
   * Snap all spring tip particles back to current bone rest tips and zero velocities.
   */
  reset() {
    for (const item of this.bones) {
      item.bone.quaternion.copy(item.restLocalQuat);
      item.bone.updateMatrixWorld(true);
      _vHead.setFromMatrixPosition(item.bone.matrixWorld);
      item.bone.getWorldQuaternion(_qTargetWorld);
      _vRestDir.copy(_upY).applyQuaternion(_qTargetWorld).normalize();
      item.tipPos.copy(_vHead).addScaledVector(_vRestDir, item.boneLength);
      item.tipVel.set(0, 0, 0);
      item.lastDisplacement = 0;
      item.initialized = true;
    }
    this.totalEnergy = 0;
    this.maxDisplacementM = 0;
  }

  /**
   * Advance all 15 secondary spring bones by `dt` seconds.
   *
   * @param {number} dt Frame delta in seconds
   * @param {Map<string, THREE.Quaternion>|null} baseCharDeltas Optional character-space deltas
   *        applied before spring simulation (e.g., ear perk, tail wag)
   */
  step(dt, baseCharDeltas = null) {
    if (this.bones.length === 0) return;

    const clampedDt = Math.min(Math.max(dt, 1 / 240), 1 / 24);
    const subSteps = 2;
    const subDt = clampedDt / subSteps;

    let energySum = 0;
    let maxDisp = 0;

    for (const item of this.bones) {
      const { bone } = item;
      const parent = bone.parent;
      if (!parent) continue;

      parent.updateWorldMatrix(true, false);

      // Compose base animated local quaternion before spring offset
      _qTargetLocal.copy(item.restLocalQuat);
      const baseDelta = baseCharDeltas ? baseCharDeltas.get(item.name) : null;
      if (baseDelta) {
        _qDeltaLocal
          .copy(item.restWorldQuat)
          .invert()
          .multiply(baseDelta)
          .multiply(item.restWorldQuat);
        _qTargetLocal.multiply(_qDeltaLocal);
      }

      if (!this.enabled) {
        bone.quaternion.copy(_qTargetLocal);
        bone.updateMatrixWorld(true);
        _vHead.setFromMatrixPosition(bone.matrixWorld);
        bone.getWorldQuaternion(_qTargetWorld);
        _vRestDir.copy(_upY).applyQuaternion(_qTargetWorld).normalize();
        item.tipPos.copy(_vHead).addScaledVector(_vRestDir, item.boneLength);
        item.tipVel.set(0, 0, 0);
        item.lastDisplacement = 0;
        item.initialized = true;
        continue;
      }

      // Compute target world transform of this bone (before spring deflection)
      _mBoneLocal.compose(bone.position, _qTargetLocal, _vOne);
      _mBoneWorld.multiplyMatrices(parent.matrixWorld, _mBoneLocal);

      _vHead.setFromMatrixPosition(_mBoneWorld);
      parent.getWorldQuaternion(_qParentWorld);
      _qTargetWorld.multiplyQuaternions(_qParentWorld, _qTargetLocal);

      // In Astra's glTF rig, every bone's local +Y points directly from rest_head -> rest_tail
      _vRestDir.copy(_upY).applyQuaternion(_qTargetWorld).normalize();
      _vRestTip.copy(_vHead).addScaledVector(_vRestDir, item.boneLength);

      if (!item.initialized) {
        item.tipPos.copy(_vRestTip);
        item.tipVel.set(0, 0, 0);
        item.initialized = true;
      }

      const k = Math.max(0.5, item.stiffness * this.stiffnessScale * 5.2);
      const zeta = Math.max(0.05, item.damping * this.dampingScale);
      const c = 2.0 * zeta * Math.sqrt(k);
      const gPull = item.gravity * this.gravityScale * 0.35;

      for (let s = 0; s < subSteps; s++) {
        _vSpring.subVectors(_vRestTip, item.tipPos).multiplyScalar(k);
        _vDamp.copy(item.tipVel).multiplyScalar(c);
        _vGravity.set(0, -gPull, 0);

        _vAccel.copy(_vSpring).sub(_vDamp).add(_vGravity);
        item.tipVel.addScaledVector(_vAccel, subDt);
        item.tipPos.addScaledVector(item.tipVel, subDt);

        // Enforce inextensible bone-length constraint
        _vDir.subVectors(item.tipPos, _vHead);
        if (_vDir.lengthSq() < 1e-10) {
          _vDir.copy(_vRestDir);
        } else {
          _vDir.normalize();
        }

        // Clamp angular deflection to avoid unnatural clipping
        const dot = THREE.MathUtils.clamp(_vRestDir.dot(_vDir), -1, 1);
        const angle = Math.acos(dot);
        if (angle > item.maxAngleRad && angle > 1e-5) {
          _vLocalAxis.crossVectors(_vRestDir, _vDir);
          if (_vLocalAxis.lengthSq() > 1e-10) {
            _vLocalAxis.normalize();
            _qClamp.setFromAxisAngle(_vLocalAxis, item.maxAngleRad);
            _vDir.copy(_vRestDir).applyQuaternion(_qClamp).normalize();
            // Damp radial/overshoot velocity when hitting angle limit
            item.tipVel.multiplyScalar(0.75);
          }
        }

        item.tipPos.copy(_vHead).addScaledVector(_vDir, item.boneLength);
      }

      const disp = item.tipPos.distanceTo(_vRestTip);
      item.lastDisplacement = disp;
      if (disp > maxDisp) maxDisp = disp;
      energySum += 0.5 * item.tipVel.lengthSq() + 0.5 * k * disp * disp;

      // Rotate bone from restTipDirWorld -> solved dir, composed cleanly onto _qTargetLocal
      _qDeltaWorld.setFromUnitVectors(_vRestDir, _vDir);
      _qDeltaLocal
        .copy(_qTargetWorld)
        .invert()
        .multiply(_qDeltaWorld)
        .multiply(_qTargetWorld);

      bone.quaternion.copy(_qTargetLocal).multiply(_qDeltaLocal).normalize();
      bone.updateMatrixWorld(true);
    }

    this.totalEnergy = energySum;
    this.maxDisplacementM = maxDisp;
  }
}
