import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { AstraSpringSolver } from './spring_solver.js';
import { WebGLGaussianSplatRenderer, parseAsplatBuffer } from './splat_renderer.js';

export { WebGLGaussianSplatRenderer, parseAsplatBuffer };

// Canonical 12-dim EXPRESSION_CHANNELS (matches astra_avatar/deform_mlp.py & Stage-1/3)
export const EXPRESSION_LABELS = [
  'blink_l',
  'blink_r',
  'aa',
  'ih',
  'ou',
  'ee',
  'oh',
  'smile',
  'blush',
  'pupil_x',
  'pupil_y',
  'brow',
];

const DEFAULT_GLB_URL = './assets/astra_armature_preview.glb';
const DEFAULT_SKEL_URL = './assets/astra_skeleton.json';
const DEFAULT_ASPLAT_URL = './assets/astra_preview.asplat';

// ---------------------------------------------------------------------------
// AvatarRendererAdapter Interface & Implementations (Stage-4 Desktop Seam)
// ---------------------------------------------------------------------------

/**
 * Base adapter interface decoupling Astra's 32-joint + 12-expr kinematics
 * from the active WebGL rendering backend.
 *
 * Designed for direct migration into D:\Projects\terra-desktop-pet once
 * A100 produces a quantized WebGL 3DGS checkpoint (astra_avatar_fp16.pt / .splat).
 */
export class AvatarRendererAdapter {
  constructor(name) {
    this.name = name;
    this.loaded = false;
  }

  /** @param {string|ArrayBuffer|File} _source */
  async load(_source) {
    throw new Error('AvatarRendererAdapter.load() must be implemented by subclass');
  }

  /**
   * @param {object} _poseFrame
   * @param {string[]} _poseFrame.jointNames
   * @param {Float32Array} _poseFrame.jointWorldMatrices  32 * 16 column-major
   * @param {Float32Array} _poseFrame.skinMatrices        32 * 16 world * invBind
   * @param {Float32Array} _poseFrame.localQuatsWxyz      32 * 4 [w, x, y, z]
   * @param {Float32Array} _poseFrame.exprVec12           12 * [0..1]
   * @param {number} _poseFrame.timestampSec
   */
  updatePose(_poseFrame) {}

  render(_renderer, _scene, _camera) {}

  setVisible(_visible) {}

  setPointScale(_scale) {}

  getCapabilities() {
    return { supports3DGS: false, supportsSkeletonHelper: false, supportsWireframe: false };
  }

  dispose() {}
}

/**
 * Active Stage-4 preview renderer driving `astra_armature_preview.glb`
 * (`THREE.SkinnedMesh` + 32-bone hierarchy + optional `SkeletonHelper`).
 */
export class ArmatureProxyRenderer extends AvatarRendererAdapter {
  constructor(scene) {
    super('ArmatureProxyRenderer');
    this.scene = scene;
    this.loader = new GLTFLoader();
    this.rootGroup = null;
    this.skinnedMesh = null;
    this.skeletonHelper = null;
    this.bones = new Map();
    this.restPose = new Map();
    this.jointOrder = [];
    this.wireframe = false;
    this.showSkeleton = true;
    this.meshVisible = true;
    this.materials = [];
    this.baseEmissive = new Map();
  }

  async load(source, jointOrder = null) {
    this.dispose();

    const gltf = await new Promise((resolve, reject) => {
      if (typeof source === 'string') {
        this.loader.load(source, resolve, undefined, reject);
      } else if (source instanceof ArrayBuffer) {
        this.loader.parse(source, '', resolve, reject);
      } else if (source instanceof File) {
        source.arrayBuffer().then((buf) => this.loader.parse(buf, '', resolve, reject)).catch(reject);
      } else {
        reject(new Error('Unsupported GLB source'));
      }
    });

    this.rootGroup = gltf.scene;
    this.rootGroup.updateMatrixWorld(true);

    this.bones.clear();
    this.restPose.clear();
    this.materials = [];
    this.baseEmissive.clear();

    this.rootGroup.traverse((obj) => {
      if (obj.isBone) {
        this.bones.set(obj.name, obj);
      }
      if (obj.isMesh) {
        obj.visible = this.meshVisible;
        obj.castShadow = true;
        obj.receiveShadow = true;
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of mats) {
          if (!m) continue;
          m.wireframe = this.wireframe;
          this.materials.push(m);
          if (m.emissive) {
            this.baseEmissive.set(m, m.emissive.clone());
          }
        }
      }
      if (obj.isSkinnedMesh && !this.skinnedMesh) {
        this.skinnedMesh = obj;
      }
    });

    // Capture exact rest local & world quaternions after full world matrix update
    this.rootGroup.updateMatrixWorld(true);
    for (const [name, bone] of this.bones.entries()) {
      const worldQuat = new THREE.Quaternion();
      const worldPos = new THREE.Vector3();
      bone.getWorldQuaternion(worldQuat);
      bone.getWorldPosition(worldPos);
      this.restPose.set(name, {
        localQuat: bone.quaternion.clone(),
        localPos: bone.position.clone(),
        localScale: bone.scale.clone(),
        worldQuat,
        worldPos,
      });
    }

    this.jointOrder = Array.isArray(jointOrder) && jointOrder.length > 0
      ? [...jointOrder]
      : Array.from(this.bones.keys());

    this.scene.add(this.rootGroup);

    this.skeletonHelper = new THREE.SkeletonHelper(this.rootGroup);
    this.skeletonHelper.material.depthTest = false;
    this.skeletonHelper.material.transparent = true;
    this.skeletonHelper.material.opacity = 0.78;
    this.skeletonHelper.renderOrder = 10;
    this.skeletonHelper.visible = this.showSkeleton;
    this.scene.add(this.skeletonHelper);

    this.loaded = true;
    return {
      boneCount: this.bones.size,
      boneNames: Array.from(this.bones.keys()),
    };
  }

  setWireframe(enabled) {
    this.wireframe = Boolean(enabled);
    for (const mat of this.materials) {
      mat.wireframe = this.wireframe;
    }
  }

  setSkeletonVisible(visible) {
    this.showSkeleton = Boolean(visible);
    if (this.skeletonHelper) {
      this.skeletonHelper.visible = this.showSkeleton;
    }
  }

  setMeshVisible(visible) {
    this.meshVisible = Boolean(visible);
    if (this.rootGroup) {
      this.rootGroup.traverse((obj) => {
        if (obj.isMesh) {
          obj.visible = this.meshVisible;
        }
      });
    }
  }

  setVisible(visible) {
    this.setMeshVisible(visible);
  }

  /**
   * Apply subtle proxy visual cues for expression channels (eye blink scale,
   * blush / sparkle emissive tint) since the capsule GLB has no morph targets.
   */
  updatePose(poseFrame) {
    if (!this.loaded || !poseFrame?.exprVec12) return;
    const expr = poseFrame.exprVec12;
    const blinkL = expr[0];
    const blinkR = expr[1];
    const mouthOpen = Math.max(expr[2], expr[3] * 0.5, expr[4] * 0.7, expr[5] * 0.4, expr[6] * 0.85);
    const smile = expr[7];
    const blush = expr[8];
    const brow = expr[11];

    const eyeL = this.bones.get('eye_l');
    const eyeR = this.bones.get('eye_r');
    const restEyeL = this.restPose.get('eye_l');
    const restEyeR = this.restPose.get('eye_r');

    // For eye_l/eye_r in GLB, local +Z points along +Y_world (vertical axis of eye)
    if (eyeL && restEyeL) {
      const openFactor = THREE.MathUtils.clamp(1.0 - blinkL * 0.88 + brow * 0.22, 0.12, 1.35);
      const pop = 1.0 + smile * 0.10 + brow * 0.10;
      eyeL.scale.set(
        restEyeL.localScale.x * pop,
        restEyeL.localScale.y,
        restEyeL.localScale.z * openFactor * pop
      );
    }
    if (eyeR && restEyeR) {
      const openFactor = THREE.MathUtils.clamp(1.0 - blinkR * 0.88 + brow * 0.22, 0.12, 1.35);
      const pop = 1.0 + smile * 0.10 + brow * 0.10;
      eyeR.scale.set(
        restEyeR.localScale.x * pop,
        restEyeR.localScale.y,
        restEyeR.localScale.z * openFactor * pop
      );
    }

    for (const mat of this.materials) {
      if (!mat.emissive) continue;
      const base = this.baseEmissive.get(mat) || new THREE.Color(0x000000);
      mat.emissive.copy(base);
      if (mat.name === 'Mat_TrunkHead' && blush > 0.01) {
        mat.emissive.setRGB(blush * 0.24, blush * 0.05, blush * 0.09);
      } else if (mouthOpen > 0.05 || smile > 0.05) {
        const glow = Math.max(mouthOpen * 0.45, smile * 0.6);
        mat.emissive.setRGB(glow * 0.06, glow * 0.05, glow * 0.09);
      }
    }
  }

  /**
   * Build the standardized PoseFrame payload for downstream 3DGS / Desktop Pet consumers.
   */
  extractPoseFrame(exprVec12, timestampSec, jointOrder = this.jointOrder) {
    const n = jointOrder.length;
    const jointWorldMatrices = new Float32Array(n * 16);
    const skinMatrices = new Float32Array(n * 16);
    const localQuatsWxyz = new Float32Array(n * 4);

    if (this.rootGroup) {
      this.rootGroup.updateMatrixWorld(true);
    }

    const skel = this.skinnedMesh?.skeleton;
    const invBindByBone = new Map();
    if (skel) {
      skel.bones.forEach((b, idx) => {
        if (skel.boneInverses[idx]) invBindByBone.set(b, skel.boneInverses[idx]);
      });
    }

    const tmpSkin = new THREE.Matrix4();
    const tmpDeltaQ = new THREE.Quaternion();
    for (let i = 0; i < n; i++) {
      const name = jointOrder[i];
      const bone = this.bones.get(name);
      if (!bone) {
        tmpSkin.identity();
        jointWorldMatrices.set(tmpSkin.elements, i * 16);
        skinMatrices.set(tmpSkin.elements, i * 16);
        localQuatsWxyz[i * 4] = 1;
        continue;
      }
      jointWorldMatrices.set(bone.matrixWorld.elements, i * 16);
      const invBind = invBindByBone.get(bone);
      if (invBind) {
        tmpSkin.multiplyMatrices(bone.matrixWorld, invBind);
      } else {
        tmpSkin.copy(bone.matrixWorld);
      }
      skinMatrices.set(tmpSkin.elements, i * 16);

      // Export rest-relative local delta quaternion (identity [1,0,0,0] at rest,
      // matching astra_avatar/skeleton.py `T_loc = rest_local @ R(q)` and PoseDeformMLP)
      const rest = this.restPose.get(name);
      if (rest) {
        tmpDeltaQ.copy(rest.localQuat).invert().multiply(bone.quaternion).normalize();
      } else {
        tmpDeltaQ.copy(bone.quaternion).normalize();
      }
      if (tmpDeltaQ.w < 0) {
        tmpDeltaQ.set(-tmpDeltaQ.x, -tmpDeltaQ.y, -tmpDeltaQ.z, -tmpDeltaQ.w);
      }
      localQuatsWxyz[i * 4 + 0] = tmpDeltaQ.w;
      localQuatsWxyz[i * 4 + 1] = tmpDeltaQ.x;
      localQuatsWxyz[i * 4 + 2] = tmpDeltaQ.y;
      localQuatsWxyz[i * 4 + 3] = tmpDeltaQ.z;
    }

    return {
      jointNames: jointOrder,
      jointWorldMatrices,
      skinMatrices,
      localQuatsWxyz,
      exprVec12: new Float32Array(exprVec12),
      timestampSec,
    };
  }

  getCapabilities() {
    return { supports3DGS: false, supportsSkeletonHelper: true, supportsWireframe: true };
  }

  render(_renderer, _scene, _camera) {
    // Standard Three.js scene.add(rootGroup) renders via main renderer.render(scene, camera)
  }

  dispose() {
    if (this.skeletonHelper) {
      this.scene.remove(this.skeletonHelper);
      this.skeletonHelper.dispose();
      this.skeletonHelper = null;
    }
    if (this.rootGroup) {
      this.scene.remove(this.rootGroup);
      this.rootGroup.traverse((obj) => {
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
          mats.forEach((m) => m?.dispose?.());
        }
      });
      this.rootGroup = null;
    }
    this.skinnedMesh = null;
    this.bones.clear();
    this.restPose.clear();
    this.materials = [];
    this.baseEmissive.clear();
    this.loaded = false;
  }
}

/**
 * Typed placeholder adapter for the upcoming WebGL 3D Gaussian Splatting renderer
 * (`astra_avatar_fp16.pt` / `.splat` exported from A100 Stage 3).
 *
 * Keeps an identical contract to ArmatureProxyRenderer so D:\Projects\terra-desktop-pet
 * can hot-swap the renderer backend without touching the 32-joint kinematics or UI.
 */
export class GaussianSplatRendererStub extends AvatarRendererAdapter {
  constructor() {
    super('GaussianSplatRendererStub');
    this.checkpointMeta = null;
    this.lastPoseSummary = null;
    this.splatCount = 0;
  }

  async load(checkpointSource) {
    if (typeof checkpointSource === 'string') {
      this.checkpointMeta = {
        sourceType: 'url',
        name: checkpointSource.split('/').pop() || checkpointSource,
        byteSize: null,
        loadedAt: new Date().toISOString(),
      };
    } else if (checkpointSource instanceof File) {
      this.checkpointMeta = {
        sourceType: 'file',
        name: checkpointSource.name,
        byteSize: checkpointSource.size,
        loadedAt: new Date().toISOString(),
      };
    } else {
      this.checkpointMeta = {
        sourceType: 'buffer',
        name: 'in-memory-splat-buffer',
        byteSize: checkpointSource?.byteLength ?? 0,
        loadedAt: new Date().toISOString(),
      };
    }
    this.splatCount = 80000;
    this.loaded = true;
    return this.checkpointMeta;
  }

  /**
   * Receives the live 32-joint skinMatrices + 12-dim expression vector every frame.
   * In the production WebGL 3DGS backend, this uploads the 32x16 skinning UBO and
   * evaluates the lightweight WatercolorExpr/PoseDeform residual shader.
   */
  updatePose(poseFrame) {
    if (!poseFrame) return;
    let exprEnergy = 0;
    for (let i = 0; i < poseFrame.exprVec12.length; i++) {
      exprEnergy += poseFrame.exprVec12[i] * poseFrame.exprVec12[i];
    }
    this.lastPoseSummary = {
      jointCount: poseFrame.jointNames.length,
      skinFloats: poseFrame.skinMatrices.length,
      exprNorm: Math.sqrt(exprEnergy),
      timestampSec: poseFrame.timestampSec,
    };
  }

  render(_renderer, _scene, _camera) {
    // Production WebGL 3DGS pass (radix depth sort + instanced splat quad draw)
  }

  getCapabilities() {
    return { supports3DGS: true, supportsSkeletonHelper: false, supportsWireframe: false };
  }

  dispose() {
    this.checkpointMeta = null;
    this.lastPoseSummary = null;
    this.splatCount = 0;
    this.loaded = false;
  }
}

// ---------------------------------------------------------------------------
// Character-Space Bone Rotation Helper (respecting GLB rest quaternions)
// ---------------------------------------------------------------------------

const _axisX = new THREE.Vector3(1, 0, 0);
const _axisY = new THREE.Vector3(0, 1, 0);
const _axisZ = new THREE.Vector3(0, 0, 1);
const _qTmpA = new THREE.Quaternion();
const _qTmpB = new THREE.Quaternion();
const _qTmpC = new THREE.Quaternion();

function makeCharEulerDelta(pitchX, yawY, rollZ, target = new THREE.Quaternion()) {
  target.identity();
  if (Math.abs(yawY) > 1e-6) {
    _qTmpA.setFromAxisAngle(_axisY, yawY);
    target.multiply(_qTmpA);
  }
  if (Math.abs(pitchX) > 1e-6) {
    _qTmpA.setFromAxisAngle(_axisX, pitchX);
    target.multiply(_qTmpA);
  }
  if (Math.abs(rollZ) > 1e-6) {
    _qTmpA.setFromAxisAngle(_axisZ, rollZ);
    target.multiply(_qTmpA);
  }
  return target;
}

/**
 * Apply a character-space delta quaternion onto a bone relative to its rest pose.
 * Character space in Three.js Y-up: +X = left, +Y = up, +Z = front.
 */
function applyCharDeltaToBone(bone, restPose, charDeltaQuat) {
  if (!bone || !restPose) return;
  _qTmpB
    .copy(restPose.worldQuat)
    .invert()
    .multiply(charDeltaQuat)
    .multiply(restPose.worldQuat);
  bone.quaternion.copy(restPose.localQuat).multiply(_qTmpB).normalize();
}

// ---------------------------------------------------------------------------
// Astra Stage-4 Interactive Viewer Application
// ---------------------------------------------------------------------------

class AstraViewerApp {
  constructor() {
    this.canvas = document.getElementById('viewport');
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#191724');
    this.scene.fog = new THREE.Fog('#191724', 3.5, 9.0);

    // Astra faces +Z, total height 1.0m, boot sole at Y = 0
    this.camera = new THREE.PerspectiveCamera(36, 1, 0.05, 30);
    this.camera.position.set(0, 0.56, 1.95);

    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.target.set(0, 0.50, 0);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 0.55;
    this.controls.maxDistance = 5.0;
    this.controls.maxPolarAngle = Math.PI * 0.52;
    this.controls.update();

    this.#setupStudioLighting();
    this.#setupStageProps();

    // Adapters & Spring Solver
    this.armatureAdapter = new ArmatureProxyRenderer(this.scene);
    this.splatAdapter = new WebGLGaussianSplatRenderer(this.scene);
    this.splatStubAdapter = new GaussianSplatRendererStub();
    this.renderMode = 'armature';
    this.activeAdapter = this.armatureAdapter;
    this.skeletonData = null;
    this.springSolver = null;

    // Interactive State
    this.exprVec = new Float32Array(12);
    this.presetExprOverlay = new Float32Array(12);
    this.activePreset = 'idle';
    this.presetStartTime = 0;

    this.gazeEnabled = true;
    this.pointerNdc = new THREE.Vector2(0, 0);
    this.pointerInside = false;
    this.isOrbitDragging = false;
    this.smoothHeadYaw = 0;
    this.smoothHeadPitch = 0;
    this.smoothEyeYaw = 0;
    this.smoothEyePitch = 0;

    // Auto-blink state for Idle Breathing
    this.nextBlinkAt = 2.4;
    this.blinkPhase = -1;

    // Telemetry
    this.clock = new THREE.Clock();
    this.elapsedSec = 0;
    this.fpsFrames = 0;
    this.fpsAccum = 0;
    this.currentFps = 60;
    this.lastUiSync = 0;

    this.#bindUI();
    this.#bindPointerAndDrop();
    this.#resize();
    window.addEventListener('resize', () => this.#resize());

    this.#bootstrapDefaultAssets();
  }

  #setupStudioLighting() {
    const hemi = new THREE.HemisphereLight('#f3e8ff', '#2a2438', 0.95);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight('#fff4e6', 2.0);
    key.position.set(1.4, 2.2, 2.0);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.camera.near = 0.3;
    key.shadow.camera.far = 6.0;
    const d = 0.95;
    key.shadow.camera.left = -d;
    key.shadow.camera.right = d;
    key.shadow.camera.top = d * 1.4;
    key.shadow.camera.bottom = -0.3;
    key.shadow.bias = -0.0005;
    this.scene.add(key);

    const rim = new THREE.DirectionalLight('#b9a6ff', 1.1);
    rim.position.set(-1.5, 1.4, -1.6);
    this.scene.add(rim);

    const fill = new THREE.DirectionalLight('#d7f0d2', 0.45);
    fill.position.set(0.8, 0.5, -1.2);
    this.scene.add(fill);
  }

  #setupStageProps() {
    // Ground plane at Y = 0 (boot sole datum)
    const floorGeo = new THREE.CircleGeometry(1.4, 64);
    floorGeo.rotateX(-Math.PI / 2);
    const floorMat = new THREE.MeshStandardMaterial({
      color: '#232032',
      roughness: 0.9,
      metalness: 0.05,
    });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.receiveShadow = true;
    this.scene.add(floor);

    const grid = new THREE.GridHelper(2.4, 24, '#5a4e7c', '#2e2942');
    grid.position.y = 0.001;
    this.scene.add(grid);

    // Subtle 1.0m height & forward +Z orientation guide group
    this.datumGroup = new THREE.Group();
    const ringGeo = new THREE.RingGeometry(0.32, 0.332, 48);
    ringGeo.rotateX(-Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: '#95b878',
      transparent: true,
      opacity: 0.45,
      side: THREE.DoubleSide,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.position.y = 0.002;
    this.datumGroup.add(ring);

    // Forward +Z arrow on floor
    const arrow = new THREE.ArrowHelper(
      new THREE.Vector3(0, 0, 1),
      new THREE.Vector3(0, 0.004, 0.34),
      0.18,
      0x95b878,
      0.06,
      0.04
    );
    this.datumGroup.add(arrow);

    // 1.000m height reference tick bar on the left side (-0.38m)
    const barPoints = [
      new THREE.Vector3(-0.38, 0, 0),
      new THREE.Vector3(-0.38, 1.0, 0),
      new THREE.Vector3(-0.34, 1.0, 0),
      new THREE.Vector3(-0.38, 1.0, 0),
      new THREE.Vector3(-0.38, 0.92182, 0),
      new THREE.Vector3(-0.35, 0.92182, 0),
    ];
    const barGeo = new THREE.BufferGeometry().setFromPoints(barPoints);
    const barMat = new THREE.LineBasicMaterial({ color: '#cbb8f5', transparent: true, opacity: 0.45 });
    this.datumGroup.add(new THREE.Line(barGeo, barMat));
    this.scene.add(this.datumGroup);
  }

  async #bootstrapDefaultAssets() {
    this.#setStatus('Loading Astra 32-joint skeleton & preview GLB...');
    try {
      const skelResp = await fetch(DEFAULT_SKEL_URL);
      if (!skelResp.ok) throw new Error(`HTTP ${skelResp.status} loading ${DEFAULT_SKEL_URL}`);
      this.skeletonData = await skelResp.json();

      const jointOrder = this.skeletonData.joints.map((j) => j.name);
      const glbInfo = await this.armatureAdapter.load(DEFAULT_GLB_URL, jointOrder);

      this.#rebuildSpringSolver();
      const matched = this.#countMatchedBones();

      let autoSplatMeta = null;
      try {
        const asplatResp = await fetch(DEFAULT_ASPLAT_URL);
        if (asplatResp.ok) {
          const asplatBuf = await asplatResp.arrayBuffer();
          autoSplatMeta = await this.splatAdapter.load(asplatBuf, 'astra_preview.asplat');
        }
      } catch (_err) {
        // Optional startup .asplat asset; gracefully falls back to Armature Proxy mode
      }

      if (autoSplatMeta) {
        this.setRenderMode('splat');
        this.#setStatus(
          `Ready · ${matched}/${this.skeletonData.joint_count} joints · ${autoSplatMeta.numGaussians.toLocaleString()} 3DGS splats active`
        );
      } else {
        this.setRenderMode('armature');
        this.#setStatus(
          `Ready · ${matched}/${this.skeletonData.joint_count} joints matched · ${this.springSolver.bones.length} spring bones active`
        );
      }

      this.#updateAssetBadges(glbInfo.boneCount);
      this.#animate();
    } catch (err) {
      console.error(err);
      this.#setStatus(`Load error: ${err.message} (serve via python -m http.server)`, true);
    }
  }

  #rebuildSpringSolver() {
    if (!this.skeletonData || !this.armatureAdapter.loaded) return;
    this.springSolver = new AstraSpringSolver(
      this.skeletonData,
      this.armatureAdapter.bones,
      this.armatureAdapter.restPose
    );
    this.springSolver.enabled = document.getElementById('springToggle').checked;
    this.springSolver.stiffnessScale = parseFloat(document.getElementById('stiffnessSlider').value);
    this.springSolver.dampingScale = parseFloat(document.getElementById('dampingSlider').value);
    this.springSolver.gravityScale = parseFloat(document.getElementById('gravitySlider').value);
    this.springSolver.reset();
  }

  #countMatchedBones() {
    if (!this.skeletonData) return 0;
    let count = 0;
    for (const j of this.skeletonData.joints) {
      if (this.armatureAdapter.bones.has(j.name)) count++;
    }
    return count;
  }

  #bindUI() {
    // Build 12 expression sliders dynamically
    const exprContainer = document.getElementById('exprSliders');
    exprContainer.innerHTML = '';
    this.exprSliderEls = [];

    EXPRESSION_LABELS.forEach((label, idx) => {
      const row = document.createElement('div');
      row.className = 'expr-row';

      const meta = document.createElement('div');
      meta.className = 'expr-meta';
      const nameSpan = document.createElement('span');
      nameSpan.textContent = `${idx.toString().padStart(2, '0')} · ${label}`;
      const valSpan = document.createElement('span');
      valSpan.className = 'mono val';
      valSpan.textContent = '0.00';
      meta.append(nameSpan, valSpan);

      const input = document.createElement('input');
      input.type = 'range';
      input.min = '0';
      input.max = '1';
      input.step = '0.01';
      input.value = '0';
      input.addEventListener('input', () => {
        const v = parseFloat(input.value);
        this.exprVec[idx] = v;
        valSpan.textContent = v.toFixed(2);
        this.#syncExprReadout();
      });

      row.append(meta, input);
      exprContainer.appendChild(row);
      this.exprSliderEls.push({ input, valSpan });
    });

    // Preset buttons
    document.querySelectorAll('[data-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.setPreset(btn.dataset.preset);
      });
    });

    // Toggles & Physics Sliders
    document.getElementById('gazeToggle').addEventListener('change', (e) => {
      this.gazeEnabled = e.target.checked;
    });

    document.getElementById('skeletonToggle').addEventListener('change', (e) => {
      this.armatureAdapter.setSkeletonVisible(e.target.checked);
    });

    document.getElementById('wireframeToggle').addEventListener('change', (e) => {
      this.armatureAdapter.setWireframe(e.target.checked);
    });

    document.getElementById('datumToggle').addEventListener('change', (e) => {
      this.datumGroup.visible = e.target.checked;
    });

    document.getElementById('springToggle').addEventListener('change', (e) => {
      if (this.springSolver) this.springSolver.enabled = e.target.checked;
    });

    const bindPhysicsSlider = (id, labelId, prop) => {
      const el = document.getElementById(id);
      const lbl = document.getElementById(labelId);
      el.addEventListener('input', () => {
        const v = parseFloat(el.value);
        lbl.textContent = `${v.toFixed(2)}x`;
        if (this.springSolver) this.springSolver[prop] = v;
      });
    };
    bindPhysicsSlider('stiffnessSlider', 'stiffnessVal', 'stiffnessScale');
    bindPhysicsSlider('dampingSlider', 'dampingVal', 'dampingScale');
    bindPhysicsSlider('gravitySlider', 'gravityVal', 'gravityScale');

    document.getElementById('resetExprBtn').addEventListener('click', () => {
      this.exprVec.fill(0);
      this.exprSliderEls.forEach(({ input, valSpan }) => {
        input.value = '0';
        valSpan.textContent = '0.00';
      });
      this.#syncExprReadout();
    });

    document.getElementById('copyExprBtn').addEventListener('click', async () => {
      const payload = JSON.stringify(
        {
          expr_vec12: Array.from(this.#combinedExprVec(), (v) => Number(v.toFixed(4))),
          labels: EXPRESSION_LABELS,
        },
        null,
        2
      );
      try {
        await navigator.clipboard.writeText(payload);
        this.#setStatus('Copied 12-dim expression vector JSON to clipboard.');
      } catch {
        this.#setStatus('Clipboard unavailable; inspect readout panel.');
      }
    });

    document.getElementById('resetCameraBtn').addEventListener('click', () => {
      this.camera.position.set(0, 0.56, 1.95);
      this.controls.target.set(0, 0.50, 0);
      this.controls.update();
    });

    document.querySelectorAll('[data-render-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.renderMode;
        this.setRenderMode(mode);
        if (mode === 'armature') {
          this.#setStatus('Renderer mode -> Armature Proxy (.glb)');
        } else if (mode === 'splat') {
          this.#setStatus(
            this.splatAdapter.loaded
              ? `Renderer mode -> WebGL 3DGS Splats (${this.splatAdapter.numGaussians.toLocaleString()} Gaussians)`
              : 'Renderer mode -> WebGL 3DGS Splats (drop a .asplat file to render live splats)'
          );
        } else {
          this.#setStatus(
            this.splatAdapter.loaded
              ? 'Renderer mode -> Overlay (GLB Proxy + WebGL 3DGS Alignment)'
              : 'Renderer mode -> Overlay (GLB Proxy visible; drop a .asplat file to overlay 3DGS)'
          );
        }
      });
    });

    const splatScaleSlider = document.getElementById('splatScaleSlider');
    const splatScaleVal = document.getElementById('splatScaleVal');
    splatScaleSlider.addEventListener('input', () => {
      const v = parseFloat(splatScaleSlider.value);
      splatScaleVal.textContent = `${v.toFixed(2)}x`;
      this.splatAdapter.setPointScale(v);
      if (this.renderMode === 'splat' || this.renderMode === 'overlay') {
        this.#updateAssetBadges(this.armatureAdapter.bones.size);
      }
    });

    const fileInput = document.getElementById('fileInput');
    document.getElementById('loadFileBtn').addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', (e) => {
      if (e.target.files?.length) {
        this.#handleFiles(e.target.files);
        fileInput.value = '';
      }
    });
  }

  #bindPointerAndDrop() {
    this.canvas.addEventListener('pointermove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      this.pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointerNdc.y = -(((e.clientY - rect.top) / rect.height) * 2 - 1);
      this.pointerInside = true;
    });
    this.canvas.addEventListener('pointerleave', () => {
      this.pointerInside = false;
    });

    this.controls.addEventListener('start', () => {
      this.isOrbitDragging = true;
    });
    this.controls.addEventListener('end', () => {
      this.isOrbitDragging = false;
    });

    const dropOverlay = document.getElementById('dropOverlay');
    const stageWrap = document.getElementById('stageWrap');

    stageWrap.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropOverlay.classList.add('active');
    });
    stageWrap.addEventListener('dragleave', () => {
      dropOverlay.classList.remove('active');
    });
    stageWrap.addEventListener('drop', (e) => {
      e.preventDefault();
      dropOverlay.classList.remove('active');
      if (e.dataTransfer?.files?.length) {
        this.#handleFiles(e.dataTransfer.files);
      }
    });
  }

  async #handleFiles(fileList) {
    for (const file of fileList) {
      const lower = file.name.toLowerCase();
      if (lower.endsWith('.glb') || lower.endsWith('.gltf')) {
        try {
          const jointOrder = this.skeletonData ? this.skeletonData.joints.map((j) => j.name) : null;
          const info = await this.armatureAdapter.load(file, jointOrder);
          this.armatureAdapter.setMeshVisible(this.renderMode !== 'splat');
          this.#rebuildSpringSolver();
          this.#updateAssetBadges(info.boneCount);
          this.#setStatus(`Loaded custom GLB: ${file.name} (${info.boneCount} bones)`);
        } catch (err) {
          this.#setStatus(`Failed loading ${file.name}: ${err.message}`, true);
        }
      } else if (lower.endsWith('.asplat')) {
        try {
          const meta = await this.splatAdapter.load(file);
          this.setRenderMode('splat');
          this.#updateAssetBadges(this.armatureAdapter.bones.size);
          this.#setStatus(
            `Loaded 3DGS asset "${meta.name}": ${meta.numGaussians.toLocaleString()} Gaussians (${meta.numJoints} joints, ${(meta.byteSize / 1048576).toFixed(2)} MB)`
          );
        } catch (err) {
          this.#setStatus(`Failed loading ${file.name}: ${err.message}`, true);
        }
      } else if (lower.endsWith('.json')) {
        try {
          const text = await file.text();
          const parsed = JSON.parse(text);
          if (!Array.isArray(parsed.joints)) {
            throw new Error('Missing "joints" array in skeleton JSON');
          }
          this.skeletonData = parsed;
          this.#rebuildSpringSolver();
          const matched = this.#countMatchedBones();
          this.#updateAssetBadges(this.armatureAdapter.bones.size);
          this.#setStatus(`Loaded skeleton JSON: ${file.name} (${matched}/${parsed.joints.length} joints matched)`);
        } catch (err) {
          this.#setStatus(`Invalid skeleton JSON ${file.name}: ${err.message}`, true);
        }
      } else if (lower.endsWith('.pt') || lower.endsWith('.splat') || lower.endsWith('.ply')) {
        const meta = await this.splatStubAdapter.load(file);
        this.activeAdapter = this.splatStubAdapter;
        this.#updateAssetBadges(this.armatureAdapter.bones.size);
        this.#setStatus(
          `Staged 3DGS asset "${meta.name}" (${(meta.byteSize / 1048576).toFixed(2)} MB) in GaussianSplatRendererStub.`
        );
      } else {
        this.#setStatus(`Unsupported file type: ${file.name}`, true);
      }
    }
  }

  setPreset(presetName) {
    this.activePreset = presetName;
    this.presetStartTime = this.elapsedSec;
    this.presetExprOverlay.fill(0);

    document.querySelectorAll('[data-preset]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.preset === presetName);
    });

    if (presetName === 'apose') {
      this.exprVec.fill(0);
      this.exprSliderEls.forEach(({ input, valSpan }) => {
        input.value = '0';
        valSpan.textContent = '0.00';
      });
      this.smoothHeadYaw = 0;
      this.smoothHeadPitch = 0;
      this.smoothEyeYaw = 0;
      this.smoothEyePitch = 0;
      for (const [name, bone] of this.armatureAdapter.bones.entries()) {
        const rest = this.armatureAdapter.restPose.get(name);
        if (!rest) continue;
        bone.position.copy(rest.localPos);
        bone.quaternion.copy(rest.localQuat);
        bone.scale.copy(rest.localScale);
      }
      if (this.springSolver) this.springSolver.reset();
    }
    this.#syncExprReadout();
  }

  #combinedExprVec() {
    const out = new Float32Array(12);
    for (let i = 0; i < 12; i++) {
      out[i] = THREE.MathUtils.clamp(Math.max(this.exprVec[i], this.presetExprOverlay[i]), 0, 1);
    }
    return out;
  }

  #evaluatePoseAndGaze(dt, t) {
    const bones = this.armatureAdapter.bones;
    const restPose = this.armatureAdapter.restPose;
    if (!this.armatureAdapter.loaded) return null;

    // Reset non-spring base bones to rest first
    for (const [name, bone] of bones.entries()) {
      const rest = restPose.get(name);
      if (!rest) continue;
      bone.position.copy(rest.localPos);
      bone.quaternion.copy(rest.localQuat);
    }

    this.presetExprOverlay.fill(0);

    // 1. Evaluate Preset Base Pose (character-space deltas)
    const pt = t - this.presetStartTime;
    const baseSpringCharDeltas = new Map();

    // Auto-blink timer during idle
    if (this.activePreset === 'idle') {
      if (t >= this.nextBlinkAt) {
        this.blinkPhase = 0;
        this.nextBlinkAt = t + 2.6 + Math.random() * 2.4;
      }
      if (this.blinkPhase >= 0) {
        this.blinkPhase += dt * 7.5;
        const blinkVal = this.blinkPhase <= 1.0 ? Math.sin(this.blinkPhase * Math.PI) : 0;
        this.presetExprOverlay[0] = blinkVal;
        this.presetExprOverlay[1] = blinkVal;
        if (this.blinkPhase >= 1.0) this.blinkPhase = -1;
      }
    }

    let presetChestPitch = 0;
    let presetChestYaw = 0;
    let presetChestRoll = 0;
    let presetHeadPitch = 0;
    let presetHeadYaw = 0;
    let presetHeadRoll = 0;

    if (this.activePreset === 'idle') {
      const breath = Math.sin(t * 2.1);
      const sway = Math.sin(t * 1.05);
      presetChestPitch = breath * 0.025;
      presetChestRoll = sway * 0.022;
      presetHeadPitch = -breath * 0.018;
      presetHeadRoll = -sway * 0.015;

      const root = bones.get('root');
      const restRoot = restPose.get('root');
      if (root && restRoot) {
        root.position.y = restRoot.localPos.y + breath * 0.004;
      }
      // Subtle relaxed arm breathe
      applyCharDeltaToBone(bones.get('upper_arm_l'), restPose.get('upper_arm_l'),
        makeCharEulerDelta(0, 0, -0.04 + breath * 0.025, _qTmpC));
      applyCharDeltaToBone(bones.get('upper_arm_r'), restPose.get('upper_arm_r'),
        makeCharEulerDelta(0, 0, 0.04 - breath * 0.025, _qTmpC));
      // Gentle idle tail sway
      baseSpringCharDeltas.set('tail_01', makeCharEulerDelta(0, Math.sin(t * 1.6) * 0.14, 0, new THREE.Quaternion()));
    } else if (this.activePreset === 'ear_twitch') {
      const cycle = pt % 2.4;
      const twitchL = cycle < 0.45 ? Math.sin((cycle / 0.45) * Math.PI * 2) * 0.35 : 0;
      const twitchR = (cycle > 0.75 && cycle < 1.2) ? Math.sin(((cycle - 0.75) / 0.45) * Math.PI * 2) * 0.38 : 0;
      presetHeadRoll = Math.sin(pt * 1.8) * 0.14;
      presetHeadYaw = Math.sin(pt * 0.9) * 0.12;
      this.presetExprOverlay[7] = 0.55; // smile
      this.presetExprOverlay[11] = 0.65; // brow perk
      baseSpringCharDeltas.set('ear_l', makeCharEulerDelta(-Math.abs(twitchL) * 0.3, 0, -twitchL, new THREE.Quaternion()));
      baseSpringCharDeltas.set('ear_r', makeCharEulerDelta(-Math.abs(twitchR) * 0.3, 0, twitchR, new THREE.Quaternion()));
    } else if (this.activePreset === 'tail_wag') {
      const w = pt * 6.5;
      const hipSway = Math.sin(w) * 0.08;
      applyCharDeltaToBone(bones.get('hips'), restPose.get('hips'), makeCharEulerDelta(0, hipSway, hipSway * 0.5, _qTmpC));
      presetChestYaw = -hipSway * 0.7;
      this.presetExprOverlay[7] = 0.75; // smile
      this.presetExprOverlay[8] = 0.35; // blush
      baseSpringCharDeltas.set('tail_01', makeCharEulerDelta(0.08, Math.sin(w) * 0.48, Math.sin(w) * 0.25, new THREE.Quaternion()));
      baseSpringCharDeltas.set('tail_02', makeCharEulerDelta(0, Math.sin(w - 0.7) * 0.42, 0, new THREE.Quaternion()));
      baseSpringCharDeltas.set('tail_03', makeCharEulerDelta(0, Math.sin(w - 1.4) * 0.38, 0, new THREE.Quaternion()));
    } else if (this.activePreset === 'wave_r') {
      const wave = Math.sin(pt * 7.0);
      presetHeadRoll = -0.14;
      presetHeadYaw = -0.10;
      presetChestRoll = -0.06;
      this.presetExprOverlay[0] = 0.75; // blink_l (playful wink)
      this.presetExprOverlay[7] = 0.85; // smile
      this.presetExprOverlay[8] = 0.50; // blush

      // Lift right arm up (-Z lifts -X arm) and slightly forward (+X)
      applyCharDeltaToBone(
        bones.get('upper_arm_r'),
        restPose.get('upper_arm_r'),
        makeCharEulerDelta(0.35, 0.15, -2.02 + wave * 0.08, _qTmpC)
      );
      applyCharDeltaToBone(
        bones.get('lower_arm_r'),
        restPose.get('lower_arm_r'),
        makeCharEulerDelta(0.18, 0, -0.35 + wave * 0.45, _qTmpC)
      );
      applyCharDeltaToBone(
        bones.get('hand_r'),
        restPose.get('hand_r'),
        makeCharEulerDelta(0, 0, wave * 0.35, _qTmpC)
      );
      // Left arm cute balance
      applyCharDeltaToBone(
        bones.get('upper_arm_l'),
        restPose.get('upper_arm_l'),
        makeCharEulerDelta(0.1, 0, -0.15, _qTmpC)
      );
    } else if (this.activePreset === 'happy_jump') {
      const cycle = (pt * 1.45) % 1.0;
      const air = Math.sin(cycle * Math.PI);
      const jumpY = Math.pow(air, 1.3) * 0.11;
      const crouch = cycle < 0.18 ? Math.sin((cycle / 0.18) * Math.PI) * 0.025 : 0;

      const root = bones.get('root');
      const restRoot = restPose.get('root');
      if (root && restRoot) {
        root.position.y = restRoot.localPos.y + jumpY - crouch;
      }

      const kneeBend = crouch * 14.0 + air * 0.25;
      applyCharDeltaToBone(bones.get('thigh_l'), restPose.get('thigh_l'), makeCharEulerDelta(-kneeBend, 0, 0.06 * air, _qTmpC));
      applyCharDeltaToBone(bones.get('shin_l'), restPose.get('shin_l'), makeCharEulerDelta(kneeBend * 1.85, 0, 0, _qTmpC));
      applyCharDeltaToBone(bones.get('thigh_r'), restPose.get('thigh_r'), makeCharEulerDelta(-kneeBend, 0, -0.06 * air, _qTmpC));
      applyCharDeltaToBone(bones.get('shin_r'), restPose.get('shin_r'), makeCharEulerDelta(kneeBend * 1.85, 0, 0, _qTmpC));

      const armLift = 0.25 + air * 0.85;
      applyCharDeltaToBone(bones.get('upper_arm_l'), restPose.get('upper_arm_l'), makeCharEulerDelta(0.15, 0, armLift, _qTmpC));
      applyCharDeltaToBone(bones.get('upper_arm_r'), restPose.get('upper_arm_r'), makeCharEulerDelta(0.15, 0, -armLift, _qTmpC));

      presetChestPitch = Math.sin(cycle * Math.PI * 2) * 0.06;
      presetHeadPitch = -0.08 * air;
      presetHeadRoll = Math.sin(pt * 3.0) * 0.10;
      this.presetExprOverlay[2] = 0.45; // aa (happy cheer)
      this.presetExprOverlay[7] = 0.90; // smile
      this.presetExprOverlay[8] = 0.65; // blush
      this.presetExprOverlay[11] = 0.75; // brow
    }

    // 2. Expression-driven secondary rig modulation (canonical EXPRESSION_CHANNELS)
    const expr = this.#combinedExprVec();
    const smile = expr[7];
    const brow = expr[11];

    if (smile > 0.01 || brow > 0.01) {
      const perkAngle = brow * 0.26 + smile * 0.14;
      const pitchEar = brow * 0.12 + smile * 0.06;
      const curL = baseSpringCharDeltas.get('ear_l') || new THREE.Quaternion();
      const curR = baseSpringCharDeltas.get('ear_r') || new THREE.Quaternion();
      curL.multiply(makeCharEulerDelta(pitchEar, 0, perkAngle, _qTmpC));
      curR.multiply(makeCharEulerDelta(pitchEar, 0, -perkAngle, _qTmpC));
      baseSpringCharDeltas.set('ear_l', curL);
      baseSpringCharDeltas.set('ear_r', curR);
    }

    presetHeadPitch -= brow * 0.08;

    // 3. Mouse Gaze Tracking (smooth clamped head + neck + chest + fast eye saccade)
    let targetHeadYaw = 0;
    let targetHeadPitch = 0;
    let targetEyeYaw = 0;
    let targetEyePitch = 0;

    if (this.gazeEnabled && !this.isOrbitDragging && this.pointerInside) {
      const nx = THREE.MathUtils.clamp(this.pointerNdc.x, -1, 1);
      const ny = THREE.MathUtils.clamp(this.pointerNdc.y, -1, 1);
      // +X_world = viewer right, so nx > 0 -> +yaw; ny > 0 (up) -> -pitch around +X
      targetHeadYaw = THREE.MathUtils.clamp(nx * 0.44, -0.45, 0.45);
      targetHeadPitch = THREE.MathUtils.clamp(-ny * 0.30, -0.30, 0.30);
      targetEyeYaw = THREE.MathUtils.clamp(nx * 0.26, -0.28, 0.28);
      targetEyePitch = THREE.MathUtils.clamp(-ny * 0.18, -0.20, 0.20);
    }

    const headAlpha = 1 - Math.exp(-7.5 * dt);
    const eyeAlpha = 1 - Math.exp(-16.0 * dt);
    this.smoothHeadYaw = THREE.MathUtils.lerp(this.smoothHeadYaw, targetHeadYaw, headAlpha);
    this.smoothHeadPitch = THREE.MathUtils.lerp(this.smoothHeadPitch, targetHeadPitch, headAlpha);
    this.smoothEyeYaw = THREE.MathUtils.lerp(this.smoothEyeYaw, targetEyeYaw, eyeAlpha);
    this.smoothEyePitch = THREE.MathUtils.lerp(this.smoothEyePitch, targetEyePitch, eyeAlpha);

    applyCharDeltaToBone(
      bones.get('chest'),
      restPose.get('chest'),
      makeCharEulerDelta(
        presetChestPitch + this.smoothHeadPitch * 0.16,
        presetChestYaw + this.smoothHeadYaw * 0.16,
        presetChestRoll,
        _qTmpC
      )
    );
    applyCharDeltaToBone(
      bones.get('neck'),
      restPose.get('neck'),
      makeCharEulerDelta(
        this.smoothHeadPitch * 0.30,
        this.smoothHeadYaw * 0.30,
        0,
        _qTmpC
      )
    );
    applyCharDeltaToBone(
      bones.get('head'),
      restPose.get('head'),
      makeCharEulerDelta(
        presetHeadPitch + this.smoothHeadPitch * 0.54,
        presetHeadYaw + this.smoothHeadYaw * 0.54,
        presetHeadRoll,
        _qTmpC
      )
    );

    // Eyes lead with subtle extra saccade relative to head
    const eyeDelta = makeCharEulerDelta(this.smoothEyePitch, this.smoothEyeYaw, 0, _qTmpC);
    applyCharDeltaToBone(bones.get('eye_l'), restPose.get('eye_l'), eyeDelta);
    applyCharDeltaToBone(bones.get('eye_r'), restPose.get('eye_r'), eyeDelta);

    // 4. Step 15 Secondary Spring Bones
    if (this.springSolver) {
      this.springSolver.step(dt, baseSpringCharDeltas);
    }

    return expr;
  }

  #syncExprReadout() {
    const combined = this.#combinedExprVec();
    const el = document.getElementById('exprJsonReadout');
    if (el) {
      const arr = Array.from(combined, (v) => v.toFixed(2));
      el.textContent = `[${arr.join(', ')}]`;
    }
  }

  setRenderMode(mode) {
    if (mode !== 'armature' && mode !== 'splat' && mode !== 'overlay') return;
    this.renderMode = mode;

    if (mode === 'armature') {
      this.armatureAdapter.setMeshVisible(true);
      this.splatAdapter.setVisible(false);
      this.activeAdapter = this.armatureAdapter;
    } else if (mode === 'splat') {
      this.armatureAdapter.setMeshVisible(false);
      this.splatAdapter.setVisible(true);
      this.activeAdapter = this.splatAdapter.loaded
        ? this.splatAdapter
        : (this.splatStubAdapter.loaded ? this.splatStubAdapter : this.splatAdapter);
    } else {
      this.armatureAdapter.setMeshVisible(true);
      this.splatAdapter.setVisible(true);
      this.activeAdapter = this.splatAdapter;
    }

    document.querySelectorAll('[data-render-mode]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.renderMode === mode);
    });

    const splatControlsRow = document.getElementById('splatControlsRow');
    if (splatControlsRow) {
      splatControlsRow.style.display = mode === 'armature' ? 'none' : 'flex';
    }

    this.#updateAssetBadges(this.armatureAdapter.bones.size);
  }

  #updateAssetBadges(boneCount) {
    document.getElementById('boneStat').textContent = `${boneCount} / 32`;
    document.getElementById('springStat').textContent = `${this.springSolver ? this.springSolver.bones.length : 0} active`;

    const adapterLabel =
      this.renderMode === 'overlay'
        ? 'Overlay (GLB + 3DGS)'
        : this.activeAdapter.name;
    document.getElementById('adapterStat').textContent = adapterLabel;

    const stubBox = document.getElementById('stubTelemetry');
    if (this.activeAdapter === this.splatStubAdapter) {
      stubBox.style.display = 'block';
      const meta = this.splatStubAdapter.checkpointMeta;
      const pose = this.splatStubAdapter.lastPoseSummary;
      stubBox.textContent = meta
        ? `3DGS Stub: ${meta.name} (${this.splatStubAdapter.splatCount.toLocaleString()} splats) | Pose UBO: ${pose ? pose.jointCount : 32} joints, ||expr||=${pose ? pose.exprNorm.toFixed(2) : '0.00'}`
        : '3DGS Stub standby: drop a .pt / .splat file or await A100 Stage-3 checkpoint.';
    } else if (this.renderMode === 'splat' || this.renderMode === 'overlay') {
      stubBox.style.display = 'block';
      if (this.splatAdapter.loaded && this.splatAdapter.meta) {
        const m = this.splatAdapter.meta;
        stubBox.textContent = `3DGS Live: ${m.name} · ${m.numGaussians.toLocaleString()} splats · ${m.numJoints} joints · scale ${this.splatAdapter.splatScale.toFixed(2)}x`;
      } else {
        stubBox.textContent = '3DGS Standby: drop a .asplat file (or place ./assets/astra_preview.asplat).';
      }
    } else {
      stubBox.style.display = 'none';
    }
  }

  #setStatus(msg, isError = false) {
    const el = document.getElementById('statusBanner');
    el.textContent = msg;
    el.classList.toggle('error', isError);
  }

  #resize() {
    const wrap = document.getElementById('stageWrap');
    const w = wrap.clientWidth;
    const h = wrap.clientHeight;
    if (w <= 0 || h <= 0) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  #animate() {
    requestAnimationFrame(() => this.#animate());

    const dt = Math.min(this.clock.getDelta(), 0.05);
    this.elapsedSec += dt;

    this.controls.update();

    const expr = this.#evaluatePoseAndGaze(dt, this.elapsedSec);
    if (expr) {
      const jointOrder = this.skeletonData
        ? this.skeletonData.joints.map((j) => j.name)
        : Array.from(this.armatureAdapter.bones.keys());
      const poseFrame = this.armatureAdapter.extractPoseFrame(expr, this.elapsedSec, jointOrder);
      this.armatureAdapter.updatePose(poseFrame);
      if (this.splatAdapter.loaded && (this.renderMode === 'splat' || this.renderMode === 'overlay')) {
        this.splatAdapter.updatePose(poseFrame);
      }
      if (this.activeAdapter === this.splatStubAdapter) {
        this.splatStubAdapter.updatePose(poseFrame);
      }
    }

    this.renderer.render(this.scene, this.camera);
    if (this.activeAdapter === this.splatStubAdapter) {
      this.splatStubAdapter.render(this.renderer, this.scene, this.camera);
    }

    // Telemetry throttle (~10 Hz)
    this.fpsFrames++;
    this.fpsAccum += dt;
    if (this.fpsAccum >= 0.4) {
      this.currentFps = Math.round(this.fpsFrames / this.fpsAccum);
      this.fpsFrames = 0;
      this.fpsAccum = 0;
      document.getElementById('fpsStat').textContent = `${this.currentFps} FPS`;
    }

    if (this.elapsedSec - this.lastUiSync > 0.1) {
      this.lastUiSync = this.elapsedSec;
      if (this.springSolver) {
        document.getElementById('energyStat').textContent =
          `${this.springSolver.totalEnergy.toFixed(2)} J · ${(this.springSolver.maxDisplacementM * 1000).toFixed(1)} mm`;
      }
      this.#syncExprReadout();
      if (this.activeAdapter === this.splatStubAdapter) {
        this.#updateAssetBadges(this.armatureAdapter.bones.size);
      }
    }
  }
}

window.addEventListener('DOMContentLoaded', () => {
  window.__astraViewer = new AstraViewerApp();
});
