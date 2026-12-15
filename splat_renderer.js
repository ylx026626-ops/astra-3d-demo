import * as THREE from 'three';

const ASPLAT_MAGIC = 'ASPL';
const ASPLAT_VERSION = 1;
const ASPLAT_HEADER_BYTES = 32;
const ASPLAT_STRIDE_BYTES = 52;
const MAX_SKIN_JOINTS = 32;
const COS_TWO_DEG = Math.cos((2 * Math.PI) / 180);

/**
 * Parse and validate an `.asplat` v1.0 binary buffer matching `astra_avatar/webgl_export.py`.
 *
 * Header (32 bytes, little-endian):
 *   0..3   : ASCII "ASPL"
 *   4..7   : uint32 version (1)
 *   8..11  : uint32 numGaussians (N)
 *   12..15 : uint32 numJoints (J, default 32)
 *   16..19 : uint32 flags (bit 0 = 1 => glTF Y-up space)
 *   20..31 : 3 x uint32 reserved (0)
 *
 * Payload (N * 52 bytes starting at offset 32):
 *   means_gltf      : Float32Array(N * 3)
 *   scales          : Float32Array(N * 3)
 *   quats_xyzw      : Float32Array(N * 4)
 *   rgba_u8         : Uint8Array(N * 4)
 *   bone_indices_u8 : Uint8Array(N * 4)
 *   bone_weights_u8 : Uint8Array(N * 4)
 *
 * @param {ArrayBuffer|ArrayBufferView} inputBuffer
 */
export function parseAsplatBuffer(inputBuffer) {
  let arrayBuffer;
  if (inputBuffer instanceof ArrayBuffer) {
    arrayBuffer = inputBuffer;
  } else if (ArrayBuffer.isView(inputBuffer)) {
    arrayBuffer = inputBuffer.buffer.slice(
      inputBuffer.byteOffset,
      inputBuffer.byteOffset + inputBuffer.byteLength
    );
  } else {
    throw new TypeError('parseAsplatBuffer expects an ArrayBuffer or ArrayBufferView');
  }

  if (arrayBuffer.byteLength < ASPLAT_HEADER_BYTES) {
    throw new Error(
      `Invalid .asplat file: expected at least ${ASPLAT_HEADER_BYTES} header bytes, got ${arrayBuffer.byteLength}`
    );
  }

  const headerU8 = new Uint8Array(arrayBuffer, 0, 4);
  const magic = String.fromCharCode(headerU8[0], headerU8[1], headerU8[2], headerU8[3]);
  if (magic !== ASPLAT_MAGIC) {
    throw new Error(`Invalid .asplat magic "${magic}" (expected "${ASPLAT_MAGIC}")`);
  }

  const view = new DataView(arrayBuffer, 0, ASPLAT_HEADER_BYTES);
  const version = view.getUint32(4, true);
  if (version !== ASPLAT_VERSION) {
    throw new Error(`Unsupported .asplat version ${version} (expected ${ASPLAT_VERSION})`);
  }

  const numGaussians = view.getUint32(8, true);
  const numJoints = view.getUint32(12, true);
  const flags = view.getUint32(16, true);

  if (numJoints === 0 || numJoints > MAX_SKIN_JOINTS) {
    throw new Error(`Unsupported .asplat numJoints=${numJoints} (expected 1..${MAX_SKIN_JOINTS})`);
  }

  const expectedByteLength = ASPLAT_HEADER_BYTES + numGaussians * ASPLAT_STRIDE_BYTES;
  if (arrayBuffer.byteLength !== expectedByteLength) {
    throw new Error(
      `Invalid .asplat byte length: got ${arrayBuffer.byteLength}, expected ${expectedByteLength} (N=${numGaussians})`
    );
  }

  let offset = ASPLAT_HEADER_BYTES;
  const means = new Float32Array(arrayBuffer, offset, numGaussians * 3);
  offset += numGaussians * 12;

  const scales = new Float32Array(arrayBuffer, offset, numGaussians * 3);
  offset += numGaussians * 12;

  const quats = new Float32Array(arrayBuffer, offset, numGaussians * 4);
  offset += numGaussians * 16;

  const rgba = new Uint8Array(arrayBuffer, offset, numGaussians * 4);
  offset += numGaussians * 4;

  const boneIndices = new Uint8Array(arrayBuffer, offset, numGaussians * 4);
  offset += numGaussians * 4;

  const boneWeights = new Uint8Array(arrayBuffer, offset, numGaussians * 4);

  return {
    version,
    numGaussians,
    numJoints,
    flags,
    isYup: (flags & 1) !== 0,
    means,
    scales,
    quats,
    rgba,
    boneIndices,
    boneWeights,
  };
}

const SPLAT_VERTEX_SHADER = /* glsl */ `
  uniform mat4 uSkinMatrices[32];
  uniform vec2 uViewport;
  uniform float uSplatScale;

  attribute vec3 aCenter;
  attribute vec3 aScale;
  attribute vec4 aQuat;
  attribute vec4 aColor;
  attribute vec4 aBoneIdx;
  attribute vec4 aBoneW;

  varying vec2 vQuadPos;
  varying vec4 vColor;

  mat3 quatToMat3(vec4 qRaw) {
    float qLen = length(qRaw);
    vec4 q = qLen > 1e-6 ? (qRaw / qLen) : vec4(0.0, 0.0, 0.0, 1.0);
    float x = q.x;
    float y = q.y;
    float z = q.z;
    float w = q.w;
    return mat3(
      vec3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
      vec3(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
      vec3(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y))
    );
  }

  void main() {
    if (aColor.a < 0.005) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      vQuadPos = vec2(0.0);
      vColor = vec4(0.0);
      return;
    }

    float wSum = aBoneW.x + aBoneW.y + aBoneW.z + aBoneW.w;
    mat4 skinMat;
    if (wSum > 1e-4) {
      vec4 wNorm = aBoneW / wSum;
      int i0 = clamp(int(aBoneIdx.x + 0.5), 0, 31);
      int i1 = clamp(int(aBoneIdx.y + 0.5), 0, 31);
      int i2 = clamp(int(aBoneIdx.z + 0.5), 0, 31);
      int i3 = clamp(int(aBoneIdx.w + 0.5), 0, 31);
      skinMat = wNorm.x * uSkinMatrices[i0]
              + wNorm.y * uSkinMatrices[i1]
              + wNorm.z * uSkinMatrices[i2]
              + wNorm.w * uSkinMatrices[i3];
    } else {
      skinMat = mat4(1.0);
    }

    vec4 posedPos = skinMat * vec4(aCenter, 1.0);
    vec4 viewPos = modelViewMatrix * posedPos;
    float z = -viewPos.z;
    if (z <= 0.05) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      vQuadPos = vec2(0.0);
      vColor = vec4(0.0);
      return;
    }

    // Transform 3D ellipsoid axes into view space
    mat3 Rq = quatToMat3(aQuat);
    vec3 s = max(aScale * max(uSplatScale, 0.05), vec3(1e-5));
    mat3 RS = mat3(Rq[0] * s.x, Rq[1] * s.y, Rq[2] * s.z);
    mat3 M_cam = mat3(modelViewMatrix) * mat3(skinMat) * RS;

    // Perspective EWA Jacobian (view space -> pixel space)
    float fx = 0.5 * uViewport.x * projectionMatrix[0][0];
    float fy = 0.5 * uViewport.y * projectionMatrix[1][1];
    float limX = 1.3 / max(projectionMatrix[0][0], 1e-4);
    float limY = 1.3 / max(projectionMatrix[1][1], 1e-4);
    float txtz = clamp(viewPos.x / z, -limX, limX);
    float tytz = clamp(viewPos.y / z, -limY, limY);

    mat3 J = mat3(
      vec3(fx / z, 0.0, 0.0),
      vec3(0.0, fy / z, 0.0),
      vec3(fx * txtz / z, fy * tytz / z, 0.0)
    );

    // T = J * M_cam => 2D covariance cov2d = T * transpose(T) + 0.3 * I
    mat3 T = J * M_cam;
    vec3 t0 = vec3(T[0][0], T[1][0], T[2][0]);
    vec3 t1 = vec3(T[0][1], T[1][1], T[2][1]);
    float cov00 = dot(t0, t0) + 0.3;
    float cov01 = dot(t0, t1);
    float cov11 = dot(t1, t1) + 0.3;

    // Exact 2x2 symmetric eigendecomposition
    float mid = 0.5 * (cov00 + cov11);
    float halfDiff = 0.5 * (cov00 - cov11);
    float r = sqrt(max(0.0, halfDiff * halfDiff + cov01 * cov01));
    float lambda1 = max(0.3, mid + r);
    float lambda2 = max(0.3, mid - r);

    vec2 v1;
    if (r < 1e-5) {
      v1 = vec2(1.0, 0.0);
    } else if (halfDiff >= 0.0) {
      v1 = normalize(vec2(halfDiff + r, cov01));
    } else {
      v1 = normalize(vec2(cov01, -halfDiff + r));
    }
    vec2 v2 = vec2(-v1.y, v1.x);

    float maxPx = 0.75 * max(uViewport.x, uViewport.y);
    float radius1 = min(3.0 * sqrt(lambda1), maxPx);
    float radius2 = min(3.0 * sqrt(lambda2), maxPx);

    vec2 pixelOffset = position.x * radius1 * v1 + position.y * radius2 * v2;
    vec2 ndcOffset = pixelOffset * (2.0 / max(uViewport, vec2(1.0)));

    vec4 clipPos = projectionMatrix * viewPos;
    clipPos.xy += ndcOffset * clipPos.w;

    gl_Position = clipPos;
    vQuadPos = position.xy * 3.0;
    vColor = aColor;
  }
`;

const SPLAT_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uExprBlushTint;
  uniform float uExprSmileGlow;

  varying vec2 vQuadPos;
  varying vec4 vColor;

  void main() {
    float r2 = dot(vQuadPos, vQuadPos);
    if (r2 > 9.0) discard;

    float alpha = vColor.a * exp(-0.5 * r2);
    if (alpha < 0.01) discard;

    vec3 rgb = vColor.rgb;
    rgb = mix(rgb, rgb * (1.0 + uExprBlushTint), 0.35);
    rgb += vec3(0.03, 0.025, 0.04) * uExprSmileGlow;
    rgb = clamp(rgb, 0.0, 1.0);

    gl_FragColor = vec4(rgb, alpha);
  }
`;

/**
 * Live WebGL 3D Gaussian Splatting renderer with GPU Top-4 LBS skinning,
 * 3D->2D EWA ellipsoid projection, watercolor soft splat blending, and
 * GC-free 16-bit counting depth sort.
 *
 * Duck-types the exact `AvatarRendererAdapter` contract (`load`, `updatePose`,
 * `render`, `setVisible`, `setPointScale`, `getCapabilities`, `dispose`).
 */
export class WebGLGaussianSplatRenderer {
  constructor(scene) {
    this.name = 'WebGLGaussianSplatRenderer';
    this.scene = scene;
    this.loaded = false;
    this.visible = true;
    this.splatScale = 1.0;

    this.numGaussians = 0;
    this.numJoints = MAX_SKIN_JOINTS;
    this.meta = null;
    this.srcData = null;

    this.geometry = null;
    this.material = null;
    this.mesh = null;

    this.skinMatrices = Array.from({ length: MAX_SKIN_JOINTS }, () => new THREE.Matrix4());
    this.viewSkinRow2 = new Float32Array(MAX_SKIN_JOINTS * 4);

    // Preallocated sort buffers
    this.sortDepths = null;
    this.sortOrder = null;
    this.sortCounts = new Uint32Array(65536);
    this.sortedCenters = null;
    this.sortedScales = null;
    this.sortedQuats = null;
    this.sortedColors = null;
    this.sortedBoneIndices = null;
    this.sortedBoneWeights = null;

    this.attrCenter = null;
    this.attrScale = null;
    this.attrQuat = null;
    this.attrColor = null;
    this.attrBoneIdx = null;
    this.attrBoneW = null;

    this.sortDirty = true;
    this.framesSinceSort = 0;
    this.hasSortedOnce = false;
    this.lastCamForward = new THREE.Vector3(0, 0, -1);
    this.lastCamPos = new THREE.Vector3();
    this._curCamForward = new THREE.Vector3();
    this._viewportSize = new THREE.Vector2(1280, 720);
    this._preparedFrameId = -1;
  }

  /**
   * @param {string|ArrayBuffer|ArrayBufferView|File} source
   * @param {string|null} sourceNameHint
   */
  async load(source, sourceNameHint = null) {
    let arrayBuffer;
    let sourceName = sourceNameHint || 'in-memory.asplat';

    if (typeof source === 'string') {
      sourceName = sourceNameHint || source.split('/').pop() || source;
      const resp = await fetch(source);
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} loading ${source}`);
      }
      arrayBuffer = await resp.arrayBuffer();
    } else if (typeof File !== 'undefined' && source instanceof File) {
      sourceName = source.name;
      arrayBuffer = await source.arrayBuffer();
    } else if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
      arrayBuffer = source;
    } else {
      throw new Error('Unsupported .asplat source');
    }

    const parsed = parseAsplatBuffer(arrayBuffer);

    const prevVisible = this.visible;
    const prevScale = this.splatScale;
    this.dispose();
    this.visible = prevVisible;
    this.splatScale = prevScale;

    this.srcData = parsed;
    this.numGaussians = parsed.numGaussians;
    this.numJoints = parsed.numJoints;

    const N = parsed.numGaussians;
    this.sortDepths = new Float32Array(N);
    this.sortOrder = new Uint32Array(N);
    this.sortedCenters = new Float32Array(N * 3);
    this.sortedScales = new Float32Array(N * 3);
    this.sortedQuats = new Float32Array(N * 4);
    this.sortedColors = new Uint8Array(N * 4);
    this.sortedBoneIndices = new Uint8Array(N * 4);
    this.sortedBoneWeights = new Uint8Array(N * 4);

    // Seed initial order 0..N-1 before first camera sort
    this.sortedCenters.set(parsed.means);
    this.sortedScales.set(parsed.scales);
    this.sortedQuats.set(parsed.quats);
    this.sortedColors.set(parsed.rgba);
    this.sortedBoneIndices.set(parsed.boneIndices);
    this.sortedBoneWeights.set(parsed.boneWeights);

    this.geometry = new THREE.InstancedBufferGeometry();
    const quadPos = new Float32Array([
      -1, -1, 0,
       1, -1, 0,
       1,  1, 0,
      -1,  1, 0,
    ]);
    this.geometry.setAttribute('position', new THREE.BufferAttribute(quadPos, 3));
    this.geometry.setIndex([0, 1, 2, 0, 2, 3]);
    this.geometry.instanceCount = N;

    this.attrCenter = new THREE.InstancedBufferAttribute(this.sortedCenters, 3).setUsage(THREE.DynamicDrawUsage);
    this.attrScale = new THREE.InstancedBufferAttribute(this.sortedScales, 3).setUsage(THREE.DynamicDrawUsage);
    this.attrQuat = new THREE.InstancedBufferAttribute(this.sortedQuats, 4).setUsage(THREE.DynamicDrawUsage);
    this.attrColor = new THREE.InstancedBufferAttribute(this.sortedColors, 4, true).setUsage(THREE.DynamicDrawUsage);
    this.attrBoneIdx = new THREE.InstancedBufferAttribute(this.sortedBoneIndices, 4, false).setUsage(THREE.DynamicDrawUsage);
    this.attrBoneW = new THREE.InstancedBufferAttribute(this.sortedBoneWeights, 4, true).setUsage(THREE.DynamicDrawUsage);

    this.geometry.setAttribute('aCenter', this.attrCenter);
    this.geometry.setAttribute('aScale', this.attrScale);
    this.geometry.setAttribute('aQuat', this.attrQuat);
    this.geometry.setAttribute('aColor', this.attrColor);
    this.geometry.setAttribute('aBoneIdx', this.attrBoneIdx);
    this.geometry.setAttribute('aBoneW', this.attrBoneW);

    for (let i = 0; i < MAX_SKIN_JOINTS; i++) {
      this.skinMatrices[i].identity();
    }

    this.material = new THREE.ShaderMaterial({
      uniforms: {
        uSkinMatrices: { value: this.skinMatrices },
        uViewport: { value: new THREE.Vector2(1280, 720) },
        uSplatScale: { value: this.splatScale },
        uExprBlushTint: { value: new THREE.Vector3(0, 0, 0) },
        uExprSmileGlow: { value: 0.0 },
      },
      vertexShader: SPLAT_VERTEX_SHADER,
      fragmentShader: SPLAT_FRAGMENT_SHADER,
      transparent: true,
      depthTest: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      side: THREE.DoubleSide,
    });

    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.name = 'Astra3DGS_SplatMesh';
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 2;
    this.mesh.visible = this.visible;
    this.mesh.onBeforeRender = (renderer, _scene, camera) => {
      this.#prepareFrame(renderer, camera);
    };

    if (this.scene) {
      this.scene.add(this.mesh);
    }

    this.sortDirty = true;
    this.hasSortedOnce = false;
    this.framesSinceSort = 0;
    this.loaded = true;

    this.meta = {
      name: sourceName,
      byteSize: arrayBuffer.byteLength,
      numGaussians: N,
      numJoints: parsed.numJoints,
      flags: parsed.flags,
      isYup: parsed.isYup,
      loadedAt: new Date().toISOString(),
    };
    return this.meta;
  }

  /**
   * Upload live 32-joint `skinMatrices` and 12-dim expression modulation uniforms.
   */
  updatePose(poseFrame) {
    if (!this.loaded || !poseFrame) return;

    if (poseFrame.skinMatrices) {
      const jointCount = Math.min(MAX_SKIN_JOINTS, Math.floor(poseFrame.skinMatrices.length / 16));
      for (let i = 0; i < jointCount; i++) {
        this.skinMatrices[i].fromArray(poseFrame.skinMatrices, i * 16);
      }
    }

    if (poseFrame.exprVec12 && this.material) {
      const smile = poseFrame.exprVec12[7] || 0;
      const blush = poseFrame.exprVec12[8] || 0;
      this.material.uniforms.uExprBlushTint.value.set(blush * 0.28, -blush * 0.04, blush * 0.04);
      this.material.uniforms.uExprSmileGlow.value = smile;
    }
  }

  render(renderer, _scene, camera) {
    if (!this.loaded || !this.visible) return;
    this.#prepareFrame(renderer, camera);
  }

  setVisible(visible) {
    this.visible = Boolean(visible);
    if (this.mesh) {
      this.mesh.visible = this.visible;
    }
  }

  setPointScale(scale) {
    const numeric = Number(scale);
    if (!Number.isFinite(numeric)) return;
    this.splatScale = THREE.MathUtils.clamp(numeric, 0.1, 4.0);
    if (this.material) {
      this.material.uniforms.uSplatScale.value = this.splatScale;
    }
  }

  getCapabilities() {
    return { supports3DGS: true, supportsSkeletonHelper: false, supportsWireframe: false };
  }

  #prepareFrame(renderer, camera) {
    if (!this.loaded || !this.material || !camera) return;

    const frameId = renderer?.info?.render?.frame ?? -1;
    if (frameId >= 0 && frameId === this._preparedFrameId) return;
    this._preparedFrameId = frameId;

    if (renderer) {
      renderer.getDrawingBufferSize(this._viewportSize);
      this.material.uniforms.uViewport.value.copy(this._viewportSize);
    }

    if (this.numGaussians === 0) return;

    camera.getWorldDirection(this._curCamForward);
    const angleChanged = !this.hasSortedOnce || this._curCamForward.dot(this.lastCamForward) < COS_TWO_DEG;
    const posChanged = !this.hasSortedOnce || camera.position.distanceToSquared(this.lastCamPos) > 1e-4;
    const periodicSmallSort = this.numGaussians <= 10000 && this.framesSinceSort >= 6;

    this.framesSinceSort++;
    if (this.sortDirty || angleChanged || posChanged || periodicSmallSort) {
      this.#sortBackToFront(camera);
      this.lastCamForward.copy(this._curCamForward);
      this.lastCamPos.copy(camera.position);
      this.sortDirty = false;
      this.hasSortedOnce = true;
      this.framesSinceSort = 0;
    }
  }

  /**
   * GC-free 16-bit counting sort in view-space Z (farthest negative Z first, closest last).
   */
  #sortBackToFront(camera) {
    const N = this.numGaussians;
    if (N <= 1 || !this.srcData) return;

    camera.updateMatrixWorld();
    const V = camera.matrixWorldInverse.elements;
    const v2 = V[2];
    const v6 = V[6];
    const v10 = V[10];
    const v14 = V[14];

    // Precompute row 2 of (viewMatrix * skinMatrix[j]) for all 32 joints
    const row2 = this.viewSkinRow2;
    for (let j = 0; j < MAX_SKIN_JOINTS; j++) {
      const S = this.skinMatrices[j].elements;
      const off = j * 4;
      row2[off + 0] = v2 * S[0] + v6 * S[1] + v10 * S[2] + v14 * S[3];
      row2[off + 1] = v2 * S[4] + v6 * S[5] + v10 * S[6] + v14 * S[7];
      row2[off + 2] = v2 * S[8] + v6 * S[9] + v10 * S[10] + v14 * S[11];
      row2[off + 3] = v2 * S[12] + v6 * S[13] + v10 * S[14] + v14 * S[15];
    }

    const srcMeans = this.srcData.means;
    const srcScales = this.srcData.scales;
    const srcQuats = this.srcData.quats;
    const srcRgba = this.srcData.rgba;
    const srcBoneIdx = this.srcData.boneIndices;
    const srcBoneW = this.srcData.boneWeights;
    const depths = this.sortDepths;

    let minZ = Infinity;
    let maxZ = -Infinity;

    for (let i = 0; i < N; i++) {
      const b0 = srcBoneIdx[i * 4];
      const rOff = (b0 < MAX_SKIN_JOINTS ? b0 : 0) * 4;
      const mOff = i * 3;
      const viewZ =
        row2[rOff + 0] * srcMeans[mOff + 0] +
        row2[rOff + 1] * srcMeans[mOff + 1] +
        row2[rOff + 2] * srcMeans[mOff + 2] +
        row2[rOff + 3];
      depths[i] = viewZ;
      if (viewZ < minZ) minZ = viewZ;
      if (viewZ > maxZ) maxZ = viewZ;
    }

    const counts = this.sortCounts;
    counts.fill(0);

    const range = maxZ - minZ;
    const invScale = range > 1e-6 ? 65535.0 / range : 0.0;

    for (let i = 0; i < N; i++) {
      const bucket = Math.min(65535, Math.max(0, ((depths[i] - minZ) * invScale) | 0));
      counts[bucket]++;
    }

    let accum = 0;
    for (let b = 0; b < 65536; b++) {
      const c = counts[b];
      counts[b] = accum;
      accum += c;
    }

    const order = this.sortOrder;
    for (let i = 0; i < N; i++) {
      const bucket = Math.min(65535, Math.max(0, ((depths[i] - minZ) * invScale) | 0));
      order[counts[bucket]++] = i;
    }

    const dstCenters = this.sortedCenters;
    const dstScales = this.sortedScales;
    const dstQuats = this.sortedQuats;
    const dstColors = this.sortedColors;
    const dstBoneIdx = this.sortedBoneIndices;
    const dstBoneW = this.sortedBoneWeights;

    for (let i = 0; i < N; i++) {
      const src = order[i];
      const s3 = src * 3;
      const d3 = i * 3;
      dstCenters[d3 + 0] = srcMeans[s3 + 0];
      dstCenters[d3 + 1] = srcMeans[s3 + 1];
      dstCenters[d3 + 2] = srcMeans[s3 + 2];

      dstScales[d3 + 0] = srcScales[s3 + 0];
      dstScales[d3 + 1] = srcScales[s3 + 1];
      dstScales[d3 + 2] = srcScales[s3 + 2];

      const s4 = src * 4;
      const d4 = i * 4;
      dstQuats[d4 + 0] = srcQuats[s4 + 0];
      dstQuats[d4 + 1] = srcQuats[s4 + 1];
      dstQuats[d4 + 2] = srcQuats[s4 + 2];
      dstQuats[d4 + 3] = srcQuats[s4 + 3];

      dstColors[d4 + 0] = srcRgba[s4 + 0];
      dstColors[d4 + 1] = srcRgba[s4 + 1];
      dstColors[d4 + 2] = srcRgba[s4 + 2];
      dstColors[d4 + 3] = srcRgba[s4 + 3];

      dstBoneIdx[d4 + 0] = srcBoneIdx[s4 + 0];
      dstBoneIdx[d4 + 1] = srcBoneIdx[s4 + 1];
      dstBoneIdx[d4 + 2] = srcBoneIdx[s4 + 2];
      dstBoneIdx[d4 + 3] = srcBoneIdx[s4 + 3];

      dstBoneW[d4 + 0] = srcBoneW[s4 + 0];
      dstBoneW[d4 + 1] = srcBoneW[s4 + 1];
      dstBoneW[d4 + 2] = srcBoneW[s4 + 2];
      dstBoneW[d4 + 3] = srcBoneW[s4 + 3];
    }

    this.attrCenter.needsUpdate = true;
    this.attrScale.needsUpdate = true;
    this.attrQuat.needsUpdate = true;
    this.attrColor.needsUpdate = true;
    this.attrBoneIdx.needsUpdate = true;
    this.attrBoneW.needsUpdate = true;
  }

  dispose() {
    if (this.mesh && this.scene) {
      this.scene.remove(this.mesh);
    }
    if (this.geometry) {
      this.geometry.dispose();
      this.geometry = null;
    }
    if (this.material) {
      this.material.dispose();
      this.material = null;
    }
    this.mesh = null;
    this.srcData = null;
    this.sortDepths = null;
    this.sortOrder = null;
    this.sortedCenters = null;
    this.sortedScales = null;
    this.sortedQuats = null;
    this.sortedColors = null;
    this.sortedBoneIndices = null;
    this.sortedBoneWeights = null;
    this.attrCenter = null;
    this.attrScale = null;
    this.attrQuat = null;
    this.attrColor = null;
    this.attrBoneIdx = null;
    this.attrBoneW = null;
    this.numGaussians = 0;
    this.meta = null;
    this.loaded = false;
  }
}
