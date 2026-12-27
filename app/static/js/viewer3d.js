// WHT-HTO Studio v4.0 — No-Build Three.js CAE Viewport (HyperMesh default, Triad, Clipping, Instanced Playback)
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const PASTELJET_STOPS = [
  [0.00, 0x5b, 0x7c, 0xfa],
  [0.18, 0x67, 0xb7, 0xe8],
  [0.35, 0x7a, 0xdb, 0xc4],
  [0.52, 0xb2, 0xe8, 0x9b],
  [0.68, 0xf8, 0xe5, 0x8c],
  [0.84, 0xf6, 0xad, 0x70],
  [1.00, 0xe8, 0x6a, 0x6a],
];

export function pasteljetColor(t, targetColor = new THREE.Color()) {
  const c = Math.max(0, Math.min(1, t));
  for (let i = 0; i < PASTELJET_STOPS.length - 1; i++) {
    const a = PASTELJET_STOPS[i];
    const b = PASTELJET_STOPS[i + 1];
    if (c >= a[0] && c <= b[0]) {
      const u = (c - a[0]) / Math.max(b[0] - a[0], 1e-9);
      return targetColor.setRGB(
        (a[1] + (b[1] - a[1]) * u) / 255,
        (a[2] + (b[2] - a[2]) * u) / 255,
        (a[3] + (b[3] - a[3]) * u) / 255,
      );
    }
  }
  return targetColor.setRGB(0xe8 / 255, 0x6a / 255, 0x6a / 255);
}

export function decodeUint8Base64(b64) {
  if (!b64) return null;
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export class CAEViewer3D {
  constructor(container, triadCanvas) {
    this.container = container;
    this.triadCanvas = triadCanvas;
    this.triadCtx = triadCanvas ? triadCanvas.getContext("2d") : null;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b1220);

    const w = Math.max(container.clientWidth, 1);
    const h = Math.max(container.clientHeight, 1);
    this.perspCam = new THREE.PerspectiveCamera(42, w / h, 1, 10000);
    this.perspCam.up.set(0, 0, 1);
    this.perspCam.position.set(420, -340, 260);

    this.orthoHalf = 260;
    this.orthoCam = new THREE.OrthographicCamera(
      (-this.orthoHalf * w) / h, (this.orthoHalf * w) / h,
      this.orthoHalf, -this.orthoHalf,
      -5000, 10000,
    );
    this.orthoCam.up.set(0, 0, 1);
    this.orthoCam.position.copy(this.perspCam.position);

    this.projection = "persp";
    this.camera = this.perspCam;

    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    container.appendChild(this.renderer.domElement);

    // Prevent browser context menu on right-button pan in HyperMesh preset.
    this.renderer.domElement.addEventListener("contextmenu", (e) => e.preventDefault());
    this.renderer.domElement.addEventListener("pointerdown", (e) => {
      if (this.selectionMode) this._pickDown = { x: e.clientX, y: e.clientY };
    });
    this.renderer.domElement.addEventListener("pointerup", (e) => {
      if (!this.selectionMode || !this._pickDown || !this.onElementPick) return;
      const dx = e.clientX - this._pickDown.x;
      const dy = e.clientY - this._pickDown.y;
      this._pickDown = null;
      if (dx * dx + dy * dy > 36) return;
      const elemIdx = this.pickElementAt(e.clientX, e.clientY);
      if (elemIdx != null) this.onElementPick(elemIdx);
    });

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = false;
    this.controls.screenSpacePanning = true;
    this.setMousePreset("hypermesh");

    // 3-point Precision CAE Studio lighting
    this.ambient = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.72);
    this.scene.add(this.ambient);
    this.dl1 = new THREE.DirectionalLight(0xffffff, 0.92);
    this.dl1.position.set(380, -460, 560);
    this.scene.add(this.dl1);
    this.dl2 = new THREE.DirectionalLight(0x7dd3fc, 0.42);
    this.dl2.position.set(-380, 380, -240);
    this.scene.add(this.dl2);
    this.dlRim = new THREE.DirectionalLight(0xc4b5fd, 0.24);
    this.dlRim.position.set(0, 420, 320);
    this.scene.add(this.dlRim);

    this.originAxes = new THREE.AxesHelper(110);
    this.scene.add(this.originAxes);

    this.floorGrid = new THREE.GridHelper(600, 12, 0x334155, 0x1e293b);
    this.floorGrid.rotation.x = Math.PI / 2;
    this.floorGrid.position.set(200, 0, -60);
    this.floorGrid.visible = false;
    this.scene.add(this.floorGrid);

    this.voxelMesh = null;
    this.voxelCap = 0;
    this.voxelSizeKey = "";
    this.ghostMesh = null;
    this.edgeLines = null;
    this.bboxWire = null;
    this.selectionMesh = null;
    this.selectionMode = false;
    this.onElementPick = null;
    this._lastVisible = [];
    this._lastVoxelById = new Map();
    this._voxelByIdAll = new Map();
    this._selectedElements = new Set();
    this._pickDown = null;
    this.raycaster = new THREE.Raycaster();
    this._ndc = new THREE.Vector2();
    this.arrowGroup = new THREE.Group();
    this.spiderGroup = new THREE.Group();
    this.spcGroup = new THREE.Group();
    this.surfaceGroup = new THREE.Group();
    this.cadOverlayGroup = new THREE.Group();
    this.undeformedGroup = new THREE.Group();
    this.scene.add(this.arrowGroup);
    this.scene.add(this.spiderGroup);
    this.scene.add(this.spcGroup);
    this.scene.add(this.surfaceGroup);
    this.scene.add(this.cadOverlayGroup);
    this.scene.add(this.undeformedGroup);

    this.bbox = [400, 80, 100];
    this.voxelSize = [20, 20, 20];
    this.theme = "dark";
    this._dirty = true;
    this._rafScheduled = false;

    this._dummy = new THREE.Object3D();
    this._tmpColor = new THREE.Color();

    this.controls.addEventListener("change", () => this.requestRender());
    this._onResize = () => this.resize();
    window.addEventListener("resize", this._onResize);
    if (window.ResizeObserver) {
      this._ro = new ResizeObserver(() => this.resize());
      this._ro.observe(container);
    }
    this.requestRender();
  }

  setSelectionMode(enabled) {
    this.selectionMode = Boolean(enabled);
    this.controls.enabled = !this.selectionMode;
    if (!this.selectionMode) this._pickDown = null;
    this.requestRender();
    return this.selectionMode;
  }

  setGridVisible(visible) {
    if (!this.floorGrid) return;
    this.floorGrid.visible = Boolean(visible);
    if (this.floorGrid.visible && this.bbox) {
      const [lx, , lz] = this.bbox;
      this.floorGrid.position.set(lx * 0.5, 0, -lz * 0.52);
    }
    this.requestRender();
  }

  capturePngDataUrl() {
    this.renderer.render(this.scene, this.camera);
    return this.renderer.domElement.toDataURL("image/png");
  }

  pickElementAt(clientX, clientY) {
    if (!this.voxelMesh || !this.voxelMesh.visible || this._lastVisible.length === 0) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    this._ndc.set(
      ((clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1,
      -((clientY - rect.top) / Math.max(rect.height, 1)) * 2 + 1,
    );
    this.raycaster.setFromCamera(this._ndc, this.camera);
    const hits = this.raycaster.intersectObject(this.voxelMesh, false);
    if (!hits.length || hits[0].instanceId == null) return null;
    const v = this._lastVisible[hits[0].instanceId];
    if (!v) return null;
    return v.elem_idx ?? v.elemIdx ?? null;
  }

  setSelectedElements(elemIndices) {
    this._selectedElements = new Set((elemIndices || []).map((n) => parseInt(n, 10)));
    this._renderSelectionOverlay();
  }

  getSelectedElements() {
    return [...this._selectedElements];
  }

  _renderSelectionOverlay() {
    if (this.selectionMesh) {
      this.scene.remove(this.selectionMesh);
      this.selectionMesh.geometry.dispose();
      this.selectionMesh.material.dispose();
      this.selectionMesh.dispose();
      this.selectionMesh = null;
    }
    const ids = [...this._selectedElements].filter((id) => this._voxelByIdAll.has(id) || this._lastVoxelById.has(id));
    if (ids.length === 0) {
      this.requestRender();
      return;
    }
    const geo = new THREE.BoxGeometry(
      this.voxelSize[0] * 1.03, this.voxelSize[1] * 1.03, this.voxelSize[2] * 1.03,
    );
    const mat = new THREE.MeshBasicMaterial({
      color: 0xec4899,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    this.selectionMesh = new THREE.InstancedMesh(geo, mat, ids.length);
    ids.forEach((id, k) => {
      const v = this._voxelByIdAll.get(id) || this._lastVoxelById.get(id);
      this._dummy.position.set(v.x, v.y, v.z);
      this._dummy.updateMatrix();
      this.selectionMesh.setMatrixAt(k, this._dummy.matrix);
    });
    this.selectionMesh.instanceMatrix.needsUpdate = true;
    this.scene.add(this.selectionMesh);
    this.requestRender();
  }

  setMousePreset(preset) {
    this.mousePreset = preset;
    if (preset === "hypermesh") {
      this.controls.mouseButtons = {
        LEFT: null,
        MIDDLE: THREE.MOUSE.ROTATE,
        RIGHT: THREE.MOUSE.PAN,
      };
    } else if (preset === "ansys") {
      this.controls.mouseButtons = {
        LEFT: THREE.MOUSE.ROTATE,
        MIDDLE: THREE.MOUSE.ROTATE,
        RIGHT: THREE.MOUSE.PAN,
      };
    } else {
      this.controls.mouseButtons = {
        LEFT: THREE.MOUSE.ROTATE,
        MIDDLE: THREE.MOUSE.DOLLY,
        RIGHT: THREE.MOUSE.PAN,
      };
    }
  }

  setTheme(theme) {
    this.theme = theme;
    if (theme === "light") {
      this.scene.background = new THREE.Color(0xeef2f7);
      this.ambient.intensity = 0.72;
      this.dl2.color.setHex(0x94a3b8);
    } else {
      this.scene.background = new THREE.Color(0x0b1220);
      this.ambient.intensity = 0.58;
      this.dl2.color.setHex(0x60a5fa);
    }
    if (this.bboxWire) {
      this.bboxWire.material.color.setHex(theme === "light" ? 0x64748b : 0x475569);
    }
    this.requestRender();
  }

  toggleProjection(mode = null) {
    const next = mode || (this.projection === "persp" ? "ortho" : "persp");
    if (next === this.projection) return this.projection;

    const target = this.controls.target.clone();
    const pos = this.camera.position.clone();
    const up = this.camera.up.clone();
    const dist = Math.max(pos.distanceTo(target), 10);

    if (next === "ortho") {
      const fovRad = THREE.MathUtils.degToRad(this.perspCam.fov);
      this.orthoHalf = dist * Math.tan(fovRad * 0.5);
      const aspect = Math.max(this.container.clientWidth, 1) / Math.max(this.container.clientHeight, 1);
      this.orthoCam.left = -this.orthoHalf * aspect;
      this.orthoCam.right = this.orthoHalf * aspect;
      this.orthoCam.top = this.orthoHalf;
      this.orthoCam.bottom = -this.orthoHalf;
      this.orthoCam.zoom = 1;
      this.orthoCam.updateProjectionMatrix();
      this.camera = this.orthoCam;
    } else {
      this.camera = this.perspCam;
    }

    this.camera.position.copy(pos);
    this.camera.up.copy(up);
    this.camera.lookAt(target);
    this.controls.object = this.camera;
    this.controls.target.copy(target);
    this.controls.update();
    this.projection = next;
    this.requestRender();
    return this.projection;
  }

  setStandardView(viewName) {
    const [Lx, Ly, Lz] = this.bbox;
    const cx = Lx * 0.5, cy = 0, cz = 0;
    const span = Math.max(Lx, Ly, Lz, 80);
    const dist = span * 1.45;
    this.controls.target.set(cx, cy, cz);

    if (viewName === "xy") {
      this.camera.up.set(0, 1, 0);
      this.camera.position.set(cx, cy, cz + dist);
    } else if (viewName === "yz") {
      this.camera.up.set(0, 0, 1);
      this.camera.position.set(cx + dist, cy, cz);
    } else if (viewName === "zx") {
      this.camera.up.set(0, 0, 1);
      this.camera.position.set(cx, cy - dist, cz);
    } else {
      this.camera.up.set(0, 0, 1);
      this.camera.position.set(cx + span * 0.85, cy - span * 1.15, cz + span * 0.72);
    }
    if (this.projection === "ortho") {
      const aspect = Math.max(this.container.clientWidth, 1) / Math.max(this.container.clientHeight, 1);
      this.orthoHalf = span * 0.68;
      this.orthoCam.left = -this.orthoHalf * aspect;
      this.orthoCam.right = this.orthoHalf * aspect;
      this.orthoCam.top = this.orthoHalf;
      this.orthoCam.bottom = -this.orthoHalf;
      this.orthoCam.zoom = 1;
      this.orthoCam.updateProjectionMatrix();
    }
    this.controls.update();
    this.requestRender();
  }

  fitToView(bbox = null) {
    if (bbox) this.bbox = bbox;
    this.setStandardView("iso");
  }

  resize() {
    const w = Math.max(this.container.clientWidth, 1);
    const h = Math.max(this.container.clientHeight, 1);
    const aspect = w / h;
    this.perspCam.aspect = aspect;
    this.perspCam.updateProjectionMatrix();
    this.orthoCam.left = -this.orthoHalf * aspect;
    this.orthoCam.right = this.orthoHalf * aspect;
    this.orthoCam.top = this.orthoHalf;
    this.orthoCam.bottom = -this.orthoHalf;
    this.orthoCam.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.requestRender();
  }

  requestRender() {
    this._dirty = true;
    if (this._rafScheduled) return;
    this._rafScheduled = true;
    requestAnimationFrame(() => {
      this._rafScheduled = false;
      if (!this._dirty) return;
      this._dirty = false;
      this.renderer.render(this.scene, this.camera);
      this._drawTriad();
    });
  }

  _drawTriad() {
    if (!this.triadCtx || !this.triadCanvas) return;
    const ctx = this.triadCtx;
    const w = this.triadCanvas.width;
    const h = this.triadCanvas.height;
    ctx.clearRect(0, 0, w, h);

    const cx = w * 0.5;
    const cy = h * 0.52;
    const len = 34;

    const invQ = this.camera.quaternion.clone().invert();
    const axes = [
      { vec: new THREE.Vector3(1, 0, 0), label: "X", color: "#ef4444" },
      { vec: new THREE.Vector3(0, 1, 0), label: "Y", color: "#22c55e" },
      { vec: new THREE.Vector3(0, 0, 1), label: "Z", color: "#3b82f6" },
    ].map((a) => {
      const p = a.vec.clone().applyQuaternion(invQ);
      return { ...a, px: p.x, py: p.y, pz: p.z };
    });

    // Draw back-to-front by view Z.
    axes.sort((a, b) => a.pz - b.pz);

    // Subtle circular plate
    ctx.beginPath();
    ctx.arc(cx, cy, 46, 0, Math.PI * 2);
    ctx.fillStyle = this.theme === "light" ? "rgba(255,255,255,0.68)" : "rgba(15,23,42,0.58)";
    ctx.fill();
    ctx.strokeStyle = this.theme === "light" ? "rgba(100,116,139,0.4)" : "rgba(100,116,139,0.35)";
    ctx.lineWidth = 1;
    ctx.stroke();

    axes.forEach((a) => {
      const ex = cx + a.px * len;
      const ey = cy - a.py * len;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ex, ey);
      ctx.strokeStyle = a.color;
      ctx.lineWidth = 2.6;
      ctx.stroke();

      // Arrow tip circle
      ctx.beginPath();
      ctx.arc(ex, ey, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = a.color;
      ctx.fill();

      // Label
      const lx = cx + a.px * (len + 12);
      const ly = cy - a.py * (len + 12);
      ctx.font = "bold 11px Segoe UI, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = a.color;
      ctx.fillText(a.label, lx, ly);
    });

    ctx.beginPath();
    ctx.arc(cx, cy, 3, 0, Math.PI * 2);
    ctx.fillStyle = this.theme === "light" ? "#334155" : "#e2e8f0";
    ctx.fill();
  }

  _clearGroup(grp) {
    while (grp.children.length > 0) {
      const ch = grp.children[0];
      grp.remove(ch);
      ch.traverse?.((obj) => {
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
          else obj.material.dispose();
        }
      });
    }
  }

  _ensureVoxelMesh(count, voxelSize) {
    const sizeKey = voxelSize.map((v) => v.toFixed(3)).join(",");
    if (this.voxelMesh && this.voxelCap >= count && this.voxelSizeKey === sizeKey) {
      return;
    }
    if (this.voxelMesh) {
      this.scene.remove(this.voxelMesh);
      this.voxelMesh.geometry.dispose();
      this.voxelMesh.material.dispose();
      this.voxelMesh.dispose();
      this.voxelMesh = null;
    }
    if (count <= 0) return;
    const cap = Math.max(count, Math.ceil(count * 1.15));
    const geo = new THREE.BoxGeometry(voxelSize[0] * 0.965, voxelSize[1] * 0.965, voxelSize[2] * 0.965);
    const mat = new THREE.MeshStandardMaterial({ roughness: 0.42, metalness: 0.14 });
    this.voxelMesh = new THREE.InstancedMesh(geo, mat, cap);
    this.voxelMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.voxelCap = cap;
    this.voxelSizeKey = sizeKey;
    this.scene.add(this.voxelMesh);
  }

  renderVoxels({
    voxels,
    bbox,
    voxelSize,
    isPreview = false,
    fieldMode = "strain_energy",
    rhoCut = 0.45,
    clip = { x: 1, y: 1, z: 1, flipX: false, flipY: false, flipZ: false },
    showBBox = true,
    showGhost = false,
    showEdges = true,
    deformScale = 0.0,
    showUndeformed = false,
  }) {
    this.bbox = bbox;
    this.voxelSize = voxelSize;
    this._clearGroup(this.surfaceGroup);
    this._clearGroup(this.undeformedGroup);

    const [Lx, Ly, Lz] = bbox;
    const xThresh = clip.flipX ? Lx * (1 - clip.x) : Lx * clip.x;
    const yThresh = clip.flipY ? (-0.5 * Ly + Ly * (1 - clip.y)) : (-0.5 * Ly + Ly * clip.y);
    const zThresh = clip.flipZ ? (-0.5 * Lz + Lz * (1 - clip.z)) : (-0.5 * Lz + Lz * clip.z);

    const visible = [];
    for (let i = 0; i < voxels.length; i++) {
      const v = voxels[i];
      if (!isPreview && (v.rho ?? 1.0) < rhoCut) continue;
      if (clip.flipX ? v.x < xThresh - 1e-6 : v.x > xThresh + 1e-6) continue;
      if (clip.flipY ? v.y < yThresh - 1e-6 : v.y > yThresh + 1e-6) continue;
      if (clip.flipZ ? v.z < zThresh - 1e-6 : v.z > zThresh + 1e-6) continue;
      visible.push(v);
    }

    this._lastVisible = visible;
    this._lastVoxelById = new Map();
    for (const v of visible) {
      const id = v.elem_idx ?? v.elemIdx;
      if (id != null) this._lastVoxelById.set(parseInt(id, 10), v);
    }
    this._voxelByIdAll = new Map();
    for (const v of voxels) {
      const id = v.elem_idx ?? v.elemIdx;
      if (id != null) this._voxelByIdAll.set(parseInt(id, 10), v);
    }
    const hasDisp = !isPreview && deformScale > 0 && visible.some((v) => v.ux != null);
    this._ensureVoxelMesh(visible.length, voxelSize);
    if (this.voxelMesh) {
      this.voxelMesh.count = visible.length;
      for (let i = 0; i < visible.length; i++) {
        const v = visible[i];
        const px = hasDisp ? (v.x + deformScale * (v.ux || 0)) : v.x;
        const py = hasDisp ? (v.y + deformScale * (v.uy || 0)) : v.y;
        const pz = hasDisp ? (v.z + deformScale * (v.uz || 0)) : v.z;
        this._dummy.position.set(px, py, pz);
        this._dummy.updateMatrix();
        this.voxelMesh.setMatrixAt(i, this._dummy.matrix);
        if (fieldMode === "regions") {
          const reg = v.region || v.role || "design";
          const hex = reg === "load" ? 0xef4444
            : reg === "bc" ? 0x06b6d4
            : reg === "cut_cell" ? 0xa855f7
            : reg === "non_design" ? 0xf59e0b
            : 0x60a5fa;
          this._tmpColor.setHex(hex);
        } else if (isPreview) {
          this._tmpColor.setHex(v.role === "non_design" ? 0xf59e0b : (v.is_cut_cell ? 0x38bdf8 : 0x60a5fa));
        } else if (fieldMode === "density") {
          pasteljetColor(v.rho ?? 1.0, this._tmpColor);
        } else if (fieldMode === "von_mises") {
          pasteljetColor(v.vm_norm ?? v.val ?? 0.5, this._tmpColor);
        } else if (fieldMode === "disp_mag") {
          pasteljetColor(v.disp_norm ?? v.val ?? 0.5, this._tmpColor);
        } else {
          pasteljetColor(v.val ?? 0.5, this._tmpColor);
        }
        this.voxelMesh.setColorAt(i, this._tmpColor);
      }
      this.voxelMesh.instanceMatrix.needsUpdate = true;
      if (this.voxelMesh.instanceColor) this.voxelMesh.instanceColor.needsUpdate = true;
      this.voxelMesh.visible = visible.length > 0;
    }

    // Optional voxel edges (single LineSegments draw; capped at the 20,000-voxel interactive limit).
    if (this.edgeLines) {
      this.scene.remove(this.edgeLines);
      this.edgeLines.geometry.dispose();
      this.edgeLines.material.dispose();
      this.edgeLines = null;
    }
    if (showEdges && visible.length > 0 && visible.length <= 20000) {
      const [dx, dy, dz] = [voxelSize[0] * 0.968, voxelSize[1] * 0.968, voxelSize[2] * 0.968];
      const hx = dx * 0.5, hy = dy * 0.5, hz = dz * 0.5;
      const boxEdges = [
        [-hx, -hy, -hz, hx, -hy, -hz], [hx, -hy, -hz, hx, hy, -hz], [hx, hy, -hz, -hx, hy, -hz], [-hx, hy, -hz, -hx, -hy, -hz],
        [-hx, -hy, hz, hx, -hy, hz], [hx, -hy, hz, hx, hy, hz], [hx, hy, hz, -hx, hy, hz], [-hx, hy, hz, -hx, -hy, hz],
        [-hx, -hy, -hz, -hx, -hy, hz], [hx, -hy, -hz, hx, -hy, hz], [hx, hy, -hz, hx, hy, hz], [-hx, hy, -hz, -hx, hy, hz],
      ];
      const pos = new Float32Array(visible.length * 12 * 6);
      let p = 0;
      for (let i = 0; i < visible.length; i++) {
        const v = visible[i];
        const x = hasDisp ? (v.x + deformScale * (v.ux || 0)) : v.x;
        const y = hasDisp ? (v.y + deformScale * (v.uy || 0)) : v.y;
        const z = hasDisp ? (v.z + deformScale * (v.uz || 0)) : v.z;
        for (let e = 0; e < 12; e++) {
          const seg = boxEdges[e];
          pos[p++] = x + seg[0]; pos[p++] = y + seg[1]; pos[p++] = z + seg[2];
          pos[p++] = x + seg[3]; pos[p++] = y + seg[4]; pos[p++] = z + seg[5];
        }
      }
      const lgeo = new THREE.BufferGeometry();
      lgeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      const lmat = new THREE.LineBasicMaterial({ color: this.theme === "light" ? 0x334155 : 0x0f172a, transparent: true, opacity: 0.32 });
      this.edgeLines = new THREE.LineSegments(lgeo, lmat);
      this.scene.add(this.edgeLines);
    }

    // Optional undeformed reference ghost when deformation scaling is active.
    if (hasDisp && showUndeformed && visible.length > 0 && visible.length <= 12000) {
      const uGeo = new THREE.BoxGeometry(voxelSize[0] * 0.99, voxelSize[1] * 0.99, voxelSize[2] * 0.99);
      const uMat = new THREE.MeshBasicMaterial({
        color: 0x94a3b8,
        transparent: true,
        opacity: 0.14,
        depthWrite: false,
      });
      const uMesh = new THREE.InstancedMesh(uGeo, uMat, visible.length);
      for (let i = 0; i < visible.length; i++) {
        this._dummy.position.set(visible[i].x, visible[i].y, visible[i].z);
        this._dummy.updateMatrix();
        uMesh.setMatrixAt(i, this._dummy.matrix);
      }
      uMesh.instanceMatrix.needsUpdate = true;
      this.undeformedGroup.add(uMesh);
    }

    // Optional translucent design-domain ghost.
    if (this.ghostMesh) {
      this.scene.remove(this.ghostMesh);
      this.ghostMesh.geometry.dispose();
      this.ghostMesh.material.dispose();
      this.ghostMesh.dispose();
      this.ghostMesh = null;
    }
    if (showGhost && !isPreview && voxels.length > 0 && voxels.length <= 12000) {
      const geo = new THREE.BoxGeometry(voxelSize[0] * 0.99, voxelSize[1] * 0.99, voxelSize[2] * 0.99);
      const mat = new THREE.MeshBasicMaterial({
        color: this.theme === "light" ? 0x64748b : 0x94a3b8,
        transparent: true,
        opacity: 0.08,
        depthWrite: false,
      });
      this.ghostMesh = new THREE.InstancedMesh(geo, mat, voxels.length);
      for (let i = 0; i < voxels.length; i++) {
        this._dummy.position.set(voxels[i].x, voxels[i].y, voxels[i].z);
        this._dummy.updateMatrix();
        this.ghostMesh.setMatrixAt(i, this._dummy.matrix);
      }
      this.ghostMesh.instanceMatrix.needsUpdate = true;
      this.scene.add(this.ghostMesh);
    }

    // Bounding box wireframe.
    if (this.bboxWire) {
      this.scene.remove(this.bboxWire);
      this.bboxWire.geometry.dispose();
      this.bboxWire.material.dispose();
      this.bboxWire = null;
    }
    if (showBBox) {
      const tmpBox = new THREE.BoxGeometry(Lx, Ly, Lz);
      const bgeo = new THREE.EdgesGeometry(tmpBox);
      tmpBox.dispose();
      const bmat = new THREE.LineBasicMaterial({ color: this.theme === "light" ? 0x64748b : 0x475569 });
      this.bboxWire = new THREE.LineSegments(bgeo, bmat);
      this.bboxWire.position.set(Lx * 0.5, 0, 0);
      this.scene.add(this.bboxWire);
    }

    this.originAxes.scale.setScalar(Math.max(0.5, Math.min(Lx, Ly, Lz) / 80));
    this._renderSelectionOverlay();
    this.requestRender();
    return visible.length;
  }

  renderSurfaceMesh({
    surfaceMesh,
    bbox,
    isPreview = false,
    fieldMode = "von_mises",
    clip = { x: 1, y: 1, z: 1, flipX: false, flipY: false, flipZ: false },
    showBBox = true,
    showEdges = true,
    deformScale = 0.0,
    showUndeformed = false,
  }) {
    if (this.voxelMesh) this.voxelMesh.visible = false;
    if (this.edgeLines) {
      this.scene.remove(this.edgeLines);
      this.edgeLines.geometry.dispose();
      this.edgeLines.material.dispose();
      this.edgeLines = null;
    }
    if (this.ghostMesh) {
      this.scene.remove(this.ghostMesh);
      this.ghostMesh.geometry.dispose();
      this.ghostMesh.material.dispose();
      this.ghostMesh.dispose();
      this.ghostMesh = null;
    }
    if (this.selectionMesh) {
      this.scene.remove(this.selectionMesh);
      this.selectionMesh.geometry.dispose();
      this.selectionMesh.material.dispose();
      this.selectionMesh.dispose();
      this.selectionMesh = null;
    }
    this._clearGroup(this.surfaceGroup);
    this._clearGroup(this.undeformedGroup);
    if (!surfaceMesh || !surfaceMesh.vertices || !surfaceMesh.faces) {
      this.requestRender();
      return 0;
    }

    this.bbox = bbox;
    const [Lx, Ly, Lz] = bbox;
    const verts = surfaceMesh.vertices;
    const faces = surfaceMesh.faces;
    const roles = surfaceMesh.face_roles || [];
    const vmArr = surfaceMesh.face_vm_norm || null;
    const dispArr = surfaceMesh.face_disp_norm || null;
    const valArr = surfaceMesh.face_val_norm || null;
    const nd = surfaceMesh.node_disp || null;
    const hasDisp = !isPreview && deformScale > 0 && Array.isArray(nd) && nd.length === verts.length;

    // Derive world-space bounds for accurate clipping regardless of origin offset.
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (let i = 0; i < verts.length; i += 3) {
      const vx = verts[i], vy = verts[i + 1], vz = verts[i + 2];
      if (vx < minX) minX = vx; if (vx > maxX) maxX = vx;
      if (vy < minY) minY = vy; if (vy > maxY) maxY = vy;
      if (vz < minZ) minZ = vz; if (vz > maxZ) maxZ = vz;
    }
    const sx = Math.max(maxX - minX, 1e-6);
    const sy = Math.max(maxY - minY, 1e-6);
    const sz = Math.max(maxZ - minZ, 1e-6);
    const xThresh = clip.flipX ? minX + sx * (1 - clip.x) : minX + sx * clip.x;
    const yThresh = clip.flipY ? minY + sy * (1 - clip.y) : minY + sy * clip.y;
    const zThresh = clip.flipZ ? minZ + sz * (1 - clip.z) : minZ + sz * clip.z;

    const nFaces = Math.floor(faces.length / 3);
    const posList = [];
    const origPosList = hasDisp && showUndeformed ? [] : null;
    const colList = [];
    let visCount = 0;
    for (let t = 0; t < nFaces; t++) {
      const i0 = faces[3 * t] * 3;
      const i1 = faces[3 * t + 1] * 3;
      const i2 = faces[3 * t + 2] * 3;
      const cx = (verts[i0] + verts[i1] + verts[i2]) / 3;
      const cy = (verts[i0 + 1] + verts[i1 + 1] + verts[i2 + 1]) / 3;
      const cz = (verts[i0 + 2] + verts[i1 + 2] + verts[i2 + 2]) / 3;
      if (clip.flipX ? cx < xThresh - 1e-6 : cx > xThresh + 1e-6) continue;
      if (clip.flipY ? cy < yThresh - 1e-6 : cy > yThresh + 1e-6) continue;
      if (clip.flipZ ? cz < zThresh - 1e-6 : cz > zThresh + 1e-6) continue;

      if (origPosList) {
        origPosList.push(
          verts[i0], verts[i0 + 1], verts[i0 + 2],
          verts[i1], verts[i1 + 1], verts[i1 + 2],
          verts[i2], verts[i2 + 1], verts[i2 + 2],
        );
      }
      if (hasDisp) {
        posList.push(
          verts[i0] + deformScale * nd[i0], verts[i0 + 1] + deformScale * nd[i0 + 1], verts[i0 + 2] + deformScale * nd[i0 + 2],
          verts[i1] + deformScale * nd[i1], verts[i1 + 1] + deformScale * nd[i1 + 1], verts[i1 + 2] + deformScale * nd[i1 + 2],
          verts[i2] + deformScale * nd[i2], verts[i2 + 1] + deformScale * nd[i2 + 1], verts[i2 + 2] + deformScale * nd[i2 + 2],
        );
      } else {
        posList.push(
          verts[i0], verts[i0 + 1], verts[i0 + 2],
          verts[i1], verts[i1 + 1], verts[i1 + 2],
          verts[i2], verts[i2 + 1], verts[i2 + 2],
        );
      }
      if (fieldMode === "regions") {
        const r = roles[t] || 0;
        this._tmpColor.setHex(r === 3 ? 0xef4444 : (r === 2 ? 0x06b6d4 : 0x60a5fa));
      } else if (isPreview) {
        const r = roles[t] || 0;
        this._tmpColor.setHex(r === 3 ? 0xef4444 : (r === 2 ? 0x06b6d4 : 0x38bdf8));
      } else if (fieldMode === "von_mises" && vmArr) {
        pasteljetColor(vmArr[t] ?? 0.5, this._tmpColor);
      } else if (fieldMode === "disp_mag" && dispArr) {
        pasteljetColor(dispArr[t] ?? 0.5, this._tmpColor);
      } else {
        pasteljetColor((valArr ? valArr[t] : 0.5) ?? 0.5, this._tmpColor);
      }
      for (let k = 0; k < 3; k++) {
        colList.push(this._tmpColor.r, this._tmpColor.g, this._tmpColor.b);
      }
      visCount++;
    }

    if (visCount > 0) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Float32BufferAttribute(posList, 3));
      geo.setAttribute("color", new THREE.Float32BufferAttribute(colList, 3));
      geo.computeVertexNormals();
      const mat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.40,
        metalness: 0.12,
        side: THREE.DoubleSide,
      });
      this.surfaceGroup.add(new THREE.Mesh(geo, mat));

      if (showEdges) {
        const wGeo = new THREE.WireframeGeometry(geo);
        const wMat = new THREE.LineBasicMaterial({
          color: this.theme === "light" ? 0x334155 : 0x0f172a,
          transparent: true,
          opacity: 0.28,
        });
        this.surfaceGroup.add(new THREE.LineSegments(wGeo, wMat));
      }

      if (origPosList && origPosList.length > 0) {
        const uGeo = new THREE.BufferGeometry();
        uGeo.setAttribute("position", new THREE.Float32BufferAttribute(origPosList, 3));
        uGeo.computeVertexNormals();
        const uMat = new THREE.MeshBasicMaterial({
          color: 0x94a3b8,
          transparent: true,
          opacity: 0.12,
          depthWrite: false,
          side: THREE.DoubleSide,
        });
        this.undeformedGroup.add(new THREE.Mesh(uGeo, uMat));
        const uEdgeGeo = new THREE.EdgesGeometry(uGeo, 25);
        const uEdgeMat = new THREE.LineBasicMaterial({
          color: 0x94a3b8,
          transparent: true,
          opacity: 0.45,
        });
        this.undeformedGroup.add(new THREE.LineSegments(uEdgeGeo, uEdgeMat));
      }
    }

    if (this.bboxWire) {
      this.scene.remove(this.bboxWire);
      this.bboxWire.geometry.dispose();
      this.bboxWire.material.dispose();
      this.bboxWire = null;
    }
    if (showBBox) {
      const tmpBox = new THREE.BoxGeometry(sx, sy, sz);
      const bgeo = new THREE.EdgesGeometry(tmpBox);
      tmpBox.dispose();
      const bmat = new THREE.LineBasicMaterial({ color: this.theme === "light" ? 0x64748b : 0x475569 });
      this.bboxWire = new THREE.LineSegments(bgeo, bmat);
      this.bboxWire.position.set(0.5 * (minX + maxX), 0.5 * (minY + maxY), 0.5 * (minZ + maxZ));
      this.scene.add(this.bboxWire);
    }

    this.originAxes.scale.setScalar(Math.max(0.5, Math.min(Lx, Ly, Lz) / 80));
    this.requestRender();
    return visCount;
  }

  renderCadOverlay(cadOverlay, visible = true) {
    this._clearGroup(this.cadOverlayGroup);
    if (!cadOverlay || !visible || !cadOverlay.vertices || !cadOverlay.faces) {
      this.requestRender();
      return;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(cadOverlay.vertices, 3));
    geo.setIndex(cadOverlay.faces);
    geo.computeVertexNormals();
    const mat = new THREE.MeshPhongMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.14,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.cadOverlayGroup.add(new THREE.Mesh(geo, mat));
    const edgeGeo = new THREE.EdgesGeometry(geo, 22);
    const edgeMat = new THREE.LineBasicMaterial({
      color: 0x7dd3fc,
      transparent: true,
      opacity: 0.72,
    });
    this.cadOverlayGroup.add(new THREE.LineSegments(edgeGeo, edgeMat));
    this.requestRender();
  }

  renderSpcCones(points, scaleHint = 10) {
    this._clearGroup(this.spcGroup);
    if (!points || points.length === 0) {
      this.requestRender();
      return;
    }
    const r = Math.max(2.6, scaleHint * 0.24);
    const h = r * 2.2;
    const mat = new THREE.MeshStandardMaterial({ color: 0x22c55e, roughness: 0.4 });
    // Stride if dense so view stays crisp.
    const stride = Math.max(1, Math.floor(points.length / 28));
    for (let i = 0; i < points.length; i += stride) {
      const pt = points[i];
      const cone = new THREE.Mesh(new THREE.ConeGeometry(r, h, 8), mat.clone());
      cone.rotation.z = -Math.PI * 0.5;
      cone.position.set(pt[0] - h * 0.55, pt[1], pt[2]);
      this.spcGroup.add(cone);
    }
    mat.dispose();
    this.requestRender();
  }

  renderLoadArrows(arrowsList, activeIdx = 0, showAll = false, opts = {}) {
    this._clearGroup(this.arrowGroup);
    if (!arrowsList || arrowsList.length === 0) {
      this.requestRender();
      return;
    }
    const span = Math.max(...this.bbox, 100);
    const baseArrowLen = Math.max(45, span * 0.24);
    const maxForce = Math.max(...arrowsList.map((a) => new THREE.Vector3(...(a.force || [0, 0, 0])).length()), 0);
    const maxMoment = Math.max(...arrowsList.map((a) => new THREE.Vector3(...(a.moment || [0, 0, 0])).length()), 0);
    const forceRef = Math.max(Number(opts.forceRef) || maxForce || 1e-9, 1e-9);
    const momentRef = Math.max(Number(opts.momentRef) || maxMoment || 1e-9, 1e-9);

    arrowsList.forEach((a, idx) => {
      if (!showAll && idx !== activeIdx) return;
      const origin = new THREE.Vector3(...(a.origin || [this.bbox[0], 0, 0]));
      const fv = new THREE.Vector3(...(a.force || [0, 0, 0]));
      const color = idx === activeIdx ? 0xef4444 : 0xf59e0b;
      const fmag = fv.length();
      if (fmag > 1e-6) {
        // Magnitude-proportional length (relative to model reference, clamped for readability).
        const relF = Math.max(0.28, Math.min(2.4, fmag / forceRef));
        const arrowLen = baseArrowLen * relF;
        this.arrowGroup.add(
          new THREE.ArrowHelper(fv.clone().normalize(), origin, arrowLen, color, arrowLen * 0.24, arrowLen * 0.13),
        );
      }
      // Moment torque ring if provided, radius scales with moment magnitude.
      const mv = new THREE.Vector3(...(a.moment || [0, 0, 0]));
      const mmag = mv.length();
      if (mmag > 1e-4) {
        const relM = Math.max(0.3, Math.min(1.8, mmag / momentRef));
        const ringR = baseArrowLen * 0.28 * relM;
        const ringGeo = new THREE.TorusGeometry(ringR, Math.max(1.4, baseArrowLen * 0.024), 8, 28, Math.PI * 1.65);
        const ringMat = new THREE.MeshBasicMaterial({ color: 0xa855f7 });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.position.copy(origin);
        ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), mv.clone().normalize());
        this.arrowGroup.add(ring);
      }
    });
    this.requestRender();
  }

  renderRbeSpider(rbeOrigin, loadPoints) {
    this._clearGroup(this.spiderGroup);
    if (!rbeOrigin || !loadPoints || loadPoints.length === 0) {
      this.requestRender();
      return;
    }
    const origin = rbeOrigin;
    const n = loadPoints.length;
    const pos = new Float32Array(n * 6);
    let p = 0;
    for (let i = 0; i < n; i++) {
      const pt = loadPoints[i];
      pos[p++] = origin[0]; pos[p++] = origin[1]; pos[p++] = origin[2];
      pos[p++] = pt[0]; pos[p++] = pt[1]; pos[p++] = pt[2];
    }
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const lineMat = new THREE.LineBasicMaterial({
      color: 0xf59e0b,
      transparent: true,
      opacity: 0.6,
      depthWrite: false,
    });
    this.spiderGroup.add(new THREE.LineSegments(lineGeo, lineMat));

    // RBE2 reference node + dependent slave nodes as highlight points.
    const pointPos = new Float32Array((n + 1) * 3);
    pointPos[0] = origin[0]; pointPos[1] = origin[1]; pointPos[2] = origin[2];
    for (let i = 0; i < n; i++) {
      pointPos[3 * (i + 1)] = loadPoints[i][0];
      pointPos[3 * (i + 1) + 1] = loadPoints[i][1];
      pointPos[3 * (i + 1) + 2] = loadPoints[i][2];
    }
    const ptGeo = new THREE.BufferGeometry();
    ptGeo.setAttribute("position", new THREE.BufferAttribute(pointPos, 3));
    const ptMat = new THREE.PointsMaterial({
      color: 0xfbbf24,
      size: 4.5,
      sizeAttenuation: false,
      depthWrite: false,
    });
    this.spiderGroup.add(new THREE.Points(ptGeo, ptMat));
    this.requestRender();
  }
}
