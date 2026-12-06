// RoboCodeVerse project page: interactive 3D viewer of one generated asset.
// Loads the asset's GLB (exported from the simulation package the verifier tests: same meshes, same joints and ranges),
// shows it on a white floor with a light grid and a soft shadow (dark theme: dark floor, faint grid), lets the
// reader orbit / zoom, poses the joints (with the package's joint couplings), tints one part and picks parts under the pointer.
// Uses three.js r170 (MIT; three.module.min.js and OrbitControls.js sit next to it).  The GLB is read by readGLB() below: the
// exporter writes one small fixed subset of glTF 2.0 (TRS nodes, one triangle primitive per mesh, KHR_mesh_quantization int16
// positions + int8 normals, u16/u32 indices, metallic-roughness factors), so no general loader is needed.
import * as THREE from "./three.module.min.js";
import { OrbitControls } from "./OrbitControls.js";

const ACC = new THREE.Color("#4a4fe0");
const PALE = new THREE.Color("#e7e9f2");
const LOOK = {
  light: { bg: 0xffffff, grid: 0xd9dbe1, axis: 0xc9ccd4, shadow: 0.13, pale: "#e7e9f2" },
  dark: { bg: 0x161922, grid: 0x2b303c, axis: 0x363c4a, shadow: 0.38, pale: "#3a3f4c" }
};
const D2R = Math.PI / 180;

export function supported() {
  try {
    const c = document.createElement("canvas");
    return !!(window.WebGLRenderingContext && (c.getContext("webgl2") || c.getContext("webgl")));
  } catch (_) { return false; }
}

export function createViewer(host, opts = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "low-power" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const cv = renderer.domElement;
  cv.className = "v3d";
  cv.setAttribute("aria-hidden", "true");
  host.appendChild(cv);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, cv);
  controls.enableDamping = true; controls.dampingFactor = 0.12;
  controls.enableZoom = false;                                 // wheel zoom only after the reader engages the viewer
  controls.rotateSpeed = 0.8;
  controls.maxPolarAngle = Math.PI * 0.495;                    // never under the floor
  controls.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_ROTATE };
  cv.style.touchAction = "pan-y";                              // phones: a vertical swipe still scrolls the page
  // lights: soft sky/ground fill, a key light with a soft shadow, a weak light following the camera
  const hemi = new THREE.HemisphereLight(0xffffff, 0xb9bcc6, 1.9);
  const key = new THREE.DirectionalLight(0xffffff, 1.7);
  key.castShadow = true; key.shadow.mapSize.set(2048, 2048); key.shadow.bias = -0.0004; key.shadow.normalBias = 0.01; key.shadow.radius = 6;
  const fill = new THREE.DirectionalLight(0xdfe6ff, 0.55);
  const head = new THREE.DirectionalLight(0xffffff, 0.75);
  scene.add(hemi, key, key.target, fill, fill.target);
  camera.add(head); head.position.set(0, 0, 1); head.target.position.set(0, 0, -1); camera.add(head.target);
  scene.add(camera);
  const shadowMat = new THREE.ShadowMaterial({ opacity: 0.13 });
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), shadowMat);
  ground.receiveShadow = true;
  scene.add(ground);
  let grid = null;
  const S = { root: null, info: null, bodies: {}, joints: {}, q: {}, drive: [], couple: [], meshes: [], hl: null, dirty: true,
              vis: true, dark: false, cell: 0.1, ext: 1, pick: null, frame: null, clock: null };

  function theme(dark) {
    S.dark = !!dark;
    const L = S.dark ? LOOK.dark : LOOK.light;
    scene.background = new THREE.Color(L.bg);
    scene.fog = new THREE.Fog(L.bg, 1, 2);
    shadowMat.opacity = L.shadow;
    PALE.set(L.pale);
    buildGrid();
    if (S.hl !== null) highlight(S.hl, true);
    S.dirty = true;
  }
  function gridTexture(L) {                                     // one grid cell: floor colour, a 2 px line on two edges
    const N = 128, c = document.createElement("canvas");
    c.width = c.height = N;
    const g = c.getContext("2d");
    g.fillStyle = "#" + new THREE.Color(L.bg).getHexString(); g.fillRect(0, 0, N, N);
    g.fillStyle = "#" + new THREE.Color(L.grid).getHexString(); g.fillRect(0, 0, N, 2); g.fillRect(0, 0, 2, N);
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    return t;
  }
  function buildGrid() {                                        // a large floor plane under the asset, fading into the background
    if (grid) { scene.remove(grid); grid.geometry.dispose(); grid.material.map.dispose(); grid.material.dispose(); grid = null; }
    if (!S.info) return;
    const L = S.dark ? LOOK.dark : LOOK.light;
    const n = 120, size = n * S.cell, tex = gridTexture(L);
    tex.repeat.set(n, n);
    grid = new THREE.Mesh(new THREE.PlaneGeometry(size, size), new THREE.MeshBasicMaterial({ map: tex, fog: true }));
    const c = S.centre;
    grid.position.set(Math.round(c.x / S.cell) * S.cell, Math.round(c.y / S.cell) * S.cell, S.floor - 0.0005);
    grid.renderOrder = -1;
    scene.add(grid);
  }
  function resize() {
    const w = Math.max(1, host.clientWidth), h = Math.max(1, host.clientHeight);
    renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix();
    S.dirty = true;
  }
  const ro = "ResizeObserver" in window ? new ResizeObserver(resize) : null;
  if (ro) ro.observe(host); else window.addEventListener("resize", resize);

  function placeCamera(c) {                                     // the clip's camera: MuJoCo azimuth / elevation / distance
    const az = c.azimuth * D2R, el = c.elevation * D2R;
    const f = new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el));
    const look = new THREE.Vector3(...c.lookat);
    camera.fov = c.fovy || 45;
    camera.position.copy(look).addScaledVector(f, -c.distance);
    controls.target.copy(look);
    camera.near = c.distance / 40; camera.far = c.distance * 12;
    camera.updateProjectionMatrix();
    controls.minDistance = c.distance * 0.35; controls.maxDistance = c.distance * 2.6;
    scene.fog.near = c.distance * 1.6; scene.fog.far = c.distance * 4.2;
    controls.update();
    S.dirty = true;
  }

  // ---------------------------------------------------------------- joints (MuJoCo convention: displacement from ref)
  const tmpM = new THREE.Matrix4(), tmpQ = new THREE.Quaternion(), tmpV = new THREE.Vector3();
  function applyBody(name) {
    const b = S.bodies[name]; if (!b) return;
    const M = new THREE.Matrix4().compose(b.p0, b.q0, new THREE.Vector3(1, 1, 1));
    for (const j of b.joints) {
      const dq = (S.q[j.name] ?? j.ref) - j.ref;
      if (j.type === "hinge") {
        const p = new THREE.Vector3(...j.pos);
        tmpM.makeTranslation(p.x, p.y, p.z); M.multiply(tmpM);
        tmpQ.setFromAxisAngle(tmpV.set(...j.axis).normalize(), dq); tmpM.makeRotationFromQuaternion(tmpQ); M.multiply(tmpM);
        tmpM.makeTranslation(-p.x, -p.y, -p.z); M.multiply(tmpM);
      } else {
        tmpV.set(...j.axis).normalize().multiplyScalar(dq); tmpM.makeTranslation(tmpV.x, tmpV.y, tmpV.z); M.multiply(tmpM);
      }
    }
    M.decompose(b.node.position, b.node.quaternion, b.node.scale);
  }
  function setQ(name, value) {                                  // one joint (absolute qpos), then its followers
    const j = S.joints[name]; if (!j) return;
    S.q[name] = value;
    for (const c of S.couple) if (c.leader === name) {
      const f = S.joints[c.joint]; if (!f) continue;
      const x = value - j.ref, k = c.poly;
      S.q[c.joint] = f.ref + k[0] + k[1] * x + k[2] * x * x + k[3] * x ** 3 + k[4] * x ** 4;
      applyBody(f.body);
    }
    applyBody(j.body);
    S.dirty = true;
  }
  function setFracs(fr) {                                       // opening fraction per driven joint, as the clips drive them
    S.drive.forEach((d, i) => { const j = S.joints[d.joint]; if (j) setQ(d.joint, j.ref + d.target * (fr[i] || 0)); });
  }
  function ease(t) { t = Math.min(1, Math.max(0, t)); return 0.5 - 0.5 * Math.cos(Math.PI * t); }
  function timeline() {                                         // as in the clips: rest, each joint opens and stays, all close
    const fps = 24, nrest = 10, nopen = 24, nhold = 8, nclose = 30, n = S.drive.length, spans = [];
    let f = nrest;
    for (let i = 0; i < n; i++) { spans.push([f, f + nopen - 1]); f += nopen + nhold; }
    const closeAt = f, total = f + nclose + nrest / 2;
    const at = t => {
      const fr = t * fps, out = [];
      for (let i = 0; i < n; i++) {
        if (fr < closeAt) out.push(ease((fr - spans[i][0] + 1) / nopen));
        else out.push(1 - ease((fr - closeAt + 1) / nclose));
      }
      return out;
    };
    return { fps, duration: total / fps, at, spans: spans.map(([a, b]) => [a / fps, b / fps]) };
  }

  // ---------------------------------------------------------------- highlight one part (its own meshes, not its child parts)
  function highlight(name, force) {
    if (name !== null && !S.meshes.some(m => m.userData.body === name)) name = null;   // a part without meshes of its own
    if (!force && name === S.hl) return;
    S.hl = name;
    for (const m of S.meshes) {
      const mat = m.material, o = m.userData.orig;
      const mine = name !== null && m.userData.body === name;
      if (name === null) {
        mat.color.copy(o.color); mat.emissive.setRGB(0, 0, 0); mat.opacity = o.opacity; mat.transparent = o.transparent; mat.depthWrite = o.depthWrite;
        m.renderOrder = 0;
      } else if (mine) {
        mat.color.copy(o.color).lerp(ACC, 0.55); mat.emissive.copy(ACC).multiplyScalar(0.28);
        mat.opacity = Math.max(o.opacity, 0.92); mat.transparent = mat.opacity < 1; mat.depthWrite = true;
        m.renderOrder = 2;
      } else {
        mat.color.copy(o.color).lerp(PALE, 0.7); mat.emissive.setRGB(0, 0, 0);
        mat.opacity = 0.3 * o.opacity; mat.transparent = true; mat.depthWrite = false;
        m.renderOrder = 1;
      }
      mat.needsUpdate = true;
    }
    S.dirty = true;
  }

  // ---------------------------------------------------------------- picking: a click (not a drag) on a part
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  function partAt(e) {
    const r = cv.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const hit = ray.intersectObjects(S.meshes, false).find(h => h.object.visible);
    return hit ? hit.object.userData.body : null;
  }
  // A drag must never be lost: OrbitControls ignores a press while it still tracks a pointer whose release never arrived
  // (released outside the page or frame, a window switch, a cancelled native drag), and it then turns the camera on a plain
  // mouse move.  Capture-phase listeners run before its own, so a new press or a buttonless move clears such a stale drag.
  function dropDrag() {
    if (!controls._pointers.length) return;
    controls._pointers.length = 0; controls.state = -1;         // OrbitControls' NONE
    cv.removeEventListener("pointermove", controls._onPointerMove); cv.removeEventListener("pointerup", controls._onPointerUp);
    controls.dispatchEvent({ type: "end" });
  }
  cv.addEventListener("pointerdown", e => {
    if (e.pointerType !== "touch") dropDrag();                  // a mouse or pen press always starts a fresh drag
    S.vis = true; wake();                                       // the reader is looking at it: render
  }, true);
  cv.addEventListener("pointermove", e => { if (e.pointerType === "mouse" && !e.buttons) dropDrag(); }, true);
  cv.addEventListener("lostpointercapture", e => { if (controls._pointers.includes(e.pointerId)) dropDrag(); });
  cv.addEventListener("dragstart", e => e.preventDefault());
  let down = null;
  cv.addEventListener("pointerdown", e => {
    down = { x: e.clientX, y: e.clientY, t: performance.now() };
    controls.enableZoom = true;                                 // engaged: the wheel zooms until the pointer leaves
    if (e.pointerType === "mouse") cv.style.cursor = "grabbing";
    if (opts.onEngage) opts.onEngage("down");
  });
  cv.addEventListener("pointerup", e => {
    if (!down) return;
    const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y), dt = performance.now() - down.t;
    down = null;
    if (e.pointerType === "mouse") cv.style.cursor = "grab";
    if (moved < 6 && dt < 600 && opts.onPick) opts.onPick(partAt(e));
  });
  cv.addEventListener("pointerleave", () => { controls.enableZoom = false; cv.style.cursor = ""; });
  let hovT = 0;
  cv.addEventListener("pointermove", e => {
    if (e.pointerType !== "mouse" || e.buttons) return;
    const now = performance.now(); if (now - hovT < 60) return; hovT = now;
    cv.style.cursor = partAt(e) ? "pointer" : "grab";
  });
  cv.addEventListener("wheel", e => { if (!controls.enableZoom && opts.onWheelIdle) opts.onWheelIdle(e); }, { passive: true });
  controls.addEventListener("end", () => { if (opts.onEngage) opts.onEngage("end"); });   // after a drag, a click or a wheel zoom
  controls.addEventListener("change", () => { S.dirty = true; wake(); });
  cv.addEventListener("webglcontextrestored", () => { S.dirty = true; wake(); });

  // ---------------------------------------------------------------- load one asset
  function readGLB(ab) {                                       // -> a Group whose userData is the scene extras
    const dv = new DataView(ab);
    if (dv.getUint32(0, true) !== 0x46546C67) throw new Error("not a GLB");
    const jl = dv.getUint32(12, true);
    const g = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 20, jl)));
    const bin = 20 + jl + 8;                                    // the BIN chunk's data
    const view = i => { const v = g.bufferViews[i]; return [bin + (v.byteOffset || 0), v.byteStride || 0]; };
    const attr = (ai, T, n) => {                                // packed copy of an interleaved accessor
      const a = g.accessors[ai], [off, st] = view(a.bufferView), es = T.BYTES_PER_ELEMENT, stride = (st || n * es) / es;
      const src = new T(ab, off + (a.byteOffset || 0), (a.count - 1) * stride + n), out = new T(a.count * n);
      for (let i = 0; i < a.count; i++) for (let k = 0; k < n; k++) out[i * n + k] = src[i * stride + k];
      return out;
    };
    const mats = (g.materials || []).map(m => {
      const f = (m.pbrMetallicRoughness || {}).baseColorFactor || [1, 1, 1, 1], pm = m.pbrMetallicRoughness || {};
      const mat = new THREE.MeshStandardMaterial({ roughness: pm.roughnessFactor ?? 1, metalness: pm.metallicFactor ?? 1,
        side: m.doubleSided ? THREE.DoubleSide : THREE.FrontSide, transparent: m.alphaMode === "BLEND", opacity: f[3] });
      mat.color.setRGB(f[0], f[1], f[2], THREE.LinearSRGBColorSpace);   // glTF factors are linear
      if (m.alphaMode === "BLEND") mat.depthWrite = false;
      return mat;
    });
    const objs = g.nodes.map(nd => {
      let o;
      if (nd.mesh !== undefined) {
        const pr = g.meshes[nd.mesh].primitives[0], geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.BufferAttribute(attr(pr.attributes.POSITION, Int16Array, 3), 3, true));
        geo.setAttribute("normal", new THREE.BufferAttribute(attr(pr.attributes.NORMAL, Int8Array, 3), 3, true));
        const ia = g.accessors[pr.indices], [ioff] = view(ia.bufferView);
        const IT = ia.componentType === 5125 ? Uint32Array : Uint16Array;
        geo.setIndex(new THREE.BufferAttribute(new IT(ab.slice(ioff + (ia.byteOffset || 0), ioff + (ia.byteOffset || 0) + ia.count * IT.BYTES_PER_ELEMENT)), 1));
        o = new THREE.Mesh(geo, mats[pr.material] || new THREE.MeshStandardMaterial());
      } else o = new THREE.Group();
      o.name = nd.name || "";
      if (nd.translation) o.position.fromArray(nd.translation);
      if (nd.rotation) o.quaternion.fromArray(nd.rotation);
      if (nd.scale) o.scale.fromArray(nd.scale);
      o.userData = Object.assign({}, nd.extras || {});
      return o;
    });
    g.nodes.forEach((nd, i) => (nd.children || []).forEach(c => objs[i].add(objs[c])));
    const root = new THREE.Group(), sc = g.scenes[g.scene || 0];
    sc.nodes.forEach(i => root.add(objs[i]));
    root.userData = Object.assign({}, sc.extras || {});
    return { scene: root };
  }
  let token = 0;
  function clear() {
    if (!S.root) return;
    scene.remove(S.root);
    S.root.traverse(o => { if (o.isMesh) { o.geometry.dispose(); o.material.dispose(); } });
    S.root = null; S.meshes = []; S.bodies = {}; S.joints = {}; S.q = {}; S.hl = null; S.info = null;
  }
  async function load(url, pre) {                               // pre: the model JSON, already being fetched by the page
    const my = ++token;
    let gltf;
    if (pre || /\.json(\?|$)/.test(url)) {                      // {"format": "glb-base64", "glb": ...}: the GLB's bytes in JSON
      let j = pre ? await pre : null;
      if (!j) { const r = await fetch(url); if (!r.ok) throw new Error("model " + r.status); j = await r.json(); }
      const s = atob(j.glb), u8 = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) u8[i] = s.charCodeAt(i);
      gltf = readGLB(u8.buffer);
    } else {
      const r = await fetch(url);
      if (!r.ok) throw new Error("model " + r.status);
      gltf = readGLB(await r.arrayBuffer());
    }
    if (my !== token) return null;
    clear();
    const root = gltf.scene, ex = root.userData || {};
    S.info = ex;
    root.traverse(o => {
      if (o.userData && o.userData.body) {
        S.bodies[o.name] = { node: o, p0: o.position.clone(), q0: o.quaternion.clone(), joints: [] };
      }
    });
    root.traverse(o => {
      if (!o.isMesh) return;
      let b = o.parent; while (b && !(b.userData && b.userData.body)) b = b.parent;
      o.userData.body = b ? b.name : null;
      const mat = o.material.clone();
      mat.fog = false; mat.side = THREE.DoubleSide;
      if (o.userData.front) { mat.polygonOffset = true; mat.polygonOffsetFactor = -1; mat.polygonOffsetUnits = -4; }
      o.material = mat;
      o.userData.orig = { color: mat.color.clone(), opacity: mat.opacity, transparent: mat.transparent, depthWrite: mat.depthWrite };
      o.castShadow = mat.opacity > 0.5; o.receiveShadow = false;
      S.meshes.push(o);
    });
    (ex.joints || []).forEach(j => { S.joints[j.name] = j; S.q[j.name] = j.ref; if (S.bodies[j.body]) S.bodies[j.body].joints.push(j); });
    S.drive = ex.drive || []; S.couple = ex.couplings || [];
    scene.add(root); S.root = root;
    const lo = new THREE.Vector3(...ex.bbox[0]), hi = new THREE.Vector3(...ex.bbox[1]);
    S.centre = lo.clone().add(hi).multiplyScalar(0.5);
    S.floor = ex.floor;
    S.ext = Math.max(hi.x - lo.x, hi.y - lo.y);
    const cells = [0.05, 0.1, 0.2, 0.25, 0.5, 1.0];             // same rule as the clips' floor
    S.cell = cells.reduce((a, c) => Math.abs(Math.log(c / Math.max(S.ext / 4, 1e-3))) < Math.abs(Math.log(a / Math.max(S.ext / 4, 1e-3))) ? c : a);
    const R = lo.distanceTo(hi) / 2;
    ground.scale.set(R * 14, R * 14, 1); ground.position.set(S.centre.x, S.centre.y, S.floor);
    key.position.set(S.centre.x - 0.35 * 3 * R, S.centre.y - 0.55 * 3 * R, S.floor + 3 * R + (hi.z - lo.z));
    key.target.position.copy(S.centre);
    const sc = key.shadow.camera; sc.left = sc.bottom = -1.6 * R; sc.right = sc.top = 1.6 * R; sc.near = 0.01; sc.far = 10 * R; sc.updateProjectionMatrix();
    fill.position.set(S.centre.x + 0.6 * 3 * R, S.centre.y - 0.3 * 3 * R, S.centre.z + 2 * R); fill.target.position.copy(S.centre);
    theme(S.dark);
    placeCamera(ex.camera);
    S.frame = ex.camera;
    S.dirty = true;
    return { joints: ex.joints, drive: S.drive, couplings: S.couple, timeline: timeline(), bodies: Object.keys(S.bodies) };
  }

  // ---------------------------------------------------------------- render loop: only when something changed and on screen
  let raf = 0;
  let failed = false;
  function frame(now) {
    raf = 0;
    if (!S.vis || document.hidden) return;
    raf = requestAnimationFrame(frame);                         // first: an error in one frame never stops the loop
    try {
      if (S.clock) S.clock(now);
      const moved = controls.update();
      if (moved || S.dirty) { renderer.render(scene, camera); S.dirty = false; }
    } catch (e) { if (!failed) { failed = true; console.error("viewer frame", e); } }
  }
  function wake() { if (!raf) raf = requestAnimationFrame(frame); }
  document.addEventListener("visibilitychange", wake);
  resize();
  theme(opts.dark);
  wake();
  return {
    canvas: cv, load, setQ, setFracs, highlight, theme, wake,
    get q() { return { ...S.q }; },
    get joints() { return S.joints; },
    reset() { if (S.frame) placeCamera(S.frame); wake(); },
    zoom(f) { const off = camera.position.clone().sub(controls.target).multiplyScalar(f); const d = off.length();
              if (d < controls.minDistance || d > controls.maxDistance) return; camera.position.copy(controls.target).add(off); S.dirty = true; wake(); },
    setVisible(v) { S.vis = !!v; if (v) { S.dirty = true; wake(); } },
    setClock(fn) { S.clock = fn; wake(); },
    render() { S.dirty = true; wake(); },
    _internals() { return { scene, grid, camera, ground, renderer }; },
    debug() { return { grid: grid && { pos: grid.position.toArray(), vis: grid.visible, n: grid.geometry.attributes.position.count }, fog: scene.fog && [scene.fog.near, scene.fog.far], cam: camera.position.toArray(), tgt: controls.target.toArray(), cell: S.cell, floor: S.floor, kids: scene.children.length }; },
    dispose() { token++; clear(); controls.dispose(); renderer.dispose(); if (ro) ro.disconnect(); cv.remove(); }
  };
}
