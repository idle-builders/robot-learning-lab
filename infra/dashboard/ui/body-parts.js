// Body from components (pilot, docs/research/build-and-landing.md): the selected body's display GLB with each pinned
// component version's parts swapped in by node name (one GLB per part, body frame, metres). Polls /api/parts so a new
// build of a component pinned to "latest" shows up by itself.
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';

const params = new URLSearchParams(location.search);
const BODY = params.get('glb') || '/artifacts/robot/body/studies/cove50-complete-fdm-body/assembly.glb';
const view = document.getElementById('view'), status = document.getElementById('status');
const list = document.getElementById('components');
const scene = new THREE.Scene(); scene.background = new THREE.Color('#e9ede6');
const camera = new THREE.PerspectiveCamera(35, 1, 0.001, 50); camera.up.set(0, 0, 1);
const renderer = new THREE.WebGLRenderer({antialias: true}); renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); view.prepend(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x9aa49b, 1.15));
for (const [x, y, z] of [[2, -2.5, 3], [-2, -2.5, 3], [0, 2.5, 3]]) {const l = new THREE.DirectionalLight(0xffffff, .7); l.position.set(x, y, z); scene.add(l);}
const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const resize = () => {const r = view.getBoundingClientRect(); renderer.setSize(r.width, r.height); camera.aspect = r.width / r.height; camera.updateProjectionMatrix();};
new ResizeObserver(resize).observe(view);
(function tick() {requestAnimationFrame(tick); controls.update(); renderer.render(scene, camera);})();

const san = n => THREE.PropertyBinding.sanitizeNodeName(n);
let body = null;
const baseNodes = new Map();          // part name -> node of the body GLB
const shown = new Map();              // component -> {version, objects: [Object3D]}
const hiddenBySwap = new Set();       // body nodes replaced by a component part
const shells = document.getElementById('shells');
const isShell = name => /shell|cover|skin/i.test(name);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));

function colorOf(node) {
  let c = null; node?.traverse(o => {if (!c && o.isMesh && o.material?.color) c = o.material.color.clone();}); return c;
}

async function loadBody() {
  const t0 = performance.now();
  const gltf = await loader.loadAsync(BODY);
  body = gltf.scene; scene.add(body);
  body.traverse(o => {if (o.name) baseNodes.set(o.name, o);});
  const box = new THREE.Box3().setFromObject(body), c = box.getCenter(new THREE.Vector3()), r = box.getSize(new THREE.Vector3()).length() / 2;
  controls.target.copy(c); camera.position.copy(c).add(new THREE.Vector3(1, -1.3, .7).normalize().multiplyScalar(r * 2.6));
  resize(); status.textContent = `Body loaded (${Math.round(performance.now() - t0)} ms)`;
}

async function showComponent(comp, info) {
  const v = info?.version;
  const prev = shown.get(comp);
  if (prev?.version === v?.version) return;
  const t0 = performance.now();
  const objects = [];
  const dispose = o => o.traverse(m => {if (m.isMesh) {m.geometry.dispose(); m.material.dispose();}});
  try {
    for (const [part, file] of Object.entries(info?.files ?? {})) {
      const g = await loader.loadAsync('/parts/' + file);
      const base = baseNodes.get(san(part));
      const color = colorOf(base) || new THREE.Color(v.level === 'draft' ? '#d9a441' : '#9aa6b5');
      g.scene.traverse(o => {if (o.isMesh) o.material = new THREE.MeshStandardMaterial({color, roughness: .7, side: THREE.DoubleSide});});
      g.scene.userData.part = part;
      objects.push(g.scene);
    }
  } catch (e) {
    objects.forEach(dispose);
    throw e;
  }
  for (const o of prev?.objects ?? []) {
    const name = san(o.userData.part), base = baseNodes.get(name);
    hiddenBySwap.delete(name);
    if (base) base.visible = !(shells.checked && isShell(name));
    scene.remove(o);
    dispose(o);
  }
  if (!v) {
    shown.delete(comp);
    return;
  }
  for (const o of objects) {
    const name = san(o.userData.part), base = baseNodes.get(name);
    if (base) {base.visible = false; hiddenBySwap.add(name);}
    o.visible = !(shells.checked && isShell(name));   // component covers follow the shells toggle too
    scene.add(o);
  }
  shown.set(comp, {version: v.version, objects});
  const lag = (Date.now() - Date.parse(v.at.replace(/([+-]\d\d)(\d\d)$/, '$1:$2'))) / 1000;
  status.textContent = `${comp} ${v.version} shown (${Math.round(performance.now() - t0)} ms to load; ${lag.toFixed(1)} s after its build finished)`;
}

function render(resolved) {
  list.innerHTML = Object.entries(resolved).map(([comp, info]) => {
    const v = info.version || {};
    const opts = [`<option value="latest" ${info.pinned === 'latest' ? 'selected' : ''}>latest (follows current builds)</option>`]
      .concat(info.versions.map(x => `<option value="${esc(x.version)}" ${info.pinned === x.version ? 'selected' : ''}>${esc(x.version)} · ${esc(x.level)} · ${esc(x.at.slice(5, 16).replace('T', ' '))} · ${Math.round(x.seconds)} s${x.valid ? '' : ' · invalid'}${x.note ? ' · ' + esc(x.note) : ''}</option>`));
    if (info.pinned !== 'latest' && !info.versions.some(x => x.version === info.pinned)) {
      opts.push(`<option selected disabled>${esc(info.pinned)} (unavailable)</option>`);
    }
    const details = v.version
      ? `Showing ${esc(v.version)}: ${Object.keys(info.files).length} parts, built in ${esc(v.seconds)} s from ${esc(v.source?.commit || '')}${v.source?.uncommitted_edits ? ' + edits' : ''} in ${esc(v.source?.checkout || '')}`
      : 'No matching build. Showing the base body.';
    return `<div class="comp"><h2><span>${esc(comp)}</span><span>${v.level ? `<span class="badge ${v.level === 'draft' ? 'draft' : ''}">${esc(v.level)}</span>` : ''}${v.valid === false ? ' <span class="badge invalid">not a valid solid</span>' : ''}${info.newer_available ? ' <span class="badge new">newer available</span>' : ''}</span></h2>
      <select data-comp="${esc(comp)}">${opts.join('')}</select>
      <div class="meta">${details}</div></div>`;
  }).join('') || '<p>No pinned components (robot/body/pins.yaml).</p>';
  list.querySelectorAll('select').forEach(s => s.addEventListener('change', async () => {
    s.disabled = true;
    try {
      const r = await fetch('/api/parts/pin', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({component: s.dataset.comp, version: s.value})});
      if (!r.ok) throw new Error((await r.json()).error);
    } catch (e) {
      status.textContent = 'Pin failed: ' + e.message;
      lastKey = '';
    } finally {
      s.disabled = false;
    }
  }));
}

let lastKey = '';
async function apply(resolved) {
  const key = JSON.stringify(Object.entries(resolved).map(([c, i]) => [c, i.pinned, i.version?.version, i.versions.length]));
  for (const comp of shown.keys()) if (!resolved[comp]) await showComponent(comp);
  for (const [comp, info] of Object.entries(resolved)) await showComponent(comp, info);
  if (key !== lastKey) {render(resolved); lastKey = key;}
}

async function poll() {
  try {await apply(await (await fetch('/api/parts')).json());} catch (e) {status.textContent = 'Parts unavailable: ' + e;}
  setTimeout(poll, 2000);
}
shells.addEventListener('change', e => {
  for (const [name, node] of baseNodes) if (isShell(name)) node.visible = !e.target.checked && !hiddenBySwap.has(name);
  for (const {objects} of shown.values()) objects.forEach(o => {if (isShell(san(o.userData.part || ''))) o.visible = !e.target.checked;});
});
document.getElementById('zoom').addEventListener('click', () => {
  const box = new THREE.Box3(); for (const {objects} of shown.values()) objects.filter(o => o.userData.part?.startsWith('R_')).forEach(o => box.expandByObject(o));
  if (box.isEmpty()) return;
  const c = box.getCenter(new THREE.Vector3()), r = box.getSize(new THREE.Vector3()).length() / 2;
  controls.target.copy(c); camera.position.copy(c).add(new THREE.Vector3(1, -1.4, .5).normalize().multiplyScalar(r * 2.2));
});
try {
  await loadBody();
  poll();
} catch (e) {
  status.textContent = 'Body unavailable: ' + e;
}
