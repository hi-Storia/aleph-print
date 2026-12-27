// 3D view of the printed pieces: plain WebGL2, flat shading from screen-space derivatives (an STL needs no normals).
// Drag turns, right drag or Shift moves, the wheel zooms. The page gives the colours as --view, --ink, --model and --model2.
// The pieces show the size of the whole model when together, and their names when apart.
// clear is the space that fit() leaves above and below the model, in pixels: more if the page has controls there.
function createViewer(canvas, clear = 24) {
  const gl = canvas.getContext("webgl2", {antialias: true});
  if (!gl) return null;
  const FOV = 35 * Math.PI / 180, cam = {target: [0, 0, 0], dist: 500, az: -0.6, el: 0.75};
  let pieces = [], size = [0, 0, 0], out = 0, apart = false, labels = [], moved = false, dirty = false;
  const overlay = document.createElement("div");
  overlay.style.cssText = "position: absolute; inset: 0; overflow: hidden; pointer-events: none;";
  canvas.after(overlay);

  const shader = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
  const program = gl.createProgram(), uni = {};
  gl.attachShader(program, shader(gl.VERTEX_SHADER, `#version 300 es
    in vec3 p; uniform mat4 P, V; uniform vec3 off; out vec3 vp;
    void main() { vec4 q = V * vec4(p + off, 1.0); vp = q.xyz; gl_Position = P * q; }`));
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `#version 300 es
    precision highp float; in vec3 vp; uniform vec3 color; uniform bool line; out vec4 o;
    void main() {
      if (line) { o = vec4(color, 1.0); return; }
      vec3 n = normalize(cross(dFdx(vp), dFdy(vp)));
      if (n.z < 0.0) n = -n;
      float d = 0.30 + 0.62 * max(dot(n, normalize(vec3(0.45, 0.55, 0.70))), 0.0) + 0.10 * n.z;
      o = vec4(color * d, 1.0);
    }`));
  gl.bindAttribLocation(program, 0, "p");
  gl.linkProgram(program);
  for (const name of ["P", "V", "off", "color", "line"]) uni[name] = gl.getUniformLocation(program, name);
  gl.enable(gl.DEPTH_TEST);

  // Corners, as x, y and z in a row, on the graphics card.
  function upload(corners) {
    const vao = gl.createVertexArray(), buffer = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, corners, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    return {vao, buffer, count: corners.length / 3};
  }
  function free({vao, buffer}) { gl.deleteVertexArray(vao); gl.deleteBuffer(buffer); }

  function cssColor(name) {
    const m = getComputedStyle(document.documentElement).getPropertyValue(name).trim().match(/^#(..)(..)(..)$/);
    return m ? m.slice(1).map(h => parseInt(h, 16) / 255) : [.8, .8, .8];
  }
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const unit = a => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

  function camera() {
    const c = Math.cos(cam.el);
    const eye = [cam.target[0] + cam.dist * c * Math.sin(cam.az), cam.target[1] - cam.dist * c * Math.cos(cam.az), cam.target[2] + cam.dist * Math.sin(cam.el)];
    const f = unit(sub(cam.target, eye)), s = unit(cross(f, [0, 0, 1])), u = cross(s, f);
    return {eye, f, s, u};
  }

  function draw() {
    dirty = false;
    const w = Math.round(canvas.clientWidth * devicePixelRatio), h = Math.round(canvas.clientHeight * devicePixelRatio);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    gl.viewport(0, 0, w, h);
    gl.clearColor(...cssColor("--view"), 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!pieces.length) return;
    const {eye, f, s, u} = camera();
    const near = cam.dist / 50, far = cam.dist * 20, t = 1 / Math.tan(FOV / 2);
    gl.useProgram(program);
    gl.uniformMatrix4fv(uni.P, false, [t / (w / h), 0, 0, 0, 0, t, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0]);
    gl.uniformMatrix4fv(uni.V, false, [s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0, -dot(s, eye), -dot(u, eye), dot(f, eye), 1]);
    const colors = [cssColor("--model"), cssColor("--model2")];
    gl.uniform1i(uni.line, 0);
    for (const piece of pieces) {
      gl.uniform3fv(uni.off, piece.at);
      gl.uniform3fv(uni.color, colors[(piece.col + piece.row) % 2]);
      gl.bindVertexArray(piece.vao);
      gl.drawArrays(gl.TRIANGLES, 0, piece.count);
    }
    gl.uniform1i(uni.line, 1);
    gl.uniform3fv(uni.color, cssColor("--ink"));
    for (const {element, at, ruler, axis} of labels) {
      const off = [0, 0, 0];
      if (ruler) {  // the size of a side is written along whichever of the two edges is nearer
        if (eye[1 - axis] > size[1 - axis] / 2) off[1 - axis] = size[1 - axis] + 2 * out;
        gl.uniform3fv(uni.off, off);
        gl.bindVertexArray(ruler.vao);
        gl.drawArrays(gl.LINES, 0, ruler.count);
      }
      const v = sub(at.map((a, i) => a + off[i]), eye), depth = dot(v, f);
      const x = (1 + dot(v, s) / depth * t * h / w) / 2 * canvas.clientWidth, y = (1 - dot(v, u) / depth * t) / 2 * canvas.clientHeight;
      element.style.transform = `translate(${x}px, ${y}px) translate(-50%, -50%)`;
      element.style.visibility = depth > near ? "" : "hidden";
    }
  }
  function redraw() { if (!dirty) { dirty = true; requestAnimationFrame(draw); } }
  new ResizeObserver(() => moved ? redraw() : fit()).observe(canvas);  // also when a hidden page is shown
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);

  // Moves as near as everything fits, looking the same way.
  function fit() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    moved = false;
    if (!pieces.length || !h) return redraw();
    const {f, s, u} = camera(), m = apart ? 0 : 1.2 * out, corners = [];
    for (const x of [-m, size[0] + m]) for (const y of [-m, size[1] + m]) for (const z of [0, size[2]]) corners.push([x, y, z]);
    const place = (axis, slope) => {  // across the screen or up: where the two outermost corners are just in view
      const a = Math.max(...corners.map(c => dot(c, axis) - slope * dot(c, f))), b = Math.min(...corners.map(c => dot(c, axis) + slope * dot(c, f)));
      return [(a + b) / 2, (b - a) / (2 * slope)];
    };
    const t = Math.tan(FOV / 2) / h, [x, zx] = place(s, t * Math.max(w - 48, w / 2)), [y, zy] = place(u, t * Math.max(h - 2 * clear, h / 2)), z = Math.min(zx, zy);
    cam.dist = dot(size, f) / 2 - z;
    cam.target = [0, 1, 2].map(i => x * s[i] + y * u[i] + (z + cam.dist) * f[i]);
    redraw();
  }

  function label(text, at, rest) {
    const element = document.createElement("span");
    element.textContent = text;
    element.style.cssText = "position: absolute; left: 0; top: 0; padding: 1px 6px; background: var(--view); white-space: nowrap;";
    if (!rest) element.style.border = "1px solid var(--ink)";
    overlay.append(element);
    return {element, at, ...rest};
  }

  // Puts the pieces together, or apart to tell them from one another.
  function separate(on) {
    apart = on;
    const side = Math.max(0, ...pieces.flatMap(p => [p.offset[0] + p.size[0], p.offset[1] + p.size[1]])), gap = apart ? .08 * side : 0;
    for (const piece of pieces) piece.at = [piece.offset[0] + piece.col * gap, piece.offset[1] + piece.row * gap, 0];
    size = [0, 1, 2].map(i => Math.max(0, ...pieces.map(p => p.at[i] + p.size[i])));
    out = .08 * side;
    for (const {ruler} of labels) if (ruler) free(ruler);
    overlay.replaceChildren();
    labels = apart ? pieces.map(p => label(p.name, p.at.map((v, i) => v + p.size[i] / 2)))
      : !side ? [] : [0, 1].map(axis => {  // a line beside the model as long as its side, with a tick at each end
        const place = (along, away) => axis ? [away, along, 0] : [along, away, 0], tick = out / 6, end = size[axis];
        const ruler = upload(new Float32Array([[0, -out], [end, -out], [0, -out - tick], [0, -out + tick], [end, -out - tick], [end, -out + tick]].flatMap(p => place(...p))));
        return label(`${Math.round(end)} mm`, place(end / 2, -out), {ruler, axis});
      });
    fit();
  }

  // Replaces what is shown: [{name, triangles: Float32Array of corners, offset: [x, y], size: [x, y, z]}], in mm.
  function show(list) {
    pieces.forEach(free);
    const places = axis => [...new Set(list.map(p => Math.round(p.offset[axis])))].sort((a, b) => a - b);
    const xs = places(0), ys = places(1);
    pieces = list.map(({name, triangles, offset, size}) =>
      ({...upload(triangles), name, offset, size, col: xs.indexOf(Math.round(offset[0])), row: ys.indexOf(Math.round(offset[1]))}));
    separate(apart);
    redraw();
  }

  let grab = null;
  canvas.addEventListener("pointerdown", e => { grab = {x: e.clientX, y: e.clientY, pan: e.button !== 0 || e.shiftKey}; canvas.setPointerCapture(e.pointerId); canvas.style.cursor = "grabbing"; });
  canvas.addEventListener("pointermove", e => {
    if (!grab) return;
    const dx = e.clientX - grab.x, dy = e.clientY - grab.y;
    grab.x = e.clientX; grab.y = e.clientY;
    moved = true;
    if (grab.pan) {
      const {s, u} = camera(), k = cam.dist * 2 * Math.tan(FOV / 2) / canvas.clientHeight;
      cam.target = cam.target.map((v, i) => v - s[i] * dx * k + u[i] * dy * k);
    } else {
      cam.az -= dx * 0.006;
      cam.el = Math.min(1.55, Math.max(0.05, cam.el + dy * 0.006));
    }
    redraw();
  });
  const release = () => { grab = null; canvas.style.cursor = "grab"; };
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("wheel", e => { e.preventDefault(); cam.dist *= Math.exp(e.deltaY * 0.0012); moved = true; redraw(); }, {passive: false});

  return {show, separate, fit};
}
