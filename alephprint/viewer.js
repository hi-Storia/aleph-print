// 3D view of the printed pieces: plain WebGL2, flat shading from screen-space derivatives (an STL needs no normals).
// Drag turns, right drag or Shift moves, the wheel zooms. The page gives the colours as --view, --model and --model2.
function createViewer(canvas) {
  const gl = canvas.getContext("webgl2", {antialias: true});
  if (!gl) return null;
  const FOV = 35 * Math.PI / 180, cam = {target: [0, 0, 0], dist: 500, az: -0.6, el: 0.75};
  let pieces = [], gap = 0, dirty = false;

  const shader = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
  const program = gl.createProgram(), uni = {};
  gl.attachShader(program, shader(gl.VERTEX_SHADER, `#version 300 es
    in vec3 p; uniform mat4 P, V; uniform vec3 off; out vec3 vp;
    void main() { vec4 q = V * vec4(p + off, 1.0); vp = q.xyz; gl_Position = P * q; }`));
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `#version 300 es
    precision highp float; in vec3 vp; uniform vec3 color; out vec4 o;
    void main() {
      vec3 n = normalize(cross(dFdx(vp), dFdy(vp)));
      if (n.z < 0.0) n = -n;
      float d = 0.30 + 0.62 * max(dot(n, normalize(vec3(0.45, 0.55, 0.70))), 0.0) + 0.10 * n.z;
      o = vec4(color * d, 1.0);
    }`));
  gl.bindAttribLocation(program, 0, "p");
  gl.linkProgram(program);
  for (const name of ["P", "V", "off", "color"]) uni[name] = gl.getUniformLocation(program, name);
  gl.enable(gl.DEPTH_TEST);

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
    for (const piece of pieces) {
      gl.uniform3fv(uni.off, piece.at);
      gl.uniform3fv(uni.color, colors[(piece.col + piece.row) % 2]);
      gl.bindVertexArray(piece.vao);
      gl.drawArrays(gl.TRIANGLES, 0, piece.count);
    }
  }
  function redraw() { if (!dirty) { dirty = true; requestAnimationFrame(draw); } }
  new ResizeObserver(redraw).observe(canvas);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);

  function fit() {
    if (!pieces.length) return;
    const x1 = Math.max(...pieces.map(p => p.at[0] + p.size[0])), y1 = Math.max(...pieces.map(p => p.at[1] + p.size[1]));
    cam.target = [x1 / 2, y1 / 2, 0];
    cam.dist = 1.35 * Math.max(x1 * canvas.clientHeight / Math.max(canvas.clientWidth, 1), y1) / (2 * Math.tan(FOV / 2));
    redraw();
  }

  // Space between the pieces, in mm.
  function separate(mm) {
    gap = mm;
    for (const piece of pieces) piece.at = [piece.offset[0] + piece.col * gap, piece.offset[1] + piece.row * gap, 0];
    fit();
  }

  // Replaces what is shown: [{triangles: Float32Array of corners, offset: [x, y], size: [x, y, z]}], in mm.
  function show(list) {
    for (const piece of pieces) { gl.deleteVertexArray(piece.vao); gl.deleteBuffer(piece.buffer); }
    const places = axis => [...new Set(list.map(p => Math.round(p.offset[axis])))].sort((a, b) => a - b);
    const xs = places(0), ys = places(1);
    pieces = list.map(({triangles, offset, size}) => {
      const vao = gl.createVertexArray(), buffer = gl.createBuffer();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, triangles, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      return {vao, buffer, count: triangles.length / 3, offset, size, col: xs.indexOf(Math.round(offset[0])), row: ys.indexOf(Math.round(offset[1]))};
    });
    separate(gap);
    redraw();
  }

  let grab = null;
  canvas.addEventListener("pointerdown", e => { grab = {x: e.clientX, y: e.clientY, pan: e.button !== 0 || e.shiftKey}; canvas.setPointerCapture(e.pointerId); canvas.style.cursor = "grabbing"; });
  canvas.addEventListener("pointermove", e => {
    if (!grab) return;
    const dx = e.clientX - grab.x, dy = e.clientY - grab.y;
    grab.x = e.clientX; grab.y = e.clientY;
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
  canvas.addEventListener("wheel", e => { e.preventDefault(); cam.dist *= Math.exp(e.deltaY * 0.0012); redraw(); }, {passive: false});

  return {show, separate, fit};
}
