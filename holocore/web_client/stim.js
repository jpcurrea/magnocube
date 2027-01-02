// The page that draws the stimulus (see holocore/web.py).
//
// It only draws. The computer with the camera makes the patterns and the
// dots, decides what every test shows, reads the triggers, and sends the
// heading of the fly as soon as it is measured. Each time the screen is
// redrawn, this page turns every stimulus with the newest heading that it
// has, and notes when it drew what, for the data file.
//
// The angle of a stimulus, in radians, as the virtual objects of
// holocore.camera have it:
//     gain * (heading - start) + start + offset + velocity * time
// where gain is the motion gain plus one: 0 for a stimulus that stays where
// it is while the fly turns, 1 for one that turns with the fly. A test can
// add more to it: angles for each frame (a wave), and for a spot or a patch
// the azimuth and the elevation of its place for each frame.
//
// What a test gives for each frame is a list with one value for each frame
// at the rate that the description is written for (test.freq). A list that
// goes "by the frame" (the steps of a wave, a jitter, a path, the light and
// the background) is shown one value for each frame that this page draws:
// the frame count of the test picks the value. A list that goes "by the
// time" (a smooth wave, a contrast) is read at the time of the frame.
//
// A screen has one view or several. A view is a part of the page with a
// matrix of its own: the two halves of a folded phone are two views, each
// looking 45 degrees to its side. Every view draws the same stimuli, turned
// the same, in the same frame.
'use strict';
(function () {
  const query = new URLSearchParams(location.search);
  const canvas = document.getElementById('view');
  const statusBox = document.getElementById('status');
  const fullButton = document.getElementById('full');
  // a device that is worked with a finger first (a phone, and not a laptop
  // that also has a touch screen): its words say what a tap does
  const touches = !!window.matchMedia && window.matchMedia('(pointer: coarse)').matches;
  // ?desync at the end of the address asks for the short way to the screen,
  // where a browser has one. The page then draws straight onto what the
  // screen is showing, which can save a frame of delay, but a frame that is
  // half drawn can be seen: on a phone held upright it showed as static. So
  // it is only on when asked for
  const desync = query.has('desync');
  // the words and the button are never shown while an experiment runs: the
  // fly would see them. ?debug keeps the words on then, for looking into a
  // problem without a fly
  // ?preview is a page that only watches, on the computer that runs the
  // experiment: it draws what the screen of its name is told to show, in
  // the shape of that screen, by the clock and not by its own frames (its
  // screen may be slower than the one the fly sees). It reports nothing,
  // nothing waits for it, and the brightness of the screen is not made
  // even on it: that is for the eye of the fly at its place. Its words
  // stay on while an experiment runs
  const preview = query.has('preview');
  const debug = query.has('debug') || preview;
  const gl = canvas.getContext('webgl', {
    antialias: false, alpha: false, depth: true, preserveDrawingBuffer: false,
    desynchronized: desync, powerPreference: 'high-performance'});

  const state = {
    socket: null, connected: false, id: -1, screen: '', views: [],
    display: {heading: 'smooth', predict: 0, predict_limit: 20, texture_filter: 'linear', report_every: 12},
    patch: {corner: 'bottom_left', size: 0.12, frames: 2},
    codes: {sample: 1, frames: 2},
    offset: 0, roundTrip: NaN, pings: [], synced: false,     // the clock of the computer less this one (s)
    sample: null, samples: 0,                                // the newest heading
    scene: null, test: null,
    flashLeft: 0, flashes: 0,
    rows: [], frames: 0, lastStamp: NaN, steps: [], refresh: NaN,
    showStatus: !query.has('quiet'), fullGone: false, problems: 0, last: null, snap: false, snapshot: null,
  };
  window.holo = state;      // for looking at it from outside
  // the brightness corrections of this screen (see screen_shade in
  // holocore/web.py), and whether this device could not do them
  state.shade = null;
  state.shadeFailed = false;
  // which of red, green and blue this screen uses: channels for the stimulus
  // (with its background and the gray between experiments), patch_channels
  // for the patch of the photodiode
  state.colors = {channels: 'rgb', patch_channels: 'rgb'};
  // a preview shows the picture of the screen ('screen'), or what the fly
  // sees of it: as a map of all directions ('map') or as a fisheye ('fisheye').
  // v goes from one to the next, and ?preview&view=map starts with one
  state.look = !preview ? 'screen' : ({map: 'map', fly: 'map', fisheye: 'fisheye'}[query.get('view')] || 'screen');
  state.eye = null;          // where each view looks and the field of the eyes, from the computer
  // a recording that is played back (python run_web.py --play FILE): a preview
  // that draws the frames that a page reported, one row of numbers for each
  // (see the message 'recording' below)
  state.play = null;
  const PLAY_HIGH = 60;      // the height of its band under the picture, as in index.html
  const SPEEDS = [0.1, 0.25, 0.5, 1, 2, 4];
  state.eyeFailed = false;
  // the measured field of view, as a picture of all directions: for each,
  // how far it is from the outline of what the left and the right eye see
  state.eyeField = null;
  state.eyeHeading = 0;
  // the size of what is drawn into: the page, or the picture of the screen
  // that eyeBegin makes
  const size = {w: 1, h: 1};
  // the width and the height of the screen, in any unit: a preview keeps that shape
  state.shape = null;
  if (preview) document.body.style.background = '#222';

  function problem(text) {
    state.problems += 1;
    statusBox.classList.remove('hidden');
    statusBox.textContent = String(text);
    if (state.connected) state.socket.send(JSON.stringify({type: 'error', text: String(text)}));
  }
  window.addEventListener('error', function (event) { problem(event.message + ' (' + event.lineno + ')'); });
  if (!gl) { problem('this browser has no WebGL'); return; }

  // ---------------------------------------------------------------- drawing
  function program(vertexText, fragmentText, names) {
    const made = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, vertexText], [gl.FRAGMENT_SHADER, fragmentText]]) {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, text);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(made, shader);
    }
    gl.linkProgram(made);
    if (!gl.getProgramParameter(made, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(made));
    const out = {id: made};
    for (const name of names) {
      out[name] = name.startsWith('a_') ? gl.getAttribLocation(made, name) : gl.getUniformLocation(made, name);
    }
    return out;
  }
  // the columns of a pattern can be narrower than the steps of a medium float
  const high = gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT).precision > 0;
  const precision = 'precision ' + (high ? 'highp' : 'mediump') + ' float;\n';
  const textured = program(
    'attribute vec3 a_pos; attribute vec2 a_uv; uniform mat4 u_view; uniform mat4 u_model; varying vec2 v_uv;\n' +
    'void main() { gl_Position = u_view * u_model * vec4(a_pos, 1.0); v_uv = a_uv; }',
    // texels that are fully clear are not drawn, so what is behind them shows.
    // A contrast below 1 brings every value towards the middle, and how solid
    // the picture is with it, as set_contrast of a Quad_image does
    precision + 'varying vec2 v_uv; uniform sampler2D u_tex; uniform float u_contrast;\n' +
    'void main() { vec4 c = texture2D(u_tex, v_uv); if (c.a < 0.004) discard;\n' +
    '  gl_FragColor = vec4(0.5 * (1.0 - u_contrast)) + u_contrast * c; }',
    ['a_pos', 'a_uv', 'u_view', 'u_model', 'u_tex', 'u_contrast']);
  // dots, and the disk of a spot: one colour
  const dots = program(
    'attribute vec3 a_pos; uniform mat4 u_view; uniform mat4 u_model; uniform float u_size;\n' +
    'void main() { gl_Position = u_view * u_model * vec4(a_pos, 1.0); gl_PointSize = u_size; }',
    precision + 'uniform vec3 u_color; void main() { gl_FragColor = vec4(u_color, 1.0); }',
    ['a_pos', 'u_view', 'u_model', 'u_size', 'u_color']);
  // a grating that drifts on a flat square, as holocore.stimuli.Grating
  // paints it: the square covers 90 degrees, u_sf is in cycles a radian,
  // u_o is the way it drifts, u_sd the width of its gaussian window
  // (radians, 0 for none) and u_phase where it is now
  const grating = program(
    'attribute vec3 a_pos; attribute vec2 a_uv; uniform mat4 u_view; uniform mat4 u_model; varying vec2 v_uv;\n' +
    'void main() { gl_Position = u_view * u_model * vec4(a_pos, 1.0); v_uv = a_uv; }',
    precision + 'varying vec2 v_uv; uniform float u_sf; uniform float u_phase; uniform float u_c; uniform float u_o;\n' +
    'uniform float u_sd;\n' +
    'void main() { vec2 p = (v_uv - 0.5) * 1.5707963;\n' +
    '  float lum = 0.498 * (1.0 + u_c * sin(6.2831853 * u_sf * (p.x * cos(u_o) + p.y * sin(u_o)) + u_phase));\n' +
    '  float a = u_sd > 0.0 ? exp(-dot(p, p) / (2.0 * u_sd * u_sd)) : 1.0;\n' +
    '  if (a < 0.004) discard; gl_FragColor = vec4(vec3(lum), a); }',
    ['a_pos', 'a_uv', 'u_view', 'u_model', 'u_sf', 'u_phase', 'u_c', 'u_o', 'u_sd']);
  // a grating on a sphere about the fly: painted by the direction from the
  // fly, so its stripes are as wide in degrees everywhere. They are the
  // circles at the same angle from the axis that lies across them (u_o, in
  // the plane that faces the middle of the stimulus). u_sf is in cycles a
  // radian, u_sd the width of its gaussian window about the middle (radians,
  // 0 for the whole field)
  const sphere = program(
    'attribute vec3 a_pos; uniform mat4 u_view; uniform mat4 u_model; varying vec3 v_dir;\n' +
    'void main() { gl_Position = u_view * u_model * vec4(a_pos, 1.0); v_dir = a_pos; }',
    precision + 'varying vec3 v_dir; uniform float u_sf; uniform float u_phase; uniform float u_c; uniform float u_o;\n' +
    'uniform float u_sd;\n' +
    'void main() { vec3 d = normalize(v_dir);\n' +
    '  float across = asin(clamp(d.x * cos(u_o) + d.y * sin(u_o), -1.0, 1.0));\n' +
    '  float lum = 0.498 * (1.0 + u_c * sin(6.2831853 * u_sf * across + u_phase));\n' +
    '  float a = 1.0;\n' +
    '  if (u_sd > 0.0) { float far = acos(clamp(-d.z, -1.0, 1.0)); a = exp(-far * far / (2.0 * u_sd * u_sd)); }\n' +
    '  if (a < 0.004) discard; gl_FragColor = vec4(vec3(lum), a); }',
    ['a_pos', 'u_view', 'u_model', 'u_sf', 'u_phase', 'u_c', 'u_o', 'u_sd']);
  const flat = program(
    'attribute vec2 a_pos; void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }',
    precision + 'uniform vec4 u_color; void main() { gl_FragColor = u_color; }',
    ['a_pos', 'u_color']);
  const patchBuffer = gl.createBuffer();

  // only these of red, green and blue are written from here on
  function useColors(letters) {
    gl.colorMask(letters.indexOf('r') >= 0, letters.indexOf('g') >= 0, letters.indexOf('b') >= 0, true);
  }
  // all of what is drawn into, black in every colour: what follows then
  // lights only the colours of the stimulus
  function startColors() {
    useColors('rgb');
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    useColors(state.colors.channels);
  }

  // ---- the brightness of the screen itself, made even.
  // With a correction set, a frame is drawn into a picture of the size of
  // the page, and this program puts that picture on the page, each pixel
  // with the part of its light that it keeps:
  // - u_skew (power, cosine): a flat screen is dimmer where it is seen at a
  //   slant, taken here as the cosine of the slant to a power. A pixel keeps
  //   (cosine / its own cosine) to that power, so all of the view shows what
  //   the part at the slant of that cosine shows. u_rect is the view on the
  //   page and u_tan the tangents at its left, right, bottom and top edge;
  // - u_crease (at, width, depth): a band along the fold, a bell curve
  //   across the page that takes away the part depth of the light in its
  //   middle.
  // The values of a picture are not light: they follow the sRGB curve. So a
  // value is turned into light, scaled, and turned back. A screen shows
  // whole values only, and one step of them is more than 1% of the light,
  // so the result is rounded up or down by a number that is fixed for each
  // pixel (interleaved gradient noise): over a few pixels the light is
  // right, and a smooth slope has no stripes. It does not change in time.
  const shader = program(
    'attribute vec2 a_pos; varying vec2 v_uv;\n' +
    'void main() { gl_Position = vec4(a_pos, 0.0, 1.0); v_uv = 0.5 * a_pos + 0.5; }',
    precision + 'varying vec2 v_uv; uniform sampler2D u_tex; uniform vec3 u_crease; uniform vec2 u_skew;\n' +
    'uniform vec4 u_rect; uniform vec4 u_tan;\n' +
    'vec3 light(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }\n' +
    'vec3 value(vec3 l) { return mix(l * 12.92, 1.055 * pow(l, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, l)); }\n' +
    'void main() { vec3 c = texture2D(u_tex, v_uv).rgb;\n' +
    '  float d = (v_uv.x - u_crease.x) / u_crease.y;\n' +
    '  float keep = 1.0 - u_crease.z * exp(-0.5 * d * d);\n' +
    '  if (u_skew.x > 0.0) { vec2 t = mix(u_tan.xz, u_tan.yw, (v_uv - u_rect.xy) / u_rect.zw);\n' +
    '    keep *= pow(u_skew.y * sqrt(1.0 + dot(t, t)), u_skew.x); }\n' +
    '  if (abs(keep - 1.0) < 0.0004) { gl_FragColor = vec4(c, 1.0); return; }\n' +
    '  float n = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));\n' +
    '  gl_FragColor = vec4(value(clamp(light(c) * keep, 0.0, 1.0)) + (n - 0.5) / 255.0, 1.0); }',
    ['a_pos', 'u_tex', 'u_crease', 'u_skew', 'u_rect', 'u_tan']);
  const shadeBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, shadeBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  let shadeTarget = null;

  function shadeOn() {
    const shade = state.shade;
    return !preview && !!shade && !state.shadeFailed && (shade.crease.depth !== 0 || shade.skew.power > 0);
  }

  // The frame that follows is drawn into the picture, if a correction is
  // set: true then, and shadeEnd puts it on the page
  function shadeBegin() {
    if (!shadeOn() || canvas.width < 1 || canvas.height < 1) return false;
    if (!shadeTarget || shadeTarget.width !== canvas.width || shadeTarget.height !== canvas.height) {
      if (shadeTarget) {
        gl.deleteFramebuffer(shadeTarget.frame);
        gl.deleteTexture(shadeTarget.texture);
        gl.deleteRenderbuffer(shadeTarget.depth);
      }
      const texture = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, canvas.width, canvas.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindTexture(gl.TEXTURE_2D, null);
      const depth = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_STENCIL, canvas.width, canvas.height);
      const frame = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_STENCIL_ATTACHMENT, gl.RENDERBUFFER, depth);
      shadeTarget = {frame: frame, texture: texture, depth: depth, width: canvas.width, height: canvas.height};
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        // this device cannot: the picture is drawn as it is, and the computer is told
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        state.shadeFailed = true;
        info();
        return false;
      }
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, shadeTarget.frame);
    return true;
  }

  function shadeEnd() {
    const shade = state.shade;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    startColors();
    gl.useProgram(shader.id);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, shadeTarget.texture);
    gl.uniform1i(shader.u_tex, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, shadeBuffer);
    gl.enableVertexAttribArray(shader.a_pos);
    gl.vertexAttribPointer(shader.a_pos, 2, gl.FLOAT, false, 0, 0);
    gl.uniform3f(shader.u_crease, shade.crease.at, Math.max(shade.crease.width, 1e-5), shade.crease.depth);
    // the whole page with the band of the crease alone, and then each view
    // again with what its slant asks for besides
    gl.uniform2f(shader.u_skew, 0, 1);
    gl.uniform4f(shader.u_rect, 0, 0, 1, 1);
    gl.uniform4f(shader.u_tan, 0, 0, 0, 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    if (shade.skew.power > 0) {
      gl.enable(gl.SCISSOR_TEST);
      gl.uniform2f(shader.u_skew, shade.skew.power, shade.skew.cosine);
      for (const view of shade.views) {
        const part = pixels(view.rect);
        if (part[2] < 1 || part[3] < 1) continue;
        gl.scissor(part[0], part[1], part[2], part[3]);
        gl.uniform4f(shader.u_rect, part[0] / canvas.width, part[1] / canvas.height,
                     part[2] / canvas.width, part[3] / canvas.height);
        gl.uniform4f(shader.u_tan, view.tan[0], view.tan[1], view.tan[2], view.tan[3]);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      gl.disable(gl.SCISSOR_TEST);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  function resize() {
    const ratio = window.devicePixelRatio || 1;
    // a recording that is played back has its band at the bottom
    const room = Math.max(window.innerHeight - (state.play ? PLAY_HIGH : 0), 1);
    if (preview && state.look !== 'screen') {
      // what the fly sees has the whole window
      canvas.style.width = window.innerWidth + 'px';
      canvas.style.height = room + 'px';
      canvas.style.left = '0px';
      canvas.style.top = '0px';
    } else if (preview && state.shape) {
      // as large as the window lets it be in the shape of the screen, in its middle
      const fit = Math.min(window.innerWidth / state.shape[0], room / state.shape[1]);
      const wide = Math.max(Math.floor(state.shape[0] * fit), 1), high = Math.max(Math.floor(state.shape[1] * fit), 1);
      canvas.style.width = wide + 'px';
      canvas.style.height = high + 'px';
      canvas.style.left = Math.floor((window.innerWidth - wide) / 2) + 'px';
      canvas.style.top = Math.floor((room - high) / 2) + 'px';
    }
    const width = Math.round(canvas.clientWidth * ratio), height = Math.round(canvas.clientHeight * ratio);
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
  }

  // ---- what the fly sees of the screen (a preview only).
  // The frame is drawn into a picture, as the screen shows it, and this
  // program puts it on the page as seen from where the fly is: each pixel
  // of the page stands for a direction (a fisheye with straight ahead in
  // its middle and straight back at its rim, or a map of all directions
  // that keeps areas), the direction is turned by the heading of the fly,
  // and the view that shows it gives the colour. Dark blue-gray is where no
  // view shows anything, black where neither eye looks. The lines: a grid
  // every 30 degrees, in red the zone that both eyes see, in green and blue
  // where the right and the left eye stop seeing elsewhere. The same
  // numbers as holocore/eyes.py, which says where they are from: the
  // outlines are read from a table that was made from the axes of the
  // ommatidia (u_field: the degrees from each direction to the outline of
  // the left and of the right eye, negative inside it), or, without it,
  // worked out from a few angles. A line of the table is where that
  // distance is near 0: how fast it changes from pixel to pixel says how
  // many degrees a pixel is there, so the line is as wide everywhere.
  const slopes = !!gl.getExtension('OES_standard_derivatives');
  const eye = program(
    'attribute vec2 a_pos; varying vec2 v_uv;\n' +
    'void main() { gl_Position = vec4(a_pos, 0.0, 1.0); v_uv = 0.5 * a_pos + 0.5; }',
    (slopes ? '#extension GL_OES_standard_derivatives : enable\n' : '') +
    precision + 'varying vec2 v_uv; uniform sampler2D u_tex; uniform vec2 u_scale; uniform float u_map;\n' +
    'uniform sampler2D u_field; uniform float u_measured; uniform float u_span;\n' +
    'uniform vec2 u_turn; uniform float u_deg; uniform int u_count; uniform mat4 u_mats[8]; uniform vec4 u_rects[8];\n' +
    'uniform vec4 u_bino; uniform vec4 u_blind;\n' +
    'const float PI = 3.14159265;\n' +
    'float taper(float e, vec2 lim) { float l = e >= 0.0 ? lim.x : lim.y;\n' +
    '  return (l <= 0.0 || abs(e) >= l) ? 0.0 : cos(0.5 * PI * e / l); }\n' +
    'float wrapped(float a, float s) { return abs(mod(a + 0.5 * s, s) - 0.5 * s); }\n' +
    'void main() { vec2 p = (v_uv - 0.5) * u_scale; vec3 d;\n' +
    '  if (u_map < 0.5) { float r = length(p);\n' +
    '    if (r > 1.0) { gl_FragColor = vec4(0.13, 0.13, 0.13, 1.0); return; }\n' +
    '    float th = r * PI; float s = sin(th);\n' +
    '    d = r > 0.00001 ? vec3(s * p.x / r, s * p.y / r, -cos(th)) : vec3(0.0, 0.0, -1.0);\n' +
    '  } else { vec2 q = p * 2.8284271; float k = 1.0 - q.x * q.x / 16.0 - q.y * q.y / 4.0;\n' +
    '    if (k < 0.5) { gl_FragColor = vec4(0.13, 0.13, 0.13, 1.0); return; }\n' +
    '    float z = sqrt(k); float lon = 2.0 * atan(z * q.x, 2.0 * (2.0 * k - 1.0));\n' +
    '    float lat = asin(clamp(z * q.y, -1.0, 1.0));\n' +
    '    d = vec3(cos(lat) * sin(lon), sin(lat), -cos(lat) * cos(lon)); }\n' +
    '  float az = degrees(atan(d.x, -d.z)); float el = degrees(asin(clamp(d.y, -1.0, 1.0)));\n' +
    '  float c = cos(radians(el)); float tb = taper(el, u_bino.zw); float tg = taper(el, u_blind.zw);\n' +
    '  float nasalR = u_bino.x * tb; float nasalL = u_bino.y * tb;\n' +
    '  float backR = 180.0 - u_blind.y * tg; float backL = 180.0 - u_blind.x * tg;\n' +
    '  bool right; bool left; float sl = 1.0; float sr = 1.0; float wl = u_deg; float wr = u_deg;\n' +
    '  if (u_measured > 0.5) { vec4 f = texture2D(u_field, vec2(az / 360.0 + 0.5, el / 180.0 + 0.5));\n' +
    '    sl = (f.r * 255.0 - 128.0) * u_span / 127.0; sr = (f.a * 255.0 - 128.0) * u_span / 127.0;\n' +
    (slopes ? '    wl = min(length(vec2(dFdx(sl), dFdy(sl))), 3.0 * u_deg);\n' +
              '    wr = min(length(vec2(dFdx(sr), dFdy(sr))), 3.0 * u_deg);\n' : '') +
    '    left = sl < 0.0; right = sr < 0.0;\n' +
    '  } else { right = az >= -nasalR && az <= backR; left = az <= nasalL && az >= -backL; }\n' +
    '  vec3 col = vec3(0.0);\n' +
    '  if (right || left) { col = vec3(0.07, 0.08, 0.10);\n' +
    '    vec3 w = vec3(u_turn.x * d.x + u_turn.y * d.z, d.y, -u_turn.y * d.x + u_turn.x * d.z);\n' +
    '    for (int i = 0; i < 8; i++) { if (i >= u_count) break;\n' +
    '      vec4 clip = u_mats[i] * vec4(w, 1.0);\n' +
    '      if (clip.w > 0.0 && abs(clip.x) <= clip.w && abs(clip.y) <= clip.w) {\n' +
    '        col = texture2D(u_tex, u_rects[i].xy + (clip.xy / clip.w * 0.5 + 0.5) * u_rects[i].zw).rgb; break; } } }\n' +
    // a fisheye draws a degree along a circle around straight ahead longer the
    // farther back it is: lines are made thinner by that much (thinning in eyes.py)
    '  float lw = 1.2 * u_deg; float fe = 1.0; float fa = 1.0;\n' +
    '  if (u_map < 0.5) { float ah = c * cos(radians(az)); float off = sqrt(max(1.0 - ah * ah, 0.00000001));\n' +
    '    float an = acos(clamp(ah, -1.0, 1.0)); float sq = an > 0.0001 ? off / an : 1.0; sq = sq * sq;\n' +
    '    float aw = sin(radians(el)) * cos(radians(az)) / off; aw = min(aw * aw, 1.0);\n' +
    '    fe = sqrt(aw + (1.0 - aw) * sq); fa = sqrt(1.0 - aw + aw * sq); }\n' +
    '  if (wrapped(el, 30.0) < 0.5 * lw * fe || (abs(el) < 80.0 && wrapped(az, 30.0) * c < 0.5 * lw * fa)) col = mix(col, vec3(1.0), 0.16);\n' +
    '  lw = lw * fa;\n' +
    '  if (u_measured > 0.5) { bool el_ = abs(sl) < 1.2 * wl; bool er = abs(sr) < 1.2 * wr;\n' +
    '    if ((el_ && right) || (er && left)) col = vec3(0.769, 0.306, 0.322);\n' +
    '    if (er && !left) col = vec3(0.333, 0.659, 0.408);\n' +
    '    if (el_ && !right) col = vec3(0.298, 0.447, 0.690);\n' +
    '  } else {\n' +
    '    if (tb > 0.0 && (abs(az + nasalR) * c < lw || abs(az - nasalL) * c < lw)) col = vec3(0.769, 0.306, 0.322);\n' +
    '    if (tg > 0.0 && abs(az - backR) * c < lw) col = vec3(0.333, 0.659, 0.408);\n' +
    '    if (tg > 0.0 && abs(az + backL) * c < lw) col = vec3(0.298, 0.447, 0.690); }\n' +
    '  gl_FragColor = vec4(col, 1.0); }',
    ['a_pos', 'u_tex', 'u_scale', 'u_map', 'u_turn', 'u_deg', 'u_count', 'u_mats[0]', 'u_rects[0]', 'u_bino', 'u_blind',
     'u_field', 'u_measured', 'u_span']);

  // the table of the measured field of view, from the computer: a picture
  // of all directions, azimuths across (they wrap around) and elevations up
  function loadEyeField(info) {
    state.eyeField = null;
    fetch('/eyefield.bin' + location.search).then(function (answer) {
      if (!answer.ok) throw new Error(answer.status);
      return answer.arrayBuffer();
    }).then(function (data) {
      const bytes = new Uint8Array(data);
      if (bytes.length !== info.cols * info.rows * 2) return;
      const texture = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE_ALPHA, info.cols, info.rows, 0, gl.LUMINANCE_ALPHA, gl.UNSIGNED_BYTE, bytes);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindTexture(gl.TEXTURE_2D, null);
      state.eyeField = {texture: texture, span: info.span};
    }).catch(function () {});      // without it the outlines are those of the angles
  }
  let eyeTarget = null;

  // a picture to draw into, of this size
  function makeTarget(width, height, filter) {
    const texture = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);
    const depth = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_STENCIL, width, height);
    const frame = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_STENCIL_ATTACHMENT, gl.RENDERBUFFER, depth);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return {frame: frame, texture: texture, depth: depth, width: width, height: height, ok: ok};
  }

  // The frame that follows is drawn into a picture of the screen, if the
  // preview shows what the fly sees: true then, and eyeEnd puts it on the page
  function eyeBegin() {
    if (!preview || state.look === 'screen' || !state.eye || !state.eye.views.length || state.eyeFailed) return false;
    // as the screen is shaped, 1024 high (2048 across at the most)
    const shape = state.shape || [canvas.width, canvas.height];
    const high = 1024, wide = Math.max(Math.min(Math.round(high * shape[0] / shape[1]), 2048), 16);
    if (!eyeTarget || eyeTarget.width !== wide || eyeTarget.height !== high) {
      eyeTarget = makeTarget(wide, high, gl.LINEAR);
      if (!eyeTarget.ok) { state.eyeFailed = true; return false; }
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, eyeTarget.frame);
    return true;
  }

  function eyeEnd(heading) {
    const views = state.eye.views.slice(0, 8), field = state.eye.field;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    useColors('rgb');
    gl.useProgram(eye.id);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, eyeTarget.texture);
    gl.uniform1i(eye.u_tex, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, shadeBuffer);
    gl.enableVertexAttribArray(eye.a_pos);
    gl.vertexAttribPointer(eye.a_pos, 2, gl.FLOAT, false, 0, 0);
    // p of the program: 1 is the rim of the fisheye, and the end of the map,
    // which is half as high. A little room is left around either
    const across = canvas.width / Math.max(canvas.height, 1), map = state.look === 'map', room = 1.04;
    const scale = map ? (across >= 2 ? [room * across, room] : [room * 2, room * 2 / across])
                      : [2 * room * Math.max(across, 1), 2 * room * Math.max(1 / across, 1)];
    gl.uniform2f(eye.u_scale, scale[0], scale[1]);
    gl.uniform1f(eye.u_map, map ? 1 : 0);
    gl.uniform2f(eye.u_turn, Math.cos(heading), Math.sin(heading));
    gl.uniform1f(eye.u_deg, 180 * scale[0] / Math.max(canvas.width, 1));
    gl.uniform1i(eye.u_count, views.length);
    const mats = new Float32Array(16 * 8), rects = new Float32Array(4 * 8);
    views.forEach(function (view, i) { mats.set(view.matrix, 16 * i); rects.set(view.rect, 4 * i); });
    gl.uniformMatrix4fv(eye['u_mats[0]'], false, mats);
    gl.uniform4fv(eye['u_rects[0]'], rects);
    gl.uniform4f(eye.u_bino, field.binocular_left, field.binocular_right, field.binocular_up, field.binocular_down);
    gl.uniform4f(eye.u_blind, field.blind_left, field.blind_right, field.blind_up, field.blind_down);
    const table = state.eye.table && state.eyeField ? state.eyeField : null;
    gl.uniform1f(eye.u_measured, table ? 1 : 0);
    gl.uniform1f(eye.u_span, table ? table.span : 1);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, table ? table.texture : null);
    gl.uniform1i(eye.u_field, 1);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, null);
    state.eyeHeading = heading;
  }

  function bytes(text) {
    const raw = atob(text), out = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
    return out;
  }

  function buildScene(msg) {
    // free what the scene before this one used
    if (state.scene) {
      for (const stim of state.scene.stimuli) {
        gl.deleteBuffer(stim.verts);
        if (stim.coords) gl.deleteBuffer(stim.coords);
        if (stim.inds) gl.deleteBuffer(stim.inds);
        for (const texture of stim.textures || []) gl.deleteTexture(texture);
      }
    }
    const scene = {run: msg.run, name: msg.name, background: msg.background, columns: msg.columns, stimuli: [],
                   tracked: msg.tracked !== false,
                   views: msg.views.map(function (view) {
                     return {name: view.name, rect: view.rect, matrix: new Float32Array(view.matrix)};
                   })};
    for (const item of msg.stimuli) {
      const stim = {name: item.name, kind: item.kind, order: item.order, size: item.size || 1,
                    color: item.color || [1, 1, 1], grating: item.grating || null};
      stim.verts = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, stim.verts);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(item.verts), gl.STATIC_DRAW);
      stim.count = item.verts.length / 3;
      if (item.kind === 'cylinder') {
        stim.coords = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, stim.coords);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(item.coords), gl.STATIC_DRAW);
        stim.inds = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, stim.inds);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(item.inds), gl.STATIC_DRAW);
        stim.count = item.inds.length;
        // the pictures: the pattern as it was made, then one for each blur that
        // a test asks for. The first row of a picture is the bottom of the cylinder
        stim.textures = [];
        for (const image of item.images) {
          const texture = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, texture);
          gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, item.cols, item.rows, 0, gl.RGBA, gl.UNSIGNED_BYTE, bytes(image));
          const filter = state.display.texture_filter === 'nearest' ? gl.NEAREST : gl.LINEAR;
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          stim.textures.push(texture);
        }
      } else if (item.kind === 'patch') {
        stim.coords = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, stim.coords);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(item.coords), gl.STATIC_DRAW);
      }
      scene.stimuli.push(stim);
    }
    // those with a higher order are drawn later, in front
    scene.drawn = scene.stimuli.slice().sort(function (a, b) { return a.order - b.order; });
    state.scene = scene;
    state.test = null;
    state.rows = [];
  }

  // a move and then a turn about the fly (the vertical axis), column by
  // column: a point q of a stimulus is seen at R(angle) (q + pos), as
  // holocore.build draws what it moves (see VirtualObject.update_position)
  function modelMatrix(angle, pos) {
    const c = Math.cos(angle), s = Math.sin(angle);
    return new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0,
                             c * pos[0] + s * pos[2], pos[1], -s * pos[0] + c * pos[2], 1]);
  }

  // turns about the three axes, and the product of two matrixes (column by
  // column, as WebGL takes them)
  function turnX(angle) {
    const c = Math.cos(angle), s = Math.sin(angle);
    return new Float32Array([1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]);
  }
  function turnY(angle) {
    const c = Math.cos(angle), s = Math.sin(angle);
    return new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]);
  }
  function turnZ(angle) {
    const c = Math.cos(angle), s = Math.sin(angle);
    return new Float32Array([c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  }
  function times(a, b) {
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++) for (let row = 0; row < 4; row++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += a[k * 4 + row] * b[col * 4 + k];
      out[col * 4 + row] = sum;
    }
    return out;
  }

  // where a stimulus is drawn. A spot or a patch is made straight ahead: it is
  // raised to its elevation and then turned about the fly. Points that the fly
  // pitches and rolls past: the world, moved and turned as above, is turned
  // again about the axes of a fly that faces `yaw` (tilt: the pitch and the
  // roll of the world), as set_state of a Movable in holocore.stimuli has it
  function placeMatrix(what) {
    if (what.rise !== null) return times(turnY(what.angle), turnX(what.rise));
    const model = modelMatrix(what.angle, what.pos);
    if (!what.tilt) return model;
    return times(turnY(what.yaw), times(turnX(what.tilt[0]), times(turnZ(what.tilt[1]),
                 times(turnY(-what.yaw), model))));
  }

  // the value of this frame from a list of one for each frame (see the top)
  function pick(list, byFrame, test, time) {
    if (list.length === 1) return list[0];
    const k = byFrame ? test.count : Math.max(Math.round(time * test.freq), 0);
    // a test that lasts one round of it stops at its end: the rest wrap
    return list[test.once ? Math.min(k, list.length - 1) : k % list.length];
  }

  // the part of the canvas, in whole pixels, of a rectangle given in parts of
  // the page: left, bottom, width, height. Two that touch share an edge
  function pixels(rect) {
    const x0 = Math.round(rect[0] * size.w), y0 = Math.round(rect[1] * size.h);
    const x1 = Math.round((rect[0] + rect[2]) * size.w), y1 = Math.round((rect[1] + rect[3]) * size.h);
    return [x0, y0, Math.max(x1 - x0, 0), Math.max(y1 - y0, 0)];
  }

  // lit: how light, from 0 to 1 (true for 1)
  function drawPatch(lit) {
    const corner = state.patch.corner;
    if (corner === 'off') return;
    let high = 2 * state.patch.size, wide = high * size.h / size.w;
    let x0 = corner.endsWith('left') ? -1 : 1 - wide, y0 = corner.startsWith('bottom') ? -1 : 1 - high;
    if (state.patch.rect) {
      // where the reference light of the layout is
      const rect = state.patch.rect;
      x0 = 2 * rect[0] - 1; y0 = 2 * rect[1] - 1; wide = 2 * rect[2]; high = 2 * rect[3];
    }
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(flat.id);
    gl.bindBuffer(gl.ARRAY_BUFFER, patchBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([x0, y0, x0 + wide, y0, x0, y0 + high, x0 + wide, y0 + high]),
                  gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(flat.a_pos);
    gl.vertexAttribPointer(flat.a_pos, 2, gl.FLOAT, false, 0, 0);
    const value = lit === true ? 1 : Number(lit) || 0;
    // black in every colour where the patch is, and then its light in its own
    useColors('rgb');
    if (state.colors.patch_channels !== 'rgb') {
      gl.uniform4f(flat.u_color, 0, 0, 0, 1);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      useColors(state.colors.patch_channels);
    }
    gl.uniform4f(flat.u_color, value, value, value, 1);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    useColors('rgb');
  }

  function frame(stamp) {
    requestAnimationFrame(frame);
    resize();
    // how often this screen is really redrawn
    if (isFinite(state.lastStamp)) {
      state.steps.push(stamp - state.lastStamp);
      if (state.steps.length > 240) state.steps.shift();
      if (state.frames % 30 === 0 && state.steps.length > 20) {
        const sorted = state.steps.slice().sort(function (a, b) { return a - b; });
        state.refresh = 1000 / sorted[sorted.length >> 1];
      }
    }
    const passed = isFinite(state.lastStamp) ? (stamp - state.lastStamp) / 1000 : 0;
    state.lastStamp = stamp;
    state.frames += 1;
    const scene = state.scene, test = state.test;
    const now = stamp / 1000 + state.offset;       // the time of this frame on the clock of the computer
    // a recording that is played back: the frame of it to show now (shot),
    // and what its test or rest says that the frame does not (shotTest)
    const play = preview && scene && state.play ? state.play : null;
    let shot = null, shotTest = null;
    if (play) {
      playStep(passed);
      shot = play.rows.subarray(play.index * play.cols, (play.index + 1) * play.cols);
      shotTest = shot[4] >= 0 ? (play.tests[shot[4]] || null) : null;
    }
    // a preview of what the fly sees draws the screen into a picture first
    const eyed = eyeBegin();
    size.w = eyed ? eyeTarget.width : canvas.width;
    size.h = eyed ? eyeTarget.height : canvas.height;
    gl.viewport(0, 0, size.w, size.h);
    if (!scene) {
      // nothing runs: gray, as the window of the rig is between experiments,
      // with the patch, so that a photodiode can be put on it and tried
      // The brightness of the screen is made even here too: this plain
      // gray is what to look at while the numbers for it are found
      const evened = shadeBegin();
      gl.disable(gl.SCISSOR_TEST);
      startColors();
      gl.clearColor(0.5, 0.5, 0.5, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (evened) shadeEnd();
      const shines = state.flashLeft > 0;
      if (shines) state.flashLeft -= 1;
      drawPatch(shines);
      if (eyed) eyeEnd(0);
      if (state.frames % 30 === 0) showStatus();
      return;
    }
    // the newest heading, a little ahead if a prediction is asked for
    let heading = NaN, number = -1;
    const sample = state.sample;
    if (sample) {
      number = sample.number;
      heading = state.display.heading === 'raw' ? sample.raw : sample.smooth;
      if (state.display.predict > 0 && isFinite(sample.velocity)) {
        const limit = state.display.predict_limit * Math.PI / 180;
        heading += Math.max(-limit, Math.min(limit, sample.velocity * state.display.predict));
      }
    }
    // an experiment without the camera: the fly faces straight ahead
    if (!scene.tracked) heading = 0;
    if (play) { heading = shot[3]; number = shot[2]; }
    const time = play ? (shotTest ? Math.max(shot[1] - shotTest.start, 0) : 0) :
                 (test ? Math.max(now - test.time, 0) : 0);
    // a preview is where the screen should be by now, however many frames it drew itself
    if (preview && test && !play) test.count = Math.max(Math.round(time * test.freq), 0);
    // the background: that of the experiment, or what the test says
    let bg = scene.background, ground = NaN;
    if (play) {
      if (shotTest && shotTest.ground) bg = shotTest.ground;
      if (isFinite(shot[7])) { ground = shot[7]; bg = [ground, ground, ground]; }
    } else if (test && test.ground) {
      if (test.ground.color) {
        bg = test.ground.color;
      } else {
        const k = test.count;
        // a flicker of the whole field. A test of one round of it ends dark
        ground = (test.once && k >= test.ground.levels.length) ? 0 : pick(test.ground.levels, true, test, time);
        bg = [ground, ground, ground];
      }
    }
    // with a correction of the brightness of the screen, all of this is
    // drawn into a picture first. The patch is drawn after it, as it is
    const shaded = shadeBegin();
    gl.disable(gl.SCISSOR_TEST);
    startColors();
    gl.clearColor(bg[0], bg[1], bg[2], 1);
    gl.clearDepth(1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    const row = play ? [shot[0], shot[1], shot[2], shot[3], shot[4], 0, shot[6], shot[7]] :
                [stamp, now, number, heading, test ? test.row : -1, 0, test ? test.count : -1, ground];
    const drawn = {};
    if (play) {
      // what the page reported of each stimulus for this frame
      for (const stim of scene.stimuli) {
        const at = play.at[stim.name], angle = shot[at];
        if (!isFinite(angle)) continue;
        const points = stim.kind === 'points';
        const placed = stim.kind === 'spot' || stim.kind === 'patch' || stim.kind === 'sphere';
        drawn[stim.name] = {
          // the grating that a sphere showed (cycles a degree in the file)
          image: stim.kind === 'sphere' ? {index: shot[at + 3], sf: shot[at + 4] * 180 / Math.PI, o: shot[at + 5],
                                           phase: shot[at + 6]} : null,
          angle: angle, shown: shot[at + 1] === 1,
          pos: points ? [shot[at + 2], shot[at + 3], shot[at + 4]] : [0, 0, 0],
          rise: placed ? shot[at + 2] : null,
          yaw: isFinite(heading) ? heading : (shotTest ? shotTest.start_heading || 0 : 0),
          tilt: points && (shot[at + 5] || shot[at + 6]) ? [shot[at + 5], shot[at + 6]] : null,
          picture: (shotTest && shotTest.pictures[stim.name]) || 0,
          contrast: points || placed || !isFinite(shot[at + 2]) ? 1 : shot[at + 2]};
      }
    } else if (test) {
      for (const stim of scene.stimuli) {
        const item = test.items[stim.name];
        if (!item) continue;
        const used = isFinite(heading) ? heading : item.start;
        const byFrame = item.by === 'frame';
        let angle = item.gain * (used - item.start) + item.start + item.offset +
                    item.velocity * Math.max(time - (item.delay || 0), 0);
        if (item.angles) angle += pick(item.angles, byFrame, test, time);
        let rise = null;
        if (item.place) {
          // azimuths count to the right, and a stimulus is turned to the left
          angle -= pick(item.place.az, byFrame, test, time);
          rise = pick(item.place.el, byFrame, test, time);
        }
        if (item.step) {
          // the fly travels: the world slides by the step of this frame along
          // the axes of the fly (to its right, up, to its back), turned to
          // where it faces now, or faced at the start (see update_position of
          // a VirtualObject in holocore.camera)
          const way = (item.relative ? used : item.start) - angle, c = Math.cos(way), s = Math.sin(way);
          item.pos[0] += (item.step[0] * c + item.step[2] * s) * passed;
          item.pos[1] += item.step[1] * passed;
          item.pos[2] += (-item.step[0] * s + item.step[2] * c) * passed;
        }
        const contrast = item.contrasts ? pick(item.contrasts, false, test, time) :
                         (item.contrast === undefined ? 1 : item.contrast);
        // the grating of a sphere: the one of this step of its subspace, or its own
        let image = null, over = false;
        if (stim.kind === 'sphere') {
          const g = stim.grating;
          if (item.images) {
            const set = item.images, steps = set.order.length, k = Math.floor(test.count / set.hold);
            // a test of one round shows nothing after it: the rest start over
            over = test.once && k >= steps;
            const which = set.order[over ? steps - 1 : k % steps];
            image = {index: which, sf: set.table[3 * which], o: set.table[3 * which + 1], phase: set.table[3 * which + 2]};
          } else {
            const turns = g.tf * time;
            image = {index: -1, sf: g.sf, o: g.orientation, phase: g.phase - 2 * Math.PI * (turns - Math.floor(turns))};
          }
        }
        drawn[stim.name] = {angle: angle, shown: item.shown && !over, pos: item.pos, rise: rise, yaw: used, image: image,
                            tilt: item.tilt ? [item.tilt[0] * time, item.tilt[1] * time] : null,
                            picture: item.picture || 0, contrast: contrast};
      }
    }
    if (test || play) {
      // every view draws the same stimuli, in its own part of the page
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.SCISSOR_TEST);
      for (const view of scene.views) for (const stim of scene.drawn) {
        const what = drawn[stim.name];
        if (!what || !what.shown) continue;
        const part = pixels(view.rect);
        gl.viewport(part[0], part[1], part[2], part[3]);
        // a dot at the edge of a view does not reach into the next one
        gl.scissor(part[0], part[1], part[2], part[3]);
        const model = placeMatrix(what);
        if (stim.kind === 'cylinder') {
          gl.useProgram(textured.id);
          gl.uniformMatrix4fv(textured.u_view, false, view.matrix);
          gl.uniformMatrix4fv(textured.u_model, false, model);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, stim.textures[what.picture] || stim.textures[0]);
          gl.uniform1i(textured.u_tex, 0);
          gl.uniform1f(textured.u_contrast, what.contrast);
          gl.bindBuffer(gl.ARRAY_BUFFER, stim.verts);
          gl.enableVertexAttribArray(textured.a_pos);
          gl.vertexAttribPointer(textured.a_pos, 3, gl.FLOAT, false, 0, 0);
          gl.bindBuffer(gl.ARRAY_BUFFER, stim.coords);
          gl.enableVertexAttribArray(textured.a_uv);
          gl.vertexAttribPointer(textured.a_uv, 2, gl.FLOAT, false, 0, 0);
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, stim.inds);
          gl.drawElements(gl.TRIANGLES, stim.count, gl.UNSIGNED_SHORT, 0);
        } else if (stim.kind === 'patch') {
          const g = stim.grating, turns = g.tf * time;
          gl.useProgram(grating.id);
          gl.uniformMatrix4fv(grating.u_view, false, view.matrix);
          gl.uniformMatrix4fv(grating.u_model, false, model);
          gl.uniform1f(grating.u_sf, g.sf);
          // only the part of a round, so that the number stays small
          gl.uniform1f(grating.u_phase, -2 * Math.PI * (turns - Math.floor(turns)));
          gl.uniform1f(grating.u_c, g.contrast);
          gl.uniform1f(grating.u_o, g.orientation);
          gl.uniform1f(grating.u_sd, g.window);
          gl.bindBuffer(gl.ARRAY_BUFFER, stim.verts);
          gl.enableVertexAttribArray(grating.a_pos);
          gl.vertexAttribPointer(grating.a_pos, 3, gl.FLOAT, false, 0, 0);
          gl.bindBuffer(gl.ARRAY_BUFFER, stim.coords);
          gl.enableVertexAttribArray(grating.a_uv);
          gl.vertexAttribPointer(grating.a_uv, 2, gl.FLOAT, false, 0, 0);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        } else if (stim.kind === 'sphere') {
          gl.useProgram(sphere.id);
          gl.uniformMatrix4fv(sphere.u_view, false, view.matrix);
          gl.uniformMatrix4fv(sphere.u_model, false, model);
          gl.uniform1f(sphere.u_sf, what.image.sf);
          gl.uniform1f(sphere.u_phase, what.image.phase);
          gl.uniform1f(sphere.u_c, stim.grating.contrast);
          gl.uniform1f(sphere.u_o, what.image.o);
          gl.uniform1f(sphere.u_sd, stim.grating.window);
          gl.bindBuffer(gl.ARRAY_BUFFER, stim.verts);
          gl.enableVertexAttribArray(sphere.a_pos);
          gl.vertexAttribPointer(sphere.a_pos, 3, gl.FLOAT, false, 0, 0);
          gl.drawArrays(gl.TRIANGLES, 0, stim.count);
        } else {
          // dots, or the disk of a spot (a fan about its middle)
          gl.useProgram(dots.id);
          gl.uniformMatrix4fv(dots.u_view, false, view.matrix);
          gl.uniformMatrix4fv(dots.u_model, false, model);
          gl.uniform1f(dots.u_size, stim.size * (window.devicePixelRatio || 1));
          gl.uniform3f(dots.u_color, stim.color[0], stim.color[1], stim.color[2]);
          gl.bindBuffer(gl.ARRAY_BUFFER, stim.verts);
          gl.enableVertexAttribArray(dots.a_pos);
          gl.vertexAttribPointer(dots.a_pos, 3, gl.FLOAT, false, 0, 0);
          gl.drawArrays(stim.kind === 'spot' ? gl.TRIANGLE_FAN : gl.POINTS, 0, stim.count);
        }
      }
    }
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, size.w, size.h);
    if (shaded) shadeEnd();
    // the patch for the photodiode. In an experiment with a light of its own
    // it shows what the light of the test says: a level, or one for each frame
    // (after one round of a test that lasts just that, dark). Otherwise it is
    // light for a few frames at the start of a test and at every change
    let lit = state.flashLeft > 0 ? 1 : 0;
    if (state.flashLeft > 0) state.flashLeft -= 1;
    if (play) {
      lit = shot[5];
    } else if (test && test.light) {
      const light = test.light;
      if (light.levels) {
        lit = (test.once && test.count >= light.levels.length) ? 0 : pick(light.levels, true, test, time);
      } else {
        lit = light.level;
      }
    }
    drawPatch(lit);
    row[5] = lit;
    // the picture of the screen is done: as the fly sees it, turned by its heading
    if (eyed) eyeEnd(isFinite(heading) ? heading : 0);
    // what this frame was, for the data file
    for (const stim of scene.stimuli) {
      const what = drawn[stim.name];
      row.push(what ? what.angle : NaN, what && what.shown ? 1 : 0);
      if (stim.kind === 'points') {
        const pos = what ? what.pos : [NaN, NaN, NaN];
        row.push(pos[0], pos[1], pos[2]);
        // how far the world is pitched and rolled about the fly
        const tilt = what && what.tilt ? what.tilt : [0, 0];
        row.push(tilt[0], tilt[1]);
      } else if (stim.kind === 'sphere') {
        // its elevation, and the grating of this frame: its number in the set,
        // its cycles a degree, its orientation and its phase
        const image = what && what.shown ? what.image : null;
        row.push(what ? what.rise : NaN, image ? image.index : NaN, image ? image.sf * Math.PI / 180 : NaN,
                 image ? image.o : NaN, image ? image.phase : NaN);
      } else if (stim.kind === 'spot' || stim.kind === 'patch') {
        row.push(what ? what.rise : NaN);
      } else {
        row.push(what ? what.contrast : NaN);
      }
    }
    if (test && !preview) {
      test.count += 1;
      // a test that lasts as long as a list of frames: tell the server when the
      // whole list is drawn, and one frame after it (see Hub.run)
      if (test.once && !test.told && test.count > test.frames) {
        test.told = true;
        if (state.connected) state.socket.send(JSON.stringify({type: 'done', run: state.scene.run, row: test.row}));
      }
    }
    state.rows.push(row);
    state.last = row;
    // for checking from outside: holo.snap = true keeps the picture of the
    // next frame with its numbers (holo.snap = 'flash': of the next one
    // with the patch lit)
    if (state.snap === true || (state.snap === 'flash' && lit > 0)) {
      state.snap = false;
      state.snapshot = {row: row, columns: scene.columns, width: canvas.width, height: canvas.height,
                        views: scene.views.map(function (view) { return {name: view.name, part: pixels(view.rect)}; }),
                        image: canvas.toDataURL('image/png')};
    }
    if (state.rows.length >= state.display.report_every) report();
    if (state.frames % 30 === 0) showStatus();
  }

  function report() {
    const rows = state.rows, scene = state.scene;
    state.rows = [];
    if (!rows.length || !scene || !state.connected || preview) return;
    const cols = rows[0].length, out = new Float64Array(3 + rows.length * cols);
    out[0] = state.codes.frames;
    out[1] = scene.run;
    out[2] = cols;
    for (let i = 0; i < rows.length; i++) out.set(rows[i], 3 + i * cols);
    state.socket.send(out.buffer);
  }

  // ---- the menu of a preview on the computer: which of red, green and blue
  // the screen uses, for the stimulus and for the patch of the photodiode.
  // A tick asks the computer, and the ticks then follow what it answers, so
  // they always show what the screen has. Not while an experiment runs
  const colorBox = document.getElementById('colors');
  const colorNote = document.getElementById('colornote');
  const keepButton = document.getElementById('keepcolors');

  function showColors() {
    const running = !!state.scene;
    colorBox.classList.toggle('hidden', !preview || !state.controls || !state.connected);
    for (const box of colorBox.querySelectorAll('input')) {
      box.checked = state.colors[box.dataset.of].indexOf(box.dataset.letter) >= 0;
      box.disabled = running;
      box.parentNode.classList.toggle('off', running);
    }
    keepButton.disabled = running;
    if (running) colorNote.textContent = 'set between experiments';
    else if (colorNote.textContent === 'set between experiments') colorNote.textContent = '';
  }

  colorBox.addEventListener('change', function (event) {
    const of = event.target.dataset.of;
    if (!of || !state.connected) return;
    let letters = '';
    for (const box of colorBox.querySelectorAll('input')) {
      if (box.dataset.of === of && box.checked) letters += box.dataset.letter;
    }
    if (!letters) {
      // a screen with no colour at all shows nothing
      event.target.checked = true;
      colorNote.textContent = 'one colour at least';
      return;
    }
    colorNote.textContent = '';
    // shown at once; the answer of the computer then says what the screen has
    state.colors = Object.assign({}, state.colors);
    state.colors[of] = letters;
    const msg = {type: 'colors'};
    msg[of] = letters;
    state.socket.send(JSON.stringify(msg));
  });
  keepButton.addEventListener('click', function () {
    if (state.connected) state.socket.send(JSON.stringify({type: 'keep_colors'}));
  });

  function showStatus() {
    showColors();
    const running = !!state.scene && !debug;
    // the button comes back when nothing runs and the page is not in full screen
    fullButton.classList.toggle('hidden', preview || running || state.fullGone || !!document.fullscreenElement);
    if (state.problems) return;
    if (!state.showStatus || running) { statusBox.classList.add('hidden'); return; }
    statusBox.classList.remove('hidden');
    const sample = state.sample, age = sample ? (performance.now() / 1000 + state.offset - sample.time) * 1000 : NaN;
    statusBox.textContent =
      (state.connected ? (preview ? 'preview ' : 'connected, page ') + state.id + ', screen ' + state.screen +
       (state.views.length > 1 ? ' (' + state.views.join(', ') + ')' : '') : 'not connected') +
       (desync ? ', desync' : '') + '\n' +
      'screen    ' + state.refresh.toFixed(1) + ' frames a second, ' + canvas.width + ' x ' + canvas.height + '\n' +
      (state.play ? 'heading   ' + (isFinite(state.play.rows[state.play.index * state.play.cols + 3]) ?
                                    (state.play.rows[state.play.index * state.play.cols + 3] * 180 / Math.PI).toFixed(1) +
                                    ' deg in this frame' : 'none in this recording') + '\n' :
       'network   ' + state.roundTrip.toFixed(1) + ' ms there and back\n' +
       'heading   ' + (sample ? (sample.smooth * 180 / Math.PI).toFixed(1) + ' deg, ' + age.toFixed(0) + ' ms old' : 'none yet') + '\n') +
      (state.shadeFailed ? 'this device cannot make the brightness of the screen even\n' :
       shadeOn() ? 'brightness made even: slant power ' + state.shade.skew.power + ', crease ' +
                   state.shade.crease.depth + '\n' : '') +
      (state.colors.channels + state.colors.patch_channels !== 'rgbrgb' ?
       'colours   the stimulus in ' + state.colors.channels + ', the patch in ' + state.colors.patch_channels + '\n' : '') +
      (state.scene ? state.scene.name + (state.test ? ', ' + state.test.label : '') : 'nothing is running') + '\n' +
      (preview ? (state.eyeFailed ? 'this browser cannot draw what the fly sees\n' : '') +
                 (state.look === 'screen' ? (state.play ? 'what the page drew' : 'what the screen is told to show') :
                  'what the fly sees of the screen, as a ' + (state.look === 'map' ? 'map of all directions' : 'fisheye') +
                  ': straight ahead in the middle,\nstraight back at the ' + (state.look === 'map' ? 'two ends' : 'rim') +
                  '. Black: no eye looks there. Dark: no screen there.\nred: both eyes see between these lines. ' +
                  'green, blue: where the right and left eye stop') +
                 (state.play ? '.\nEvery frame is drawn as the page of the run reported it.' : ', by the clock.') +
                 '\nv: the screen, what the fly sees as a map, as a fisheye. Click to hide this' +
                 (state.play ? '\nspace: play or pause. left, right: one frame (ten with shift). up, down: the ' +
                               'next and the previous test.\nhome, end: the ends. [ and ]: the speed' : '') :
       (touches && !document.fullscreenElement && !state.fullGone ? 'tap for full screen' : 'tap to hide this') +
       '. It is hidden while an experiment runs');
  }

  // ----------------------------------------------------------- the computer
  function ping() {
    if (state.connected) state.socket.send(JSON.stringify({type: 'ping', t0: performance.now()}));
  }

  function pong(msg) {
    // the clock of the computer when it answered, against the middle of the
    // time that the question and the answer were under way. The fastest of
    // the last answers is the one to trust
    const back = performance.now(), trip = back - msg.t0;
    state.pings.push({trip: trip, offset: msg.time - (msg.t0 + trip / 2) / 1000});
    if (state.pings.length > 40) state.pings.shift();
    let best = state.pings[0];
    for (const one of state.pings) if (one.trip < best.trip) best = one;
    state.offset = best.offset;
    state.roundTrip = best.trip;
    state.synced = true;
    state.socket.send(JSON.stringify({type: 'clock', offset: best.offset, rtt: best.trip}));
  }

  function info() {
    if (!state.connected) return;
    let renderer = '';
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (ext) renderer = gl.getParameter(ext.UNMASKED_RENDERER_WEBGL);
    state.socket.send(JSON.stringify({
      type: 'info', agent: navigator.userAgent, width: canvas.width, height: canvas.height,
      pixel_ratio: window.devicePixelRatio || 1, refresh: state.refresh, renderer: renderer,
      desync_asked: desync, desync: !!(gl.getContextAttributes() || {}).desynchronized,
      upright: canvas.height >= canvas.width,
      // whether the page is the one in front on its device
      visible: document.visibilityState === 'visible',
      // whether the brightness of the screen is made even on this page
      shade: state.shadeFailed ? 'failed' : (shadeOn() ? 'on' : 'off'),
      // the colours that it uses, as it was told
      channels: state.colors.channels, patch_channels: state.colors.patch_channels,
      full_screen: !!document.fullscreenElement}));
  }

  function onText(msg) {
    if (msg.type === 'pong') {
      pong(msg);
    } else if (msg.type === 'hello') {
      state.id = msg.id;
      state.screen = msg.screen;
      state.views = msg.views || [];
      state.display = msg.display;
      state.patch = msg.patch;
      state.shade = msg.shade || null;
      if (msg.colors) state.colors = msg.colors;
      state.controls = !!msg.controls;
      state.eye = msg.eye || null;
      if (preview && state.eye && state.eye.table) loadEyeField(state.eye.table);
      state.shape = msg.shape || null;
      state.codes = msg.codes;
    } else if (msg.type === 'scene') {
      buildScene(msg);
      state.socket.send(JSON.stringify({type: 'ready', run: msg.run}));
      info();
      // the fly should not see the words
      showStatus();
    } else if (msg.type === 'test') {
      if (!state.scene || state.scene.run !== msg.run) return;
      for (const name in msg.items) msg.items[name].pos = [0, 0, 0];
      // the frames that this page has drawn of the test
      msg.count = 0;
      state.test = msg;
      // a light of its own takes the place of the flash at the start
      state.flashLeft = msg.light ? 0 : (msg.flash || 0);
    } else if (msg.type === 'change') {
      if (!state.test) return;
      for (const name in msg.items) {
        const item = state.test.items[name];
        if (item) Object.assign(item, msg.items[name]);
      }
      if (!state.test.light) state.flashLeft = msg.flash || 0;
    } else if (msg.type === 'shade') {
      // new numbers for the brightness of the screen, between experiments
      state.shade = msg.shade;
      info();
      showStatus();
    } else if (msg.type === 'colors') {
      // other colours for this screen, between experiments
      state.colors = msg.colors;
      info();
      showStatus();
    } else if (msg.type === 'note') {
      // how what the menu asked for went
      colorNote.textContent = msg.text || '';
    } else if (msg.type === 'flash') {
      state.flashLeft = msg.frames || 1;
      state.flashes += 1;
    } else if (msg.type === 'idle') {
      report();
      state.test = null;
      state.scene = null;
      showStatus();
    } else if (msg.type === 'recording') {
      loadRecording(msg);
    }
  }

  // ---- a recording that is played back (a preview only).
  // The computer says what the recording is: its tests and rests, and for
  // each what a frame does not say (which picture of a cylinder, the colour
  // of the background). The frames themselves are numbers at /rows.bin, one
  // row for each frame that the page of the run drew, in the columns that
  // the page reports (see the end of frame). Drawing a frame again is
  // drawing its stimuli at the angles of its row.
  const playBox = document.getElementById('play'), bar = document.getElementById('bar');
  const playButton = document.getElementById('playbutton'), speedBox = document.getElementById('speed');
  const playText = document.getElementById('playtext');
  for (const speed of SPEEDS) {
    const option = document.createElement('option');
    option.value = String(speed);
    option.textContent = speed + 'x';
    if (speed === 1) option.selected = true;
    speedBox.appendChild(option);
  }

  function loadRecording(msg) {
    if (!preview || !state.scene) return;
    const scene = state.scene;
    fetch('/rows.bin' + location.search).then(function (answer) { return answer.arrayBuffer(); }).then(function (data) {
      const rows = new Float64Array(data), cols = msg.cols, n = msg.rows;
      // where the numbers of each stimulus start in a row, after those of the frame
      const at = {};
      let place = 8;
      for (const stim of scene.stimuli) {
        at[stim.name] = place;
        place += 2 + (stim.kind === 'points' || stim.kind === 'sphere' ? 5 : 1);
      }
      if (rows.length !== n * cols || place !== cols || !n) {
        problem('the frames of this recording are not as its stimuli say: ' + rows.length + ' numbers for ' +
                n + ' frames of ' + cols + ' (' + place + ' expected)');
        return;
      }
      // the time of each frame since the first, on the clock of the computer of the run
      const times = new Float64Array(n);
      for (let i = 0; i < n; i++) times[i] = rows[i * cols + 1] - rows[1];
      state.play = {file: msg.file, name: msg.name, about: msg.about, tests: msg.tests, rows: rows, cols: cols, n: n,
                    at: at, times: times, index: 0, clock: 0, playing: false, speed: 1, shown: -1, was: null};
      document.title = 'playback: ' + msg.file;
      playBox.classList.remove('hidden');
      resize();
      showPlay();
      showStatus();
    }).catch(function (err) { problem('the frames of the recording did not come: ' + err); });
  }

  // the frame that the time of the playback has come to
  function playStep(passed) {
    const play = state.play;
    if (play.playing) {
      play.clock += passed * play.speed;
      const end = play.times[play.n - 1];
      if (play.clock >= end) { play.clock = end; play.playing = false; }
      let i = play.index;
      while (i + 1 < play.n && play.times[i + 1] <= play.clock) i += 1;
      play.index = i;
    }
    if (play.index !== play.shown || play.playing !== play.was) showPlay();
  }

  function playSeek(index) {
    const play = state.play;
    if (!play) return;
    play.index = Math.max(0, Math.min(play.n - 1, Math.round(index)));
    play.clock = play.times[play.index];
  }

  function playToggle() {
    const play = state.play;
    if (!play) return;
    // at the end, play starts over
    if (!play.playing && play.index >= play.n - 1) playSeek(0);
    play.playing = !play.playing;
  }

  // the band: a block for each test and rest, as wide as its time, and where the playback is
  function showPlay() {
    const play = state.play;
    play.shown = play.index;
    play.was = play.playing;
    const ratio = window.devicePixelRatio || 1;
    const wide = Math.max(Math.round(bar.clientWidth * ratio), 1), high = Math.max(Math.round(bar.clientHeight * ratio), 1);
    if (bar.width !== wide || bar.height !== high) { bar.width = wide; bar.height = high; }
    const pen = bar.getContext('2d'), total = Math.max(play.times[play.n - 1], 1e-9);
    pen.fillStyle = '#101216';
    pen.fillRect(0, 0, wide, high);
    pen.font = Math.round(11 * ratio) + 'px sans-serif';
    pen.textAlign = 'center';
    pen.textBaseline = 'middle';
    for (const test of play.tests) {
      if (test.first < 0) continue;
      const x0 = play.times[test.first] / total * wide;
      const x1 = (test.last + 1 < play.n ? play.times[test.last + 1] : total) / total * wide;
      pen.fillStyle = test.is_test ? '#4a5e82' : '#262c3a';
      pen.fillRect(x0, 0, Math.max(x1 - x0 - 1, 1), high);
      if (test.is_test && x1 - x0 > 22 * ratio) {
        pen.fillStyle = '#d0d4dc';
        pen.fillText(String(test.number), (x0 + x1) / 2, high / 2);
      }
    }
    pen.fillStyle = '#ffffff';
    pen.fillRect(Math.min(play.clock / total * wide, wide - 2 * ratio), 0, 2 * ratio, high);
    const row = play.index * play.cols, test = play.rows[row + 4] >= 0 ? play.tests[play.rows[row + 4]] : null;
    const about = play.about;
    playButton.textContent = play.playing ? 'pause' : 'play';
    playText.textContent =
      play.clock.toFixed(2) + ' s of ' + total.toFixed(2) + ' s    frame ' + (play.index + 1) + ' of ' + play.n +
      '    ' + (!test ? 'between tests' : test.is_test ? 'test ' + test.number + ' of ' + about.tests :
                'rest before test ' + (test.number + 1)) +
      (test && test.words ? '    ' + test.words : '') + '    ' + play.file;
  }

  // a click or a drag in the band goes to that time
  let dragging = false;
  function seekAt(event) {
    const play = state.play;
    if (!play) return;
    const box = bar.getBoundingClientRect();
    const time = Math.max(0, Math.min(1, (event.clientX - box.left) / Math.max(box.width, 1))) * play.times[play.n - 1];
    // the last frame that is not after it
    let low = 0, high = play.n - 1;
    while (low < high) {
      const mid = (low + high + 1) >> 1;
      if (play.times[mid] <= time) low = mid; else high = mid - 1;
    }
    playSeek(low);
  }
  bar.addEventListener('mousedown', function (event) { dragging = true; seekAt(event); event.preventDefault(); });
  window.addEventListener('mousemove', function (event) { if (dragging) seekAt(event); });
  window.addEventListener('mouseup', function () { dragging = false; });
  playButton.addEventListener('click', function () { playToggle(); playButton.blur(); });
  speedBox.addEventListener('change', function () {
    if (state.play) state.play.speed = Number(speedBox.value) || 1;
    speedBox.blur();
  });
  window.addEventListener('keydown', function (event) {
    const play = state.play;
    if (!play) return;
    const key = event.key, many = event.shiftKey ? 10 : 1;
    if (key === ' ') {
      playToggle();
    } else if (key === 'ArrowRight' || key === 'ArrowLeft') {
      play.playing = false;
      playSeek(play.index + (key === 'ArrowRight' ? many : -many));
    } else if (key === 'ArrowUp' || key === 'ArrowDown') {
      // the first frame of the next test, or of the one before
      const starts = play.tests.filter(function (test) { return test.is_test && test.first >= 0; })
                               .map(function (test) { return test.first; });
      let to = -1;
      if (key === 'ArrowUp') { for (const first of starts) if (first > play.index) { to = first; break; } }
      else { for (const first of starts) if (first < play.index) to = first; }
      if (to >= 0) playSeek(to);
    } else if (key === 'Home' || key === 'End') {
      playSeek(key === 'Home' ? 0 : play.n - 1);
    } else if (key === '[' || key === ']') {
      const now = SPEEDS.indexOf(play.speed), to = Math.max(0, Math.min(SPEEDS.length - 1, now + (key === ']' ? 1 : -1)));
      play.speed = SPEEDS[to];
      speedBox.value = String(play.speed);
    } else {
      return;
    }
    event.preventDefault();
  });

  function connect() {
    const scheme = location.protocol === 'https:' ? 'wss://' : 'ws://';
    const socket = new WebSocket(scheme + location.host + '/socket' + location.search);
    socket.binaryType = 'arraybuffer';
    state.socket = socket;
    socket.onopen = function () {
      state.connected = true;
      state.pings = [];
      info();
      // a burst to set the clock, then a few each second to keep it
      for (let i = 0; i < 10; i++) setTimeout(ping, 30 * i);
    };
    socket.onmessage = function (event) {
      if (typeof event.data === 'string') { onText(JSON.parse(event.data)); return; }
      const vals = new Float64Array(event.data);
      if (vals[0] === state.codes.sample) {
        state.sample = {number: vals[1], time: vals[2], smooth: vals[3], raw: vals[4], velocity: vals[5]};
        state.samples += 1;
      }
    };
    socket.onclose = function () {
      state.connected = false;
      state.scene = null;
      state.test = null;
      setTimeout(connect, 1000);
    };
  }

  setInterval(ping, 250);
  setInterval(info, 5000);
  function goFull() {
    fullButton.classList.add('hidden');
    const root = document.documentElement;
    // a browser that cannot do it (an iPhone) does not get the button back
    if (!root.requestFullscreen) state.fullGone = true;
    if (root.requestFullscreen) root.requestFullscreen().catch(function () {});
    // keep the screen on, where the browser lets a page ask (it needs https, or this computer itself)
    if (navigator.wakeLock) navigator.wakeLock.request('screen').catch(function () {});
  }
  document.body.addEventListener('click', function (event) {
    if (event.target === fullButton || playBox.contains(event.target) || colorBox.contains(event.target)) return;
    // A tap of a finger on a page that is not in full screen puts it there,
    // also while an experiment runs: a browser lets a page fill the screen
    // only when it is touched, so this is also how the computer does it
    // through the USB cable (full_screen of the Hub in holocore/web.py)
    const finger = event.pointerType === 'touch' ||
                   !!(event.sourceCapabilities && event.sourceCapabilities.firesTouchEvents);
    if (finger && !preview && !document.fullscreenElement && !state.fullGone) { goFull(); return; }
    // otherwise a tap during an experiment changes nothing
    if (state.scene && !debug) return;
    state.showStatus = !state.showStatus;
    showStatus();
  });
  fullButton.addEventListener('click', goFull);
  // v in a preview: the screen, what the fly sees of it as a map, the same as a fisheye
  window.addEventListener('keydown', function (event) {
    if (!preview || (event.key !== 'v' && event.key !== 'V')) return;
    state.look = {screen: 'map', map: 'fisheye', fisheye: 'screen'}[state.look];
    resize();
    showStatus();
  });
  // the computer hears at once that the page filled the screen, or left the front
  document.addEventListener('fullscreenchange', function () { info(); showStatus(); });
  document.addEventListener('visibilitychange', info);
  connect();
  requestAnimationFrame(frame);
})();
