// MorphoGem Native WebGL2 2.5D Live2D Mesh Deformation Renderer (zero PixiJS, zero external deps)
// Features:
//  - Subdivided dynamic mesh deformation per layer with premultiplied alpha + normal/multiply/screen blend modes
//  - Offscreen FBO alpha clipping masks (clipTo) so pupils/mouth-inside clip cleanly with zero bleed
//  - Multi-view optical-flow head morphing (head_morph.json) via shared-vertex offscreen compositing
//  - Real-time cast shadows (castShadows) following head turn & physics sway
//  - 2.5D normal-mapped dynamic key/specular/rim lighting (lighting.normalMap + specularMask)
//  - Inspection modes: stage | exploded (2.5D depth peel) | mesh (wireframe + bone pivots)
//  - Clean offscreen transparent RGBA capture for Animated WebP / Sprite Sheet / PNG export

import {
  IDENTITY,
  applyAffine,
  boneRegions,
  buildGrid,
  clamp,
  defaultValues,
  deformLayer,
  evaluateBones,
  evaluateChannels,
} from './rig-evaluator.mjs';

const DEG = Math.PI / 180;

const LAYER_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUV;
uniform vec4 uView; // cx, cy, invHalfW, invHalfH
out vec2 vUV;
out vec2 vScr;
void main() {
  vec2 ndc = vec2((aPos.x - uView.x) * uView.z, -(aPos.y - uView.y) * uView.w);
  vUV = aUV;
  vScr = ndc * 0.5 + 0.5;
  gl_Position = vec4(ndc, 0.0, 1.0);
}
`;

const LAYER_FS = `#version 300 es
precision highp float;
in vec2 vUV;
in vec2 vScr;
out vec4 oColor;

uniform sampler2D uTex;
uniform sampler2D uMask;
uniform sampler2D uHairMask;
uniform float uAlpha;
uniform int uMode; // 0 = normal/screen/multiply, 2 = alpha-mask write, 3 = cast-shadow tint
uniform int uUseMask;
uniform vec3 uTint;
uniform vec2 uTexelSize;

void main() {
  vec4 c = texture(uTex, vUV);
  if (uMode == 2) {
    float a = c.a * uAlpha;
    oColor = vec4(a, a, a, a);
    return;
  }
  if (uMode == 4) {
    // Solid grayscale depth visualization (uTint.r carries the normalized layer depth)
    float solidMaskA = 1.0;
    if (uUseMask == 1) {
      solidMaskA = texture(uMask, vScr).a;
    }
    float a = c.a * uAlpha * solidMaskA;
    oColor = vec4(vec3(uTint.r) * a, a);
    return;
  }
  float maskA = 1.0;
  if (uUseMask == 1) {
    maskA = texture(uMask, vScr).a;
  }
  if (uMode == 3) {
    // Soft 9-tap feathered cast shadow: uTex holds caster alpha, uMask holds receiver alpha
    vec2 stepUv = uTexelSize * 2.6;
    float ca = c.a * 0.28
             + (texture(uTex, vUV + vec2(stepUv.x, 0.0)).a
             +  texture(uTex, vUV - vec2(stepUv.x, 0.0)).a
             +  texture(uTex, vUV + vec2(0.0, stepUv.y)).a
             +  texture(uTex, vUV - vec2(0.0, stepUv.y)).a) * 0.12
             + (texture(uTex, vUV + vec2(stepUv.x, stepUv.y)).a
             +  texture(uTex, vUV + vec2(-stepUv.x, stepUv.y)).a
             +  texture(uTex, vUV + vec2(stepUv.x, -stepUv.y)).a
             +  texture(uTex, vUV + vec2(-stepUv.x, -stepUv.y)).a) * 0.06;
    float a = ca * uAlpha * maskA;
    oColor = vec4(uTint * a, a);
    return;
  }
  if (uMode == 5) maskA *= texture(uHairMask, vScr).a;
  c.rgb *= uTint;
  c *= (uAlpha * maskA);
  oColor = c;
}
`;

const LINE_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
uniform vec4 uView;
uniform float uPointSize;
void main() {
  vec2 ndc = vec2((aPos.x - uView.x) * uView.z, -(aPos.y - uView.y) * uView.w);
  gl_Position = vec4(ndc, 0.0, 1.0);
  gl_PointSize = uPointSize;
}
`;

const LINE_FS = `#version 300 es
precision highp float;
uniform vec4 uColor;
uniform int uIsPoint;
out vec4 oColor;
void main() {
  if (uIsPoint == 1) {
    vec2 d = gl_PointCoord - vec2(0.5);
    float r = length(d);
    if (r > 0.5) discard;
    float core = smoothstep(0.5, 0.14, r);
    float a = uColor.a * core;
    oColor = vec4(uColor.rgb * a, a);
    return;
  }
  oColor = vec4(uColor.rgb * uColor.a, uColor.a);
}
`;

const GLASS_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUV;
uniform vec4 uView;
out vec2 vUV;
void main() {
  vec2 ndc = vec2((aPos.x - uView.x) * uView.z, -(aPos.y - uView.y) * uView.w);
  vUV = aUV;
  gl_Position = vec4(ndc, 0.0, 1.0);
}
`;

const GLASS_FS = `#version 300 es
precision highp float;
in vec2 vUV;
out vec4 oColor;

uniform vec3 uTint;
uniform float uAlpha;
uniform float uAspect;
uniform float uSheetIndex;

float sdRoundBox(vec2 p, vec2 b, float r) {
  vec2 q = abs(p) - b + vec2(r);
  return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

void main() {
  // vUV spans [0..1] including an outer margin for soft drop shadow
  vec2 p = (vUV - 0.5) * vec2(uAspect, 1.0);
  vec2 halfBox = vec2(uAspect * 0.435, 0.435);
  float cornerR = min(uAspect, 1.0) * 0.042;
  float d = sdRoundBox(p, halfBox, cornerR);

  // Soft outer drop shadow (offset slightly down-right for floating acrylic depth)
  vec2 shadowP = p - vec2(0.014 * uAspect, 0.018);
  float dShadow = sdRoundBox(shadowP, halfBox, cornerR);
  float shadowMask = smoothstep(0.068, 0.0, max(dShadow, 0.0)) * step(0.0, d);
  float shadowA = exp(-max(dShadow, 0.0) * 32.0) * shadowMask * 0.34 * uAlpha;

  if (d > 0.0) {
    // Pure soft shadow outside the glass slab
    vec3 sCol = vec3(0.01, 0.03, 0.08);
    oColor = vec4(sCol * shadowA, shadowA);
    return;
  }

  // Inside the frosted acrylic cel sheet
  float innerDist = -d;
  // Subtle frosted glass gradient (brighter top-left, cool deeper bottom-right)
  float topGrad = smoothstep(0.92, 0.06, vUV.y);
  float leftGrad = smoothstep(0.92, 0.06, vUV.x);
  vec3 glassBase = mix(vec3(0.08, 0.14, 0.24), uTint * 0.42 + vec3(0.14, 0.20, 0.30), topGrad * 0.65 + leftGrad * 0.35);

  // Diagonal frosted glass sheen streak
  float diag = vUV.x * 0.85 + vUV.y * 0.55 + uSheetIndex * 0.07;
  float sheen1 = exp(-pow((diag - 0.52) * 7.5, 2.0)) * 0.22;
  float sheen2 = exp(-pow((diag - 0.88) * 12.0, 2.0)) * 0.10;
  float sheen = sheen1 + sheen2;

  // Crisp inner bevel & specular rim stroke (top/left catch brighter key light)
  float outerRim = smoothstep(0.011, 0.0015, innerDist);
  float innerBevel = smoothstep(0.028, 0.006, innerDist) * (1.0 - outerRim * 0.5);
  float keyCatch = clamp(0.45 + 0.55 * (1.0 - vUV.y) + 0.35 * (1.0 - vUV.x), 0.35, 1.25);

  // Subtle cel-animation registration corner ticks
  vec2 cornerDist = abs(abs(p) - (halfBox - vec2(0.032)));
  float cornerBox = max(cornerDist.x, cornerDist.y);
  float tick = smoothstep(0.0045, 0.0015, min(cornerDist.x, cornerDist.y)) * step(cornerBox, 0.020) * step(0.010, innerDist);

  vec3 col = glassBase
    + mix(uTint, vec3(0.88, 0.96, 1.0), 0.55) * sheen
    + mix(uTint, vec3(0.95, 0.99, 1.0), 0.72) * (outerRim * 0.92 * keyCatch + innerBevel * 0.24)
    + vec3(0.75, 0.92, 1.0) * tick * 0.32;

  float fillA = (0.14 + sheen * 0.42 + innerBevel * 0.14 + outerRim * 0.56 + tick * 0.24) * uAlpha;
  fillA = clamp(fillA, 0.0, 0.85);
  oColor = vec4(col * fillA, fillA);
}
`;

const LIGHTING_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aNdc;
out vec2 vScr;
void main() {
  vScr = aNdc * 0.5 + 0.5;
  gl_Position = vec4(aNdc, 0.0, 1.0);
}
`;

const LIGHTING_FS = `#version 300 es
precision highp float;
in vec2 vScr;
out vec4 oColor;

uniform sampler2D uSceneTex;
uniform sampler2D uNormalTex;
uniform sampler2D uSpecTex;
uniform sampler2D uDepthTex;
uniform sampler2D uHairFlowTex;
uniform int uDebugMode;      // 0 = color lighting, 1 = normals, 2 = depth map
uniform int uHasNormalTex;
uniform int uHasDepthTex;
uniform int uHasHairFlowTex;
uniform vec4 uView;        // cx, cy, invHalfW, invHalfH
uniform vec2 uCanvasSize;  // canonical canvas width, height
uniform vec2 uTexelSize;   // 1/fbW, 1/fbH
uniform vec2 uHeadOffset;  // normalized (dx, dy) head bone offset so head normal follows head turns
uniform vec4 uHeadRect;    // normalized (cx, cy, rx, ry) head core ellipsoid region
uniform vec3 uHeadRot;     // (yawRad, pitchRad, rollRad) for true 3D normal rotation on head turns
uniform float uBodyYaw;    // torso yawRad for subtle 3D body lighting roll
uniform float uFlipX;      // 1.0 when horizontally mirrored (OBS flipX), 0.0 otherwise
uniform vec3 uLightDir;
uniform float uKeyIntensity;
uniform float uRimIntensity;
uniform vec3 uKeyColor;
uniform vec3 uRimWarmColor;
uniform vec3 uRimCoolColor;
uniform vec3 uAmbientTint;

const vec3 LUMA = vec3(0.299, 0.587, 0.114);

vec3 rotateNormal3D(vec3 n, float yaw, float pitch, float roll) {
  // 1. Pitch around X (+pitch = look up -> +Z tilts toward +Y)
  float cp = cos(pitch), sp = sin(pitch);
  vec3 n1 = vec3(n.x, n.y * cp + n.z * sp, -n.y * sp + n.z * cp);
  // 2. Yaw around Y (+yaw = turn viewer-right -> +Z tilts toward +X)
  float cy = cos(yaw), sy = sin(yaw);
  vec3 n2 = vec3(n1.x * cy + n1.z * sy, n1.y, -n1.x * sy + n1.z * cy);
  // 3. Roll around Z (+roll = clockwise head tilt -> +Y tilts toward +X)
  float cr = cos(roll), sr = sin(roll);
  return normalize(vec3(n2.x * cr + n2.y * sr, -n2.x * sr + n2.y * cr, n2.z));
}

void main() {
  vec4 color = texture(uSceneTex, vScr);
  if (color.a <= 0.001) {
    oColor = vec4(0.0);
    return;
  }
  vec3 base = clamp(color.rgb / color.a, 0.0, 1.0);

  // Map screen UV back to canonical canvas UV [0..1] (preserving sign of uView.z for flipX!)
  vec2 ndc = vScr * 2.0 - 1.0;
  float vz = uView.z >= 0.0 ? max(uView.z, 1e-6) : min(uView.z, -1e-6);
  float vw = uView.w >= 0.0 ? max(uView.w, 1e-6) : min(uView.w, -1e-6);
  vec2 canvasPos = vec2(
    ndc.x / vz + uView.x,
    -ndc.y / vw + uView.y
  );
  vec2 uv = clamp(canvasPos / max(uCanvasSize, vec2(1.0)), 0.0, 1.0);

  if (uDebugMode != 0) {
    if (uDebugMode == 1) {
      vec3 ncol = uHasNormalTex == 1 ? texture(uNormalTex, uv).rgb : vec3(0.5, 0.5, 1.0);
      oColor = vec4(ncol * color.a, color.a);
      return;
    }
    float d = uHasDepthTex == 1 ? texture(uDepthTex, uv).r : 0.5;
    oColor = vec4(vec3(d) * color.a, color.a);
    return;
  }

  // Dynamic head ellipsoid mask driven by actual head bone core region
  vec2 hRel = (uv - uHeadOffset - uHeadRect.xy) / max(uHeadRect.zw * vec2(1.45, 1.55), vec2(0.02));
  float headMask = 1.0 - smoothstep(0.65, 1.18, length(hRel));
  vec2 nUv = clamp(uv - uHeadOffset * headMask, 0.0, 1.0);
  float normalMip = mix(0.65, 1.25, headMask);
  vec3 nSample = texture(uNormalTex, nUv, normalMip).rgb * 2.0 - 1.0;
  float nLen = length(nSample);
  vec3 n = nLen > 0.01 ? (nSample / nLen) : vec3(0.0, 0.0, 1.0);

  // Reinforce head with clean analytical 3D egg-dome normal and rotate with live 3D head/body angles!
  vec2 domeXY = clamp((nUv - uHeadRect.xy) / max(uHeadRect.zw * vec2(1.18, 1.22), vec2(0.02)), -0.95, 0.95);
  float domeZ = sqrt(max(0.08, 1.0 - dot(domeXY, domeXY) * 0.78));
  vec3 domeN = normalize(vec3(domeXY.x * 0.82, -domeXY.y * 0.76, domeZ));
  n = normalize(mix(n, domeN, headMask * 0.30));
  n = rotateNormal3D(
    n,
    uHeadRot.x * headMask + uBodyYaw * (1.0 - headMask),
    uHeadRot.y * headMask,
    uHeadRot.z * headMask
  );
  if (uFlipX > 0.5) {
    n.x = -n.x;
  }
  vec3 spec = texture(uSpecTex, nUv, 0.8).rgb;

  vec3 l = normalize(uLightDir);
  vec3 h = normalize(l + vec3(0.0, 0.0, 1.0));
  float ndl = dot(n, l);
  float ndh = max(dot(n, h), 0.0);

  // Anime subsurface-safe 2.5D shading: vivid sculptural 3D volume on face, hair & satin folds,
  // using warm rose-peach subsurface shadow on skin so faces stay luminous & 3D (never muddy grey!)
  float baseLuma = dot(base, LUMA);
  float warmSkin = smoothstep(0.04, 0.14, base.r - base.b) * smoothstep(0.42, 0.70, baseLuma);
  float wrap = clamp((ndl + 0.42) / 1.42, 0.0, 1.0);
  float flatWrap = clamp((l.z + 0.42) / 1.42, 0.0, 1.0);
  float delta = (wrap - flatWrap) * clamp(uKeyIntensity, 0.0, 1.6);

  vec3 keyHue = uKeyColor / max(dot(uKeyColor, LUMA), 0.25);
  vec3 ambientHue = uAmbientTint / max(dot(uAmbientTint, LUMA), 0.25);
  vec3 skinShadowColor = vec3(0.93, 0.75, 0.72);
  vec3 clothShadowColor = clamp(mix(vec3(0.60, 0.64, 0.76), ambientHue * 0.68, 0.55), vec3(0.45), vec3(0.88));
  vec3 shadowTint = mix(clothShadowColor, skinShadowColor, warmSkin);

  float shadowAmt = clamp(-delta * mix(0.92, 0.68, warmSkin), 0.0, 0.62);
  float litAmt = clamp(delta * mix(0.46, 0.34, warmSkin), 0.0, 0.36);
  vec3 lit = base * mix(vec3(1.0), shadowTint, shadowAmt);
  lit += (1.0 - lit) * litAmt * mix(vec3(1.0), keyHue, 0.55);

  // Keep dark ink lineart matte; add gliding specular highlight on hair crown & satin folds
  float surface = smoothstep(0.08, 0.32, baseLuma);
  vec3 glow = mix(vec3(1.0), uKeyColor, 0.60) * spec.r * pow(ndh, 18.0) * 0.46 * uKeyIntensity * surface;

  // Dual anisotropic Kajiya-Kay hair sheen when hair_flow.png strand tangent map is present
  if (uHasHairFlowTex == 1) {
    vec3 flowSample = texture(uHairFlowTex, nUv, 0.5).rgb;
    float hairMask = flowSample.b;
    if (hairMask > 0.02) {
      vec2 t2 = flowSample.rg * 2.0 - 1.0;
      float t2Len = length(t2);
      vec2 tFlow = t2Len > 0.05 ? vec2(t2.x, -t2.y) / t2Len : vec2(0.0, -1.0);
      if (uFlipX > 0.5) {
        tFlow.x = -tFlow.x;
      }
      vec3 t3 = vec3(tFlow, 0.0);
      t3 = t3 - n * dot(t3, n);
      float t3Len = length(t3);
      vec3 T = t3Len > 0.05 ? (t3 / t3Len) : normalize(cross(n, vec3(1.0, 0.0, 0.0)));
      vec3 T1 = normalize(T + n * 0.14);
      vec3 T2 = normalize(T - n * 0.24);
      float td1 = clamp(dot(T1, h), -1.0, 1.0);
      float td2 = clamp(dot(T2, h), -1.0, 1.0);
      float spec1 = pow(sqrt(max(0.0, 1.0 - td1 * td1)), 42.0);
      float spec2 = pow(sqrt(max(0.0, 1.0 - td2 * td2)), 16.0);
      float hairGloss = max(spec.r, 0.45);
      vec3 primaryCol = mix(vec3(1.0), uKeyColor, 0.35);
      vec3 secondaryCol = mix(base * 1.15 + vec3(0.12), uKeyColor, 0.45);
      float anisoAtten = hairMask * hairGloss * surface * clamp(uKeyIntensity, 0.0, 1.5) * smoothstep(-0.15, 0.35, ndl);
      glow += (primaryCol * spec1 * 0.48 + secondaryCol * spec2 * 0.26) * anisoAtten;
    }
  }

  // Dynamic 3D Fresnel + silhouette rim light (brightens turned cheek/hair edge!)
  vec2 reach = uTexelSize * 4.5;
  float open = 1.0 - texture(uSceneTex, vScr + vec2(-reach.x, 0.0)).a;
  open = max(open, 1.0 - texture(uSceneTex, vScr + vec2(reach.x, 0.0)).a);
  open = max(open, 1.0 - texture(uSceneTex, vScr + vec2(0.0, reach.y)).a);
  open = max(open, 1.0 - texture(uSceneTex, vScr + vec2(-reach.x * 0.7, reach.y * 0.7)).a);
  open = max(open, 1.0 - texture(uSceneTex, vScr + vec2(reach.x * 0.7, reach.y * 0.7)).a);

  float fresnel = pow(1.0 - max(n.z, 0.0), 2.1);
  float curve = fresnel * max(spec.b, 0.42);
  float warmSide = smoothstep(-0.35, 0.35, dot(n.xy, l.xy));
  vec3 rimCol = mix(uRimCoolColor, uRimWarmColor, warmSide);
  glow += rimCol * (open * (0.34 + 1.9 * curve) + fresnel * 0.24 * surface) * uRimIntensity * 0.88;

  lit += (1.0 - lit) * clamp(glow, 0.0, 1.0);
  oColor = vec4(lit * color.a, color.a);
}
`;

function compileShader(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(s);
    gl.deleteShader(s);
    throw new Error(`WebGL2 shader compile failed: ${log}`);
  }
  return s;
}

function createProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const p = gl.createProgram();
  gl.attachShader(p, vs);
  gl.attachShader(p, fs);
  gl.linkProgram(p);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(p);
    gl.deleteProgram(p);
    throw new Error(`WebGL2 program link failed: ${log}`);
  }
  return p;
}

function createTextureFromImage(gl, source, { mipmap = true, premultiply = true } = {}) {
  const tex = gl.createTexture();
  if (!tex) throw new Error('WebGL2 texture allocation failed');
  try {
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, premultiply);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    if (mipmap) gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mipmap ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  } catch (error) {
    gl.deleteTexture(tex);
    throw error;
  } finally {
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  }
}

function createSolidTexture(gl, r, g, b, a) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([r, g, b, a]));
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}

function createFboTarget(gl, width, height) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return { fbo, tex, width, height };
}

function resizeFboTarget(gl, target, width, height) {
  const w = Math.max(2, Math.round(width));
  const h = Math.max(2, Math.round(height));
  if (target.width === w && target.height === h) return;
  target.width = w;
  target.height = h;
  gl.bindTexture(gl.TEXTURE_2D, target.tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
}

function destroyFboTarget(gl, target) {
  if (!target) return;
  gl.deleteFramebuffer(target.fbo);
  gl.deleteTexture(target.tex);
}

function buildWireframeEdgeIndices(cols, rows) {
  const edges = [];
  const stride = cols + 1;
  for (let r = 0; r <= rows; r++) {
    for (let c = 0; c <= cols; c++) {
      const idx = r * stride + c;
      if (c < cols) edges.push(idx, idx + 1);
      if (r < rows) edges.push(idx, idx + stride);
      if (c < cols && r < rows) edges.push(idx + 1, idx + stride);
    }
  }
  return new Uint32Array(edges);
}

function buildAllPointIndices(cols, rows) {
  const count = (cols + 1) * (rows + 1);
  const pts = new Uint32Array(count);
  for (let i = 0; i < count; i++) pts[i] = i;
  return pts;
}

// See-through front-hair overlay pass classification patterns
const FRONT_HAIR_RE = /^(hair_front|hair_bangs|front_hair|hair_side_[lr]|side_hair_[lr]|bangs)/i;
const EYE_LASH_RE = /^(eye_[lr]_(?:eye)?lash|eye_[lr]_upper_lid|eyelash|lash)/i;
const BROW_RE = /^(brow_[lr]|eyebrow)/i;
const DEFAULT_SEE_THROUGH_BROW_STRENGTH = 0.68;
const DEFAULT_SEE_THROUGH_LASH_STRENGTH = 0.28;

// Spherical eye parallax & decoupled catchlight lag classification patterns
const EYE_HIGHLIGHT_RE = /^(?:eye_[lr]_(?:highlight|catchlight|sparkle|shine)|(?:highlight|catchlight|eye_highlight)_[lr]|eye_highlight)$/i;
const EYE_IRIS_RE = /^(?:eye_[lr]_(?:iris|pupil|ball)|(?:iris|pupil|eyeball)_[lr])$/i;

/**
 * Classify a layer id into its spherical eye parallax role ('highlight' | 'iris' | null).
 */
export function classifyEyeParallaxRole(layerId) {
  const id = String(layerId || '').trim();
  if (!id) return null;
  if (EYE_HIGHLIGHT_RE.test(id)) return 'highlight';
  if (EYE_IRIS_RE.test(id)) return 'iris';
  return null;
}

/**
 * Advance damped eye-gaze catchlight lag state (exponential follower in live mode,
 * deterministic slight trail in single-frame / headless QA mode).
 */
export function stepCatchlightLag(prevState, targetX, targetY, dtSec = 0, { tau = 0.085, deterministic = false } = {}) {
  const tx = clamp(Number.isFinite(Number(targetX)) ? Number(targetX) : 0, -1, 1);
  const ty = clamp(Number.isFinite(Number(targetY)) ? Number(targetY) : 0, -1, 1);
  if (deterministic) {
    return {
      x: tx * 0.72,
      y: ty * 0.72,
      initialized: true,
    };
  }
  if (!prevState || !prevState.initialized) {
    return { x: tx, y: ty, initialized: true };
  }
  const dt = Number.isFinite(Number(dtSec)) ? clamp(Number(dtSec), 0, 0.25) : 0;
  if (dt <= 0) {
    return { x: prevState.x, y: prevState.y, initialized: true };
  }
  const safeTau = Math.max(0.01, Number.isFinite(Number(tau)) ? Number(tau) : 0.085);
  const alpha = 1 - Math.exp(-dt / safeTau);
  return {
    x: prevState.x + (tx - prevState.x) * alpha,
    y: prevState.y + (ty - prevState.y) * alpha,
    initialized: true,
  };
}

/**
 * Compute bounded spherical eyeball parallax + catchlight lag affine adjustment in canvas pixels.
 * Positive scaleX/scaleY guarantees zero triangle winding inversions.
 */
export function computeEyeParallaxOffsets(
  role,
  {
    angleX = 0,
    angleY = 0,
    eyeX = 0,
    eyeY = 0,
    lagX = eyeX,
    lagY = eyeY,
    spanX = 64,
    spanY = 64,
    enabled = true,
  } = {}
) {
  if (!enabled || (role !== 'highlight' && role !== 'iris')) {
    return { dx: 0, dy: 0, scaleX: 1, scaleY: 1 };
  }
  const ax = clamp((Number(angleX) || 0) / 30, -1.25, 1.25);
  const ay = clamp((Number(angleY) || 0) / 25, -1.25, 1.25);
  const ex = clamp(Number(eyeX) || 0, -1, 1);
  const ey = clamp(Number(eyeY) || 0, -1, 1);
  const lx = clamp(Number.isFinite(Number(lagX)) ? Number(lagX) : ex, -1, 1);
  const ly = clamp(Number.isFinite(Number(lagY)) ? Number(lagY) : ey, -1, 1);
  const sx = clamp(Number(spanX) || 64, 8, 512);
  const sy = clamp(Number(spanY) || 64, 8, 512);

  if (role === 'highlight') {
    // Anterior corneal dome: catchlight trails gaze slightly and shifts slightly forward on head turn
    const lagDx = (lx - ex) * sx * 0.085;
    const lagDy = -(ly - ey) * sy * 0.07;
    const headDx = ax * sx * 0.065;
    const headDy = -ay * sy * 0.05;
    return {
      dx: clamp(lagDx + headDx, -sx * 0.16, sx * 0.16),
      dy: clamp(lagDy + headDy, -sy * 0.14, sy * 0.14),
      scaleX: clamp(1 - Math.abs(ex) * 0.04, 0.9, 1),
      scaleY: clamp(1 - Math.abs(ey) * 0.03, 0.92, 1),
    };
  }

  // Recessed spherical iris: slight inverse depth parallax + subtle spherical foreshortening
  return {
    dx: clamp(-ax * sx * 0.028, -sx * 0.06, sx * 0.06),
    dy: clamp(ay * sy * 0.022, -sy * 0.05, sy * 0.05),
    scaleX: clamp(1 - 0.065 * ex * ex - 0.03 * Math.abs(ax), 0.86, 1),
    scaleY: clamp(1 - 0.055 * ey * ey - 0.025 * Math.abs(ay), 0.88, 1),
  };
}

function applyEyeParallaxToPositions(positions, offset) {
  if (!positions || positions.length < 2 || !offset) return;
  const { dx, dy, scaleX, scaleY } = offset;
  if (Math.abs(dx) < 1e-5 && Math.abs(dy) < 1e-5 && Math.abs(scaleX - 1) < 1e-5 && Math.abs(scaleY - 1) < 1e-5) {
    return;
  }
  const nVerts = positions.length >> 1;
  let sumX = 0;
  let sumY = 0;
  for (let i = 0; i < positions.length; i += 2) {
    sumX += positions[i];
    sumY += positions[i + 1];
  }
  const cx = sumX / nVerts;
  const cy = sumY / nVerts;
  for (let i = 0; i < positions.length; i += 2) {
    positions[i] = cx + (positions[i] - cx) * scaleX + dx;
    positions[i + 1] = cy + (positions[i + 1] - cy) * scaleY + dy;
  }
}

/**
 * Build a compact CPU alpha-only cache for one layer image (gracefully returns null if unavailable).
 */
function buildLayerAlphaCache(img, budget) {
  if (!img) return null;
  const w = img.naturalWidth || img.videoWidth || img.width || 0;
  const h = img.naturalHeight || img.videoHeight || img.height || 0;
  if (w < 1 || h < 1 || w * h > budget) return null;
  try {
    // Edited canvases are already readable. Copy in strips to avoid allocating
    // another full RGBA surface on top of the editor's undo history.
    const source = img.getContext?.('2d');
    if (source) {
      const data = new Uint8Array(w * h);
      const rows = Math.max(1, Math.floor(1024 * 1024 / w));
      for (let y = 0; y < h; y += rows) {
        const rgba = source.getImageData(0, y, w, Math.min(rows, h - y)).data;
        for (let i = y * w, j = 3; j < rgba.length; i++, j += 4) data[i] = rgba[j];
      }
      return { width: w, height: h, data };
    }
    if (typeof document === 'undefined') return null;
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);
    const rgba = ctx.getImageData(0, 0, w, h).data;
    const data = new Uint8Array(w * h);
    for (let i = 0, j = 3; i < data.length; i++, j += 4) {
      data[i] = rgba[j];
    }
    return { width: w, height: h, data };
  } catch {
    return null;
  }
}

let _alphaSamplerCanvas = null;
let _alphaSamplerCtx = null;

/**
 * Sample a layer image's alpha channel onto a compact offscreen canvas (longest edge <= 256px)
 * and build silhouette-clamped triangle wireframe edges + active control-point indices.
 * Falls back safely to the full mesh if the layer is tiny or alpha sampling is unavailable.
 */
function buildSilhouetteWireAndPoints(img, cols, rows) {
  const fallback = () => ({
    wireIndices: buildWireframeEdgeIndices(cols, rows),
    pointIndices: buildAllPointIndices(cols, rows),
  });

  if (typeof document === 'undefined' || !img) return fallback();
  const imgW = img.naturalWidth || img.videoWidth || img.width || 0;
  const imgH = img.naturalHeight || img.videoHeight || img.height || 0;
  if (imgW < 2 || imgH < 2) return fallback();

  const maxSide = Math.max(imgW, imgH);
  const scale = Math.min(1, 256 / maxSide);
  const sw = Math.max(2, Math.round(imgW * scale));
  const sh = Math.max(2, Math.round(imgH * scale));

  let data;
  try {
    if (!_alphaSamplerCanvas) {
      _alphaSamplerCanvas = document.createElement('canvas');
      _alphaSamplerCtx = _alphaSamplerCanvas.getContext('2d', { willReadFrequently: true });
    }
    if (!_alphaSamplerCtx) return fallback();
    if (_alphaSamplerCanvas.width !== sw) _alphaSamplerCanvas.width = sw;
    if (_alphaSamplerCanvas.height !== sh) _alphaSamplerCanvas.height = sh;
    _alphaSamplerCtx.clearRect(0, 0, sw, sh);
    _alphaSamplerCtx.drawImage(img, 0, 0, sw, sh);
    data = _alphaSamplerCtx.getImageData(0, 0, sw, sh).data;
  } catch {
    return fallback();
  }

  const alphaAtPixel = (px, py) => {
    const x = Math.max(0, Math.min(sw - 1, px));
    const y = Math.max(0, Math.min(sh - 1, py));
    return data[(y * sw + x) * 4 + 3];
  };

  const stride = cols + 1;
  const vertCount = (cols + 1) * (rows + 1);
  const vertAlpha = new Uint8Array(vertCount);

  // Sample vertex alpha (max in 3x3 px neighborhood so fine hair strands aren't missed)
  for (let r = 0; r <= rows; r++) {
    const py = Math.round((r / rows) * (sh - 1));
    for (let c = 0; c <= cols; c++) {
      const px = Math.round((c / cols) * (sw - 1));
      let maxA = 0;
      for (let oy = -1; oy <= 1; oy++) {
        for (let ox = -1; ox <= 1; ox++) {
          const a = alphaAtPixel(px + ox, py + oy);
          if (a > maxA) maxA = a;
        }
      }
      vertAlpha[r * stride + c] = maxA;
    }
  }

  // Sample per-cell max alpha (3x3 taps inside each quad cell)
  const cellAlpha = new Uint8Array(cols * rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      let maxA = 0;
      for (let sy = 0; sy < 3; sy++) {
        const v = (r + (sy + 0.5) / 3) / rows;
        const py = Math.round(v * (sh - 1));
        for (let sx = 0; sx < 3; sx++) {
          const u = (c + (sx + 0.5) / 3) / cols;
          const px = Math.round(u * (sw - 1));
          const a = alphaAtPixel(px, py);
          if (a > maxA) maxA = a;
        }
      }
      cellAlpha[r * cols + c] = maxA;
    }
  }

  const vertActive = new Uint8Array(vertCount);
  for (let r = 0; r <= rows; r++) {
    for (let c = 0; c <= cols; c++) {
      const idx = r * stride + c;
      let adjMax = 0;
      if (r > 0 && c > 0) adjMax = Math.max(adjMax, cellAlpha[(r - 1) * cols + (c - 1)]);
      if (r > 0 && c < cols) adjMax = Math.max(adjMax, cellAlpha[(r - 1) * cols + c]);
      if (r < rows && c > 0) adjMax = Math.max(adjMax, cellAlpha[r * cols + (c - 1)]);
      if (r < rows && c < cols) adjMax = Math.max(adjMax, cellAlpha[r * cols + c]);
      vertActive[idx] = (vertAlpha[idx] >= 48 || adjMax > 18) ? 1 : 0;
    }
  }

  const edges = [];
  const usedVert = new Uint8Array(vertCount);
  const pushEdge = (i0, i1) => {
    edges.push(i0, i1);
    usedVert[i0] = 1;
    usedVert[i1] = 1;
  };

  for (let r = 0; r <= rows; r++) {
    for (let c = 0; c <= cols; c++) {
      const idx = r * stride + c;
      if (!vertActive[idx]) continue;

      if (c < cols && vertActive[idx + 1]) {
        const upA = r > 0 ? cellAlpha[(r - 1) * cols + c] : 0;
        const dnA = r < rows ? cellAlpha[r * cols + c] : 0;
        if (upA > 18 || dnA > 18 || vertAlpha[idx] >= 48 || vertAlpha[idx + 1] >= 48) {
          pushEdge(idx, idx + 1);
        }
      }
      if (r < rows && vertActive[idx + stride]) {
        const lfA = c > 0 ? cellAlpha[r * cols + (c - 1)] : 0;
        const rtA = c < cols ? cellAlpha[r * cols + c] : 0;
        if (lfA > 18 || rtA > 18 || vertAlpha[idx] >= 48 || vertAlpha[idx + stride] >= 48) {
          pushEdge(idx, idx + stride);
        }
      }
      if (c < cols && r < rows) {
        const trIdx = idx + 1;
        const blIdx = idx + stride;
        const cA = cellAlpha[r * cols + c];
        if (vertActive[trIdx] && vertActive[blIdx] && (cA > 18 || (vertAlpha[trIdx] >= 48 && vertAlpha[blIdx] >= 48))) {
          pushEdge(trIdx, blIdx);
        }
      }
    }
  }

  if (edges.length < 6) {
    return fallback();
  }

  const points = [];
  for (let i = 0; i < vertCount; i++) {
    if (usedVert[i]) points.push(i);
  }
  return {
    wireIndices: new Uint32Array(edges),
    pointIndices: new Uint32Array(points),
  };
}

// 6 semantic 3D acrylic cel-sheets for Exploded View:
// 0: Back hair & background accessories
// 1: Lower body, skirts & legs
// 2: Torso, neck & core outfit
// 3: Arms, sleeves, outerwear & props
// 4: Face base & facial expressions
// 5: Front bangs, side locks & headwear
const EXPLODED_SHEET_TINTS = [
  [0.44, 0.56, 0.98], // 0: Back Hair / BG (indigo-blue)
  [0.32, 0.72, 0.94], // 1: Lower / Legs (cerulean)
  [0.52, 0.76, 0.92], // 2: Torso / Neck (ice-slate)
  [0.36, 0.86, 0.88], // 3: Arms / Outerwear (aqua)
  [0.95, 0.68, 0.78], // 4: Face & Expressions (warm rose tint)
  [0.48, 0.88, 1.00], // 5: Front Bangs & Headwear (bright sky-cyan)
];

function classifyExplodedSheet(layer) {
  const id = String(layer?.id || '').toLowerCase();
  const group = String(layer?.group || '').toLowerCase();
  const bone = String(layer?.boneId || '').toLowerCase();
  const depth = Number(layer?.depth) || 0;
  const tag = `${id} ${group}`;

  // 0: Back hair & rear appendages
  if (/(hair_back|back_hair|ponytail|twintail|cape|cloak|wing|tail|halo|backdrop|shadow_bg|\bbg\b|back_acc)/i.test(tag)) {
    return 0;
  }
  // 5: Front hair, bangs, side locks & headwear
  if (/(hair_front|front_hair|bangs|side_hair|hair_side|ahoge|hat|hairpin|hair_clip|hair_acc|tiara|crown|ribbon_head|headband|horn|glasses|butterfly|flower|ornament|head_acc)/i.test(tag)) {
    return 5;
  }
  // 4: Face base & facial features
  if (/(face|head_base|ear|eye|iris|pupil|lash|brow|nose|mouth|blush|cheek|tear|sweat|sclera|lip|tongue|tooth|teeth|expr)/i.test(tag)) {
    return 4;
  }
  // 1: Lower body & legs
  if (/(leg|foot|feet|shoe|boot|skirt|pant|lower|thigh|calf|sock|hip|hem|knee)/i.test(tag)) {
    return 1;
  }
  // 3: Arms, hands, sleeves & outerwear/props
  if (/(arm|hand|sleeve|jacket|coat|shoulder|glove|wrist|elbow|prop|weapon|wand|bag|outer|cardigan|vest)/i.test(tag)) {
    return 3;
  }
  // 2: Torso, neck, chest & inner outfit
  if (/(torso|body|chest|neck|collar|shirt|dress|waist|bust|tie|bowtie|ribbon|scarf|apron)/i.test(tag)) {
    return 2;
  }

  // Fallback by bone & depth
  if (/head/i.test(bone)) {
    if (depth <= -0.18) return 0;
    if (depth >= 0.14) return 5;
    return 4;
  }
  if (depth <= -0.3) return 0;
  if (depth < 0.02) return 2;
  return 3;
}

function projectExplodedPoint3D(x, y, z3d, cw, ch, cam) {
  const px = (x - cw * 0.5) * cam.normScale;
  const py = (y - ch * 0.5) * cam.normScale;
  const pz = z3d;
  // Yaw around vertical Y axis
  const x1 = px * cam.cosYaw + pz * cam.sinYaw;
  const z1 = -px * cam.sinYaw + pz * cam.cosYaw;
  // Pitch around horizontal X axis
  const y2 = py * cam.cosPitch - z1 * cam.sinPitch;
  const z2 = py * cam.sinPitch + z1 * cam.cosPitch;
  const persp = cam.camDist / Math.max(420, cam.camDist - z2);
  return {
    x: cw * 0.5 + (x1 * persp) * cam.invNormScale,
    y: ch * 0.5 + (y2 * persp) * cam.invNormScale,
  };
}

export class WebGL2Live2DRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      alpha: true,
      premultipliedAlpha: true,
      antialias: true,
      preserveDrawingBuffer: true,
    });
    if (!gl) {
      throw new Error('WebGL2 context is not available in this browser');
    }
    this.gl = gl;

    // Compile shader programs
    this.layerProg = createProgram(gl, LAYER_VS, LAYER_FS);
    this.uLayer = {
      uView: gl.getUniformLocation(this.layerProg, 'uView'),
      uTex: gl.getUniformLocation(this.layerProg, 'uTex'),
      uMask: gl.getUniformLocation(this.layerProg, 'uMask'),
      uHairMask: gl.getUniformLocation(this.layerProg, 'uHairMask'),
      uAlpha: gl.getUniformLocation(this.layerProg, 'uAlpha'),
      uMode: gl.getUniformLocation(this.layerProg, 'uMode'),
      uUseMask: gl.getUniformLocation(this.layerProg, 'uUseMask'),
      uTint: gl.getUniformLocation(this.layerProg, 'uTint'),
      uTexelSize: gl.getUniformLocation(this.layerProg, 'uTexelSize'),
    };

    this.lineProg = createProgram(gl, LINE_VS, LINE_FS);
    this.uLine = {
      uView: gl.getUniformLocation(this.lineProg, 'uView'),
      uColor: gl.getUniformLocation(this.lineProg, 'uColor'),
      uPointSize: gl.getUniformLocation(this.lineProg, 'uPointSize'),
      uIsPoint: gl.getUniformLocation(this.lineProg, 'uIsPoint'),
    };

    this.glassProg = createProgram(gl, GLASS_VS, GLASS_FS);
    this.uGlass = {
      uView: gl.getUniformLocation(this.glassProg, 'uView'),
      uTint: gl.getUniformLocation(this.glassProg, 'uTint'),
      uAlpha: gl.getUniformLocation(this.glassProg, 'uAlpha'),
      uAspect: gl.getUniformLocation(this.glassProg, 'uAspect'),
      uSheetIndex: gl.getUniformLocation(this.glassProg, 'uSheetIndex'),
    };

    this.lightProg = createProgram(gl, LIGHTING_VS, LIGHTING_FS);
    this.uLight = {
      uSceneTex: gl.getUniformLocation(this.lightProg, 'uSceneTex'),
      uNormalTex: gl.getUniformLocation(this.lightProg, 'uNormalTex'),
      uSpecTex: gl.getUniformLocation(this.lightProg, 'uSpecTex'),
      uDepthTex: gl.getUniformLocation(this.lightProg, 'uDepthTex'),
      uHairFlowTex: gl.getUniformLocation(this.lightProg, 'uHairFlowTex'),
      uDebugMode: gl.getUniformLocation(this.lightProg, 'uDebugMode'),
      uHasNormalTex: gl.getUniformLocation(this.lightProg, 'uHasNormalTex'),
      uHasDepthTex: gl.getUniformLocation(this.lightProg, 'uHasDepthTex'),
      uHasHairFlowTex: gl.getUniformLocation(this.lightProg, 'uHasHairFlowTex'),
      uView: gl.getUniformLocation(this.lightProg, 'uView'),
      uCanvasSize: gl.getUniformLocation(this.lightProg, 'uCanvasSize'),
      uTexelSize: gl.getUniformLocation(this.lightProg, 'uTexelSize'),
      uHeadOffset: gl.getUniformLocation(this.lightProg, 'uHeadOffset'),
      uHeadRect: gl.getUniformLocation(this.lightProg, 'uHeadRect'),
      uHeadRot: gl.getUniformLocation(this.lightProg, 'uHeadRot'),
      uBodyYaw: gl.getUniformLocation(this.lightProg, 'uBodyYaw'),
      uFlipX: gl.getUniformLocation(this.lightProg, 'uFlipX'),
      uLightDir: gl.getUniformLocation(this.lightProg, 'uLightDir'),
      uKeyIntensity: gl.getUniformLocation(this.lightProg, 'uKeyIntensity'),
      uRimIntensity: gl.getUniformLocation(this.lightProg, 'uRimIntensity'),
      uKeyColor: gl.getUniformLocation(this.lightProg, 'uKeyColor'),
      uRimWarmColor: gl.getUniformLocation(this.lightProg, 'uRimWarmColor'),
      uRimCoolColor: gl.getUniformLocation(this.lightProg, 'uRimCoolColor'),
      uAmbientTint: gl.getUniformLocation(this.lightProg, 'uAmbientTint'),
    };

    // Fallback neutral textures
    this.whiteTex = createSolidTexture(gl, 255, 255, 255, 255);
    this.flatNormalTex = createSolidTexture(gl, 128, 128, 255, 255);
    this.defaultSpecTex = createSolidTexture(gl, 80, 0, 140, 255);
    this.neutralHairFlowTex = createSolidTexture(gl, 128, 128, 0, 255);

    // Fullscreen NDC quad for post-process lighting & shadow overlays
    this.fsQuadVao = gl.createVertexArray();
    gl.bindVertexArray(this.fsQuadVao);
    this.fsQuadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.fsQuadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    // Reusable quad mesh with UVs for shadow pass & head-morph output quad
    this.quadMesh = this._createDynamicMesh(
      new Float32Array(8),
      new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]),
      new Uint32Array([0, 1, 2, 1, 3, 2]),
      null
    );
    // Fullscreen quad with flipped V for sampling WebGL FBO textures directly
    this.fboOverlayQuad = this._createDynamicMesh(
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]),
      new Uint32Array([0, 1, 2, 1, 3, 2]),
      null
    );

    // Subdivided 12x12 frosted acrylic cel-sheet mesh for perspective-accurate 3D Exploded View
    const glassGrid = buildGrid({ x: 0, y: 0, width: 1, height: 1 }, 12, 12);
    this.glassGridCols = glassGrid.cols;
    this.glassGridRows = glassGrid.rows;
    this.glassPositions = new Float32Array(glassGrid.rest.length);
    this.glassMesh = this._createDynamicMesh(
      this.glassPositions,
      glassGrid.uvs,
      glassGrid.indices,
      null
    );

    // Dynamic line scratch buffer for bone pivot crosses / exploded bounding frames
    this.scratchLineVao = gl.createVertexArray();
    gl.bindVertexArray(this.scratchLineVao);
    this.scratchLineBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.scratchLineBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    // Offscreen FBOs (resized dynamically to match canvas/export dimensions)
    this.clipMaskTarget = createFboTarget(gl, 256, 256);
    this.shadowCastTarget = createFboTarget(gl, 256, 256);
    this.shadowRecvTarget = createFboTarget(gl, 256, 256);
    this.sceneTarget = createFboTarget(gl, 256, 256);
    this.exportTarget = null;
    this.headMorphTarget = null;

    // Rig state
    this.rig = null;
    this.defaults = {};
    this.regions = new Map();
    this.layerEntries = []; // sorted by zIndex
    this.layerById = new Map();
    this.hiddenLayers = new Set();
    this.castShadows = [];

    // Preview-only overrides (Solo layer & temporary opacity multipliers; never mutate rig.layers)
    this.soloLayerId = null;
    this.tempLayerOpacities = new Map();

    // Toggleable see-through front-hair translucent overlay pass (brow-only by default; lashes opt-in)
    this.seeThroughEnabled = true;
    this.seeThroughBrowStrength = DEFAULT_SEE_THROUGH_BROW_STRENGTH;
    this.seeThroughLashStrength = 0.0;

    // Spherical eye parallax + damped catchlight lag (active even with 2.5D lighting off)
    this.eyeParallaxEnabled = true;
    this._eyeLag = { x: 0, y: 0, initialized: false };

    // Diagnostic channel ('color' | 'normals' | 'depth')
    this.debugChannel = 'color';
    this.depthTex = null;
    this.hairFlowTex = null;

    // Last-frame view info & per-layer alpha for pixel-level picking / diagnostics
    this.lastView = null;

    // Multi-view head morph GPU resources
    this.headMorph = null;
    this.headMorphGpu = null; // { posBuf, indexBuf, indexCount, views: { front/left/right/up/down: { vao, uvBuf, tex } } }
    this.enableHeadMorph = true;

    // 2.5D normal lighting state
    this.normalTex = null;
    this.specTex = null;
    this.lighting = {
      enabled: false,
      azimuth: 28,    // -180..180 deg
      elevation: 42,  // 10..80 deg
      intensity: 0.9,
      rimIntensity: 0.7,
      keyColor: [1.0, 0.94, 0.84],
      rimWarmColor: [1.0, 0.78, 0.45],
      rimCoolColor: [0.32, 0.76, 1.0],
      ambientTint: [0.45, 0.54, 0.72],
    };

    // Cast shadow global toggle
    this.enableCastShadows = true;

    // Viewport camera & display modes
    this.viewMode = 'stage'; // 'stage' | 'exploded' | 'mesh'
    this.bgMode = 'studio';  // 'studio' | 'checker' | 'chroma_green' | 'chroma_blue' | 'transparent'
    this.zoom = 1.0;
    this.panX = 0; // canonical canvas pixels
    this.panY = 0;
    this.flipX = false; // OBS horizontal mirror flip
    this.explodedSpread = 1.0;
    this.explodedOrbit = 0.0; // -0.45..+0.45 rad 3D exploded yaw offset

    // Last evaluated bone states for inspection overlay
    this._lastBones = new Map();
    this._lastValues = {};
  }

  _createDynamicMesh(positions, uvs, indices, wireIndices, pointIndices = null) {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    const uvBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);

    const indexBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

    let wireVao = null;
    let wireIndexBuf = null;
    let wireCount = 0;
    if (wireIndices) {
      wireVao = gl.createVertexArray();
      gl.bindVertexArray(wireVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      wireIndexBuf = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireIndexBuf);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, wireIndices, gl.STATIC_DRAW);
      wireCount = wireIndices.length;
    }

    let pointVao = null;
    let pointIndexBuf = null;
    let pointCount = 0;
    if (pointIndices && pointIndices.length > 0) {
      pointVao = gl.createVertexArray();
      gl.bindVertexArray(pointVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      pointIndexBuf = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, pointIndexBuf);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, pointIndices, gl.STATIC_DRAW);
      pointCount = pointIndices.length;
    }

    gl.bindVertexArray(null);
    return {
      vao,
      posBuf,
      uvBuf,
      indexBuf,
      uvs,
      indices,
      indexCount: indices.length,
      wireVao,
      wireIndexBuf,
      wireCount,
      pointVao,
      pointIndexBuf,
      pointCount,
    };
  }

  _destroyMesh(mesh) {
    if (!mesh) return;
    const gl = this.gl;
    gl.deleteVertexArray(mesh.vao);
    gl.deleteBuffer(mesh.posBuf);
    gl.deleteBuffer(mesh.uvBuf);
    gl.deleteBuffer(mesh.indexBuf);
    if (mesh.wireVao) gl.deleteVertexArray(mesh.wireVao);
    if (mesh.wireIndexBuf) gl.deleteBuffer(mesh.wireIndexBuf);
    if (mesh.pointVao) gl.deleteVertexArray(mesh.pointVao);
    if (mesh.pointIndexBuf) gl.deleteBuffer(mesh.pointIndexBuf);
  }

  clearRig() {
    const gl = this.gl;
    for (const entry of this.layerEntries) {
      this._destroyMesh(entry.mesh);
      if (entry.tex) gl.deleteTexture(entry.tex);
    }
    this.layerEntries = [];
    this.layerById.clear();
    this.hiddenLayers.clear();
    this.castShadows = [];

    if (this.headMorphGpu) {
      gl.deleteBuffer(this.headMorphGpu.posBuf);
      gl.deleteBuffer(this.headMorphGpu.indexBuf);
      for (const v of Object.values(this.headMorphGpu.views)) {
        gl.deleteVertexArray(v.vao);
        gl.deleteBuffer(v.uvBuf);
        if (v.tex) gl.deleteTexture(v.tex);
      }
      this.headMorphGpu = null;
    }
    this.headMorph = null;
    if (this.headMorphTarget) {
      destroyFboTarget(gl, this.headMorphTarget);
      this.headMorphTarget = null;
    }

    if (this.normalTex) {
      gl.deleteTexture(this.normalTex);
      this.normalTex = null;
    }
    if (this.specTex) {
      gl.deleteTexture(this.specTex);
      this.specTex = null;
    }
    if (this.depthTex) {
      gl.deleteTexture(this.depthTex);
      this.depthTex = null;
    }
    if (this.hairFlowTex) {
      gl.deleteTexture(this.hairFlowTex);
      this.hairFlowTex = null;
    }
    this._eyeLag = { x: 0, y: 0, initialized: false };
    this.rig = null;
    this.lastView = null;
    this.defaults = {};
    this.regions.clear();
  }

  /**
   * Load a complete 2.5D Rig bundle onto WebGL2.
   * bundle: {
   *   rig: RigDocument,
   *   layerImages: Map<string, HTMLImageElement|HTMLCanvasElement|ImageBitmap>,
   *   headMorph?: MultiViewHeadMorph,
   *   headMorphImages?: { front, left, right, up, down },
   *   normalMapImage?: HTMLImageElement|HTMLCanvasElement,
   *   specularMaskImage?: HTMLImageElement|HTMLCanvasElement,
   * }
   */
  loadRig(bundle) {
    this.clearRig();
    this.soloLayerId = null;
    this.tempLayerOpacities.clear();
    const gl = this.gl;
    const { rig, layerImages, headMorph, headMorphImages, normalMapImage, specularMaskImage, depthMapImage, hairFlowMapImage } = bundle;
    this.rig = rig;
    this.defaults = defaultValues(rig);
    this.regions = boneRegions(rig.layers || [], rig.bones || []);

    const sortedLayers = [...(rig.layers || [])].sort((a, b) => (a.zIndex ?? 0) - (b.zIndex ?? 0));
    let alphaBudget = 64 * 1024 * 1024;
    for (const layer of sortedLayers) {
      const img = layerImages?.get(layer.id) || layerImages?.get(layer.src);
      if (!img) continue;
      const [cols, rows] = Array.isArray(layer.meshGrid) && layer.meshGrid.length === 2
        ? layer.meshGrid
        : [10, 10];
      const grid = buildGrid(layer.bbox, cols, rows);
      const { wireIndices, pointIndices } = buildSilhouetteWireAndPoints(img, grid.cols, grid.rows);
      const positions = grid.rest.slice();
      const explodedPositions = grid.rest.slice();
      const mesh = this._createDynamicMesh(positions, grid.uvs, grid.indices, wireIndices, pointIndices);
      const tex = createTextureFromImage(gl, img, { mipmap: true, premultiply: true });

      const entry = {
        layer,
        rest: grid.rest,
        positions,
        explodedPositions,
        mesh,
        tex,
        sheetIndex: classifyExplodedSheet(layer),
        eyeParallaxRole: classifyEyeParallaxRole(layer.id),
        visible: layer.defaultVisible !== false,
        lastAlpha: 1,
        drawn: false,
        cpuAlpha: buildLayerAlphaCache(img, Math.min(alphaBudget, 16 * 1024 * 1024)),
        lastVisible: false,
        lastMask: null,
      };
      alphaBudget -= entry.cpuAlpha?.data.byteLength || 0;
      this.layerEntries.push(entry);
      this.layerById.set(layer.id, entry);
      if (!entry.visible) this.hiddenLayers.add(layer.id);
    }

    // Optional castShadows configuration (Keshin2D-inspired real-time offset shadows)
    if (Array.isArray(rig.castShadows)) {
      this.castShadows = rig.castShadows.map((s, idx) => ({
        id: s.id || `shadow_${idx}`,
        castIds: Array.isArray(s.cast) ? s.cast : (s.cast ? [s.cast] : []),
        recvIds: Array.isArray(s.on) ? s.on : (s.on ? [s.on] : []),
        afterId: s.after || (Array.isArray(s.on) ? s.on[s.on.length - 1] : s.on),
        dx: Number(s.dx) || 0,
        dy: Number(s.dy) || 14,
        yawFactor: Number.isFinite(s.yaw) ? Number(s.yaw) : 0.35,
        pitchFactor: Number.isFinite(s.pitch) ? Number(s.pitch) : 0.35,
        color: Array.isArray(s.color) && s.color.length === 3 ? s.color : [0.78, 0.65, 0.72],
        opacity: Number.isFinite(s.opacity) ? clamp(Number(s.opacity), 0, 1) : 0.55,
      }));
    }

    // Optional Multi-View Head Morph setup
    if (headMorph && headMorphImages) {
      this._initHeadMorphGpu(headMorph, headMorphImages);
    }

    // Optional 2.5D normal & specular maps
    if (normalMapImage) {
      this.normalTex = createTextureFromImage(gl, normalMapImage, { mipmap: true, premultiply: false });
    }
    if (specularMaskImage) {
      this.specTex = createTextureFromImage(gl, specularMaskImage, { mipmap: true, premultiply: false });
    }
    this.lighting.enabled = Boolean(this.normalTex) && this.lighting.enabled;

    // Optional pre-rendered depth map & hair strand flow map
    if (depthMapImage) {
      this.depthTex = createTextureFromImage(gl, depthMapImage, { mipmap: true, premultiply: false });
    }
    if (hairFlowMapImage) {
      this.hairFlowTex = createTextureFromImage(gl, hairFlowMapImage, { mipmap: true, premultiply: false });
    }

    this.resetCamera();
  }

  /**
   * Backwards-compatible alias for loadRig().
   */
  loadBundle(bundle) {
    this.loadRig(bundle);
  }

  /** Replace just the color texture and its pick data. Preserve geometry and live overrides. */
  updateLayerTexture(layerId, imageSource) {
    const entry = this.layerById.get(layerId);
    if (!entry || !imageSource) return false;
    const gl = this.gl;
    if (gl.isContextLost?.()) return false;
    const cpuAlpha = buildLayerAlphaCache(imageSource, 64 * 1024 * 1024);
    const tex = createTextureFromImage(gl, imageSource, { mipmap: true, premultiply: true });
    if (entry.tex) gl.deleteTexture(entry.tex);
    entry.tex = tex;
    entry.cpuAlpha = cpuAlpha;
    entry.pixelsEdited = true;
    return true;
  }

  /** Replace one multi-view bare-head texture (`front`/`left`/`right`/`up`/`down`) and trigger recomposite. */
  updateHeadMorphViewTexture(viewName, imageSource) {
    const viewKey = String(viewName || '').trim();
    const viewGpu = this.headMorphGpu?.views?.[viewKey];
    if (!this.headMorph || !viewGpu || !imageSource) return false;
    const gl = this.gl;
    if (gl.isContextLost?.()) return false;
    const tex = createTextureFromImage(gl, imageSource, { mipmap: true, premultiply: true });
    if (viewGpu.tex) gl.deleteTexture(viewGpu.tex);
    viewGpu.tex = tex;
    if (typeof this.headMorph.invalidateComposite === 'function') {
      this.headMorph.invalidateComposite();
    } else {
      this.headMorph.dirtyComposite = true;
    }
    return true;
  }

  setLayerPreviewOverrides({ soloLayerId, opacityMultipliers } = {}) {
    if (soloLayerId !== undefined) {
      this.soloLayerId = typeof soloLayerId === 'string' && soloLayerId.length > 0 ? soloLayerId : null;
    }
    if (opacityMultipliers !== undefined) {
      this.tempLayerOpacities.clear();
      if (opacityMultipliers && typeof opacityMultipliers === 'object') {
        const entries = opacityMultipliers instanceof Map
          ? opacityMultipliers.entries()
          : Object.entries(opacityMultipliers);
        for (const [layerId, value] of entries) {
          const v = Number(value);
          if (!layerId || !Number.isFinite(v)) continue;
          this.tempLayerOpacities.set(String(layerId), clamp(v, 0, 1));
        }
      }
    }
  }

  getLayerPreviewOverrides() {
    return {
      soloLayerId: this.soloLayerId,
      opacityMultipliers: Object.fromEntries(this.tempLayerOpacities),
    };
  }

  setSeeThrough(enabled) {
    this.seeThroughEnabled = Boolean(enabled);
  }

  getSeeThrough() {
    return this.seeThroughEnabled;
  }

  setSeeThroughLash(enabled) {
    this.seeThroughLashStrength = enabled ? DEFAULT_SEE_THROUGH_LASH_STRENGTH : 0.0;
  }

  getSeeThroughLash() {
    return (Number(this.seeThroughLashStrength) || 0) > 0.001;
  }

  setSeeThroughStrengths({ brow, lash } = {}) {
    if (brow !== undefined && Number.isFinite(Number(brow))) {
      this.seeThroughBrowStrength = clamp(Number(brow), 0, 1);
    }
    if (lash !== undefined && Number.isFinite(Number(lash))) {
      this.seeThroughLashStrength = clamp(Number(lash), 0, 1);
    }
  }

  getSeeThroughStrengths() {
    const brow = Number.isFinite(this.seeThroughBrowStrength)
      ? clamp(this.seeThroughBrowStrength, 0, 1)
      : DEFAULT_SEE_THROUGH_BROW_STRENGTH;
    const lash = Number.isFinite(this.seeThroughLashStrength)
      ? clamp(this.seeThroughLashStrength, 0, 1)
      : 0.0;
    return { brow, lash };
  }

  setDebugChannel(ch) {
    this.debugChannel = (ch === 'normals' || ch === 'depth') ? ch : 'color';
  }

  getDebugChannel() {
    return this.debugChannel;
  }

  hasDepthMap() {
    return Boolean(this.depthTex);
  }

  hasHairFlowMap() {
    return Boolean(this.hairFlowTex);
  }

  setEyeParallaxEnabled(enabled) {
    this.eyeParallaxEnabled = Boolean(enabled);
  }

  getEyeParallaxEnabled() {
    return this.eyeParallaxEnabled;
  }

  resetEyeLag(x = 0, y = 0) {
    this._eyeLag = {
      x: clamp(Number(x) || 0, -1, 1),
      y: clamp(Number(y) || 0, -1, 1),
      initialized: true,
    };
  }

  /**
   * Resolve a layer's preview override multiplier & whether it is excluded by solo preview.
   */
  _isEntrySoloExcluded(entry) {
    return Boolean(this.soloLayerId) && entry.layer.id !== this.soloLayerId;
  }

  _layerPreviewMultiplier(layerId) {
    if (!this.tempLayerOpacities.has(layerId)) return 1;
    const m = this.tempLayerOpacities.get(layerId);
    return Number.isFinite(m) ? clamp(m, 0, 1) : 1;
  }

  _initHeadMorphGpu(headMorph, images) {
    const gl = this.gl;
    this.headMorph = headMorph;
    const scale = Math.min(2, 1600 / Math.max(headMorph.fboWidth, headMorph.fboHeight, 1));
    const fboW = Math.max(2, Math.round(headMorph.fboWidth * scale));
    const fboH = Math.max(2, Math.round(headMorph.fboHeight * scale));
    this.headMorphTarget = createFboTarget(gl, fboW, fboH);

    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, headMorph.sharedPositions, gl.DYNAMIC_DRAW);

    const indexBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, headMorph.indices, gl.STATIC_DRAW);

    const views = {};
    for (const viewName of ['front', 'left', 'right', 'up', 'down']) {
      const img = images[viewName];
      if (!img) continue;
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);

      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      const uvBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
      gl.bufferData(gl.ARRAY_BUFFER, headMorph.viewUvs[viewName], gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuf);
      gl.bindVertexArray(null);

      const tex = createTextureFromImage(gl, img, { mipmap: true, premultiply: true });
      views[viewName] = { vao, uvBuf, tex };
    }

    this.headMorphGpu = {
      posBuf,
      indexBuf,
      indexCount: headMorph.indices.length,
      views,
    };
  }

  hasNormalMap() {
    return Boolean(this.normalTex);
  }

  hasHeadMorph() {
    return Boolean(this.headMorph && this.headMorphGpu);
  }

  setLayerVisible(layerId, visible) {
    if (visible) this.hiddenLayers.delete(layerId);
    else this.hiddenLayers.add(layerId);
  }

  isLayerVisible(layerId) {
    return !this.hiddenLayers.has(layerId);
  }

  setViewMode(mode) {
    this.viewMode = mode === 'exploded' || mode === 'mesh' ? mode : 'stage';
  }

  setBgMode(mode) {
    this.bgMode = mode || 'studio';
  }

  setLightingConfig(partial) {
    Object.assign(this.lighting, partial || {});
  }

  setFlipX(enabled) {
    this.flipX = Boolean(enabled);
  }

  getFlipX() {
    return this.flipX;
  }

  setExplodedOrbit(rad) {
    this.explodedOrbit = clamp(Number(rad) || 0, -0.45, 0.45);
  }

  getExplodedOrbit() {
    return this.explodedOrbit;
  }

  /**
   * Re-sort layer draw order, recompute bone anchor regions, and refresh exploded sheet buckets
   * after live depth / pivot / zIndex edits in the inspector (zero GPU texture rebuild).
   */
  refreshLayerMetadata() {
    if (!this.rig) return;
    this.layerEntries.sort((a, b) => (a.layer.zIndex ?? 0) - (b.layer.zIndex ?? 0));
    for (const entry of this.layerEntries) {
      entry.sheetIndex = classifyExplodedSheet(entry.layer);
    }
    this.regions = boneRegions(this.rig.layers || [], this.rig.bones || []);
  }

  resetCamera() {
    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.explodedOrbit = 0.0;
  }

  zoomBy(factor) {
    this.zoom = clamp(this.zoom * factor, 0.35, 4.5);
  }

  panByCssPixels(dxCss, dyCss) {
    if (!this.rig) return;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    const view = this._computeViewVec(rect.width, rect.height);
    // 1 CSS px in canonical canvas units = (2 / rect.width) / view[2]
    const canvasPerPxX = (2 / rect.width) / view[2];
    const canvasPerPxY = (2 / rect.height) / view[3];
    this.panX -= dxCss * canvasPerPxX;
    this.panY -= dyCss * canvasPerPxY;
  }

  resize(cssWidth, cssHeight) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.round(cssWidth * dpr));
    const h = Math.max(2, Math.round(cssHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    resizeFboTarget(this.gl, this.clipMaskTarget, w, h);
    resizeFboTarget(this.gl, this.shadowCastTarget, w, h);
    resizeFboTarget(this.gl, this.shadowRecvTarget, w, h);
    resizeFboTarget(this.gl, this.sceneTarget, w, h);
  }

  _unbindTextures() {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  _computeViewVec(fbWidth, fbHeight, { ignoreCamera = false, paddingScale = 1.18 } = {}) {
    const cw = this.rig?.canvas?.width || 1024;
    const ch = this.rig?.canvas?.height || 1024;
    const aspect = fbWidth / Math.max(1, fbHeight);
    const canvasAspect = cw / Math.max(1, ch);

    let halfW;
    let halfH;
    if (aspect >= canvasAspect) {
      halfH = (ch * 0.5) * paddingScale;
      halfW = halfH * aspect;
    } else {
      halfW = (cw * 0.5) * paddingScale;
      halfH = halfW / aspect;
    }

    const z = ignoreCamera ? 1.0 : this.zoom;
    halfW /= z;
    halfH /= z;

    // Compact headroom offset shifts character gently away from top single-row floating toolbar
    const toolbarHeadroomY = ignoreCamera ? 0 : -ch * 0.022;
    const cx = cw * 0.5 + (ignoreCamera ? 0 : this.panX);
    const cy = ch * 0.5 + toolbarHeadroomY + (ignoreCamera ? 0 : this.panY);
    const flipSign = this.flipX ? -1 : 1;
    return [cx, cy, flipSign / Math.max(1e-3, halfW), 1 / Math.max(1e-3, halfH)];
  }

  _setBlendMode(mode) {
    const gl = this.gl;
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    if (mode === 'multiply') {
      gl.blendFuncSeparate(gl.DST_COLOR, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
    } else if (mode === 'screen') {
      gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_COLOR, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    } else {
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    }
  }

  _compositeHeadMorph(morphRes) {
    const gl = this.gl;
    const hm = this.headMorph;
    const gpu = this.headMorphGpu;
    if (!hm || !gpu || !this.headMorphTarget) return;

    // Upload updated shared vertices once for all passes
    gl.bindBuffer(gl.ARRAY_BUFFER, gpu.posBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, hm.sharedPositions);

    this._unbindTextures();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.headMorphTarget.fbo);
    gl.viewport(0, 0, this.headMorphTarget.width, this.headMorphTarget.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.useProgram(this.layerProg);
    const pad = hm.padding;
    const cx = hm.bbox.x + hm.bbox.width * 0.5;
    const cy = hm.bbox.y + hm.bbox.height * 0.5;
    const invHalfW = 1 / Math.max(1, hm.bbox.width * 0.5 + pad);
    const invHalfH = 1 / Math.max(1, hm.bbox.height * 0.5 + pad);
    gl.uniform4f(this.uLayer.uView, cx, cy, invHalfW, invHalfH);
    gl.uniform1i(this.uLayer.uTex, 0);
    gl.uniform1i(this.uLayer.uMask, 1);
    gl.uniform1i(this.uLayer.uMode, 0);
    gl.uniform1i(this.uLayer.uUseMask, 0);
    gl.uniform3f(this.uLayer.uTint, 1, 1, 1);

    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    for (let i = 0; i < morphRes.passes.length; i++) {
      const pass = morphRes.passes[i];
      const viewGpu = gpu.views[pass.viewName];
      if (!viewGpu) continue;
      const w = pass.passAlpha;
      // Exact Porter-Duff linear blend across premultiplied pixels:
      // dst' = (src * w) * 1 + dst * (1 - w)
      gl.blendColor(0, 0, 0, w);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_CONSTANT_ALPHA);
      gl.uniform1f(this.uLayer.uAlpha, w);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, viewGpu.tex);
      gl.bindVertexArray(viewGpu.vao);
      gl.drawElements(gl.TRIANGLES, gpu.indexCount, gl.UNSIGNED_INT, 0);
    }
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  _drawHeadMorphQuad(viewVec, alpha) {
    const gl = this.gl;
    if (!this.headMorph || !this.headMorphTarget || alpha <= 0.001) return;

    // Flip UV vertically when sampling WebGL FBO texture
    const positions = this.headMorph.quadPositions;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadMesh.posBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, positions);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadMesh.uvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 1, 1, 1, 0, 0, 1, 0]), gl.DYNAMIC_DRAW);

    gl.useProgram(this.layerProg);
    gl.uniform4fv(this.uLayer.uView, viewVec);
    gl.uniform1i(this.uLayer.uMode, 0);
    gl.uniform1i(this.uLayer.uUseMask, 0);
    gl.uniform1f(this.uLayer.uAlpha, alpha);
    gl.uniform3f(this.uLayer.uTint, 1, 1, 1);
    this._setBlendMode('normal');

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.headMorphTarget.tex);
    gl.bindVertexArray(this.quadMesh.vao);
    gl.drawElements(gl.TRIANGLES, this.quadMesh.indexCount, gl.UNSIGNED_INT, 0);
    gl.bindVertexArray(null);
    this._unbindTextures();
  }

  _drawCastShadow(sh, viewVec, targetFbo, fbW, fbH, angleX, angleY, morphAlpha = 0) {
    const gl = this.gl;
    const hmActive = Boolean(this.headMorph && this.headMorphTarget && morphAlpha > 0.004);
    const castHasBaked = hmActive && sh.castIds.some(id => this.headMorph.isBakedLayer(id));
    const recvHasBaked = hmActive && sh.recvIds.some(id => this.headMorph.isBakedLayer(id));
    const casters = sh.castIds.map(id => this.layerById.get(id)).filter(e => e && e.drawn && !this._isEntrySoloExcluded(e) && e.lastAlpha > 0.004);
    const receivers = sh.recvIds.map(id => this.layerById.get(id)).filter(e => e && e.drawn && !this._isEntrySoloExcluded(e) && e.lastAlpha > 0.004);
    if ((!casters.length && !castHasBaked) || (!receivers.length && !recvHasBaked)) return;

    const flipSign = this.flipX ? -1 : 1;
    const dx = sh.dx * flipSign + (angleX / 30) * 14 * sh.yawFactor;
    const dy = sh.dy - (angleY / 30) * 10 * sh.pitchFactor;
    if (Math.abs(dx) < 0.1 && Math.abs(dy) < 0.1) return;

    const drawMorphAlphaMask = () => {
      const positions = this.headMorph.quadPositions;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quadMesh.posBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, positions);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quadMesh.uvBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 1, 1, 1, 0, 0, 1, 0]), gl.DYNAMIC_DRAW);
      gl.uniform1f(this.uLayer.uAlpha, morphAlpha);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.headMorphTarget.tex);
      gl.bindVertexArray(this.quadMesh.vao);
      gl.drawElements(gl.TRIANGLES, this.quadMesh.indexCount, gl.UNSIGNED_INT, 0);
    };

    gl.useProgram(this.layerProg);
    gl.uniform1i(this.uLayer.uTex, 0);
    gl.uniform1i(this.uLayer.uMask, 1);
    gl.uniform1i(this.uLayer.uMode, 2);
    gl.uniform1i(this.uLayer.uUseMask, 0);
    gl.uniform3f(this.uLayer.uTint, 1, 1, 1);

    // 1. Render receiver alpha union into shadowRecvTarget
    this._unbindTextures();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowRecvTarget.fbo);
    gl.viewport(0, 0, fbW, fbH);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.MAX);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.uniform4fv(this.uLayer.uView, viewVec);
    for (const r of receivers) {
      gl.uniform1f(this.uLayer.uAlpha, r.lastAlpha);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, r.tex);
      gl.bindVertexArray(r.mesh.vao);
      gl.drawElements(gl.TRIANGLES, r.mesh.indexCount, gl.UNSIGNED_INT, 0);
    }
    if (recvHasBaked) {
      drawMorphAlphaMask();
    }

    // 2. Render caster alpha union shifted by (dx, dy) into shadowCastTarget
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowCastTarget.fbo);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const shiftedView = [viewVec[0] - dx, viewVec[1] - dy, viewVec[2], viewVec[3]];
    gl.uniform4fv(this.uLayer.uView, shiftedView);
    for (const c of casters) {
      gl.uniform1f(this.uLayer.uAlpha, c.lastAlpha);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, c.tex);
      gl.bindVertexArray(c.mesh.vao);
      gl.drawElements(gl.TRIANGLES, c.mesh.indexCount, gl.UNSIGNED_INT, 0);
    }
    if (castHasBaked) {
      drawMorphAlphaMask();
    }

    // 3. Multiply cast shadow onto receiver area in targetFbo
    gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
    gl.viewport(0, 0, fbW, fbH);
    this._setBlendMode('multiply');
    gl.uniform4f(this.uLayer.uView, 0, 0, 1, -1); // NDC identity (aPos in [-1, 1], y not flipped)
    gl.uniform1i(this.uLayer.uMode, 3);
    gl.uniform1i(this.uLayer.uUseMask, 1);
    gl.uniform1f(this.uLayer.uAlpha, sh.opacity);
    gl.uniform3f(this.uLayer.uTint, sh.color[0], sh.color[1], sh.color[2]);
    gl.uniform2f(this.uLayer.uTexelSize, 1 / Math.max(1, fbW), 1 / Math.max(1, fbH));

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.shadowCastTarget.tex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.shadowRecvTarget.tex);
    gl.bindVertexArray(this.fboOverlayQuad.vao);
    gl.drawElements(gl.TRIANGLES, this.fboOverlayQuad.indexCount, gl.UNSIGNED_INT, 0);
    gl.bindVertexArray(null);
    this._unbindTextures();
  }

  /**
   * Evaluate rig math and render one frame onto `targetFbo` (null = main canvas).
   */
  render(paramValues = {}, options = {}) {
    const gl = this.gl;
    const {
      targetFbo = null,
      fbWidth = this.canvas.width,
      fbHeight = this.canvas.height,
      ignoreCamera = false,
      forceTransparentBg = false,
      forceStageMode = false,
      paddingScale = 1.18,
      dt = 0,
      deterministic = false,
    } = options;

    this._lastValues = paramValues;

    const clearTarget = () => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
      gl.viewport(0, 0, fbWidth, fbHeight);
      if (!forceTransparentBg && this.bgMode === 'chroma_green') {
        gl.clearColor(0, 1, 0, 1);
      } else if (!forceTransparentBg && this.bgMode === 'chroma_blue') {
        gl.clearColor(0, 0.28, 1, 1);
      } else {
        gl.clearColor(0, 0, 0, 0);
      }
      gl.clear(gl.COLOR_BUFFER_BIT);
    };

    if (!this.rig || !this.layerEntries.length) {
      clearTarget();
      return;
    }

    // Ensure offscreen FBOs match render size
    resizeFboTarget(gl, this.clipMaskTarget, fbWidth, fbHeight);
    resizeFboTarget(gl, this.shadowCastTarget, fbWidth, fbHeight);
    resizeFboTarget(gl, this.shadowRecvTarget, fbWidth, fbHeight);
    resizeFboTarget(gl, this.sceneTarget, fbWidth, fbHeight);

    const viewMode = forceStageMode ? 'stage' : this.viewMode;
    const isExploded = viewMode === 'exploded';
    const isMesh = viewMode === 'mesh';
    const viewVec = this._computeViewVec(fbWidth, fbHeight, {
      ignoreCamera,
      paddingScale: isExploded ? 1.52 : paddingScale,
    });
    this.lastView = {
      exploded: isExploded,
      cx: viewVec[0],
      cy: viewVec[1],
      invHalfW: viewVec[2],
      invHalfH: viewVec[3],
      fbWidth,
      fbHeight,
    };

    // 1. Evaluate bone hierarchy
    const bones = evaluateBones(this.rig.bones || [], paramValues, this.defaults);
    this._lastBones = bones;

    // 2. Evaluate optional multi-view head morph & spherical eye catchlight lag state
    const angleX = Number(paramValues.ParamAngleX ?? 0);
    const angleY = Number(paramValues.ParamAngleY ?? 0);
    const eyeBallX = Number(paramValues.ParamEyeBallX ?? this.defaults.ParamEyeBallX ?? 0);
    const eyeBallY = Number(paramValues.ParamEyeBallY ?? this.defaults.ParamEyeBallY ?? 0);
    this._eyeLag = stepCatchlightLag(this._eyeLag, eyeBallX, eyeBallY, dt, { deterministic });
    let morphRes = { visible: false, needsComposite: false, passes: [], alpha: 0 };
    // A pre-baked quad cannot represent new pixels, isolated layers, opacity or per-layer depth.
    const needsLayers = this.soloLayerId || (this.debugChannel === 'depth' && !this.depthTex) ||
      (this.headMorph && this.layerEntries.some(e => this.headMorph.isBakedLayer(e.layer.id) &&
        (e.pixelsEdited || this.hiddenLayers.has(e.layer.id) || this._layerPreviewMultiplier(e.layer.id) !== 1)));
    if (this.headMorph && this.headMorphGpu && this.enableHeadMorph && !isExploded && !needsLayers) {
      const headBone = bones.get(this.headMorph.boneId)?.world ?? IDENTITY;
      morphRes = this.headMorph.update(angleX, angleY, headBone, true);
      if (morphRes.visible && morphRes.needsComposite) {
        this._compositeHeadMorph(morphRes);
      }
    }

    const morphAlpha = morphRes.visible ? (morphRes.alpha || 0) : 0;
    const warpProvider = morphAlpha > 0.001 && this.headMorph
      ? { blend: morphAlpha, sample: (x, y) => this.headMorph.sampleFlowDisplacement(x, y) }
      : undefined;

    // Determine where to insert the head morph composite quad in draw order
    let headMorphInsertAfterIdx = -1;
    if (morphRes.visible && this.headMorph) {
      for (let i = 0; i < this.layerEntries.length; i++) {
        const l = this.layerEntries[i].layer;
        if (this.headMorph.isBakedLayer(l.id)) {
          headMorphInsertAfterIdx = i;
        }
      }
      if (headMorphInsertAfterIdx < 0) {
        headMorphInsertAfterIdx = this.layerEntries.findIndex(e => e.layer.boneId === this.headMorph.boneId);
      }
    }

    // 3. Deform all visible layers & upload vertex buffers
    const cw = this.rig.canvas?.width || 1024;
    const ch = this.rig.canvas?.height || 1024;
    const stanceParamId = this.rig.variantToggle?.param || 'ParamStance';
    const stanceVal = Number(paramValues[stanceParamId] ?? this.defaults[stanceParamId] ?? 0);

    for (let idx = 0; idx < this.layerEntries.length; idx++) {
      const entry = this.layerEntries[idx];
      const layer = entry.layer;
      entry.drawn = false;
      entry.visible = !this.hiddenLayers.has(layer.id);
      entry.lastVisible = false;
      entry.lastMask = null;

      if (!entry.visible) {
        entry.lastAlpha = 0;
        continue;
      }

      const bone = bones.get(layer.boneId);
      const region = this.regions.get(layer.boneId) || layer.bbox;
      const channels = evaluateChannels(layer.bindings || [], paramValues, this.defaults, region.height);

      let alpha = channels.opacity !== null
        ? channels.opacity
        : (Number.isFinite(layer.defaultOpacity) ? layer.defaultOpacity : 1);

      if (layer.stanceGroup === 'relaxed') {
        alpha *= clamp(1 - stanceVal, 0, 1);
      } else if (layer.stanceGroup === 'guard') {
        alpha *= clamp(stanceVal, 0, 1);
      }

      if (morphAlpha > 0.001 && this.headMorph?.isBakedLayer(layer.id)) {
        alpha *= (1 - morphAlpha);
      }

      // Preview-only temporary opacity multiplier (never mutates rig.layers; solo exclusion handled at draw time so clipTo masks remain usable)
      const previewMult = this._layerPreviewMultiplier(layer.id);
      alpha *= previewMult;

      entry.lastAlpha = clamp(alpha, 0, 1);
      if (entry.lastAlpha <= 0.001) continue;

      const useWarp = warpProvider && this.headMorph?.isOverlayLayer(layer.id) ? warpProvider : undefined;
      deformLayer(
        {
          layer,
          depth: Number(layer.depth) || 0,
          channels,
          bone,
          region,
          warp: useWarp,
        },
        entry.rest,
        entry.positions
      );

      if (this.eyeParallaxEnabled && entry.eyeParallaxRole && !isExploded) {
        const clipLayer = layer.clipTo ? this.layerById.get(layer.clipTo)?.layer : null;
        const refBbox = clipLayer?.bbox || layer.bbox || { width: 64, height: 64 };
        const eyeOff = computeEyeParallaxOffsets(entry.eyeParallaxRole, {
          angleX,
          angleY,
          eyeX: eyeBallX,
          eyeY: eyeBallY,
          lagX: this._eyeLag.x,
          lagY: this._eyeLag.y,
          spanX: Math.max(refBbox.width || 64, layer.bbox?.width || 32),
          spanY: Math.max(refBbox.height || 64, layer.bbox?.height || 32),
          enabled: this.eyeParallaxEnabled,
        });
        applyEyeParallaxToPositions(entry.positions, eyeOff);
      }

      if (!isExploded) {
        gl.bindBuffer(gl.ARRAY_BUFFER, entry.mesh.posBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, entry.positions);
      }
      entry.drawn = true;
    }

    // 3b. True 3D Oblique Acrylic Cel-Sheet Exploded View
    if (isExploded) {
      this._renderExploded3D(viewVec, targetFbo, fbWidth, fbHeight, clearTarget, cw, ch);
      return;
    }

    // 4. Choose whether to render into sceneTarget (when 2.5D lighting is enabled, or normals/depth-map diagnostics need the offscreen silhouette) or directly into targetFbo
    const debugChannel = isExploded ? 'color' : this.debugChannel;
    const layerDepthMode = debugChannel === 'depth' && !isExploded && !this.depthTex;
    const useLighting = Boolean(!isExploded && !layerDepthMode && (
      (this.lighting.enabled && this.normalTex) || debugChannel === 'normals' || debugChannel === 'depth'
    ));
    const drawTargetFbo = useLighting ? this.sceneTarget.fbo : targetFbo;
    const layerDepthNormalized = (() => {
      if (!layerDepthMode) return null;
      const entries = this.layerEntries.filter(e => e.visible && !this._isEntrySoloExcluded(e));
      let minD = Infinity;
      let maxD = -Infinity;
      for (const e of entries) {
        const d = Number(e.layer.depth) || 0;
        if (d < minD) minD = d;
        if (d > maxD) maxD = d;
      }
      if (!Number.isFinite(minD) || !Number.isFinite(maxD)) return { minD: 0, span: 1 };
      return { minD, span: maxD - minD };
    })();
    const normalizedLayerDepth = (layer) => {
      const d = Number(layer.depth) || 0;
      if (!layerDepthNormalized || layerDepthNormalized.span < 1e-6) return 0.55;
      const t = clamp((d - layerDepthNormalized.minD) / layerDepthNormalized.span, 0, 1);
      return 0.15 + t * 0.8;
    };
    // Per-frame cache of clipTo mask FBO content id (so see-through overlay pass can reuse generated mask)
    let clipMaskLayerId = null;

    if (useLighting) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.sceneTarget.fbo);
      gl.viewport(0, 0, fbWidth, fbHeight);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    } else {
      clearTarget();
    }

    // Build shadow trigger map: afterLayerId -> list of shadows
    const shadowsAfter = new Map();
    if (this.enableCastShadows && !this.soloLayerId && !isExploded && !layerDepthMode && this.castShadows.length) {
      for (const sh of this.castShadows) {
        if (!sh.afterId) continue;
        if (!shadowsAfter.has(sh.afterId)) shadowsAfter.set(sh.afterId, []);
        shadowsAfter.get(sh.afterId).push(sh);
      }
    }

    const prepareClip = (maskEntry, resumeFbo) => {
      if (!maskEntry || clipMaskLayerId === maskEntry.layer.id) return;
      // Unbind all texture units before attaching clipMaskTarget.fbo to avoid WebGL2 feedback loop!
      this._unbindTextures();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.clipMaskTarget.fbo);
      gl.viewport(0, 0, fbWidth, fbHeight);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      gl.useProgram(this.layerProg);
      gl.uniform4fv(this.uLayer.uView, viewVec);
      gl.uniform1i(this.uLayer.uTex, 0);
      gl.uniform1i(this.uLayer.uMode, 2);
      gl.uniform1i(this.uLayer.uUseMask, 0);
      gl.uniform1f(this.uLayer.uAlpha, maskEntry.lastAlpha);
      gl.uniform3f(this.uLayer.uTint, 1, 1, 1);
      gl.disable(gl.BLEND);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, maskEntry.tex);
      gl.bindVertexArray(maskEntry.mesh.vao);
      gl.drawElements(gl.TRIANGLES, maskEntry.mesh.indexCount, gl.UNSIGNED_INT, 0);
      gl.bindVertexArray(null);
      this._unbindTextures();

      gl.bindFramebuffer(gl.FRAMEBUFFER, resumeFbo);
      gl.viewport(0, 0, fbWidth, fbHeight);
      clipMaskLayerId = maskEntry.layer.id;
    };

    // 5. Render sorted layers with on-demand clipTo FBO masks
    for (let idx = 0; idx < this.layerEntries.length; idx++) {
      const entry = this.layerEntries[idx];
      const layer = entry.layer;

      const soloExcluded = this._isEntrySoloExcluded(entry);
      if (entry.drawn && !soloExcluded) {
        let useMask = 0;
        let skipClipped = false;

        if (layer.clipTo && !isExploded) {
          const maskEntry = this.layerById.get(layer.clipTo);
          if (!maskEntry || !maskEntry.drawn || maskEntry.lastAlpha <= 0.001) {
            skipClipped = true;
          } else {
            useMask = 1;
            entry.lastMask = maskEntry;
            prepareClip(maskEntry, drawTargetFbo);
          }
        }

        if (!skipClipped) {
          entry.lastVisible = true;
          gl.useProgram(this.layerProg);
          gl.uniform4fv(this.uLayer.uView, viewVec);
          gl.uniform1i(this.uLayer.uTex, 0);
          gl.uniform1i(this.uLayer.uMask, 1);
          if (layerDepthMode) {
            gl.uniform1i(this.uLayer.uMode, 4);
            gl.uniform3f(this.uLayer.uTint, normalizedLayerDepth(layer), 0, 0);
            gl.uniform1f(this.uLayer.uAlpha, entry.lastAlpha);
          } else {
            gl.uniform1i(this.uLayer.uMode, 0);
            gl.uniform1f(this.uLayer.uAlpha, isMesh ? entry.lastAlpha * 0.78 : entry.lastAlpha);
            gl.uniform3f(this.uLayer.uTint, 1, 1, 1);
          }
          gl.uniform1i(this.uLayer.uUseMask, useMask);

          this._setBlendMode(layerDepthMode ? 'normal' : (layer.blendMode || 'normal'));
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, entry.tex);
          if (useMask) {
            gl.activeTexture(gl.TEXTURE1);
            gl.bindTexture(gl.TEXTURE_2D, this.clipMaskTarget.tex);
          }
          gl.bindVertexArray(entry.mesh.vao);
          gl.drawElements(gl.TRIANGLES, entry.mesh.indexCount, gl.UNSIGNED_INT, 0);
          gl.bindVertexArray(null);
          if (useMask) {
            gl.activeTexture(gl.TEXTURE1);
            gl.bindTexture(gl.TEXTURE_2D, null);
          }
        }
      }

      // Insert multi-view head morph quad right after baked head layers (hidden during solo preview)
      if (morphRes.visible && idx === headMorphInsertAfterIdx && !this.soloLayerId) {
        this._drawHeadMorphQuad(viewVec, morphAlpha);
      }

      // Apply cast shadows scheduled right after this layer
      const triggeredShadows = shadowsAfter.get(layer.id);
      if (triggeredShadows) {
        for (const sh of triggeredShadows) {
          this._drawCastShadow(sh, viewVec, drawTargetFbo, fbWidth, fbHeight, angleX, angleY, morphAlpha);
        }
      }
    }

    // Reuse shadow scratch space after all shadows. A global z test alone would
    // darken exposed brows, even when the bangs are transparent at that pixel.
    if (this.seeThroughEnabled && debugChannel === 'color' && !this.soloLayerId) {
      const { brow: browStrength, lash: lashStrength } = this.getSeeThroughStrengths();
      const hair = this.layerEntries.filter(e => e.lastVisible && FRONT_HAIR_RE.test(e.layer.id));
      const drawOverlay = (entry, dest, strength, mode) => {
        this._unbindTextures();
        prepareClip(entry.lastMask, dest);
        gl.bindFramebuffer(gl.FRAMEBUFFER, dest);
        gl.viewport(0, 0, fbWidth, fbHeight);
        gl.useProgram(this.layerProg);
        gl.uniform4fv(this.uLayer.uView, viewVec);
        gl.uniform1i(this.uLayer.uTex, 0);
        gl.uniform1i(this.uLayer.uMask, 1);
        gl.uniform1i(this.uLayer.uHairMask, 2);
        gl.uniform1i(this.uLayer.uMode, mode);
        gl.uniform1i(this.uLayer.uUseMask, entry.lastMask ? 1 : 0);
        gl.uniform1f(this.uLayer.uAlpha, entry.lastAlpha * strength);
        gl.uniform3f(this.uLayer.uTint, 1, 1, 1);
        this._setBlendMode(mode === 5 ? entry.layer.blendMode : 'normal');
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, entry.tex);
        if (entry.lastMask) {
          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_2D, this.clipMaskTarget.tex);
        }
        if (mode === 5) {
          gl.activeTexture(gl.TEXTURE2);
          gl.bindTexture(gl.TEXTURE_2D, this.shadowRecvTarget.tex);
        }
        gl.bindVertexArray(entry.mesh.vao);
        gl.drawElements(gl.TRIANGLES, entry.mesh.indexCount, gl.UNSIGNED_INT, 0);
        gl.bindVertexArray(null);
      };
      let firstHair = -1;
      for (const entry of this.layerEntries) {
        if (!entry.lastVisible || !hair.length) continue;
        const {id, zIndex} = entry.layer;
        const strength = BROW_RE.test(id)
          ? browStrength
          : (EYE_LASH_RE.test(id) && !/lower/i.test(id) ? lashStrength : 0);
        if (!(strength > 0.001)) continue;
        const first = hair.findIndex(h => (h.layer.zIndex ?? 0) > (zIndex ?? 0));
        if (first < 0) continue;
        if (first !== firstHair) {
          firstHair = first;
          this._unbindTextures();
          gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowRecvTarget.fbo);
          gl.clearColor(0, 0, 0, 0);
          gl.clear(gl.COLOR_BUFFER_BIT);
          for (let i = first; i < hair.length; i++) drawOverlay(hair[i], this.shadowRecvTarget.fbo, 1, 0);
        }
        drawOverlay(entry, drawTargetFbo, strength, 5);
      }
    }
    this._unbindTextures();

    // 6. Optional 2.5D normal lighting post-pass (also serves normals/depth diagnostic output)
    if (useLighting) {
      if (debugChannel !== 'color') {
        gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
        gl.viewport(0, 0, fbWidth, fbHeight);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
      } else {
        clearTarget();
      }
      gl.useProgram(this.lightProg);
      const az = this.lighting.azimuth * DEG;
      const el = clamp(this.lighting.elevation, 5, 85) * DEG;
      const lx = Math.cos(el) * Math.sin(az);
      const ly = Math.sin(el);
      const lz = Math.cos(el) * Math.cos(az);

      gl.uniform1i(this.uLight.uSceneTex, 0);
      gl.uniform1i(this.uLight.uNormalTex, 1);
      gl.uniform1i(this.uLight.uSpecTex, 2);
      gl.uniform1i(this.uLight.uDepthTex, 3);
      gl.uniform1i(this.uLight.uHairFlowTex, 4);
      gl.uniform1i(this.uLight.uDebugMode, debugChannel === 'normals' ? 1 : (debugChannel === 'depth' ? 2 : 0));
      gl.uniform1i(this.uLight.uHasNormalTex, this.normalTex ? 1 : 0);
      gl.uniform1i(this.uLight.uHasDepthTex, this.depthTex ? 1 : 0);
      gl.uniform1i(this.uLight.uHasHairFlowTex, this.hairFlowTex ? 1 : 0);
      gl.uniform4fv(this.uLight.uView, viewVec);
      gl.uniform2f(this.uLight.uCanvasSize, cw, ch);
      gl.uniform2f(this.uLight.uTexelSize, 1 / fbWidth, 1 / fbHeight);
      // Compute head core region, displacement & 3D rotation angles so head normals follow & rotate cleanly!
      let headDx = 0;
      let headDy = 0;
      let headCx = 0.5;
      let headCy = 0.24;
      let headRx = 0.14;
      let headRy = 0.12;
      let headYaw = 0;
      let headPitch = 0;
      let headRoll = 0;
      let bodyYaw = 0;
      const headBoneSpec = (this.rig.bones || []).find(b => /head/i.test(b.id));
      const headBoneSt = headBoneSpec ? bones.get(headBoneSpec.id) : null;
      const headRegion = headBoneSpec ? this.regions.get(headBoneSpec.id) : null;
      if (headRegion) {
        headCx = (headRegion.x + headRegion.width * 0.5) / Math.max(1, cw);
        headCy = (headRegion.y + headRegion.height * 0.52) / Math.max(1, ch);
        headRx = Math.max(0.04, (headRegion.width * 0.56) / Math.max(1, cw));
        headRy = Math.max(0.04, (headRegion.height * 0.54) / Math.max(1, ch));
      }
      if (headBoneSpec && headBoneSt) {
        const pv = headRegion
          ? { x: headRegion.x + headRegion.width * 0.5, y: headRegion.y + headRegion.height * 0.52 }
          : (headBoneSpec.pivot || { x: cw * 0.5, y: ch * 0.25 });
        const moved = applyAffine(headBoneSt.world, pv);
        headDx = (moved.x - pv.x) / Math.max(1, cw);
        headDy = (moved.y - pv.y) / Math.max(1, ch);
        headYaw = (headBoneSt.channels?.yaw ?? 0) * 1.25;
        headPitch = (headBoneSt.channels?.pitch ?? 0) * 1.25;
        headRoll = headBoneSt.channels?.rotation ?? 0;
      }
      const torsoBoneSpec = (this.rig.bones || []).find(b => /torso|body/i.test(b.id));
      const torsoBoneSt = torsoBoneSpec ? bones.get(torsoBoneSpec.id) : null;
      if (torsoBoneSt) {
        bodyYaw = (torsoBoneSt.channels?.yaw ?? 0) * 1.15;
      }
      gl.uniform2f(this.uLight.uHeadOffset, headDx, headDy);
      gl.uniform4f(this.uLight.uHeadRect, headCx, headCy, headRx, headRy);
      gl.uniform3f(this.uLight.uHeadRot, headYaw, headPitch, headRoll);
      gl.uniform1f(this.uLight.uBodyYaw, bodyYaw);
      gl.uniform1f(this.uLight.uFlipX, this.flipX ? 1.0 : 0.0);
      gl.uniform3f(this.uLight.uLightDir, lx, ly, lz);
      gl.uniform1f(this.uLight.uKeyIntensity, this.lighting.intensity);
      gl.uniform1f(this.uLight.uRimIntensity, this.lighting.rimIntensity);
      gl.uniform3fv(this.uLight.uKeyColor, this.lighting.keyColor);
      gl.uniform3fv(this.uLight.uRimWarmColor, this.lighting.rimWarmColor);
      gl.uniform3fv(this.uLight.uRimCoolColor, this.lighting.rimCoolColor);
      gl.uniform3fv(this.uLight.uAmbientTint, this.lighting.ambientTint);

      this._setBlendMode('normal');
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.sceneTarget.tex);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.normalTex || this.flatNormalTex);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.specTex || this.defaultSpecTex);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.depthTex || this.whiteTex);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.hairFlowTex || this.neutralHairFlowTex);

      gl.bindVertexArray(this.fsQuadVao);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.bindVertexArray(null);
      this._unbindTextures();
    }

    // 7. Wireframe inspection overlay (silhouette-clamped triangles + control points + bone pivots)
    if (isMesh) {
      this._renderWireframeOverlay(viewVec);
    }
  }

  /**
   * Convert browser client coordinates to canonical canvas coordinates using canvas CSS rect + last rendered view.
   */
  screenToCanvasPoint(clientX, clientY) {
    if (!this.canvas || !this.lastView) return { x: 0, y: 0 };
    const rect = this.canvas.getBoundingClientRect();
    if (!rect || rect.width < 1 || rect.height < 1) return { x: 0, y: 0 };
    const view = this.lastView;
    const sx = ((clientX - rect.left) / rect.width) * 2 - 1;
    const sy = 1 - ((clientY - rect.top) / rect.height) * 2;
    const x = sx / view.invHalfW + view.cx;
    const y = -sy / view.invHalfH + view.cy;
    return { x, y };
  }

  /**
   * Pixel-accurate layer pick at a canonical canvas point (top-most hits included, sorted by zIndex ascending).
   */
  pickLayersAtCanvasPoint(canvasX, canvasY) {
    const hits = [];
    if (!Number.isFinite(canvasX) || !Number.isFinite(canvasY)) return hits;
    const sample = entry => {
      const positions = this.lastView?.exploded ? entry.explodedPositions : entry.positions;
      const uvs = entry.mesh.uvs;
      const indices = entry.mesh.indices;
      const cpuAlpha = entry.cpuAlpha;
      let bestAlpha = 0;
      let bestU = 0;
      let bestV = 0;
      let found = false;

      for (let i = 0; i < indices.length; i += 3) {
        const i0 = indices[i] * 2;
        const i1 = indices[i + 1] * 2;
        const i2 = indices[i + 2] * 2;
        const ax = positions[i0], ay = positions[i0 + 1];
        const bx = positions[i1], by = positions[i1 + 1];
        const cx = positions[i2], cy = positions[i2 + 1];
        const denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
        if (Math.abs(denom) < 1e-12) continue;
        const w0 = ((by - cy) * (canvasX - cx) + (cx - bx) * (canvasY - cy)) / denom;
        const w1 = ((cy - ay) * (canvasX - cx) + (ax - cx) * (canvasY - cy)) / denom;
        const w2 = 1 - w0 - w1;
        if (w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5) continue;

        if (!cpuAlpha) {
          // Fallback: triangle hit counts as fully opaque
          if (1 > bestAlpha) {
            bestAlpha = 1;
            const u = w0 * uvs[i0] + w1 * uvs[i1] + w2 * uvs[i2];
            const v = w0 * uvs[i0 + 1] + w1 * uvs[i1 + 1] + w2 * uvs[i2 + 1];
            bestU = clamp(u, 0, 1);
            bestV = clamp(v, 0, 1);
            found = true;
          }
          continue;
        }
        const u = clamp(w0 * uvs[i0] + w1 * uvs[i1] + w2 * uvs[i2], 0, 1);
        const v = clamp(w0 * uvs[i0 + 1] + w1 * uvs[i1 + 1] + w2 * uvs[i2 + 1], 0, 1);
        const px = Math.min(cpuAlpha.width - 1, Math.max(0, Math.floor(u * cpuAlpha.width)));
        const py = Math.min(cpuAlpha.height - 1, Math.max(0, Math.floor(v * cpuAlpha.height)));
        const a = cpuAlpha.data[py * cpuAlpha.width + px] / 255;
        if (a > bestAlpha) {
          bestAlpha = a;
          bestU = u;
          bestV = v;
          found = true;
        }
      }

      return found ? { alpha: bestAlpha * entry.lastAlpha, bestU, bestV } : null;
    };
    for (const entry of this.layerEntries) {
      if (!entry.lastVisible || entry.lastAlpha <= 0.004) continue;
      const hit = sample(entry);
      if (!hit) continue;
      const { bestU, bestV } = hit;
      // Match the one-level GPU clip pass even when the mask is excluded by Solo.
      const effAlpha = hit.alpha * (entry.lastMask ? sample(entry.lastMask)?.alpha ?? 0 : 1);
      if (effAlpha < 0.01) continue;
      hits.push({
        layerId: entry.layer.id,
        name: entry.layer.name || entry.layer.id,
        zIndex: Number(entry.layer.zIndex) || 0,
        alpha: Number(effAlpha.toFixed(3)),
        uv: [Number(bestU.toFixed(4)), Number(bestV.toFixed(4))],
      });
    }
    hits.sort((a, b) => a.zIndex - b.zIndex);
    return hits;
  }

  /**
   * Diagnose triangles whose 2D winding flipped between rest pose and current deformed pose.
   */
  getVisibleTriangleInversions() {
    let totalTriangles = 0;
    let invertedCount = 0;
    const perLayer = [];
    for (const entry of this.layerEntries) {
      if (!entry.lastVisible || entry.lastAlpha <= 0.004) continue;
      const rest = entry.rest;
      const pos = entry.positions;
      const indices = entry.mesh.indices;
      let total = 0;
      let inverted = 0;
      for (let i = 0; i < indices.length; i += 3) {
        const i0 = indices[i] * 2;
        const i1 = indices[i + 1] * 2;
        const i2 = indices[i + 2] * 2;
        let ax = rest[i0], ay = rest[i0 + 1];
        let bx = rest[i1], by = rest[i1 + 1];
        let cx = rest[i2], cy = rest[i2 + 1];
        const restArea = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (Math.abs(restArea) < 1e-4) continue;
        total++;
        ax = pos[i0]; ay = pos[i0 + 1];
        bx = pos[i1]; by = pos[i1 + 1];
        cx = pos[i2]; cy = pos[i2 + 1];
        const curArea = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if ((restArea > 0 && curArea < 0) || (restArea < 0 && curArea > 0)) inverted++;
      }
      totalTriangles += total;
      invertedCount += inverted;
      perLayer.push({
        layerId: entry.layer.id,
        total,
        inverted,
      });
    }
    return { totalTriangles, invertedCount, perLayer };
  }

  /**
   * Quantitative geometry metrics (deformed bbox & centroid) for every visible layer in the
   * current rendered frame, computed purely from in-memory deformed vertex positions (zero GPU readback).
   */
  getDeformedLayerMetrics() {
    const layers = [];
    for (const entry of this.layerEntries) {
      if (!entry.lastVisible || entry.lastAlpha <= 0.004) continue;
      const pos = entry.positions;
      if (!pos || pos.length < 2) continue;
      let minX = Infinity;
      let minY = Infinity;
      let maxX = -Infinity;
      let maxY = -Infinity;
      let sumX = 0;
      let sumY = 0;
      let count = 0;
      for (let i = 0; i < pos.length; i += 2) {
        const x = pos[i];
        const y = pos[i + 1];
        if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        sumX += x;
        sumY += y;
        count++;
      }
      if (count === 0 || !Number.isFinite(minX)) continue;
      layers.push({
        layerId: entry.layer.id,
        zIndex: Number(entry.layer.zIndex) || 0,
        alpha: Number(entry.lastAlpha.toFixed(4)),
        bbox: {
          x: Number(minX.toFixed(2)),
          y: Number(minY.toFixed(2)),
          width: Number((maxX - minX).toFixed(2)),
          height: Number((maxY - minY).toFixed(2)),
        },
        centroid: {
          x: Number((sumX / count).toFixed(2)),
          y: Number((sumY / count).toFixed(2)),
        },
      });
    }
    return { layerCount: layers.length, layers };
  }

  _renderExploded3D(viewVec, targetFbo, fbWidth, fbHeight, clearTarget, cw, ch) {
    const gl = this.gl;
    clearTarget();

    // Group visible layers into 6 semantic 3D acrylic cel-sheets (preserving strict zIndex order per sheet)
    const buckets = [[], [], [], [], [], []];
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;

    const solo = this.layerById.get(this.soloLayerId);
    const soloMaskId = solo?.drawn ? solo.layer.clipTo : null;
    for (const entry of this.layerEntries) {
      if (!entry.drawn || (this._isEntrySoloExcluded(entry) && entry.layer.id !== soloMaskId)) continue;
      const sheetIdx = clamp(entry.sheetIndex ?? classifyExplodedSheet(entry.layer), 0, 5);
      buckets[entry.layer.id === soloMaskId ? (solo.sheetIndex ?? classifyExplodedSheet(solo.layer)) : sheetIdx].push(entry);
      const p = entry.positions;
      for (let i = 0; i < p.length; i += 2) {
        if (p[i] < minX) minX = p[i];
        if (p[i] > maxX) maxX = p[i];
        if (p[i + 1] < minY) minY = p[i + 1];
        if (p[i + 1] > maxY) maxY = p[i + 1];
      }
    }

    const activeSheets = [];
    for (let s = 0; s < buckets.length; s++) {
      if (buckets[s].length > 0) {
        activeSheets.push({ sheetId: s, entries: buckets[s] });
      }
    }
    if (!activeSheets.length) return;

    // Build unified museum cel-sheet bounds covering the character silhouette plus frosted acrylic border & shadow margin
    if (!Number.isFinite(minX)) {
      minX = cw * 0.15;
      maxX = cw * 0.85;
      minY = ch * 0.08;
      maxY = ch * 0.92;
    }
    const contentW = Math.max(cw * 0.44, maxX - minX);
    const contentH = Math.max(ch * 0.56, maxY - minY);
    const contentCx = (minX + maxX) * 0.5;
    const contentCy = (minY + maxY) * 0.5;
    // GLASS_FS uses halfBox=0.435 so UV [0.065..0.935] is the physical glass slab, outer 6.5% is drop shadow
    const slabW = contentW * 1.12;
    const slabH = contentH * 1.10;
    const outerW = slabW / 0.87;
    const outerH = slabH / 0.87;
    const plateX0 = contentCx - outerW * 0.5;
    const plateY0 = contentCy - outerH * 0.5;
    const plateAspect = outerW / Math.max(1, outerH);

    // True 3D perspective camera (default yaw ≈ -0.68 rad + orbit, pitch ≈ +0.20 rad, camDist = 3200)
    const yaw = -0.68 + clamp(this.explodedOrbit, -0.45, 0.45);
    const pitch = 0.20;
    const normScale = 1024 / Math.max(cw, ch, 1);
    const cam = {
      cosYaw: Math.cos(yaw),
      sinYaw: Math.sin(yaw),
      cosPitch: Math.cos(pitch),
      sinPitch: Math.sin(pitch),
      camDist: 3200,
      normScale,
      invNormScale: 1 / normScale,
    };

    const sheetCount = activeSheets.length;
    const midRank = (sheetCount - 1) * 0.5;
    const sheetSpacing = (sheetCount > 1 ? Math.min(205, 920 / (sheetCount - 1)) : 0) * this.explodedSpread;

    const gCols = this.glassGridCols;
    const gRows = this.glassGridRows;

    for (let rank = 0; rank < sheetCount; rank++) {
      const sheet = activeSheets[rank];
      const sheetZ = (rank - midRank) * sheetSpacing;
      const tint = EXPLODED_SHEET_TINTS[sheet.sheetId] || EXPLODED_SHEET_TINTS[2];

      // 1. Project & render frosted acrylic cel-sheet plate (SDF rounded bevel glass + soft outer shadow)
      let gp = 0;
      for (let r = 0; r <= gRows; r++) {
        const v = r / gRows;
        const py = plateY0 + v * outerH;
        for (let c = 0; c <= gCols; c++) {
          const u = c / gCols;
          const px = plateX0 + u * outerW;
          const proj = projectExplodedPoint3D(px, py, sheetZ, cw, ch, cam);
          this.glassPositions[gp++] = proj.x;
          this.glassPositions[gp++] = proj.y;
        }
      }

      gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
      gl.viewport(0, 0, fbWidth, fbHeight);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.glassMesh.posBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.glassPositions);

      gl.useProgram(this.glassProg);
      gl.uniform4fv(this.uGlass.uView, viewVec);
      gl.uniform3fv(this.uGlass.uTint, tint);
      gl.uniform1f(this.uGlass.uAlpha, 0.96);
      gl.uniform1f(this.uGlass.uAspect, plateAspect);
      gl.uniform1f(this.uGlass.uSheetIndex, sheet.sheetId);
      this._setBlendMode('normal');
      gl.bindVertexArray(this.glassMesh.vao);
      gl.drawElements(gl.TRIANGLES, this.glassMesh.indexCount, gl.UNSIGNED_INT, 0);
      gl.bindVertexArray(null);

      // 2. Project all layers belonging to this cel-sheet onto the same 3D plane (strict zIndex order)
      const inSheetIds = new Set();
      for (let li = 0; li < sheet.entries.length; li++) {
        const entry = sheet.entries[li];
        inSheetIds.add(entry.layer.id);
        const layerZ = sheetZ + 2.0 + li * 1.1;
        const src = entry.positions;
        const out = entry.explodedPositions;
        for (let k = 0; k < src.length; k += 2) {
          const proj = projectExplodedPoint3D(src[k], src[k + 1], layerZ, cw, ch, cam);
          out[k] = proj.x;
          out[k + 1] = proj.y;
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, entry.mesh.posBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, out);
      }

      // 3. Draw layers on this cel-sheet, preserving intra-sheet alpha clipping masks (e.g. iris -> eye_white)
      let activeClipId = null;
      for (let li = 0; li < sheet.entries.length; li++) {
        const entry = sheet.entries[li];
        const layer = entry.layer;
        let useMask = 0;
        let skipClipped = false;

        if (this._isEntrySoloExcluded(entry)) continue;
        if (layer.clipTo && (this.soloLayerId || inSheetIds.has(layer.clipTo))) {
          const maskEntry = this.layerById.get(layer.clipTo);
          if (!maskEntry || !maskEntry.drawn || maskEntry.lastAlpha <= 0.001) {
            skipClipped = true;
          } else {
            useMask = 1;
            entry.lastMask = maskEntry;
            if (activeClipId !== layer.clipTo) {
              this._unbindTextures();
              gl.bindFramebuffer(gl.FRAMEBUFFER, this.clipMaskTarget.fbo);
              gl.viewport(0, 0, fbWidth, fbHeight);
              gl.clearColor(0, 0, 0, 0);
              gl.clear(gl.COLOR_BUFFER_BIT);

              gl.useProgram(this.layerProg);
              gl.uniform4fv(this.uLayer.uView, viewVec);
              gl.uniform1i(this.uLayer.uTex, 0);
              gl.uniform1i(this.uLayer.uMode, 2);
              gl.uniform1i(this.uLayer.uUseMask, 0);
              gl.uniform1f(this.uLayer.uAlpha, maskEntry.lastAlpha);
              gl.uniform3f(this.uLayer.uTint, 1, 1, 1);
              gl.disable(gl.BLEND);

              gl.activeTexture(gl.TEXTURE0);
              gl.bindTexture(gl.TEXTURE_2D, maskEntry.tex);
              gl.bindVertexArray(maskEntry.mesh.vao);
              gl.drawElements(gl.TRIANGLES, maskEntry.mesh.indexCount, gl.UNSIGNED_INT, 0);
              gl.bindVertexArray(null);
              this._unbindTextures();

              gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
              gl.viewport(0, 0, fbWidth, fbHeight);
              activeClipId = layer.clipTo;
            }
          }
        }

        if (!skipClipped) {
          entry.lastVisible = true;
          gl.useProgram(this.layerProg);
          gl.uniform4fv(this.uLayer.uView, viewVec);
          gl.uniform1i(this.uLayer.uTex, 0);
          gl.uniform1i(this.uLayer.uMask, 1);
          gl.uniform1i(this.uLayer.uMode, 0);
          gl.uniform1i(this.uLayer.uUseMask, useMask);
          gl.uniform1f(this.uLayer.uAlpha, entry.lastAlpha);
          gl.uniform3f(this.uLayer.uTint, 1, 1, 1);

          this._setBlendMode(layer.blendMode || 'normal');
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, entry.tex);
          if (useMask) {
            gl.activeTexture(gl.TEXTURE1);
            gl.bindTexture(gl.TEXTURE_2D, this.clipMaskTarget.tex);
          }
          gl.bindVertexArray(entry.mesh.vao);
          gl.drawElements(gl.TRIANGLES, entry.mesh.indexCount, gl.UNSIGNED_INT, 0);
          gl.bindVertexArray(null);
          if (useMask) {
            gl.activeTexture(gl.TEXTURE1);
            gl.bindTexture(gl.TEXTURE_2D, null);
          }
        }
      }
    }
    this._unbindTextures();
  }

  _renderWireframeOverlay(viewVec) {
    const gl = this.gl;
    gl.useProgram(this.lineProg);
    gl.uniform4fv(this.uLine.uView, viewVec);
    this._setBlendMode('normal');

    // 1. Draw silhouette-clamped cyan/azure glowing ArtMesh triangle edges
    gl.uniform1i(this.uLine.uIsPoint, 0);
    gl.uniform1f(this.uLine.uPointSize, 1.0);
    for (let i = 0; i < this.layerEntries.length; i++) {
      const entry = this.layerEntries[i];
      if (!entry.lastVisible || !entry.mesh.wireVao || !entry.mesh.wireCount) continue;
      const t = i / Math.max(1, this.layerEntries.length - 1);
      // Cool luminous cyan-blue gradient tightly hugging silhouette geometry
      gl.uniform4f(
        this.uLine.uColor,
        0.14 + 0.24 * t,
        0.74 + 0.20 * t,
        0.96 + 0.04 * t,
        0.44 + 0.14 * t
      );
      gl.bindVertexArray(entry.mesh.wireVao);
      gl.drawElements(gl.LINES, entry.mesh.wireCount, gl.UNSIGNED_INT, 0);
    }

    // 2. Draw delicate active ArtMesh vertex control dots
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    gl.uniform1i(this.uLine.uIsPoint, 1);
    gl.uniform1f(this.uLine.uPointSize, 3.6 * dpr);
    for (let i = 0; i < this.layerEntries.length; i++) {
      const entry = this.layerEntries[i];
      if (!entry.lastVisible || !entry.mesh.pointVao || !entry.mesh.pointCount) continue;
      const t = i / Math.max(1, this.layerEntries.length - 1);
      gl.uniform4f(
        this.uLine.uColor,
        0.58 + 0.34 * t,
        0.92 + 0.06 * t,
        1.0,
        0.72
      );
      gl.bindVertexArray(entry.mesh.pointVao);
      gl.drawElements(gl.POINTS, entry.mesh.pointCount, gl.UNSIGNED_INT, 0);
    }

    // 3. Draw bone pivots as crisp golden crosshairs
    gl.uniform1i(this.uLine.uIsPoint, 0);
    gl.uniform1f(this.uLine.uPointSize, 1.0);
    const crossVerts = [];
    const crossSize = Math.max(10, (this.rig?.canvas?.width || 1024) * 0.015);
    for (const bone of this.rig?.bones || []) {
      if (this.soloLayerId && this.layerById.get(this.soloLayerId)?.layer.boneId !== bone.id) continue;
      const st = this._lastBones.get(bone.id);
      if (!st) continue;
      const p = applyAffine(st.world, bone.pivot || { x: 0, y: 0 });
      crossVerts.push(p.x - crossSize, p.y, p.x + crossSize, p.y);
      crossVerts.push(p.x, p.y - crossSize, p.x, p.y + crossSize);
    }
    if (crossVerts.length) {
      gl.uniform4f(this.uLine.uColor, 0.98, 0.82, 0.24, 0.95);
      gl.bindVertexArray(this.scratchLineVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.scratchLineBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(crossVerts), gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.LINES, 0, crossVerts.length / 2);
    }
    gl.bindVertexArray(null);
  }

  _renderExportFrame(pose, options) {
    const { soloLayerId, tempLayerOpacities, debugChannel, lastView, _lastValues, _lastBones,
      _eyeLag, layerEntries, layerById } = this;
    try {
      this.soloLayerId = null;
      this.tempLayerOpacities = new Map();
      this.debugChannel = 'color';
      // Keep offscreen poses and clip metadata out of the live Alt picker.
      this.layerEntries = layerEntries.map(entry => {
        entry.exportPositions ??= new Float32Array(entry.positions.length);
        return { ...entry, positions: entry.exportPositions };
      });
      this.layerById = new Map(this.layerEntries.map(e => [e.layer.id, e]));
      this.render(pose, { deterministic: true, ...options });
    } finally {
      Object.assign(this, { soloLayerId, tempLayerOpacities, debugChannel, lastView, _lastValues, _lastBones,
        _eyeLag, layerEntries, layerById });
    }
  }

  /**
   * Render a crisp high-resolution transparent RGBA sticker PNG Blob of the current pose/expression.
   * Preserves active 2.5D normal lighting, soft cast shadows, and flipX, with 100% transparent background.
   */
  async captureTransparentPngBlob(scale = 2, paramValues = null, { trim = true, trimPadding = 28, maxEdge = 2048 } = {}) {
    if (!this.rig || !this.layerEntries.length) {
      throw new Error('No avatar loaded to capture');
    }
    const gl = this.gl;
    const cw = this.rig.canvas?.width || 1024;
    const ch = this.rig.canvas?.height || 1024;
    const safeScale = clamp(Number(scale) || 2, 0.5, 3);
    const edgeCap = Math.min(safeScale, maxEdge / Math.max(cw, ch, 1));
    const width = Math.max(2, Math.round(cw * edgeCap));
    const height = Math.max(2, Math.round(ch * edgeCap));

    if (!this.exportTarget) {
      this.exportTarget = createFboTarget(gl, width, height);
    } else {
      resizeFboTarget(gl, this.exportTarget, width, height);
    }

    const pose = paramValues || this._lastValues || this.defaults;
    this._renderExportFrame(pose, {
      targetFbo: this.exportTarget.fbo,
      fbWidth: width,
      fbHeight: height,
      ignoreCamera: true,
      forceTransparentBg: true,
      forceStageMode: true,
      paddingScale: 1.06,
    });

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.exportTarget.fbo);
    const raw = new Uint8Array(width * height * 4);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, raw);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    // Restore live viewport FBO sizes immediately
    resizeFboTarget(gl, this.clipMaskTarget, this.canvas.width, this.canvas.height);
    resizeFboTarget(gl, this.shadowCastTarget, this.canvas.width, this.canvas.height);
    resizeFboTarget(gl, this.shadowRecvTarget, this.canvas.width, this.canvas.height);
    resizeFboTarget(gl, this.sceneTarget, this.canvas.width, this.canvas.height);

    // Flip Y & un-premultiply straight alpha, while locating tight non-transparent bounding box
    const out = new Uint8ClampedArray(width * height * 4);
    const rowBytes = width * 4;
    let minX = width, minY = height, maxX = -1, maxY = -1;
    for (let y = 0; y < height; y++) {
      const srcRow = (height - 1 - y) * rowBytes;
      const dstRow = y * rowBytes;
      for (let x = 0; x < width; x++) {
        const off = x * 4;
        const a = raw[srcRow + off + 3];
        if (a === 0) {
          out[dstRow + off] = 0;
          out[dstRow + off + 1] = 0;
          out[dstRow + off + 2] = 0;
          out[dstRow + off + 3] = 0;
        } else {
          if (a > 3) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
          if (a === 255) {
            out[dstRow + off] = raw[srcRow + off];
            out[dstRow + off + 1] = raw[srcRow + off + 1];
            out[dstRow + off + 2] = raw[srcRow + off + 2];
            out[dstRow + off + 3] = 255;
          } else {
            const inv = 255 / a;
            out[dstRow + off] = Math.min(255, Math.round(raw[srcRow + off] * inv));
            out[dstRow + off + 1] = Math.min(255, Math.round(raw[srcRow + off + 1] * inv));
            out[dstRow + off + 2] = Math.min(255, Math.round(raw[srcRow + off + 2] * inv));
            out[dstRow + off + 3] = a;
          }
        }
      }
    }

    const fullCanvas = document.createElement('canvas');
    fullCanvas.width = width;
    fullCanvas.height = height;
    const fullCtx = fullCanvas.getContext('2d');
    if (!fullCtx) throw new Error('Canvas2D context unavailable');
    fullCtx.putImageData(new ImageData(out, width, height), 0, 0);

    let exportCanvas = fullCanvas;
    if (trim && maxX >= minX && maxY >= minY) {
      const pad = Math.round(trimPadding * (width / 1024));
      const sx = Math.max(0, minX - pad);
      const sy = Math.max(0, minY - pad);
      const ex = Math.min(width - 1, maxX + pad);
      const ey = Math.min(height - 1, maxY + pad);
      const cropW = Math.max(2, ex - sx + 1);
      const cropH = Math.max(2, ey - sy + 1);
      const trimmed = document.createElement('canvas');
      trimmed.width = cropW;
      trimmed.height = cropH;
      const tCtx = trimmed.getContext('2d');
      if (tCtx) {
        tCtx.drawImage(fullCanvas, sx, sy, cropW, cropH, 0, 0, cropW, cropH);
        exportCanvas = trimmed;
      }
    }

    return new Promise((resolve, reject) => {
      exportCanvas.toBlob(blob => {
        if (!blob) reject(new Error('Failed to encode transparent PNG sticker'));
        else resolve(blob);
      }, 'image/png');
    });
  }

  /**
   * Render one clean transparent straight-RGBA frame offscreen for Animated WebP / Sprite Sheet / PNG export.
   * Returns `{ data: Uint8ClampedArray, width, height }` top-to-bottom.
   */
  captureFrameRgba(paramValues, { maxSize = 512, transparent = true } = {}) {
    const gl = this.gl;
    const cw = this.rig?.canvas?.width || 1024;
    const ch = this.rig?.canvas?.height || 1024;
    const scale = Math.min(1, maxSize / Math.max(cw, ch));
    const width = Math.max(2, Math.round(cw * scale));
    const height = Math.max(2, Math.round(ch * scale));

    if (!this.exportTarget) {
      this.exportTarget = createFboTarget(gl, width, height);
    } else {
      resizeFboTarget(gl, this.exportTarget, width, height);
    }

    this._renderExportFrame(paramValues, {
      targetFbo: this.exportTarget.fbo,
      fbWidth: width,
      fbHeight: height,
      ignoreCamera: true,
      forceTransparentBg: transparent,
      forceStageMode: true,
      paddingScale: 1.04,
    });

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.exportTarget.fbo);
    const raw = new Uint8Array(width * height * 4);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, raw);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    // Flip Y (WebGL bottom-up -> Canvas top-down) and un-premultiply straight alpha
    const out = new Uint8ClampedArray(width * height * 4);
    const rowBytes = width * 4;
    for (let y = 0; y < height; y++) {
      const srcRow = (height - 1 - y) * rowBytes;
      const dstRow = y * rowBytes;
      for (let x = 0; x < rowBytes; x += 4) {
        const a = raw[srcRow + x + 3];
        if (a === 0) {
          out[dstRow + x] = 0;
          out[dstRow + x + 1] = 0;
          out[dstRow + x + 2] = 0;
          out[dstRow + x + 3] = 0;
        } else if (a === 255) {
          out[dstRow + x] = raw[srcRow + x];
          out[dstRow + x + 1] = raw[srcRow + x + 1];
          out[dstRow + x + 2] = raw[srcRow + x + 2];
          out[dstRow + x + 3] = 255;
        } else {
          const inv = 255 / a;
          out[dstRow + x] = Math.min(255, Math.round(raw[srcRow + x] * inv));
          out[dstRow + x + 1] = Math.min(255, Math.round(raw[srcRow + x + 1] * inv));
          out[dstRow + x + 2] = Math.min(255, Math.round(raw[srcRow + x + 2] * inv));
          out[dstRow + x + 3] = a;
        }
      }
    }

    // Restore main FBO sizes for live viewport
    resizeFboTarget(gl, this.clipMaskTarget, this.canvas.width, this.canvas.height);
    resizeFboTarget(gl, this.shadowCastTarget, this.canvas.width, this.canvas.height);
    resizeFboTarget(gl, this.shadowRecvTarget, this.canvas.width, this.canvas.height);
    resizeFboTarget(gl, this.sceneTarget, this.canvas.width, this.canvas.height);

    return { data: out, width, height };
  }

  destroy() {
    this.clearRig();
    const gl = this.gl;
    this._destroyMesh(this.quadMesh);
    this._destroyMesh(this.fboOverlayQuad);
    this._destroyMesh(this.glassMesh);
    gl.deleteVertexArray(this.fsQuadVao);
    gl.deleteBuffer(this.fsQuadBuf);
    gl.deleteVertexArray(this.scratchLineVao);
    gl.deleteBuffer(this.scratchLineBuf);
    destroyFboTarget(gl, this.clipMaskTarget);
    destroyFboTarget(gl, this.shadowCastTarget);
    destroyFboTarget(gl, this.shadowRecvTarget);
    destroyFboTarget(gl, this.sceneTarget);
    destroyFboTarget(gl, this.exportTarget);
    gl.deleteTexture(this.whiteTex);
    gl.deleteTexture(this.flatNormalTex);
    gl.deleteTexture(this.defaultSpecTex);
    gl.deleteTexture(this.neutralHairFlowTex);
    gl.deleteProgram(this.layerProg);
    gl.deleteProgram(this.lineProg);
    gl.deleteProgram(this.glassProg);
    gl.deleteProgram(this.lightProg);
  }
}
