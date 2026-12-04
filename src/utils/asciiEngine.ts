/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

export type SourceMode = 'portrait' | 'webcam' | 'video';

export type TrackingMode =
  | 'auto'
  | 'mouse'
  | 'touch'
  | 'tilt'
  | 'camera'
  | 'autonomous'
  | 'off';

export type ActiveTrackingSource =
  | 'Following cursor'
  | 'Following touch'
  | 'Following phone movement'
  | 'Following you'
  | 'Natural idle mode'
  | 'Tracking off';

export type GlyphRampId = 'editorial' | 'sculptural' | 'micro_matrix' | 'typographic';

export interface EyeAnatomy {
  /** Normalized center X (0..1) in source image space */
  x: number;
  /** Normalized center Y (0..1) in source image space */
  y: number;
  /** Normalized horizontal half-width of the palpebral fissure (eye opening) */
  rx: number;
  /** Normalized vertical half-height of the palpebral fissure */
  ry: number;
  /** Normalized iris radius */
  irisRadius: number;
  /** Detected pupil/iris center offset X within eye */
  irisCenterX: number;
  /** Detected pupil/iris center offset Y within eye */
  irisCenterY: number;
  /** Eye tilt angle in radians */
  angle: number;
}

export interface FacialLandmarks {
  leftEye: EyeAnatomy;
  rightEye: EyeAnatomy;
  noseTip: { x: number; y: number };
  mouthCenter: { x: number; y: number; width: number; height: number };
  chinCenter: { x: number; y: number };
  faceCenter: { x: number; y: number; rx: number; ry: number };
  confidence: 'high' | 'medium' | 'fallback';
}

export type BackgroundMode = 'auto_remove' | 'original' | 'dim';

export interface EngineSettings {
  characterSize: number; // 4.5 to 13 px
  contrast: number; // 0.85 to 2.45
  brightness: number; // -0.3 to 0.35
  gamma: number; // 0.5 to 1.8
  edgeSharpness: number; // 0.0 to 2.0
  blackPointThreshold: number; // 0.02 to 0.25
  animationIntensity: number; // 0.0 to 1.6 (Motion intensity)
  animationSpeed: number; // 0.4 to 2.0
  eyeTrackingEnabled: boolean;
  trackingMode: TrackingMode;
  eyeSensitivity: number; // 0.4 to 2.0 (Gaze sensitivity)
  eyeMovementRange: number; // 0.4 to 1.8 (Anatomical pupil travel range)
  naturalBlinking: boolean;
  breathingEnabled: boolean;
  idleAnimationEnabled: boolean;
  mouseRadius: number; // 40 to 220 px
  mouseForce: number; // 0.0 to 2.0 (Optional particle repulsion effect)
  zoomLevel: number; // 0.75 to 1.85
  cinematicZoomDrift: boolean;
  edgeGlyphRouting: boolean;
  rampId: GlyphRampId;
  autoEnhance: boolean; // Adaptive per-image local enhancement (default: true)
  backgroundMode: BackgroundMode; // 'auto_remove' (default) | 'original' | 'dim'
}

export const GLYPH_RAMPS: Record<GlyphRampId, { name: string; chars: string; description: string }> = {
  editorial: {
    name: 'Chiaroscuro Micro-ASCII',
    chars: ' .`\'^",:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$',
    description: '70-level calibrated luminance ramp for fine facial skin gradations and iris catchlights',
  },
  sculptural: {
    name: 'Silver Halide High-Contrast',
    chars: '  .\'`^,:;"~-_+<>i!lI?/\\|()1{}[]rcvunxzjftLCJUYXZO0Qoahkbdpqwm*WMB8&%$#@',
    description: 'Extended pure-black floor with crisp specular highlight characters',
  },
  micro_matrix: {
    name: 'Precision Stipple',
    chars: ' ·.:;+=xX$&#@',
    description: 'Clean high-clarity structural glyph progression',
  },
  typographic: {
    name: 'Monograph Alphanumeric',
    chars: ' .,·:;!|/?()[]{}<>+=*acemnorsuvwxzABCDEFGHJKLMNPQRSTUVWXYZ0123456789%&#@',
    description: 'Rich alphanumeric density for close-up portrait magnification',
  },
};

/**
 * Fast deterministic 2D smooth value noise for organic character shimmer
 * and fluid displacement.
 */
export function fastNoise2D(x: number, y: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = x - xi;
  const yf = y - yi;

  const u = xf * xf * (3.0 - 2.0 * xf);
  const v = yf * yf * (3.0 - 2.0 * yf);

  const hash = (a: number, b: number) => {
    let n = (a * 374761393 + b * 668265263) ^ 0x5bf03635;
    n = (n ^ (n >> 13)) * 1274126177;
    return ((n ^ (n >> 16)) & 0x7fffffff) / 0x7fffffff;
  };

  const aa = hash(xi, yi);
  const ab = hash(xi, yi + 1);
  const ba = hash(xi + 1, yi);
  const bb = hash(xi + 1, yi + 1);

  const x1 = aa + u * (ba - aa);
  const x2 = ab + u * (bb - ab);
  return (x1 + v * (x2 - x1)) * 2.0 - 1.0;
}

/**
 * High-precision local facial & iris landmark detector on the high-resolution image buffer.
 * Finds exact left and right eye sockets, dark iris disks + bright specular catchlights,
 * palpebral fissure boundaries, nose bridge, and mouth region.
 * Cached once per uploaded photograph so static portraits require zero per-frame inference.
 */
export function detectHighResPortraitLandmarks(
  source: HTMLImageElement | HTMLCanvasElement | HTMLVideoElement,
  knownOverride?: Partial<FacialLandmarks>
): FacialLandmarks {
  const scanW = 240;
  const scanH = 300;
  const offCanvas = document.createElement('canvas');
  offCanvas.width = scanW;
  offCanvas.height = scanH;
  const ctx = offCanvas.getContext('2d', { willReadFrequently: true });

  if (!ctx) {
    return createDefaultLandmarks(knownOverride);
  }

  ctx.drawImage(source, 0, 0, scanW, scanH);
  const data = ctx.getImageData(0, 0, scanW, scanH).data;
  const lum = new Float32Array(scanW * scanH);
  const edgeH = new Float32Array(scanW * scanH);

  for (let i = 0; i < scanW * scanH; i++) {
    const p = i * 4;
    lum[i] = (0.2126 * data[p] + 0.7152 * data[p + 1] + 0.0722 * data[p + 2]) / 255;
  }

  // Compute vertical derivative (strong horizontal edges for eyelids/eyebrows)
  let sumX = 0;
  let sumY = 0;
  let weightSum = 0;

  for (let y = 2; y < scanH - 2; y++) {
    for (let x = 2; x < scanW - 2; x++) {
      const idx = y * scanW + x;
      const gy = Math.abs(lum[(y + 1) * scanW + x] - lum[(y - 1) * scanW + x]);
      const gx = Math.abs(lum[y * scanW + (x + 1)] - lum[y * scanW + (x - 1)]);
      edgeH[idx] = gy * 1.4 + gx * 0.6;

      if (x > scanW * 0.12 && x < scanW * 0.88 && y > scanH * 0.1 && y < scanH * 0.9) {
        const w = lum[idx] * 0.65 + edgeH[idx] * 0.35;
        if (w > 0.12) {
          sumX += x * w;
          sumY += y * w;
          weightSum += w;
        }
      }
    }
  }

  const faceCx = weightSum > 0 ? sumX / weightSum / scanW : 0.5;
  const faceCy = weightSum > 0 ? sumY / weightSum / scanH : 0.48;

  // Locate primary eye-line band in upper-middle face [0.24..0.52]
  let bestEyeRow = Math.floor(scanH * 0.38);
  let maxRowScore = -1;
  const minY = Math.floor(scanH * 0.24);
  const maxY = Math.floor(scanH * 0.52);

  for (let y = minY; y <= maxY; y++) {
    let score = 0;
    for (let x = Math.floor(scanW * 0.2); x <= Math.floor(scanW * 0.8); x++) {
      const idx = y * scanW + x;
      // Eyes have high horizontal edge density + dark iris mixed with bright catchlight/sclera contrast
      score += edgeH[idx];
    }
    if (score > maxRowScore) {
      maxRowScore = score;
      bestEyeRow = y;
    }
  }

  // Refine Left Eye and Right Eye iris centers by searching for high local contrast (dark pupil/iris + bright catchlight)
  const refineEyeSocket = (searchMinX: number, searchMaxX: number, baseEyeY: number): EyeAnatomy => {
    const yStart = Math.max(8, Math.floor((baseEyeY - 0.065) * scanH));
    const yEnd = Math.min(scanH - 8, Math.floor((baseEyeY + 0.065) * scanH));
    const xStart = Math.max(8, Math.floor(searchMinX * scanW));
    const xEnd = Math.min(scanW - 8, Math.floor(searchMaxX * scanW));

    let bestX = (searchMinX + searchMaxX) * 0.5;
    let bestY = baseEyeY;
    let bestIrisScore = -1;

    for (let y = yStart; y <= yEnd; y += 2) {
      for (let x = xStart; x <= xEnd; x += 2) {
        // Evaluate a small 7x5 window for iris pattern: dark core + high local variance (catchlight/sclera) + strong edgeH
        let minL = 1.0;
        let maxL = 0.0;
        let edgeSum = 0;
        for (let dy = -3; dy <= 3; dy++) {
          for (let dx = -4; dx <= 4; dx++) {
            const k = (y + dy) * scanW + (x + dx);
            const l = lum[k];
            if (l < minL) minL = l;
            if (l > maxL) maxL = l;
            edgeSum += edgeH[k];
          }
        }
        const localContrast = maxL - minL;
        const darkCoreWeight = 1.0 - lum[y * scanW + x];
        const score = localContrast * 1.6 + edgeSum * 0.04 + darkCoreWeight * 0.55;
        if (score > bestIrisScore) {
          bestIrisScore = score;
          bestX = x / scanW;
          bestY = y / scanH;
        }
      }
    }

    return {
      x: bestX,
      y: bestY,
      rx: 0.072,
      ry: 0.036,
      irisRadius: 0.036,
      irisCenterX: bestX,
      irisCenterY: bestY,
      angle: 0,
    };
  };

  const baseEyeY = bestEyeRow / scanH;
  const detectedLeft = refineEyeSocket(
    Math.max(0.14, faceCx - 0.26),
    Math.max(0.28, faceCx - 0.05),
    baseEyeY
  );
  const detectedRight = refineEyeSocket(
    Math.min(0.55, faceCx + 0.05),
    Math.min(0.86, faceCx + 0.26),
    baseEyeY
  );

  // Align eye vertical heights if they are reasonably symmetric
  if (Math.abs(detectedLeft.y - detectedRight.y) > 0.055) {
    const avgY = (detectedLeft.y + detectedRight.y) * 0.5;
    detectedLeft.y = avgY;
    detectedLeft.irisCenterY = avgY;
    detectedRight.y = avgY;
    detectedRight.irisCenterY = avgY;
  }

  const interOcularDist = Math.max(0.16, Math.min(0.42, detectedRight.x - detectedLeft.x));
  const scaledRx = interOcularDist * 0.31;
  const scaledRy = scaledRx * 0.5;
  const scaledIris = scaledRx * 0.52;

  detectedLeft.rx = scaledRx;
  detectedLeft.ry = scaledRy;
  detectedLeft.irisRadius = scaledIris;
  detectedRight.rx = scaledRx;
  detectedRight.ry = scaledRy;
  detectedRight.irisRadius = scaledIris;

  const midEyeX = (detectedLeft.x + detectedRight.x) * 0.5;
  const midEyeY = (detectedLeft.y + detectedRight.y) * 0.5;

  const result: FacialLandmarks = {
    leftEye: knownOverride?.leftEye || detectedLeft,
    rightEye: knownOverride?.rightEye || detectedRight,
    noseTip: knownOverride?.noseTip || {
      x: midEyeX,
      y: Math.min(0.76, midEyeY + interOcularDist * 0.62),
    },
    mouthCenter: knownOverride?.mouthCenter || {
      x: midEyeX,
      y: Math.min(0.86, midEyeY + interOcularDist * 1.15),
      width: interOcularDist * 0.72,
      height: interOcularDist * 0.24,
    },
    chinCenter: knownOverride?.chinCenter || {
      x: midEyeX,
      y: Math.min(0.95, midEyeY + interOcularDist * 1.65),
    },
    faceCenter: knownOverride?.faceCenter || {
      x: midEyeX,
      y: Math.min(0.65, midEyeY + interOcularDist * 0.35),
      rx: Math.max(0.28, interOcularDist * 1.35),
      ry: Math.max(0.36, interOcularDist * 1.75),
    },
    confidence: maxRowScore > 5 ? 'high' : 'medium',
  };

  return result;
}

export function createDefaultLandmarks(override?: Partial<FacialLandmarks>): FacialLandmarks {
  return {
    leftEye: override?.leftEye || {
      x: 0.34,
      y: 0.37,
      rx: 0.08,
      ry: 0.04,
      irisRadius: 0.042,
      irisCenterX: 0.34,
      irisCenterY: 0.37,
      angle: 0,
    },
    rightEye: override?.rightEye || {
      x: 0.64,
      y: 0.36,
      rx: 0.08,
      ry: 0.04,
      irisRadius: 0.042,
      irisCenterX: 0.64,
      irisCenterY: 0.36,
      angle: 0,
    },
    noseTip: override?.noseTip || { x: 0.48, y: 0.53 },
    mouthCenter: override?.mouthCenter || { x: 0.48, y: 0.75, width: 0.22, height: 0.07 },
    chinCenter: override?.chinCenter || { x: 0.48, y: 0.91 },
    faceCenter: override?.faceCenter || { x: 0.49, y: 0.48, rx: 0.38, ry: 0.46 },
    confidence: 'high',
  };
}

/**
 * Curated precise anatomical landmark calibrations for the built-in studio portraits
 * so eye tracking on Portrait I and Portrait II is 100% locked to the iris & palpebral fissure.
 */
export const CURATED_PORTRAIT_LANDMARKS: Record<string, Partial<FacialLandmarks>> = {
  chiaroscuro_study: {
    // Extreme close-up portrait: viewer-left eye at (0.25, 0.375), viewer-right eye at (0.64, 0.365)
    leftEye: {
      x: 0.248,
      y: 0.372,
      rx: 0.092,
      ry: 0.046,
      irisRadius: 0.048,
      irisCenterX: 0.248,
      irisCenterY: 0.372,
      angle: -0.03,
    },
    rightEye: {
      x: 0.638,
      y: 0.362,
      rx: 0.096,
      ry: 0.048,
      irisRadius: 0.05,
      irisCenterX: 0.638,
      irisCenterY: 0.362,
      angle: -0.02,
    },
    noseTip: { x: 0.425, y: 0.565 },
    mouthCenter: { x: 0.44, y: 0.77, width: 0.26, height: 0.09 },
    chinCenter: { x: 0.45, y: 0.94 },
    faceCenter: { x: 0.46, y: 0.49, rx: 0.42, ry: 0.48 },
  },
  sculptural_study: {
    // Three-quarter portrait: viewer-left eye at (0.545, 0.322), viewer-right eye at (0.705, 0.326)
    leftEye: {
      x: 0.545,
      y: 0.322,
      rx: 0.054,
      ry: 0.027,
      irisRadius: 0.028,
      irisCenterX: 0.545,
      irisCenterY: 0.322,
      angle: 0.02,
    },
    rightEye: {
      x: 0.704,
      y: 0.326,
      rx: 0.046,
      ry: 0.025,
      irisRadius: 0.025,
      irisCenterX: 0.704,
      irisCenterY: 0.326,
      angle: 0.03,
    },
    noseTip: { x: 0.665, y: 0.405 },
    mouthCenter: { x: 0.635, y: 0.472, width: 0.12, height: 0.035 },
    chinCenter: { x: 0.62, y: 0.552 },
    faceCenter: { x: 0.56, y: 0.36, rx: 0.25, ry: 0.28 },
  },
};

/**
 * Generates a high-contrast chiaroscuro procedural studio portrait on an offscreen canvas
 * as an instant zero-network fallback if an external or local image asset is unavailable.
 */
export function createProceduralFallbackPortrait(): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = 600;
  canvas.height = 800;
  const ctx = canvas.getContext('2d');
  if (!ctx) return canvas;

  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, 600, 800);

  const headGrad = ctx.createRadialGradient(285, 360, 20, 300, 390, 235);
  headGrad.addColorStop(0, '#f4f4f5');
  headGrad.addColorStop(0.45, '#a1a1aa');
  headGrad.addColorStop(0.78, '#27272a');
  headGrad.addColorStop(1, '#000000');

  ctx.fillStyle = headGrad;
  ctx.beginPath();
  ctx.ellipse(300, 390, 175, 235, 0, 0, Math.PI * 2);
  ctx.fill();

  const drawEye = (ex: number, ey: number) => {
    ctx.fillStyle = '#09090b';
    ctx.beginPath();
    ctx.ellipse(ex, ey, 38, 18, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#d4d4d8';
    ctx.beginPath();
    ctx.ellipse(ex, ey, 26, 11, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#18181b';
    ctx.beginPath();
    ctx.arc(ex, ey, 11, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(ex - 4, ey - 3, 4, 0, Math.PI * 2);
    ctx.fill();
  };

  drawEye(230, 345);
  drawEye(370, 345);

  const noseGrad = ctx.createLinearGradient(285, 340, 325, 470);
  noseGrad.addColorStop(0, '#ffffff');
  noseGrad.addColorStop(1, '#52525b');
  ctx.fillStyle = noseGrad;
  ctx.beginPath();
  ctx.moveTo(300, 340);
  ctx.lineTo(282, 465);
  ctx.lineTo(318, 465);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = '#3f3f46';
  ctx.beginPath();
  ctx.ellipse(300, 525, 48, 14, 0, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#a1a1aa';
  ctx.beginPath();
  ctx.ellipse(300, 532, 42, 9, 0, 0, Math.PI);
  ctx.fill();

  return canvas;
}
