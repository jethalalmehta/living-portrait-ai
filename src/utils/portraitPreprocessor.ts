/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { FaceDetector, FilesetResolver, ImageSegmenter } from '@mediapipe/tasks-vision';
import {
  CURATED_PORTRAIT_LANDMARKS,
  FacialLandmarks,
  detectHighResPortraitLandmarks,
} from './asciiEngine';

export type BackgroundMode = 'auto_remove' | 'original' | 'dim';

export interface PreprocessedPortraitBuffers {
  /** Target working buffer width (360) */
  width: number;
  /** Target working buffer height (460) */
  height: number;
  /** Intelligently framed original RGBRGBA pixel data (width * height * 4) */
  framedRgba: Uint8ClampedArray;
  /** Standard perceptual grayscale luminance [0..1] without adaptive enhancement */
  rawLum: Float32Array;
  /** Adaptively enhanced grayscale luminance [0..1] (shadow recovery, highlight compression, local contrast, bilateral denoise) */
  enhancedLum: Float32Array;
  /** Refined person segmentation alpha mask [0..1] (1.0 = subject, 0.0 = background) */
  subjectMask: Float32Array;
  /** Spatial facial priority map [0..1] (1.0 = core facial features, 0.55 = hair/head, 0.3 = shoulders/torso, 0.0 = background) */
  faceImportanceMask: Float32Array;
  /** Detected anatomical facial landmarks in framed coordinate space */
  landmarks: FacialLandmarks;
  /** True if dark sunglasses or occluded eye sockets were detected (disables iris deformation while keeping head & breathing motion) */
  wearingSunglasses: boolean;
  /** Whether AI/CV person segmentation succeeded */
  segmentationSucceeded: boolean;
  /** Aspect ratio of the framed output buffer */
  aspectRatio: number;
}

export interface DetectedFaceBox {
  /** Normalized [0..1] center X in original image */
  cx: number;
  /** Normalized [0..1] center Y in original image */
  cy: number;
  /** Normalized [0..1] face box width in original image */
  w: number;
  /** Normalized [0..1] face box height in original image */
  h: number;
  /** Optional normalized eye centers in original image */
  leftEye?: { x: number; y: number };
  rightEye?: { x: number; y: number };
  noseTip?: { x: number; y: number };
  mouthCenter?: { x: number; y: number };
  confidence: number;
}

const LOCAL_WASM_PATH = '/mediapipe/wasm';
const LOCAL_SEGMENTER_MODEL_PATH = '/mediapipe/models/selfie_segmenter.tflite';
const LOCAL_FACE_MODEL_PATH = '/mediapipe/models/blaze_face_short_range.tflite';

let sharedSegmenter: ImageSegmenter | null = null;
let sharedFaceDetector: FaceDetector | null = null;
let mediapipeInitAttempted = false;
let mediapipeInitPromise: Promise<void> | null = null;
let consoleFilterInstalled = false;

/**
 * Suppresses non-error TensorFlow Lite / MediaPipe C++ stderr diagnostic strings
 * (such as "INFO: Created TensorFlow Lite XNNPACK delegate for CPU.") that Emscripten
 * otherwise routes through console.error / console.warn.
 */
function installMediaPipeInfoConsoleFilter(): void {
  if (consoleFilterInstalled || typeof window === 'undefined') return;
  consoleFilterInstalled = true;

  const isHarmlessTfliteInfo = (args: unknown[]): boolean => {
    if (args.length === 0) return false;
    const first = typeof args[0] === 'string' ? args[0] : '';
    return (
      first.includes('Created TensorFlow Lite XNNPACK delegate') ||
      first.startsWith('INFO: Created TensorFlow Lite') ||
      first.startsWith('I0000 ') ||
      first.startsWith('W0000 ')
    );
  };

  const origError = console.error.bind(console);
  const origWarn = console.warn.bind(console);

  console.error = (...args: unknown[]) => {
    if (isHarmlessTfliteInfo(args)) return;
    origError(...args);
  };

  console.warn = (...args: unknown[]) => {
    if (isHarmlessTfliteInfo(args)) return;
    origWarn(...args);
  };
}

/**
 * Ensures any internal MediaPipe TaskRunner periodic telemetry timer is disabled
 * and cleared so zero external telemetry beacons are ever scheduled.
 */
function disableInternalTaskTelemetry(taskInstance: unknown): void {
  if (!taskInstance || typeof taskInstance !== 'object') return;
  try {
    const runner = taskInstance as Record<string, any>;
    const analytics = runner.o;
    if (analytics && typeof analytics === 'object') {
      const transport = analytics.m;
      if (transport && typeof transport === 'object') {
        if (transport.h !== undefined) {
          clearInterval(transport.h);
          transport.h = undefined;
        }
        transport.flush = (onSuccess?: () => void) => {
          transport.i = [];
          onSuccess?.();
        };
        transport.i = [];
      }
    }
  } catch {
    // ignore
  }
}

/**
 * Lazily initializes self-hosted MediaPipe ImageSegmenter and FaceDetector.
 * Strictly loads WASM and TFLite models from local `/mediapipe/` static assets ('self').
 * Never makes external network requests.
 */
async function ensureLocalMediaPipeModels(): Promise<{
  segmenter: ImageSegmenter | null;
  faceDetector: FaceDetector | null;
}> {
  installMediaPipeInfoConsoleFilter();

  if (mediapipeInitAttempted && !mediapipeInitPromise) {
    return { segmenter: sharedSegmenter, faceDetector: sharedFaceDetector };
  }

  if (mediapipeInitPromise) {
    await mediapipeInitPromise;
    return { segmenter: sharedSegmenter, faceDetector: sharedFaceDetector };
  }

  mediapipeInitAttempted = true;
  mediapipeInitPromise = (async () => {
    try {
      const vision = await FilesetResolver.forVisionTasks(LOCAL_WASM_PATH);

      try {
        sharedSegmenter = await ImageSegmenter.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: LOCAL_SEGMENTER_MODEL_PATH,
            delegate: 'CPU',
          },
          runningMode: 'IMAGE',
          outputCategoryMask: true,
          outputConfidenceMasks: true,
        });
        disableInternalTaskTelemetry(sharedSegmenter);
      } catch {
        sharedSegmenter = null;
      }

      try {
        sharedFaceDetector = await FaceDetector.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: LOCAL_FACE_MODEL_PATH,
            delegate: 'CPU',
          },
          runningMode: 'IMAGE',
          minDetectionConfidence: 0.45,
        });
        disableInternalTaskTelemetry(sharedFaceDetector);
      } catch {
        sharedFaceDetector = null;
      }
    } catch {
      sharedSegmenter = null;
      sharedFaceDetector = null;
    } finally {
      mediapipeInitPromise = null;
    }
  })();

  await mediapipeInitPromise;
  return { segmenter: sharedSegmenter, faceDetector: sharedFaceDetector };
}

/**
 * Step 1: Multi-stage local face detection on the source photograph.
 * Tries:
 * 1) Self-hosted MediaPipe BlazeFace detector
 * 2) Browser native FaceDetector API (if available)
 * 3) Local YCbCr skin-chromaticity + bilateral horizontal edge symmetry detector
 */
async function detectPrimaryFaceBox(
  sourceCanvas: HTMLCanvasElement,
  mpFaceDetector: FaceDetector | null
): Promise<DetectedFaceBox | null> {
  const srcW = sourceCanvas.width;
  const srcH = sourceCanvas.height;

  // 1. Self-hosted MediaPipe FaceDetector
  if (mpFaceDetector) {
    try {
      const res = mpFaceDetector.detect(sourceCanvas);
      if (res?.detections && res.detections.length > 0) {
        // Pick largest / most central face
        let best = res.detections[0];
        let bestScore = -1e9;
        for (const d of res.detections) {
          const bb = d.boundingBox;
          if (!bb) continue;
          const area = (bb.width * bb.height) / Math.max(1, srcW * srcH);
          const cx = (bb.originX + bb.width * 0.5) / srcW;
          const cy = (bb.originY + bb.height * 0.5) / srcH;
          const centerDist = Math.hypot(cx - 0.5, cy - 0.45);
          const conf = d.categories?.[0]?.score ?? 0.7;
          const score = area * 2.4 + conf * 0.6 - centerDist * 0.45;
          if (score > bestScore) {
            bestScore = score;
            best = d;
          }
        }

        const bb = best.boundingBox;
        if (bb && bb.width > 12 && bb.height > 12) {
          const kps = best.keypoints || [];
          // BlazeFace keypoints: 0 = right eye (viewer left), 1 = left eye (viewer right), 2 = nose, 3 = mouth
          const kp0 = kps[0];
          const kp1 = kps[1];
          let leftEye: { x: number; y: number } | undefined;
          let rightEye: { x: number; y: number } | undefined;
          if (kp0 && kp1) {
            if (kp0.x <= kp1.x) {
              leftEye = { x: kp0.x, y: kp0.y };
              rightEye = { x: kp1.x, y: kp1.y };
            } else {
              leftEye = { x: kp1.x, y: kp1.y };
              rightEye = { x: kp0.x, y: kp0.y };
            }
          }

          return {
            cx: Math.max(0.05, Math.min(0.95, (bb.originX + bb.width * 0.5) / srcW)),
            cy: Math.max(0.05, Math.min(0.95, (bb.originY + bb.height * 0.5) / srcH)),
            w: Math.max(0.08, Math.min(0.95, bb.width / srcW)),
            h: Math.max(0.08, Math.min(0.95, bb.height / srcH)),
            leftEye,
            rightEye,
            noseTip: kps[2] ? { x: kps[2].x, y: kps[2].y } : undefined,
            mouthCenter: kps[3] ? { x: kps[3].x, y: kps[3].y } : undefined,
            confidence: best.categories?.[0]?.score ?? 0.85,
          };
        }
      }
    } catch {
      // Fall through to native or local CV detector
    }
  }

  // 2. Native browser FaceDetector API if supported
  if (typeof window !== 'undefined' && 'FaceDetector' in window) {
    try {
      const NativeFaceDetector = (window as unknown as { FaceDetector: new (opts?: unknown) => { detect: (el: HTMLCanvasElement) => Promise<Array<{ boundingBox: DOMRectReadOnly }>> } }).FaceDetector;
      const detector = new NativeFaceDetector({ fastMode: true, maxDetectedFaces: 4 });
      const faces = await detector.detect(sourceCanvas);
      if (faces && faces.length > 0) {
        let bestBox = faces[0].boundingBox;
        let bestScore = -1e9;
        for (const f of faces) {
          const box = f.boundingBox;
          const area = (box.width * box.height) / Math.max(1, srcW * srcH);
          const cx = (box.x + box.width * 0.5) / srcW;
          const cy = (box.y + box.height * 0.5) / srcH;
          const score = area * 2.2 - Math.hypot(cx - 0.5, cy - 0.45) * 0.4;
          if (score > bestScore) {
            bestScore = score;
            bestBox = box;
          }
        }
        return {
          cx: (bestBox.x + bestBox.width * 0.5) / srcW,
          cy: (bestBox.y + bestBox.height * 0.5) / srcH,
          w: bestBox.width / srcW,
          h: bestBox.height / srcH,
          confidence: 0.8,
        };
      }
    } catch {
      // Fall through to local CV detector
    }
  }

  // 3. Deterministic Local CV YCbCr + Bilateral Symmetry Face Detector
  const scanW = 160;
  const scanH = 160;
  const tmp = document.createElement('canvas');
  tmp.width = scanW;
  tmp.height = scanH;
  const ctx = tmp.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;

  ctx.drawImage(sourceCanvas, 0, 0, scanW, scanH);
  const data = ctx.getImageData(0, 0, scanW, scanH).data;

  let sumX = 0;
  let sumY = 0;
  let sumW = 0;
  const skinWeights = new Float32Array(scanW * scanH);

  for (let y = 6; y < scanH - 6; y++) {
    for (let x = 6; x < scanW - 6; x++) {
      const idx = y * scanW + x;
      const p = idx * 4;
      const r = data[p];
      const g = data[p + 1];
      const b = data[p + 2];

      const Y = 0.299 * r + 0.587 * g + 0.114 * b;
      const Cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      const Cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;

      // Broad skin chromaticity + grayscale portrait structure support
      const isSkin = Y > 28 && Y < 245 && Cb >= 74 && Cb <= 135 && Cr >= 128 && Cr <= 182;
      const gx =
        Math.abs(data[p + 4] - data[p - 4]) +
        Math.abs(data[p + scanW * 4] - data[p - scanW * 4]);

      const centerPrior = Math.max(
        0.15,
        1.0 - Math.hypot(x / scanW - 0.5, y / scanH - 0.42) * 1.15
      );
      const w = (isSkin ? 1.2 : 0.0) * centerPrior + (gx / 510) * 0.35 * centerPrior;

      if (w > 0.28) {
        skinWeights[idx] = w;
        sumX += x * w;
        sumY += y * w;
        sumW += w;
      }
    }
  }

  if (sumW < 25) return null;

  const cx = sumX / sumW / scanW;
  const cy = sumY / sumW / scanH;

  // Compute standard deviation spread around centroid
  let varX = 0;
  let varY = 0;
  for (let y = 6; y < scanH - 6; y++) {
    for (let x = 6; x < scanW - 6; x++) {
      const w = skinWeights[y * scanW + x];
      if (w > 0) {
        const dx = x / scanW - cx;
        const dy = y / scanH - cy;
        varX += dx * dx * w;
        varY += dy * dy * w;
      }
    }
  }

  const stdX = Math.sqrt(varX / sumW);
  const stdY = Math.sqrt(varY / sumW);

  const estW = Math.max(0.2, Math.min(0.75, stdX * 3.1));
  const estH = Math.max(0.24, Math.min(0.82, stdY * 3.2));

  return {
    cx: Math.max(0.15, Math.min(0.85, cx)),
    cy: Math.max(0.15, Math.min(0.85, cy)),
    w: estW,
    h: estH,
    confidence: 0.55,
  };
}

/**
 * Step 2: Intelligent Portrait Framing.
 * Computes an aspect-preserving crop rectangle in the source photograph that:
 * - Centers the detected face and upper body
 * - Preserves full hair crown, forehead, chin, beard, and natural shoulder framing
 * - Handles off-center faces and wide/tall photograph aspect ratios
 * - Never stretches or distorts proportions
 * - Caps automatic zoom so low-resolution images are never over-magnified
 */
function computeIntelligentFramingRect(
  srcW: number,
  srcH: number,
  targetW: number,
  targetH: number,
  faceBox: DetectedFaceBox | null,
  isCuratedStudioSample: boolean
): { sx: number; sy: number; sw: number; sh: number } {
  const targetAspect = targetW / targetH; // 360 / 460 ≈ 0.7826
  const srcAspect = srcW / srcH;

  // Built-in curated studio portraits are already framed specifically for their calibrated landmarks
  if (isCuratedStudioSample || !faceBox) {
    if (Math.abs(srcAspect - targetAspect) < 0.08) {
      return { sx: 0, sy: 0, sw: srcW, sh: srcH };
    }
    // Gentle center cover/contain balance for uncropped studio portraits
    if (srcAspect > targetAspect) {
      const sw = Math.min(srcW, Math.round(srcH * targetAspect * 1.08));
      const sx = Math.round((srcW - sw) * 0.5);
      return { sx, sy: 0, sw, sh: srcH };
    } else {
      const sh = Math.min(srcH, Math.round((srcW / targetAspect) * 1.05));
      const sy = Math.round((srcH - sh) * 0.35);
      return { sx: 0, sy, sw: srcW, sh };
    }
  }

  // Convert normalized face box to pixels
  const facePxW = faceBox.w * srcW;
  const facePxH = faceBox.h * srcH;
  const faceCenterX = faceBox.cx * srcW;
  const faceCenterY = faceBox.cy * srcH;

  // Ideal portrait framing includes:
  // - Hair crown & headroom above face center (~1.35 * faceH above faceCenterY)
  // - Chin, neck, and upper shoulders below face center (~1.75 * faceH below faceCenterY)
  // - Horizontal shoulder span (~2.55 * faceW)
  const desiredHeightFromFace = Math.max(facePxH * 2.85, facePxW * 3.1);
  const minAllowedCropH = Math.min(srcH, Math.max(srcH * 0.46, 260)); // Avoid excessive zooming (max ~2.15x zoom)
  let cropH = Math.max(minAllowedCropH, Math.min(srcH, desiredHeightFromFace));
  let cropW = cropH * targetAspect;

  if (cropW > srcW) {
    cropW = srcW;
    cropH = Math.min(srcH, cropW / targetAspect);
  }

  // Position the face slightly above vertical midpoint (at ~41% from top of frame) so hair AND shoulders fit naturally
  const desiredTopY = faceCenterY - cropH * 0.41;
  const desiredLeftX = faceCenterX - cropW * 0.5;

  const sx = Math.max(0, Math.min(srcW - cropW, Math.round(desiredLeftX)));
  const sy = Math.max(0, Math.min(srcH - cropH, Math.round(desiredTopY)));

  return {
    sx,
    sy,
    sw: Math.max(32, Math.round(cropW)),
    sh: Math.max(32, Math.round(cropH)),
  };
}

/**
 * Step 3: Local AI Person Segmentation + Multi-Cue Computer Vision Fallback + Guided Edge Matting.
 * Separates the human subject (face, curly hair, beard, glasses, clothing, shoulders) from complex backgrounds.
 */
function computeRefinedSubjectSegmentation(
  framedCanvas: HTMLCanvasElement,
  framedRgba: Uint8ClampedArray,
  mpSegmenter: ImageSegmenter | null,
  mappedFace: { cx: number; cy: number; rx: number; ry: number }
): { mask: Float32Array; succeeded: boolean } {
  const w = framedCanvas.width;
  const h = framedCanvas.height;
  const total = w * h;
  const rawMask = new Float32Array(total);
  let usedNeuralMask = false;

  // Path A: Self-hosted MediaPipe ImageSegmenter (selfie_segmenter.tflite)
  if (mpSegmenter) {
    try {
      const segResult = mpSegmenter.segment(framedCanvas);
      if (segResult) {
        const confMasks = segResult.confidenceMasks;
        const catMask = segResult.categoryMask;

        if (confMasks && confMasks.length > 0) {
          // Selfie segmenter confidence mask (index 0 or 1 depending on model output; check center face value)
          const maskObj = confMasks[confMasks.length - 1];
          const maskFloats = maskObj.getAsFloat32Array();
          const mw = maskObj.width;
          const mh = maskObj.height;

          // Verify polarity by sampling around the detected face center vs top corners
          const sampleAt = (nx: number, ny: number) => {
            const ix = Math.max(0, Math.min(mw - 1, Math.floor(nx * mw)));
            const iy = Math.max(0, Math.min(mh - 1, Math.floor(ny * mh)));
            return maskFloats[iy * mw + ix];
          };

          const faceVal =
            (sampleAt(mappedFace.cx, mappedFace.cy) +
              sampleAt(mappedFace.cx, Math.min(0.9, mappedFace.cy + 0.25))) *
            0.5;
          const cornerVal =
            (sampleAt(0.03, 0.03) + sampleAt(0.97, 0.03)) * 0.5;
          const invertPolarity = cornerVal > faceVal + 0.15;

          // Bilinear upsample from (mw x mh) to (w x h)
          for (let y = 0; y < h; y++) {
            const sy = (y / (h - 1)) * (mh - 1);
            const y0 = Math.floor(sy);
            const y1 = Math.min(mh - 1, y0 + 1);
            const fy = sy - y0;

            for (let x = 0; x < w; x++) {
              const sx = (x / (w - 1)) * (mw - 1);
              const x0 = Math.floor(sx);
              const x1 = Math.min(mw - 1, x0 + 1);
              const fx = sx - x0;

              const v00 = maskFloats[y0 * mw + x0];
              const v10 = maskFloats[y0 * mw + x1];
              const v01 = maskFloats[y1 * mw + x0];
              const v11 = maskFloats[y1 * mw + x1];

              let val =
                (v00 * (1 - fx) + v10 * fx) * (1 - fy) +
                (v01 * (1 - fx) + v11 * fx) * fy;
              if (invertPolarity) val = 1.0 - val;
              rawMask[y * w + x] = Math.max(0, Math.min(1, val));
            }
          }
          usedNeuralMask = true;
        } else if (catMask) {
          const catBytes = catMask.getAsUint8Array();
          const mw = catMask.width;
          const mh = catMask.height;
          for (let y = 0; y < h; y++) {
            const iy = Math.min(mh - 1, Math.floor((y / h) * mh));
            for (let x = 0; x < w; x++) {
              const ix = Math.min(mw - 1, Math.floor((x / w) * mw));
              rawMask[y * w + x] = catBytes[iy * mw + ix] > 0 ? 1.0 : 0.0;
            }
          }
          usedNeuralMask = true;
        }
        segResult.close();
      }
    } catch {
      usedNeuralMask = false;
    }
  }

  // Validate whether neural mask captured a reasonable foreground region (> 6% and < 96% of frame)
  if (usedNeuralMask) {
    let fgCount = 0;
    for (let i = 0; i < total; i++) {
      if (rawMask[i] > 0.45) fgCount++;
    }
    const fgRatio = fgCount / total;
    if (fgRatio < 0.05 || fgRatio > 0.97) {
      usedNeuralMask = false;
    }
  }

  // Path B: Deterministic Multi-Cue Local Computer Vision Portrait Segmenter
  // (Also fused weakly with neural mask to protect hair, beard, and shoulders if background is complex)
  const cvMask = computeLocalCvPortraitMask(framedRgba, w, h, mappedFace);

  const combinedMask = new Float32Array(total);
  for (let y = 0; y < h; y++) {
    const ny = y / h;
    for (let x = 0; x < w; x++) {
      const nx = x / w;
      const idx = y * w + x;

      // Guaranteed anatomical core subject protection (inner face & upper torso center)
      const faceDx = (nx - mappedFace.cx) / Math.max(0.12, mappedFace.rx * 0.92);
      const faceDy = (ny - mappedFace.cy) / Math.max(0.14, mappedFace.ry * 0.96);
      const faceDistSq = faceDx * faceDx + faceDy * faceDy;
      const coreFaceLock =
        faceDistSq < 1.0 ? Math.pow(1.0 - faceDistSq, 0.65) * 0.95 : 0;

      if (usedNeuralMask) {
        // Combine neural person segmentation (85%) with local boundary & core face protection (15%)
        combinedMask[idx] = Math.max(
          coreFaceLock,
          Math.min(1.0, rawMask[idx] * 0.88 + cvMask[idx] * 0.12)
        );
      } else {
        combinedMask[idx] = Math.max(coreFaceLock, cvMask[idx]);
      }
    }
  }

  // Step 3B: Guided Edge-Preserving Alpha Matting Filter
  // Refines segmentation edges around curly hair, beards, glasses, and shoulders to prevent jagged outlines and halos
  const refinedMask = applyGuidedEdgeMatting(combinedMask, framedRgba, w, h);

  return {
    mask: refinedMask,
    succeeded: true,
  };
}

/**
 * Local Computer-Vision Portrait Foreground Segmenter.
 * Models the outer border background color distribution (top, upper-left, upper-right margins)
 * and the face/hair/torso foreground distribution to separate the human subject from outdoor/indoor backgrounds.
 */
function computeLocalCvPortraitMask(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  face: { cx: number; cy: number; rx: number; ry: number }
): Float32Array {
  const total = w * h;
  const mask = new Float32Array(total);

  // Sample outer frame border tiles (top border, left border above shoulders, right border above shoulders)
  // to build a local background color clusters model
  const bgClusters: Array<{ r: number; g: number; b: number; weight: number }> = [];
  const addBgSample = (x: number, y: number) => {
    const p = (y * w + x) * 4;
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
    for (const c of bgClusters) {
      const dist = Math.abs(c.r - r) + Math.abs(c.g - g) + Math.abs(c.b - b);
      if (dist < 42) {
        c.r = (c.r * c.weight + r) / (c.weight + 1);
        c.g = (c.g * c.weight + g) / (c.weight + 1);
        c.b = (c.b * c.weight + b) / (c.weight + 1);
        c.weight++;
        return;
      }
    }
    if (bgClusters.length < 14) {
      bgClusters.push({ r, g, b, weight: 1 });
    }
  };

  const step = 4;
  // Top border margin
  for (let y = 2; y < Math.floor(h * 0.1); y += step) {
    for (let x = 2; x < w - 2; x += step) {
      if (Math.abs(x / w - face.cx) > face.rx * 0.85 || y < h * 0.04) {
        addBgSample(x, y);
      }
    }
  }
  // Left & Right borders above lower shoulder line (y < 0.68)
  for (let y = Math.floor(h * 0.1); y < Math.floor(h * 0.68); y += step) {
    for (let x = 2; x < Math.floor(w * 0.08); x += step) addBgSample(x, y);
    for (let x = Math.floor(w * 0.92); x < w - 2; x += step) addBgSample(x, y);
  }

  // Sample face, hair crown, and torso center to build foreground color prototypes
  const fgClusters: Array<{ r: number; g: number; b: number }> = [];
  const addFgSample = (nx: number, ny: number) => {
    const ix = Math.max(0, Math.min(w - 1, Math.floor(nx * w)));
    const iy = Math.max(0, Math.min(h - 1, Math.floor(ny * h)));
    const p = (iy * w + ix) * 4;
    fgClusters.push({ r: rgba[p], g: rgba[p + 1], b: rgba[p + 2] });
  };

  // Sample grid across face, hair crown above forehead, chin/beard, and chest/clothing
  for (let dy = -1.15; dy <= 1.85; dy += 0.25) {
    const spanX = dy > 1.0 ? 1.25 : 0.75;
    for (let dx = -spanX; dx <= spanX; dx += 0.25) {
      addFgSample(face.cx + dx * face.rx, face.cy + dy * face.ry);
    }
  }

  for (let y = 0; y < h; y++) {
    const ny = y / h;
    for (let x = 0; x < w; x++) {
      const nx = x / w;
      const idx = y * w + x;
      const p = idx * 4;
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];

      // Minimum color distance to background clusters
      let minBgDist = 999;
      for (const c of bgClusters) {
        const d =
          Math.abs(r - c.r) * 0.35 +
          Math.abs(g - c.g) * 0.45 +
          Math.abs(b - c.b) * 0.2;
        if (d < minBgDist) minBgDist = d;
      }

      // Minimum color distance to foreground (face/hair/clothing) clusters
      let minFgDist = 999;
      for (const c of fgClusters) {
        const d =
          Math.abs(r - c.r) * 0.35 +
          Math.abs(g - c.g) * 0.45 +
          Math.abs(b - c.b) * 0.2;
        if (d < minFgDist) minFgDist = d;
      }

      // Anatomical portrait silhouette prior (head + hair + shoulders ellipse union)
      const headDx = (nx - face.cx) / Math.max(0.14, face.rx * 1.42);
      const headDy = (ny - (face.cy - face.ry * 0.08)) / Math.max(0.16, face.ry * 1.48);
      const headPrior = Math.max(0, 1.0 - (headDx * headDx + headDy * headDy) * 0.72);

      const shoulderCenterY = Math.min(0.98, face.cy + face.ry * 1.85);
      const shDx = (nx - face.cx) / Math.max(0.24, face.rx * 2.35);
      const shDy = (ny - shoulderCenterY) / Math.max(0.2, face.ry * 1.45);
      const shoulderPrior =
        ny >= face.cy + face.ry * 0.35
          ? Math.max(0, 1.0 - (shDx * shDx + shDy * shDy) * 0.75)
          : 0;

      const spatialPrior = Math.max(headPrior, shoulderPrior);

      // Color likelihood ratio
      const colorLikelihood = (minBgDist + 10) / (minBgDist + minFgDist + 20);
      const score = spatialPrior * 0.58 + colorLikelihood * 0.42;

      // Smooth step threshold
      const alpha = Math.max(0, Math.min(1, (score - 0.38) / 0.32));
      mask[idx] = alpha * alpha * (3.0 - 2.0 * alpha);
    }
  }

  return mask;
}

/**
 * Edge-Preserving Joint Bilateral Guided Filter for segmentation mask refinement.
 * Preserves fine curly hair strands, beard edges, glasses frames, and natural shoulder contours
 * while removing jagged staircase artifacts, background halos, and isolated noise speckles.
 */
function applyGuidedEdgeMatting(
  rawMask: Float32Array,
  rgba: Uint8ClampedArray,
  w: number,
  h: number
): Float32Array {
  const total = w * h;
  const lum = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const p = i * 4;
    lum[i] = (0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2]) / 255;
  }

  const out = new Float32Array(total);
  const radius = 3;
  const sigmaColor = 0.14;
  const invTwoSigmaColorSq = 1.0 / (2.0 * sigmaColor * sigmaColor);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const centerAlpha = rawMask[idx];

      // Fast path for definite interior foreground or definite exterior background
      if (centerAlpha > 0.94) {
        out[idx] = 1.0;
        continue;
      }
      if (centerAlpha < 0.06) {
        out[idx] = 0.0;
        continue;
      }

      // Transition boundary zone (curly hair, beard, jawline, shoulder contour):
      // Run joint bilateral filter weighted by image luminance similarity
      const centerLum = lum[idx];
      let sumAlpha = 0;
      let sumWeight = 0;

      const y0 = Math.max(0, y - radius);
      const y1 = Math.min(h - 1, y + radius);
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(w - 1, x + radius);

      for (let ny = y0; ny <= y1; ny++) {
        for (let nx = x0; nx <= x1; nx++) {
          const nIdx = ny * w + nx;
          const dLum = lum[nIdx] - centerLum;
          const spatialDistSq = (nx - x) * (nx - x) + (ny - y) * (ny - y);
          const wSpatial = Math.exp(-spatialDistSq * 0.18);
          const wColor = Math.exp(-(dLum * dLum) * invTwoSigmaColorSq);
          const weight = wSpatial * wColor;

          sumAlpha += rawMask[nIdx] * weight;
          sumWeight += weight;
        }
      }

      let refined = sumWeight > 0 ? sumAlpha / sumWeight : centerAlpha;

      // Softly inward-feather the outer halo band (0.0 .. 0.18 -> 0.0) so background noise never leaks around hair
      if (refined < 0.18) {
        refined = 0.0;
      } else if (refined > 0.88) {
        refined = 1.0;
      } else {
        refined = (refined - 0.18) / (0.88 - 0.18);
      }

      out[idx] = Math.max(0, Math.min(1, refined));
    }
  }

  return out;
}

/**
 * Step 4: Adaptive Image Enhancement Pipeline (Per-Photograph Analysis).
 * Analyzes each photograph's individual subject histogram and applies:
 * 1) Adaptive grayscale conversion
 * 2) Edge-preserving bilateral noise reduction
 * 3) Retinex illumination equalization (shadow recovery + highlight compression)
 * 4) Local contrast & facial detail enhancement (unsharp mask weighted by facial priority)
 * 5) Adaptive gamma and balanced tonal distribution
 */
function computeAdaptivePortraitEnhancement(
  rgba: Uint8ClampedArray,
  subjectMask: Float32Array,
  faceImportanceMask: Float32Array,
  w: number,
  h: number
): { rawLum: Float32Array; enhancedLum: Float32Array } {
  const total = w * h;
  const rawLum = new Float32Array(total);
  const denoisedLum = new Float32Array(total);
  const enhancedLum = new Float32Array(total);

  // 1. Adaptive Perceptual Grayscale Conversion (warm skin-tone balanced so lips, eyes, and dark/fair skin tones retain rich separation)
  for (let i = 0; i < total; i++) {
    const p = i * 4;
    const r = rgba[p] / 255;
    const g = rgba[p + 1] / 255;
    const b = rgba[p + 2] / 255;
    rawLum[i] = Math.max(0, Math.min(1, 0.25 * r + 0.65 * g + 0.1 * b));
  }

  // 2. Gentle 3x3 Edge-Preserving Bilateral Noise Reduction
  // Smooths out ISO grain / JPEG blocks while keeping eyelashes, iris rims, curly hair, and glasses crisp
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (x === 0 || x === w - 1 || y === 0 || y === h - 1) {
        denoisedLum[idx] = rawLum[idx];
        continue;
      }
      const c = rawLum[idx];
      let sum = c * 2.0;
      let wSum = 2.0;

      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const n = rawLum[(y + dy) * w + (x + dx)];
          const diff = Math.abs(n - c);
          // Only average neighbors with similar luminance (< 0.08 difference)
          const weight = diff < 0.08 ? 1.0 - diff * 10.0 : 0.05;
          sum += n * weight;
          wSum += weight;
        }
      }
      denoisedLum[idx] = sum / wSum;
    }
  }

  // 3. Individual Photograph Histogram Analysis (weighted strictly by the detected subject & face!)
  // This ensures a bright outdoor sky or pitch-black room behind the person never skews the person's exposure!
  const hist = new Float32Array(256);
  let totalSubjectWeight = 0;
  let weightedLumSum = 0;

  for (let i = 0; i < total; i++) {
    const subW = Math.max(0.1, subjectMask[i] * 0.6 + faceImportanceMask[i] * 0.4);
    if (subjectMask[i] > 0.25) {
      const bin = Math.max(0, Math.min(255, Math.floor(denoisedLum[i] * 255)));
      hist[bin] += subW;
      totalSubjectWeight += subW;
      weightedLumSum += denoisedLum[i] * subW;
    }
  }

  // Compute P5 (black floor), P20 (shadows), P50 (median), P85 (highlights), P97 (white ceiling) of the subject
  let p5 = 0.05;
  let p20 = 0.2;
  let p50 = 0.5;
  let p85 = 0.85;
  let p97 = 0.96;

  if (totalSubjectWeight > 50) {
    let accum = 0;
    for (let b = 0; b < 256; b++) {
      accum += hist[b] / totalSubjectWeight;
      const normB = b / 255;
      if (accum <= 0.05) p5 = normB;
      if (accum <= 0.2) p20 = normB;
      if (accum <= 0.5) p50 = normB;
      if (accum <= 0.85) p85 = normB;
      if (accum <= 0.97) p97 = normB;
    }
  }

  const meanSubjectLum =
    totalSubjectWeight > 50 ? weightedLumSum / totalSubjectWeight : 0.46;

  // Determine per-image adaptive parameters:
  // - If image is dark/underexposed (meanSubjectLum < 0.42), apply stronger shadow recovery & lower gamma
  // - If image is overexposed/harshly lit (meanSubjectLum > 0.62), apply stronger highlight compression & higher gamma
  const targetMidtone = 0.51;
  const clampedMedian = Math.max(0.18, Math.min(0.82, p50 * 0.6 + meanSubjectLum * 0.4));
  const adaptiveGamma = Math.max(
    0.72,
    Math.min(1.32, Math.log(targetMidtone) / Math.log(clampedMedian))
  );

  const shadowLiftStrength = p20 < 0.26 ? Math.min(0.32, (0.28 - p20) * 1.15) : 0.08;
  const highlightCompressStrength = p85 > 0.78 ? Math.min(0.28, (p85 - 0.75) * 1.1) : 0.08;

  // 4. Multi-Scale Local Illumination Envelope (Separable Box Blur at r=4 and r=14)
  // Used for Local Contrast Enhancement (CLAHE-style dodging & burning) and Controlled Facial Detail Sharpening
  const localFineMean = computeFastBoxBlur(denoisedLum, w, h, 3);
  const localCoarseMean = computeFastBoxBlur(denoisedLum, w, h, 14);

  const blackFloor = Math.max(0.01, Math.min(0.22, p5 * 0.85));
  const whiteCeiling = Math.max(blackFloor + 0.35, Math.min(0.99, p97 * 1.03));
  const dynamicSpan = whiteCeiling - blackFloor;

  for (let i = 0; i < total; i++) {
    let val = denoisedLum[i];
    const facePriority = faceImportanceMask[i]; // [0..1]
    const subWeight = subjectMask[i];

    // A. Normalize dynamic range based on subject percentiles
    val = Math.max(0, Math.min(1, (val - blackFloor) / dynamicSpan));

    // B. Local illumination equalization (fixes uneven lighting & strong side shadows across the face)
    const coarseEnv = Math.max(
      0.08,
      Math.min(0.92, (localCoarseMean[i] - blackFloor) / dynamicSpan)
    );
    // Lift dark shadows when coarse local envelope is dark; compress hot spots when coarse envelope is bright
    const localDodgeBurn = (0.5 - coarseEnv) * (0.24 + facePriority * 0.14);
    val = Math.max(0, Math.min(1, val + localDodgeBurn * val * (1.0 - val) * 1.8));

    // C. Adaptive gamma correction
    val = Math.pow(val, adaptiveGamma);

    // D. Shadow recovery (lifts crushed details in beards, dark hair, dark clothing, and shaded eye sockets)
    if (val < 0.45) {
      const shadowCurve = (0.45 - val) / 0.45;
      val += shadowCurve * shadowCurve * shadowLiftStrength * (0.7 + facePriority * 0.4);
    }

    // E. Highlight compression (prevents blown-out forehead/nose/cheek patches in harsh sunlight)
    if (val > 0.65) {
      const hiCurve = (val - 0.65) / 0.35;
      val -= hiCurve * hiCurve * highlightCompressStrength;
    }

    // F. Local micro-contrast & controlled facial detail enhancement
    // Prioritizes facial readability (eyes, nose, lips, glasses, beard, hair) over background details
    const fineDetail = denoisedLum[i] - localFineMean[i];
    const mediumDetail = localFineMean[i] - localCoarseMean[i];

    const detailBoost =
      subWeight > 0.15
        ? fineDetail * (0.85 + facePriority * 0.75) +
          mediumDetail * (0.45 + facePriority * 0.55)
        : fineDetail * 0.25;

    val = Math.max(0, Math.min(1, val + detailBoost));

    // G. Gentle S-curve for balanced tonal distribution
    const sCurve = val * val * (3.0 - 2.0 * val);
    val = val * 0.55 + sCurve * 0.45;

    enhancedLum[i] = Math.max(0, Math.min(1, val));
  }

  return { rawLum, enhancedLum };
}

/**
 * Fast O(N) separable 2D box blur for multi-scale Retinex illumination & local contrast analysis.
 */
function computeFastBoxBlur(
  src: Float32Array,
  w: number,
  h: number,
  radius: number
): Float32Array {
  const horiz = new Float32Array(w * h);
  const out = new Float32Array(w * h);

  for (let y = 0; y < h; y++) {
    const rowOffset = y * w;
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(w - 1, x + radius);
      let sum = 0;
      for (let k = x0; k <= x1; k++) {
        sum += src[rowOffset + k];
      }
      horiz[rowOffset + x] = sum / (x1 - x0 + 1);
    }
  }

  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) {
      const y0 = Math.max(0, y - radius);
      const y1 = Math.min(h - 1, y + radius);
      let sum = 0;
      for (let k = y0; k <= y1; k++) {
        sum += horiz[k * w + x];
      }
      out[y * w + x] = sum / (y1 - y0 + 1);
    }
  }

  return out;
}

/**
 * Builds a smooth spatial Facial Importance Map [0..1] so the ASCII engine gives
 * maximum detail and tonal fidelity to the eyes, eyebrows, nose, lips, glasses, beard, and hair.
 */
function buildFaceImportanceMask(
  landmarks: FacialLandmarks,
  subjectMask: Float32Array,
  w: number,
  h: number
): Float32Array {
  const mask = new Float32Array(w * h);
  const fc = landmarks.faceCenter;
  const le = landmarks.leftEye;
  const re = landmarks.rightEye;
  const nose = landmarks.noseTip;
  const mouth = landmarks.mouthCenter;

  for (let y = 0; y < h; y++) {
    const ny = y / h;
    for (let x = 0; x < w; x++) {
      const nx = x / w;
      const idx = y * w + x;

      // Overall face oval
      const fdx = (nx - fc.x) / Math.max(0.15, fc.rx * 1.15);
      const fdy = (ny - fc.y) / Math.max(0.18, fc.ry * 1.18);
      const faceOval = Math.max(0, 1.0 - (fdx * fdx + fdy * fdy) * 0.75);

      // Left & Right eye / glasses zones
      const lEyeDistSq =
        Math.pow((nx - le.x) / (le.rx * 1.75), 2) +
        Math.pow((ny - le.y) / (le.ry * 2.2), 2);
      const rEyeDistSq =
        Math.pow((nx - re.x) / (re.rx * 1.75), 2) +
        Math.pow((ny - re.y) / (re.ry * 2.2), 2);
      const eyeZone = Math.max(
        lEyeDistSq < 1.4 ? 1.0 - lEyeDistSq / 1.4 : 0,
        rEyeDistSq < 1.4 ? 1.0 - rEyeDistSq / 1.4 : 0
      );

      // Nose & Mouth / Beard zone
      const noseDistSq =
        Math.pow((nx - nose.x) / 0.11, 2) + Math.pow((ny - nose.y) / 0.12, 2);
      const mouthDistSq =
        Math.pow((nx - mouth.x) / Math.max(0.12, mouth.width * 0.85), 2) +
        Math.pow((ny - mouth.y) / Math.max(0.08, mouth.height * 1.45), 2);
      const lowerFeatureZone = Math.max(
        noseDistSq < 1.2 ? (1.0 - noseDistSq / 1.2) * 0.9 : 0,
        mouthDistSq < 1.3 ? (1.0 - mouthDistSq / 1.3) * 0.95 : 0
      );

      const featurePriority = Math.max(faceOval * 0.72, eyeZone, lowerFeatureZone);
      mask[idx] = Math.min(1.0, subjectMask[idx] * 0.25 + featurePriority * 0.75);
    }
  }

  return mask;
}

/**
 * Detects whether the subject is wearing dark sunglasses so we never invent or deform
 * artificial eyes behind dark sunglass lenses.
 */
function detectSunglassesOrOccludedEyes(
  rawLum: Float32Array,
  w: number,
  h: number,
  landmarks: FacialLandmarks
): boolean {
  const checkEyeRegion = (eye: { x: number; y: number; rx: number; ry: number }) => {
    const x0 = Math.max(2, Math.floor((eye.x - eye.rx * 1.1) * w));
    const x1 = Math.min(w - 3, Math.ceil((eye.x + eye.rx * 1.1) * w));
    const y0 = Math.max(2, Math.floor((eye.y - eye.ry * 1.3) * h));
    const y1 = Math.min(h - 3, Math.ceil((eye.y + eye.ry * 1.3) * h));

    let sum = 0;
    let count = 0;
    let darkCount = 0;

    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const l = rawLum[y * w + x];
        sum += l;
        if (l < 0.22) darkCount++;
        count++;
      }
    }

    if (count === 0) return false;
    const mean = sum / count;
    const darkRatio = darkCount / count;
    // Sunglasses cover the entire palpebral & orbital region with uniformly dark tint (>76% dark pixels and low mean)
    return mean < 0.19 && darkRatio > 0.76;
  };

  // Sample cheek/forehead skin luminance for comparison
  const cheekX = Math.max(0, Math.min(w - 1, Math.floor(landmarks.noseTip.x * w)));
  const cheekY = Math.max(0, Math.min(h - 1, Math.floor(landmarks.noseTip.y * h)));
  const noseBridgeLum = rawLum[cheekY * w + cheekX];

  // Only flag sunglasses if the face itself is reasonably lit (noseBridgeLum > 0.28) while both eye sockets are uniformly dark slabs
  if (noseBridgeLum < 0.28) return false;
  return checkEyeRegion(landmarks.leftEye) && checkEyeRegion(landmarks.rightEye);
}

// In-memory cache for built-in studio sample portraits (never stores personal user photos)
const curatedSampleCache = new Map<string, PreprocessedPortraitBuffers>();

/**
 * Master Portrait Preprocessing Pipeline.
 * Executes once when a photograph is selected:
 * 1) Local Face Detection & Intelligent Portrait Framing
 * 2) Local AI Person Segmentation + Edge-Preserving Hair/Beard Matting
 * 3) Anatomical Landmark Detection + Sunglasses Safeguard
 * 4) Per-Photograph Adaptive Image Enhancement
 */
export async function preprocessStaticPortrait(
  source: HTMLImageElement | HTMLCanvasElement,
  targetW: number,
  targetH: number,
  activeSampleId: string
): Promise<PreprocessedPortraitBuffers> {
  // Guard against uninitialized or cleared 0x0 canvas / image sources
  const rawW =
    source instanceof HTMLImageElement
      ? source.naturalWidth || source.width
      : source.width;
  const rawH =
    source instanceof HTMLImageElement
      ? source.naturalHeight || source.height
      : source.height;

  if (rawW <= 0 || rawH <= 0) {
    throw new Error('Source image or canvas has zero dimensions.');
  }

  const isCuratedSample =
    Boolean(CURATED_PORTRAIT_LANDMARKS[activeSampleId]) &&
    source instanceof HTMLImageElement &&
    source.complete &&
    source.naturalWidth > 0;
  const sourceUrlKey =
    source instanceof HTMLImageElement ? source.currentSrc || source.src || activeSampleId : 'canvas';
  const cacheKey = `${activeSampleId}::${sourceUrlKey}::${targetW}x${targetH}`;

  if (isCuratedSample && curatedSampleCache.has(cacheKey)) {
    return curatedSampleCache.get(cacheKey)!;
  }

  const srcW = Math.max(1, rawW);
  const srcH = Math.max(1, rawH);

  const srcCanvas = document.createElement('canvas');
  srcCanvas.width = srcW;
  srcCanvas.height = srcH;
  const srcCtx = srcCanvas.getContext('2d', { willReadFrequently: true });
  if (!srcCtx) {
    throw new Error('Could not allocate 2D context for portrait preprocessing.');
  }
  srcCtx.drawImage(source, 0, 0, srcW, srcH);

  // Load self-hosted MediaPipe models if available
  const { segmenter, faceDetector } = await ensureLocalMediaPipeModels();

  // 1. Detect primary face in original photograph
  const detectedFace = isCuratedSample
    ? null
    : await detectPrimaryFaceBox(srcCanvas, faceDetector);

  // 2. Compute intelligent portrait crop & framing rectangle
  const cropRect = computeIntelligentFramingRect(
    srcW,
    srcH,
    targetW,
    targetH,
    detectedFace,
    isCuratedSample
  );

  // Render framed portrait into targetW x targetH offscreen canvas
  const framedCanvas = document.createElement('canvas');
  framedCanvas.width = targetW;
  framedCanvas.height = targetH;
  const framedCtx = framedCanvas.getContext('2d', { willReadFrequently: true });

  if (framedCtx) {
    framedCtx.fillStyle = '#000000';
    framedCtx.fillRect(0, 0, targetW, targetH);
    framedCtx.drawImage(
      srcCanvas,
      cropRect.sx,
      cropRect.sy,
      cropRect.sw,
      cropRect.sh,
      0,
      0,
      targetW,
      targetH
    );
  }

  const framedRgba = framedCtx
    ? new Uint8ClampedArray(framedCtx.getImageData(0, 0, targetW, targetH).data)
    : new Uint8ClampedArray(targetW * targetH * 4);

  // Map detected face keypoints into the framed [0..1] coordinate system to seed landmark refinement
  let mappedOverride = isCuratedSample
    ? CURATED_PORTRAIT_LANDMARKS[activeSampleId]
    : undefined;

  if (!isCuratedSample && detectedFace && detectedFace.leftEye && detectedFace.rightEye) {
    const mapX = (origNormX: number) =>
      (origNormX * srcW - cropRect.sx) / Math.max(1, cropRect.sw);
    const mapY = (origNormY: number) =>
      (origNormY * srcH - cropRect.sy) / Math.max(1, cropRect.sh);

    const lx = mapX(detectedFace.leftEye.x);
    const ly = mapY(detectedFace.leftEye.y);
    const rx = mapX(detectedFace.rightEye.x);
    const ry = mapY(detectedFace.rightEye.y);

    if (lx > 0.1 && rx < 0.9 && rx - lx > 0.12) {
      const iod = rx - lx;
      const eyeRx = iod * 0.31;
      const eyeRy = eyeRx * 0.5;
      const irisR = eyeRx * 0.52;
      const eyeAngle = Math.atan2(ry - ly, rx - lx) * 0.5;

      mappedOverride = {
        leftEye: {
          x: lx,
          y: ly,
          rx: eyeRx,
          ry: eyeRy,
          irisRadius: irisR,
          irisCenterX: lx,
          irisCenterY: ly,
          angle: eyeAngle,
        },
        rightEye: {
          x: rx,
          y: ry,
          rx: eyeRx,
          ry: eyeRy,
          irisRadius: irisR,
          irisCenterX: rx,
          irisCenterY: ry,
          angle: eyeAngle,
        },
      };
    }
  }

  // 3. Detect precise high-resolution facial & iris landmarks on the framed portrait
  const landmarks = detectHighResPortraitLandmarks(framedCanvas, mappedOverride);

  // 4. Run Local AI Person Segmentation + Guided Edge Refinement
  const segResult = computeRefinedSubjectSegmentation(
    framedCanvas,
    framedRgba,
    segmenter,
    {
      cx: landmarks.faceCenter.x,
      cy: landmarks.faceCenter.y,
      rx: landmarks.faceCenter.rx,
      ry: landmarks.faceCenter.ry,
    }
  );

  // Safeguard: ensure subjectMask always retains a visible subject region and never blanks the canvas
  let maskCoverageSum = 0;
  for (let i = 0; i < segResult.mask.length; i++) {
    maskCoverageSum += segResult.mask[i];
  }
  if (maskCoverageSum / Math.max(1, segResult.mask.length) < 0.05) {
    segResult.mask.fill(1.0);
  }

  // 5. Build spatial Facial Importance Map [0..1]
  const faceImportanceMask = buildFaceImportanceMask(
    landmarks,
    segResult.mask,
    targetW,
    targetH
  );

  // 6. Run Adaptive Per-Photograph Image Enhancement
  const { rawLum, enhancedLum } = computeAdaptivePortraitEnhancement(
    framedRgba,
    segResult.mask,
    faceImportanceMask,
    targetW,
    targetH
  );

  // Verify non-blank luminance before caching
  let maxLum = 0;
  for (let i = 0; i < enhancedLum.length; i += 16) {
    if (enhancedLum[i] > maxLum) maxLum = enhancedLum[i];
  }

  // 7. Check for dark sunglasses so we never invent artificial eyes behind sunglasses
  const wearingSunglasses = isCuratedSample
    ? false
    : detectSunglassesOrOccludedEyes(rawLum, targetW, targetH, landmarks);

  // Clean up temporary canvases to release memory immediately
  srcCanvas.width = 0;
  srcCanvas.height = 0;
  framedCanvas.width = 0;
  framedCanvas.height = 0;

  const result: PreprocessedPortraitBuffers = {
    width: targetW,
    height: targetH,
    framedRgba,
    rawLum,
    enhancedLum,
    subjectMask: segResult.mask,
    faceImportanceMask,
    landmarks,
    wearingSunglasses,
    segmentationSucceeded: segResult.succeeded,
    aspectRatio: targetW / targetH,
  };

  if (isCuratedSample && maxLum > 0.05) {
    curatedSampleCache.set(cacheKey, result);
  }

  return result;
}
