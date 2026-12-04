/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useRef, useCallback } from 'react';
import {
  ActiveTrackingSource,
  CURATED_PORTRAIT_LANDMARKS,
  EngineSettings,
  EyeAnatomy,
  FacialLandmarks,
  GLYPH_RAMPS,
  SourceMode,
  createDefaultLandmarks,
  createProceduralFallbackPortrait,
  detectHighResPortraitLandmarks,
  fastNoise2D,
} from '../utils/asciiEngine';
import {
  AutonomousGazeGenerator,
  LocalCameraFaceTracker,
  PhoneTiltTracker,
} from '../utils/gazeController';
import {
  PreprocessedPortraitBuffers,
  preprocessStaticPortrait,
} from '../utils/portraitPreprocessor';

interface AsciiPortraitCanvasProps {
  sourceMode: SourceMode;
  activeSampleId: string;
  isPlaying: boolean;
  settings: EngineSettings;
  imageSource: HTMLImageElement | HTMLCanvasElement | null;
  preprocessedBuffers?: PreprocessedPortraitBuffers | null;
  videoElement: HTMLVideoElement | null;
  cameraTracker: LocalCameraFaceTracker;
  tiltTracker: PhoneTiltTracker;
  isCameraTrackingActive: boolean;
  isTiltTrackingActive: boolean;
  reconstructTrigger: number;
  onZoomChange?: (newZoom: number) => void;
  onProcessingStateChange?: (isProcessing: boolean) => void;
  onStatsUpdate?: (stats: {
    activeGlyphs: number;
    gridSpec: string;
    fps: number;
    activeTrackingSource: ActiveTrackingSource;
  }) => void;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
}

const MAX_GRID_CELLS = 72000;
const BASE_BUFFER_W = 360;
const BASE_BUFFER_H = 460;

export const AsciiPortraitCanvas: React.FC<AsciiPortraitCanvasProps> = ({
  sourceMode,
  activeSampleId,
  isPlaying,
  settings,
  imageSource,
  preprocessedBuffers,
  videoElement,
  cameraTracker,
  tiltTracker,
  isCameraTrackingActive,
  isTiltTrackingActive,
  reconstructTrigger,
  onZoomChange,
  onProcessingStateChange,
  onStatsUpdate,
  canvasRef,
}) => {
  // High-resolution intermediate canvas (360x460) for genuine localized iris & eyelid deformation BEFORE ASCII sampling
  const baseSourceCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const basePixelDataRef = useRef<Uint8ClampedArray | null>(null);
  const preprocessedRef = useRef<PreprocessedPortraitBuffers | null>(null);
  const preprocessJobIdRef = useRef<number>(0);
  const landmarksRef = useRef<FacialLandmarks>(
    createDefaultLandmarks(CURATED_PORTRAIT_LANDMARKS.chiaroscuro_study)
  );
  const fallbackCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Media contain-rect inside the normalized [0..1] grid so gaze vectors map accurately to eye coordinates
  const mediaContainBoxRef = useRef<{
    offsetX: number;
    offsetY: number;
    drawW: number;
    drawH: number;
  }>({ offsetX: 0, offsetY: 0, drawW: 1, drawH: 1 });

  // ASCII grid buffers
  const dispXRef = useRef<Float32Array>(new Float32Array(MAX_GRID_CELLS));
  const dispYRef = useRef<Float32Array>(new Float32Array(MAX_GRID_CELLS));
  const velXRef = useRef<Float32Array>(new Float32Array(MAX_GRID_CELLS));
  const velYRef = useRef<Float32Array>(new Float32Array(MAX_GRID_CELLS));
  const lumBufferRef = useRef<Float32Array>(new Float32Array(MAX_GRID_CELLS));
  const prevLumBufferRef = useRef<Float32Array>(new Float32Array(MAX_GRID_CELLS));
  const edgeMagBufferRef = useRef<Float32Array>(new Float32Array(MAX_GRID_CELLS));
  const edgeAngleBufferRef = useRef<Float32Array>(new Float32Array(MAX_GRID_CELLS));
  const facePriorityBufferRef = useRef<Float32Array>(new Float32Array(MAX_GRID_CELLS));
  const subjectMaskBufferRef = useRef<Float32Array>(new Float32Array(MAX_GRID_CELLS));

  // Cached static unwarped grid buffers so 96% of cells outside the eye sockets are not recomputed on mouse move
  const staticLumBufferRef = useRef<Float32Array>(new Float32Array(MAX_GRID_CELLS));
  const staticEdgeMagBufferRef = useRef<Float32Array>(new Float32Array(MAX_GRID_CELLS));
  const staticEdgeAngleBufferRef = useRef<Float32Array>(new Float32Array(MAX_GRID_CELLS));
  const staticCacheKeyRef = useRef<string>('');
  const lastEyeWarpKeyRef = useRef<string>('');
  const sourceVersionRef = useRef<number>(0);

  // Adaptive resolution scale (1.0 on capable 60 FPS devices, graceful fallback down to 0.76 on slower hardware)
  const perfScaleRef = useRef<number>(1.0);
  const lowFpsStreakRef = useRef<number>(0);
  const highFpsStreakRef = useRef<number>(0);

  const gridDimsRef = useRef<{ cols: number; rows: number }>({ cols: 0, rows: 0 });
  const simTimeRef = useRef<number>(0);
  const lastFrameTimeRef = useRef<number>(performance.now());
  const autonomousGazeRef = useRef<AutonomousGazeGenerator>(new AutonomousGazeGenerator());

  // Smoothed damped gaze state (-1..+1) so switching between touch/mouse/camera/tilt/idle never jumps
  const smoothedGazeRef = useRef<{ x: number; y: number; blink: number }>({
    x: 0,
    y: 0,
    blink: 0,
  });

  // Unified pointer (mouse + touch + two-finger pinch-to-zoom) tracking state
  const pointerStateRef = useRef<{
    mouseX: number;
    mouseY: number;
    mouseActive: boolean;
    lastMouseMoveMs: number;
    mouseVx: number;
    mouseVy: number;
    touchX: number;
    touchY: number;
    touchActive: boolean;
    lastTouchReleaseMs: number;
    activePointers: Map<number, { x: number; y: number }>;
    initialPinchDist: number | null;
    initialPinchZoom: number;
    shockwaveTime: number;
    shockwaveX: number;
    shockwaveY: number;
  }>({
    mouseX: -9999,
    mouseY: -9999,
    mouseActive: false,
    lastMouseMoveMs: -9999,
    mouseVx: 0,
    mouseVy: 0,
    touchX: 0,
    touchY: 0,
    touchActive: false,
    lastTouchReleaseMs: -9999,
    activePointers: new Map(),
    initialPinchDist: null,
    initialPinchZoom: 1.0,
    shockwaveTime: -100,
    shockwaveX: 0,
    shockwaveY: 0,
  });

  const fpsTrackRef = useRef<{ frames: number; lastReport: number; fps: number }>({
    frames: 0,
    lastReport: performance.now(),
    fps: 60,
  });

  // Trigger fluid character reconstruction wave
  const triggerReconstructionParticles = useCallback((cols: number, rows: number) => {
    const total = Math.min(MAX_GRID_CELLS, cols * rows);
    const dispX = dispXRef.current;
    const dispY = dispYRef.current;
    const velX = velXRef.current;
    const velY = velYRef.current;

    for (let i = 0; i < total; i++) {
      const col = i % cols;
      const row = Math.floor(i / cols);
      const nx = col / Math.max(1, cols) - 0.5;
      const ny = row / Math.max(1, rows) - 0.5;
      const dist = Math.sqrt(nx * nx + ny * ny) + 0.06;
      const angle = Math.atan2(ny, nx) + fastNoise2D(col * 0.15, row * 0.15) * 1.25;
      const spread = (85 + dist * 210) * (0.6 + Math.random() * 0.7);

      dispX[i] = Math.cos(angle) * spread;
      dispY[i] = Math.sin(angle) * spread - 22 * Math.random();
      velX[i] = -dispX[i] * 0.05;
      velY[i] = -dispY[i] * 0.05;
    }
  }, []);

  useEffect(() => {
    const { cols, rows } = gridDimsRef.current;
    if (cols > 0 && rows > 0) {
      triggerReconstructionParticles(cols, rows);
    }
  }, [reconstructTrigger, triggerReconstructionParticles]);

  // Listen to global window mousemove on desktop so cursor gaze tracking works across the entire workspace
  useEffect(() => {
    const handleWindowMouseMove = (e: MouseEvent) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      const nx = e.clientX - rect.left;
      const ny = e.clientY - rect.top;

      const p = pointerStateRef.current;
      if (p.mouseActive) {
        p.mouseVx = nx - p.mouseX;
        p.mouseVy = ny - p.mouseY;
      }
      p.mouseX = nx;
      p.mouseY = ny;
      p.mouseActive = true;
      p.lastMouseMoveMs = performance.now();
    };

    const handleWindowMouseLeave = () => {
      pointerStateRef.current.mouseActive = false;
    };

    window.addEventListener('mousemove', handleWindowMouseMove, { passive: true });
    document.addEventListener('mouseleave', handleWindowMouseLeave);
    return () => {
      window.removeEventListener('mousemove', handleWindowMouseMove);
      document.removeEventListener('mouseleave', handleWindowMouseLeave);
    };
  }, [canvasRef]);

  /**
   * Caches the clean high-resolution portrait image into `basePixelDataRef`
   * and detects & caches anatomical facial + iris landmarks ONCE when a static photo loads.
   */
  const cacheHighResPortraitSource = useCallback(
    (
      source: HTMLImageElement | HTMLCanvasElement | HTMLVideoElement,
      mirrorHorizontal: boolean,
      detectLandmarksNow: boolean
    ) => {
      // Guard against 0x0 or unready media sources so drawImage never throws InvalidStateError
      if (
        source instanceof HTMLCanvasElement &&
        (source.width <= 0 || source.height <= 0)
      ) {
        return;
      }
      if (
        source instanceof HTMLImageElement &&
        (!source.complete || source.naturalWidth <= 0 || source.naturalHeight <= 0)
      ) {
        return;
      }
      if (
        source instanceof HTMLVideoElement &&
        (source.videoWidth <= 0 || source.videoHeight <= 0)
      ) {
        return;
      }

      if (!baseSourceCanvasRef.current) {
        const c = document.createElement('canvas');
        c.width = BASE_BUFFER_W;
        c.height = BASE_BUFFER_H;
        baseSourceCanvasRef.current = c;
      }
      const bCanvas = baseSourceCanvasRef.current;
      const bCtx = bCanvas.getContext('2d', { willReadFrequently: true });
      if (!bCtx) return;

      bCtx.fillStyle = '#000000';
      bCtx.fillRect(0, 0, BASE_BUFFER_W, BASE_BUFFER_H);

      bCtx.save();
      if (mirrorHorizontal) {
        bCtx.translate(BASE_BUFFER_W, 0);
        bCtx.scale(-1, 1);
      }
      try {
        bCtx.drawImage(source, 0, 0, BASE_BUFFER_W, BASE_BUFFER_H);
      } catch {
        bCtx.restore();
        return;
      }
      bCtx.restore();

      const imgData = bCtx.getImageData(0, 0, BASE_BUFFER_W, BASE_BUFFER_H);
      basePixelDataRef.current = new Uint8ClampedArray(imgData.data);
      sourceVersionRef.current++;

      if (detectLandmarksNow) {
        const curatedOverride =
          sourceMode === 'portrait' ? CURATED_PORTRAIT_LANDMARKS[activeSampleId] : undefined;
        landmarksRef.current = detectHighResPortraitLandmarks(bCanvas, curatedOverride);
      }
    },
    [sourceMode, activeSampleId]
  );

  // When a static photograph loads or changes, apply precomputed buffers immediately or run local AI preprocessing ONCE
  useEffect(() => {
    if (sourceMode !== 'portrait') {
      preprocessedRef.current = null;
      sourceVersionRef.current++;
      return;
    }

    // If the parent already precomputed the portrait buffers before swapping (e.g. Create Another Portrait), apply them atomically in a single frame
    if (preprocessedBuffers && preprocessedBuffers.framedRgba.length > 0) {
      preprocessedRef.current = preprocessedBuffers;
      basePixelDataRef.current = preprocessedBuffers.framedRgba;
      landmarksRef.current = preprocessedBuffers.landmarks;
      sourceVersionRef.current++;

      const { cols, rows } = gridDimsRef.current;
      if (cols > 0 && rows > 0) {
        triggerReconstructionParticles(cols, rows);
      }
      return;
    }

    let activeImg: HTMLImageElement | HTMLCanvasElement | null = null;
    if (imageSource) {
      if (imageSource instanceof HTMLImageElement) {
        if (imageSource.complete && imageSource.naturalWidth > 0 && imageSource.naturalHeight > 0) {
          activeImg = imageSource;
        }
      } else if (
        imageSource instanceof HTMLCanvasElement &&
        imageSource.width > 0 &&
        imageSource.height > 0
      ) {
        activeImg = imageSource;
      }
    }

    if (!activeImg) {
      // Only fall back to procedural portrait if we have no active pixel buffer yet
      if (!basePixelDataRef.current) {
        if (!fallbackCanvasRef.current) {
          fallbackCanvasRef.current = createProceduralFallbackPortrait();
        }
        preprocessedRef.current = null;
        cacheHighResPortraitSource(fallbackCanvasRef.current, false, true);
      }
      return;
    }

    // Populate immediate synchronous buffer so there is never a blank frame while initial sample preprocessing runs
    preprocessedRef.current = null;
    cacheHighResPortraitSource(activeImg, false, true);

    const jobId = ++preprocessJobIdRef.current;
    onProcessingStateChange?.(true);

    let cancelled = false;
    const targetImg = activeImg;

    preprocessStaticPortrait(targetImg, BASE_BUFFER_W, BASE_BUFFER_H, activeSampleId)
      .then((buffers) => {
        if (cancelled || jobId !== preprocessJobIdRef.current) return;
        preprocessedRef.current = buffers;
        basePixelDataRef.current = buffers.framedRgba;
        landmarksRef.current = buffers.landmarks;
        sourceVersionRef.current++;
        onProcessingStateChange?.(false);

        const { cols, rows } = gridDimsRef.current;
        if (cols > 0 && rows > 0) {
          triggerReconstructionParticles(cols, rows);
        }
      })
      .catch(() => {
        if (cancelled || jobId !== preprocessJobIdRef.current) return;
        // Graceful fallback: retain existing local rendering buffer
        sourceVersionRef.current++;
        onProcessingStateChange?.(false);
      });

    return () => {
      cancelled = true;
    };
  }, [
    sourceMode,
    activeSampleId,
    imageSource,
    preprocessedBuffers,
    cacheHighResPortraitSource,
    triggerReconstructionParticles,
    onProcessingStateChange,
  ]);

  /**
   * Dedicated Pre-ASCII Eye Animation & Sobel Sampling Pipeline with Static Grid Caching:
   * - Caches static unwarped portrait luminance, segmentation masks, and 3x3 Sobel edges across the full grid ONCE.
   * - On mouse / gaze movement, copies the static grid via fast TypedArray.set() and only recomputes
   *   bilinear iris/pupil warping and 3x3 Sobel inside the two anatomical eye-socket bounding boxes (~4% of cells).
   */
  const buildAnimatedAsciiBuffers = useCallback(
    (
      cols: number,
      rows: number,
      gazeX: number,
      gazeY: number,
      blinkClosure: number,
      sourceW: number,
      sourceH: number,
      currentSettings: EngineSettings,
      currentSourceMode: SourceMode
    ) => {
      const baseData = basePixelDataRef.current;
      if (!baseData) return;

      const totalCells = cols * rows;
      const cellAspect = 0.58;
      const gridVisualAspect = (cols * cellAspect) / Math.max(1, rows);
      const mediaAspect = sourceW / Math.max(1, sourceH);

      // Contain-fit inside the viewport so the entire face is always visible without unwanted cropping
      let drawW = cols;
      let drawH = rows;
      if (mediaAspect > gridVisualAspect) {
        drawW = cols * 0.94;
        drawH = (drawW * cellAspect) / mediaAspect;
      } else {
        drawH = rows * 0.94;
        drawW = (drawH * mediaAspect) / cellAspect;
      }
      const offsetX = (cols - drawW) * 0.5;
      const offsetY = (rows - drawH) * 0.5;

      mediaContainBoxRef.current = {
        offsetX: offsetX / cols,
        offsetY: offsetY / rows,
        drawW: drawW / cols,
        drawH: drawH / rows,
      };

      const lum = lumBufferRef.current;
      const edgeMag = edgeMagBufferRef.current;
      const edgeAngle = edgeAngleBufferRef.current;
      const facePriorityBuf = facePriorityBufferRef.current;
      const subjectMaskBuf = subjectMaskBufferRef.current;
      const staticLum = staticLumBufferRef.current;
      const staticEdgeMag = staticEdgeMagBufferRef.current;
      const staticEdgeAngle = staticEdgeAngleBufferRef.current;

      const pre = currentSourceMode === 'portrait' ? preprocessedRef.current : null;
      const landmarks = pre ? pre.landmarks : landmarksRef.current;
      const eyes: EyeAnatomy[] = [landmarks.leftEye, landmarks.rightEye];

      const rangeScale = currentSettings.eyeMovementRange;
      const enableEyeWarp =
        currentSettings.eyeTrackingEnabled &&
        currentSourceMode === 'portrait' &&
        !(pre && pre.wearingSunglasses);

      // Helper to bilinearly sample a single cell (col, row) without eye warp
      const sampleStaticCell = (col: number, row: number, idx: number) => {
        const imgU = (col - offsetX) / Math.max(1, drawW);
        const imgV = (row - offsetY) / Math.max(1, drawH);

        if (imgU < 0 || imgU >= 1 || imgV < 0 || imgV >= 1) {
          staticLum[idx] = 0;
          facePriorityBuf[idx] = 0;
          subjectMaskBuf[idx] = 0;
          return;
        }

        const bx = Math.max(0, Math.min(BASE_BUFFER_W - 1.001, imgU * (BASE_BUFFER_W - 1)));
        const by = Math.max(0, Math.min(BASE_BUFFER_H - 1.001, imgV * (BASE_BUFFER_H - 1)));
        const x0 = Math.floor(bx);
        const y0 = Math.floor(by);
        const x1 = Math.min(BASE_BUFFER_W - 1, x0 + 1);
        const y1 = Math.min(BASE_BUFFER_H - 1, y0 + 1);
        const fx = bx - x0;
        const fy = by - y0;

        const idx00 = y0 * BASE_BUFFER_W + x0;
        const idx10 = y0 * BASE_BUFFER_W + x1;
        const idx01 = y1 * BASE_BUFFER_W + x0;
        const idx11 = y1 * BASE_BUFFER_W + x1;

        let cellLum = 0;
        let subjectAlpha = 1.0;
        let facePriority = 0.5;

        if (pre) {
          const activeLumArray = currentSettings.autoEnhance ? pre.enhancedLum : pre.rawLum;
          const l0 = activeLumArray[idx00] + fx * (activeLumArray[idx10] - activeLumArray[idx00]);
          const l1 = activeLumArray[idx01] + fx * (activeLumArray[idx11] - activeLumArray[idx01]);
          cellLum = l0 + fy * (l1 - l0);

          const m0 = pre.subjectMask[idx00] + fx * (pre.subjectMask[idx10] - pre.subjectMask[idx00]);
          const m1 = pre.subjectMask[idx01] + fx * (pre.subjectMask[idx11] - pre.subjectMask[idx01]);
          subjectAlpha = m0 + fy * (m1 - m0);

          const fp0 =
            pre.faceImportanceMask[idx00] +
            fx * (pre.faceImportanceMask[idx10] - pre.faceImportanceMask[idx00]);
          const fp1 =
            pre.faceImportanceMask[idx01] +
            fx * (pre.faceImportanceMask[idx11] - pre.faceImportanceMask[idx01]);
          facePriority = fp0 + fy * (fp1 - fp0);

          if (currentSettings.backgroundMode === 'auto_remove') {
            cellLum *= subjectAlpha;
          } else if (currentSettings.backgroundMode === 'dim') {
            cellLum *= 0.16 + 0.84 * subjectAlpha;
          }
        } else {
          const p00 = idx00 * 4;
          const p10 = idx10 * 4;
          const p01 = idx01 * 4;
          const p11 = idx11 * 4;

          const lumAt = (p: number) =>
            ((0.2126 * baseData[p] + 0.7152 * baseData[p + 1] + 0.0722 * baseData[p + 2]) /
              255) *
            (baseData[p + 3] / 255);

          const l0 = lumAt(p00) + fx * (lumAt(p10) - lumAt(p00));
          const l1 = lumAt(p01) + fx * (lumAt(p11) - lumAt(p01));
          cellLum = l0 + fy * (l1 - l0);
        }

        staticLum[idx] = Math.max(0, Math.min(1, cellLum));
        facePriorityBuf[idx] = facePriority;
        subjectMaskBuf[idx] = subjectAlpha;
      };

      const staticCacheKey = `${cols}x${rows}:${sourceW}x${sourceH}:${currentSourceMode}:${
        currentSettings.autoEnhance ? 1 : 0
      }:${currentSettings.backgroundMode}:${sourceVersionRef.current}`;

      // Rebuild static base grid only when portrait source, resolution, or preprocessing mode changes
      if (staticCacheKeyRef.current !== staticCacheKey) {
        for (let row = 0; row < rows; row++) {
          for (let col = 0; col < cols; col++) {
            sampleStaticCell(col, row, row * cols + col);
          }
        }

        for (let y = 0; y < rows; y++) {
          for (let x = 0; x < cols; x++) {
            const idx = y * cols + x;
            if (x === 0 || x === cols - 1 || y === 0 || y === rows - 1) {
              staticEdgeMag[idx] = 0;
              staticEdgeAngle[idx] = 0;
              continue;
            }

            const tl = staticLum[(y - 1) * cols + (x - 1)];
            const tc = staticLum[(y - 1) * cols + x];
            const tr = staticLum[(y - 1) * cols + (x + 1)];
            const ml = staticLum[y * cols + (x - 1)];
            const mr = staticLum[y * cols + (x + 1)];
            const bl = staticLum[(y + 1) * cols + (x - 1)];
            const bc = staticLum[(y + 1) * cols + x];
            const br = staticLum[(y + 1) * cols + (x + 1)];

            const gx = -tl - 2 * ml - bl + tr + 2 * mr + br;
            const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;

            staticEdgeMag[idx] = Math.min(1.0, Math.sqrt(gx * gx + gy * gy) * 1.35);
            staticEdgeAngle[idx] = Math.atan2(gy, gx);
          }
        }

        staticCacheKeyRef.current = staticCacheKey;
        lastEyeWarpKeyRef.current = '';
      }

      // Check if quantized eye gaze + blink state is identical to previous frame
      const eyeWarpKey = enableEyeWarp
        ? `${staticCacheKey}:${Math.round(gazeX * 360)}:${Math.round(gazeY * 360)}:${Math.round(
            blinkClosure * 240
          )}:${rangeScale.toFixed(2)}`
        : `${staticCacheKey}:no_warp`;

      if (lastEyeWarpKeyRef.current === eyeWarpKey) {
        return;
      }
      lastEyeWarpKeyRef.current = eyeWarpKey;

      // Fast native TypedArray copy of the precomputed static grid
      lum.set(staticLum.subarray(0, totalCells));
      edgeMag.set(staticEdgeMag.subarray(0, totalCells));
      edgeAngle.set(staticEdgeAngle.subarray(0, totalCells));

      if (!enableEyeWarp) {
        return;
      }

      // Compute localized bounding box around both eyes in grid coordinates (~4% of total cells)
      const minEyeU = Math.max(
        0,
        Math.min(eyes[0].x - eyes[0].rx * 1.45, eyes[1].x - eyes[1].rx * 1.45)
      );
      const maxEyeU = Math.min(
        1,
        Math.max(eyes[0].x + eyes[0].rx * 1.45, eyes[1].x + eyes[1].rx * 1.45)
      );
      const minEyeV = Math.max(
        0,
        Math.min(eyes[0].y - eyes[0].ry * 1.75, eyes[1].y - eyes[1].ry * 1.75)
      );
      const maxEyeV = Math.min(
        1,
        Math.max(eyes[0].y + eyes[0].ry * 1.75, eyes[1].y + eyes[1].ry * 1.75)
      );

      const colStart = Math.max(1, Math.floor(offsetX + minEyeU * drawW) - 2);
      const colEnd = Math.min(cols - 2, Math.ceil(offsetX + maxEyeU * drawW) + 2);
      const rowStart = Math.max(1, Math.floor(offsetY + minEyeV * drawH) - 2);
      const rowEnd = Math.min(rows - 2, Math.ceil(offsetY + maxEyeV * drawH) + 2);

      // Step 1: Re-sample only the localized eye-region cells with iris shift, sclera reveal, catchlight & blink
      for (let row = rowStart; row <= rowEnd; row++) {
        const imgV = (row - offsetY) / Math.max(1, drawH);
        if (imgV < 0 || imgV >= 1) continue;

        for (let col = colStart; col <= colEnd; col++) {
          const imgU = (col - offsetX) / Math.max(1, drawW);
          if (imgU < 0 || imgU >= 1) continue;

          let sampleU = imgU;
          let sampleV = imgV;
          let eyelidShadowMultiplier = 1.0;
          let scleraRevealBoost = 0.0;
          let catchlightSparkle = 0.0;
          let insideEyeRegion = false;

          for (let e = 0; e < 2; e++) {
            const eye = eyes[e];
            const dx = imgU - eye.x;
            const dy = imgV - eye.y;
            const cosA = Math.cos(-eye.angle);
            const sinA = Math.sin(-eye.angle);
            const rotX = dx * cosA - dy * sinA;
            const rotY = dx * sinA + dy * cosA;

            const normX = rotX / eye.rx;
            if (Math.abs(normX) > 1.2) continue;

            const horizontalArch = Math.max(0, 1.0 - normX * normX);
            const effectiveRy = eye.ry * (0.35 + 0.65 * Math.sqrt(horizontalArch));
            const normY = rotY / Math.max(0.004, effectiveRy);
            const fissureDistSq = normX * normX + normY * normY;

            if (fissureDistSq < 1.25) {
              insideEyeRegion = true;
              const innerMask = Math.max(0, 1.0 - fissureDistSq);
              const smoothEyeMask = innerMask * innerMask * (3.0 - 2.0 * innerMask);

              const maxShiftU = eye.rx * 0.44 * rangeScale;
              const maxShiftV = eye.ry * 0.48 * rangeScale;
              const shiftU = Math.max(-eye.rx * 0.62, Math.min(eye.rx * 0.62, gazeX * maxShiftU));
              const shiftV = Math.max(-eye.ry * 0.65, Math.min(eye.ry * 0.65, gazeY * maxShiftV));

              sampleU = imgU - shiftU * smoothEyeMask;
              sampleV = imgV - shiftV * smoothEyeMask;

              const shiftedDx = (imgU - (eye.x + shiftU * 0.82)) / eye.irisRadius;
              const shiftedDy = (imgV - (eye.y + shiftV * 0.82)) / (eye.irisRadius * 0.92);
              const shiftedIrisDistSq = shiftedDx * shiftedDx + shiftedDy * shiftedDy;

              const origDx = (imgU - eye.x) / eye.irisRadius;
              const origDy = (imgV - eye.y) / (eye.irisRadius * 0.92);
              const origIrisDistSq = origDx * origDx + origDy * origDy;

              if (origIrisDistSq < 1.05 && shiftedIrisDistSq > 0.92 && fissureDistSq < 0.82) {
                const revealStrength =
                  Math.min(1.0, (shiftedIrisDistSq - 0.92) * 1.4) *
                  (1.0 - origIrisDistSq / 1.05) *
                  smoothEyeMask;
                scleraRevealBoost = revealStrength * 0.34;
              }

              if (shiftedIrisDistSq < 0.85 && fissureDistSq < 0.9) {
                const clDx = shiftedDx + 0.28 - gazeX * 0.08;
                const clDy = shiftedDy + 0.28 - gazeY * 0.08;
                const clDistSq = clDx * clDx + clDy * clDy;
                if (clDistSq < 0.16 && blinkClosure < 0.35) {
                  catchlightSparkle = (1.0 - clDistSq / 0.16) * 0.42;
                }
              }

              if (blinkClosure > 0.01 && fissureDistSq < 1.05) {
                const upperLidEdge = -1.0 + blinkClosure * 1.75;
                const lowerLidEdge = 1.0 - blinkClosure * 0.35;
                if (normY < upperLidEdge || normY > lowerLidEdge) {
                  sampleV = Math.max(0.01, eye.y - eye.ry * 1.35);
                  const creaseProximity = Math.abs(normY - upperLidEdge);
                  eyelidShadowMultiplier = creaseProximity < 0.22 ? 0.25 : 0.68;
                  catchlightSparkle = 0;
                  scleraRevealBoost = 0;
                }
              }
            }
          }

          if (!insideEyeRegion) continue;

          const idx = row * cols + col;
          const bx = Math.max(0, Math.min(BASE_BUFFER_W - 1.001, sampleU * (BASE_BUFFER_W - 1)));
          const by = Math.max(0, Math.min(BASE_BUFFER_H - 1.001, sampleV * (BASE_BUFFER_H - 1)));
          const x0 = Math.floor(bx);
          const y0 = Math.floor(by);
          const x1 = Math.min(BASE_BUFFER_W - 1, x0 + 1);
          const y1 = Math.min(BASE_BUFFER_H - 1, y0 + 1);
          const fx = bx - x0;
          const fy = by - y0;

          const idx00 = y0 * BASE_BUFFER_W + x0;
          const idx10 = y0 * BASE_BUFFER_W + x1;
          const idx01 = y1 * BASE_BUFFER_W + x0;
          const idx11 = y1 * BASE_BUFFER_W + x1;

          let cellLum = 0;
          const subjectAlpha = subjectMaskBuf[idx];

          if (pre) {
            const activeLumArray = currentSettings.autoEnhance ? pre.enhancedLum : pre.rawLum;
            const l0 = activeLumArray[idx00] + fx * (activeLumArray[idx10] - activeLumArray[idx00]);
            const l1 = activeLumArray[idx01] + fx * (activeLumArray[idx11] - activeLumArray[idx01]);
            cellLum = l0 + fy * (l1 - l0);
          } else {
            const p00 = idx00 * 4;
            const p10 = idx10 * 4;
            const p01 = idx01 * 4;
            const p11 = idx11 * 4;

            const lumAt = (p: number) =>
              ((0.2126 * baseData[p] + 0.7152 * baseData[p + 1] + 0.0722 * baseData[p + 2]) /
                255) *
              (baseData[p + 3] / 255);

            const l0 = lumAt(p00) + fx * (lumAt(p10) - lumAt(p00));
            const l1 = lumAt(p01) + fx * (lumAt(p11) - lumAt(p01));
            cellLum = l0 + fy * (l1 - l0);
          }

          cellLum = (cellLum + scleraRevealBoost) * eyelidShadowMultiplier + catchlightSparkle;

          if (pre) {
            if (currentSettings.backgroundMode === 'auto_remove') {
              cellLum *= subjectAlpha;
            } else if (currentSettings.backgroundMode === 'dim') {
              cellLum *= 0.16 + 0.84 * subjectAlpha;
            }
          }

          lum[idx] = Math.max(0, Math.min(1, cellLum));
        }
      }

      // Step 2: Recompute 3x3 Sobel directional contours only within the localized eye-region bounding box
      for (let y = rowStart; y <= rowEnd; y++) {
        for (let x = colStart; x <= colEnd; x++) {
          const idx = y * cols + x;
          const tl = lum[(y - 1) * cols + (x - 1)];
          const tc = lum[(y - 1) * cols + x];
          const tr = lum[(y - 1) * cols + (x + 1)];
          const ml = lum[y * cols + (x - 1)];
          const mr = lum[y * cols + (x + 1)];
          const bl = lum[(y + 1) * cols + (x - 1)];
          const bc = lum[(y + 1) * cols + x];
          const br = lum[(y + 1) * cols + (x + 1)];

          const gx = -tl - 2 * ml - bl + tr + 2 * mr + br;
          const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;

          edgeMag[idx] = Math.min(1.0, Math.sqrt(gx * gx + gy * gy) * 1.35);
          edgeAngle[idx] = Math.atan2(gy, gx);
        }
      }
    },
    []
  );

  // Keep latest props in a ref so the persistent 60 FPS requestAnimationFrame loop never tears down on React re-renders
  const latestPropsRef = useRef({
    sourceMode,
    isPlaying,
    settings,
    imageSource,
    videoElement,
    cameraTracker,
    tiltTracker,
    isCameraTrackingActive,
    isTiltTrackingActive,
    cacheHighResPortraitSource,
    buildAnimatedAsciiBuffers,
    onStatsUpdate,
  });

  useEffect(() => {
    latestPropsRef.current = {
      sourceMode,
      isPlaying,
      settings,
      imageSource,
      videoElement,
      cameraTracker,
      tiltTracker,
      isCameraTrackingActive,
      isTiltTrackingActive,
      cacheHighResPortraitSource,
      buildAnimatedAsciiBuffers,
      onStatsUpdate,
    };
  });

  // Main persistent 60fps requestAnimationFrame rendering loop
  useEffect(() => {
    let animationFrameId: number;
    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    const renderLoop = (now: number) => {
      const {
        sourceMode: curSourceMode,
        isPlaying: curIsPlaying,
        settings: curSettings,
        imageSource: curImageSource,
        videoElement: curVideoElement,
        cameraTracker: curCameraTracker,
        tiltTracker: curTiltTracker,
        isCameraTrackingActive: curCameraActive,
        isTiltTrackingActive: curTiltActive,
        cacheHighResPortraitSource: curCacheSource,
        buildAnimatedAsciiBuffers: curBuildBuffers,
        onStatsUpdate: curOnStatsUpdate,
      } = latestPropsRef.current;

      const dt = Math.min(0.05, Math.max(0.001, (now - lastFrameTimeRef.current) * 0.001));
      lastFrameTimeRef.current = now;

      const speedMult = prefersReducedMotion ? 0.35 : curSettings.animationSpeed;
      if (curIsPlaying) {
        simTimeRef.current += dt * speedMult;
      }
      const t = simTimeRef.current;

      const canvas = canvasRef.current;
      if (!canvas) {
        animationFrameId = requestAnimationFrame(renderLoop);
        return;
      }

      const ctx = canvas.getContext('2d', { alpha: false });
      if (!ctx) {
        animationFrameId = requestAnimationFrame(renderLoop);
        return;
      }

      // Adaptive DPR & performance scaling for smooth 60 FPS on capable devices and graceful fallback on slower devices
      const isMobileViewport = window.innerWidth < 768;
      const dpr = Math.min(window.devicePixelRatio || 1, isMobileViewport ? 1.65 : 2.0);
      const rect = canvas.getBoundingClientRect();
      const targetW = Math.max(280, Math.floor(rect.width * dpr));
      const targetH = Math.max(280, Math.floor(rect.height * dpr));

      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const cellAspect = 0.58;
      const perfScale = perfScaleRef.current;
      const scaledCharH = Math.max(4.5, (curSettings.characterSize * dpr) / perfScale);
      const scaledCharW = scaledCharH * cellAspect;

      let cols = Math.max(54, Math.min(260, Math.floor(targetW / scaledCharW)));
      let rows = Math.max(40, Math.min(250, Math.floor(targetH / scaledCharH)));

      if (cols * rows > MAX_GRID_CELLS) {
        const scaleDown = Math.sqrt(MAX_GRID_CELLS / (cols * rows));
        cols = Math.floor(cols * scaleDown);
        rows = Math.floor(rows * scaleDown);
      }

      gridDimsRef.current = { cols, rows };

      // Determine active source dimensions (use framed 360x460 portrait dimensions when preprocessed portrait is active)
      let srcW = 600;
      let srcH = 800;

      if (
        (curSourceMode === 'webcam' || curSourceMode === 'video') &&
        curVideoElement &&
        curVideoElement.readyState >= 2
      ) {
        srcW = curVideoElement.videoWidth || 640;
        srcH = curVideoElement.videoHeight || 480;
        if (curIsPlaying) {
          curCacheSource(curVideoElement, curSourceMode === 'webcam', false);
        }
      } else if (curSourceMode === 'portrait' && preprocessedRef.current) {
        srcW = preprocessedRef.current.width;
        srcH = preprocessedRef.current.height;
      } else if (curImageSource) {
        if (
          curImageSource instanceof HTMLImageElement &&
          curImageSource.complete &&
          curImageSource.naturalWidth > 0
        ) {
          srcW = curImageSource.naturalWidth;
          srcH = curImageSource.naturalHeight;
        } else if (
          curImageSource instanceof HTMLCanvasElement &&
          curImageSource.width > 0 &&
          curImageSource.height > 0
        ) {
          srcW = curImageSource.width;
          srcH = curImageSource.height;
        }
      }

      // ============================================================================
      // Unified Gaze Controller (Input Priority: Touch/Mouse -> Camera -> Tilt -> Autonomous)
      // ============================================================================
      const pState = pointerStateRef.current;
      const idleOutput = autonomousGazeRef.current.update(
        t,
        curSettings.naturalBlinking && curIsPlaying,
        curSettings.idleAnimationEnabled && curIsPlaying
      );

      // Compute normalized gaze target from a screen coordinate relative to the portrait's eye line
      const screenPointToNormalizedGaze = (clientXInCanvas: number, clientYInCanvas: number) => {
        const box = mediaContainBoxRef.current;
        const lm = landmarksRef.current;
        const midEyeU = (lm.leftEye.x + lm.rightEye.x) * 0.5;
        const midEyeV = (lm.leftEye.y + lm.rightEye.y) * 0.5;

        // Eye center in canvas CSS pixel space
        const eyeCanvasX = (box.offsetX + midEyeU * box.drawW) * rect.width;
        const eyeCanvasY = (box.offsetY + midEyeV * box.drawH) * rect.height;

        const normDx = (clientXInCanvas - eyeCanvasX) / Math.max(120, rect.width * 0.36);
        const normDy = (clientYInCanvas - eyeCanvasY) / Math.max(120, rect.height * 0.32);

        return {
          x: Math.max(-1, Math.min(1, normDx * curSettings.eyeSensitivity)),
          y: Math.max(-1, Math.min(1, normDy * curSettings.eyeSensitivity)),
        };
      };

      let targetGazeX = 0;
      let targetGazeY = 0;
      let activeTrackingSource: ActiveTrackingSource = 'Natural idle mode';

      const touchRecentlyReleased = now - pState.lastTouchReleaseMs < 650;
      const mouseRecentlyMoved = pState.mouseActive && now - pState.lastMouseMoveMs < 3200;
      const camTarget = curCameraTracker.getViewerGazeTarget(now);

      if (!curSettings.eyeTrackingEnabled || curSettings.trackingMode === 'off') {
        targetGazeX = 0;
        targetGazeY = 0;
        activeTrackingSource = 'Tracking off';
      } else if (curSettings.trackingMode === 'touch') {
        if (pState.touchActive || touchRecentlyReleased) {
          const g = screenPointToNormalizedGaze(pState.touchX, pState.touchY);
          targetGazeX = g.x;
          targetGazeY = g.y;
          activeTrackingSource = 'Following touch';
        } else {
          targetGazeX = idleOutput.x;
          targetGazeY = idleOutput.y;
          activeTrackingSource = 'Natural idle mode';
        }
      } else if (curSettings.trackingMode === 'mouse') {
        if (pState.mouseActive) {
          const g = screenPointToNormalizedGaze(pState.mouseX, pState.mouseY);
          targetGazeX = g.x;
          targetGazeY = g.y;
          activeTrackingSource = 'Following cursor';
        } else {
          targetGazeX = idleOutput.x;
          targetGazeY = idleOutput.y;
          activeTrackingSource = 'Natural idle mode';
        }
      } else if (curSettings.trackingMode === 'camera') {
        if (curCameraActive && camTarget.detected) {
          targetGazeX = Math.max(-1, Math.min(1, camTarget.x * curSettings.eyeSensitivity));
          targetGazeY = Math.max(-1, Math.min(1, camTarget.y * curSettings.eyeSensitivity));
          activeTrackingSource = 'Following you';
        } else {
          targetGazeX = idleOutput.x;
          targetGazeY = idleOutput.y;
          activeTrackingSource = 'Natural idle mode';
        }
      } else if (curSettings.trackingMode === 'tilt') {
        if (curTiltActive && curTiltTracker.isAvailable()) {
          const tiltG = curTiltTracker.getTiltGaze();
          targetGazeX = Math.max(-1, Math.min(1, tiltG.x * curSettings.eyeSensitivity));
          targetGazeY = Math.max(-1, Math.min(1, tiltG.y * curSettings.eyeSensitivity));
          activeTrackingSource = 'Following phone movement';
        } else {
          targetGazeX = idleOutput.x;
          targetGazeY = idleOutput.y;
          activeTrackingSource = 'Natural idle mode';
        }
      } else if (curSettings.trackingMode === 'autonomous') {
        targetGazeX = idleOutput.x;
        targetGazeY = idleOutput.y;
        activeTrackingSource = 'Natural idle mode';
      } else {
        // AUTO mode priority:
        // 1. Active Finger Touch -> 2. Active Mouse Cursor -> 3. Front-Camera Face Tracking -> 4. Phone Tilt -> 5. Autonomous Living Mode
        if (pState.touchActive || touchRecentlyReleased) {
          const g = screenPointToNormalizedGaze(pState.touchX, pState.touchY);
          targetGazeX = g.x;
          targetGazeY = g.y;
          activeTrackingSource = 'Following touch';
        } else if (mouseRecentlyMoved && !isMobileViewport) {
          const g = screenPointToNormalizedGaze(pState.mouseX, pState.mouseY);
          targetGazeX = g.x;
          targetGazeY = g.y;
          activeTrackingSource = 'Following cursor';
        } else if (curCameraActive && camTarget.detected) {
          targetGazeX = Math.max(-1, Math.min(1, camTarget.x * curSettings.eyeSensitivity));
          targetGazeY = Math.max(-1, Math.min(1, camTarget.y * curSettings.eyeSensitivity));
          activeTrackingSource = 'Following you';
        } else if (curTiltActive && curTiltTracker.isAvailable()) {
          const tiltG = curTiltTracker.getTiltGaze();
          targetGazeX = Math.max(-1, Math.min(1, tiltG.x * curSettings.eyeSensitivity));
          targetGazeY = Math.max(-1, Math.min(1, tiltG.y * curSettings.eyeSensitivity));
          activeTrackingSource = 'Following phone movement';
        } else if (pState.mouseActive && !isMobileViewport) {
          const g = screenPointToNormalizedGaze(pState.mouseX, pState.mouseY);
          targetGazeX = g.x;
          targetGazeY = g.y;
          activeTrackingSource = 'Following cursor';
        } else {
          targetGazeX = idleOutput.x;
          targetGazeY = idleOutput.y;
          activeTrackingSource = 'Natural idle mode';
        }
      }

      // True frame-rate-independent exponential interpolation (1 - exp(-dt * rate)) for responsive, natural ocular pursuit
      const smoothingRate = 1.0 - Math.exp(-dt * 18.0);
      smoothedGazeRef.current.x += (targetGazeX - smoothedGazeRef.current.x) * smoothingRate;
      smoothedGazeRef.current.y += (targetGazeY - smoothedGazeRef.current.y) * smoothingRate;
      smoothedGazeRef.current.blink = idleOutput.blink;

      // Run cached Pre-ASCII Eye Deformation Layer + localized Sobel Edge Detection
      curBuildBuffers(
        cols,
        rows,
        smoothedGazeRef.current.x,
        smoothedGazeRef.current.y,
        smoothedGazeRef.current.blink,
        srcW,
        srcH,
        curSettings,
        curSourceMode
      );

      // Clear pure pitch-black background (#000000)
      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, targetW, targetH);

      const rampChars = GLYPH_RAMPS[curSettings.rampId].chars;
      const rampLen = rampChars.length;

      const cellW = targetW / cols;
      const cellH = targetH / rows;
      const fontSize = Math.max(4.2, Math.min(cellH * 0.98, cellW * 1.72));

      ctx.font = `500 ${fontSize.toFixed(1)}px "JetBrains Mono Variable", "JetBrains Mono", monospace`;
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'center';

      const animAmp = curIsPlaying && !prefersReducedMotion ? curSettings.animationIntensity : 0;

      // Subtle respiratory breathing + cinematic zoom
      const breathPhase =
        curSettings.breathingEnabled && curIsPlaying
          ? Math.sin(t * 1.42) * 0.55 + Math.sin(t * 0.71) * 0.3
          : 0;
      const breathZoom = breathPhase * animAmp * 0.012;
      const driftZoom =
        curSettings.cinematicZoomDrift && curIsPlaying && !prefersReducedMotion
          ? 0.035 * Math.sin(t * 0.3) + 0.015 * Math.cos(t * 0.17)
          : 0;
      const totalZoom = Math.max(0.55, curSettings.zoomLevel + driftZoom + breathZoom);

      // Very subtle head micro-posture coupled gently (~12%) to gaze direction so the portrait feels organically alive
      const headParallaxX = -smoothedGazeRef.current.x * 0.0045 * Math.min(1.2, animAmp + 0.3);
      const headParallaxY =
        -smoothedGazeRef.current.y * 0.0035 * Math.min(1.2, animAmp + 0.3) -
        breathPhase * animAmp * 0.005;

      const lumBuf = lumBufferRef.current;
      const prevLumBuf = prevLumBufferRef.current;
      const edgeMagBuf = edgeMagBufferRef.current;
      const edgeAngleBuf = edgeAngleBufferRef.current;
      const facePriorityBuf = facePriorityBufferRef.current;
      const subjectMaskBuf = subjectMaskBufferRef.current;
      const dispX = dispXRef.current;
      const dispY = dispYRef.current;
      const velX = velXRef.current;
      const velY = velYRef.current;

      const activePointerX = (pState.touchActive ? pState.touchX : pState.mouseX) * dpr;
      const activePointerY = (pState.touchActive ? pState.touchY : pState.mouseY) * dpr;
      const isPointerInteracting = pState.touchActive || pState.mouseActive;
      const mouseRadiusScaled = curSettings.mouseRadius * dpr;
      const mouseRadiusSq = mouseRadiusScaled * mouseRadiusScaled;
      const shockElapsed = now * 0.001 - pState.shockwaveTime;

      let activeGlyphCount = 0;

      const ALPHA_BUCKETS = 12;
      const bucketChars: string[][] = Array.from({ length: ALPHA_BUCKETS }, () => []);
      const bucketX: number[][] = Array.from({ length: ALPHA_BUCKETS }, () => []);
      const bucketY: number[][] = Array.from({ length: ALPHA_BUCKETS }, () => []);

      for (let row = 0; row < rows; row++) {
        const ny = row / rows;
        const basePy = (row + 0.5) * cellH;

        for (let col = 0; col < cols; col++) {
          const idx = row * cols + col;
          const nx = col / cols;
          const basePx = (col + 0.5) * cellW;

          let u = (nx - 0.5) / totalZoom + 0.5 + headParallaxX;
          let v = (ny - 0.5) / totalZoom + 0.5 + headParallaxY;

          // Subtle lower-third chest/shoulder breathing expansion
          if (curSettings.breathingEnabled && ny > 0.65 && animAmp > 0.01) {
            const chestWeight = (ny - 0.65) / 0.35;
            v += breathPhase * animAmp * 0.007 * chestWeight;
            u += (nx - 0.5) * breathPhase * animAmp * 0.006 * chestWeight;
          }

          if (u < 0 || u >= 1 || v < 0 || v >= 1) {
            dispX[idx] *= 0.85;
            dispY[idx] *= 0.85;
            continue;
          }

          const sampleX = Math.max(0, Math.min(cols - 1.001, u * cols));
          const sampleY = Math.max(0, Math.min(rows - 1.001, v * rows));
          const sx0 = Math.floor(sampleX);
          const sy0 = Math.floor(sampleY);
          const sx1 = Math.min(cols - 1, sx0 + 1);
          const sy1 = Math.min(rows - 1, sy0 + 1);
          const fx = sampleX - sx0;
          const fy = sampleY - sy0;

          const i00 = sy0 * cols + sx0;
          const i10 = sy0 * cols + sx1;
          const i01 = sy1 * cols + sx0;
          const i11 = sy1 * cols + sx1;

          const l0 = lumBuf[i00] + fx * (lumBuf[i10] - lumBuf[i00]);
          const l1 = lumBuf[i01] + fx * (lumBuf[i11] - lumBuf[i01]);
          const rawLum = l0 + fy * (l1 - l0);

          const eMag =
            (edgeMagBuf[i00] * (1 - fx) + edgeMagBuf[i10] * fx) * (1 - fy) +
            (edgeMagBuf[i01] * (1 - fx) + edgeMagBuf[i11] * fx) * fy;
          const eAngle = edgeAngleBuf[i00];
          const cellFacePriority =
            (facePriorityBuf[i00] * (1 - fx) + facePriorityBuf[i10] * fx) * (1 - fy) +
            (facePriorityBuf[i01] * (1 - fx) + facePriorityBuf[i11] * fx) * fy;
          const cellSubjectAlpha =
            (subjectMaskBuf[i00] * (1 - fx) + subjectMaskBuf[i10] * fx) * (1 - fy) +
            (subjectMaskBuf[i01] * (1 - fx) + subjectMaskBuf[i11] * fx) * fy;

          // Ensure pure black background areas in Auto Remove mode produce zero visible ASCII characters
          if (
            curSourceMode === 'portrait' &&
            preprocessedRef.current &&
            curSettings.backgroundMode === 'auto_remove' &&
            cellSubjectAlpha < 0.06
          ) {
            dispX[idx] *= 0.85;
            dispY[idx] *= 0.85;
            velX[idx] *= 0.8;
            velY[idx] *= 0.8;
            continue;
          }

          if ((curSourceMode === 'webcam' || curSourceMode === 'video') && curIsPlaying) {
            const deltaLum = rawLum - prevLumBuf[idx];
            prevLumBuf[idx] = rawLum;
            if (Math.abs(deltaLum) > 0.08) {
              velX[idx] += Math.cos(eAngle) * deltaLum * 1.8;
              velY[idx] += Math.sin(eAngle) * deltaLum * 1.8;
            }
          }

          // Enhance facial feature detail & tonal separation while keeping background areas clean
          const effectiveContrast = curSettings.contrast * (0.94 + cellFacePriority * 0.14);
          const effectiveEdgeBoost = curSettings.edgeSharpness * (0.22 + cellFacePriority * 0.16);

          let lum = Math.pow(Math.max(0, rawLum), curSettings.gamma);
          lum = (lum - 0.5) * effectiveContrast + 0.5 + curSettings.brightness;
          lum += eMag * effectiveEdgeBoost;

          const adaptiveBlackPoint =
            curSettings.blackPointThreshold * (1.12 - cellFacePriority * 0.28);

          if (lum <= adaptiveBlackPoint) {
            dispX[idx] *= 0.88;
            dispY[idx] *= 0.88;
            velX[idx] *= 0.8;
            velY[idx] *= 0.8;
            continue;
          }

          let normLum =
            (lum - adaptiveBlackPoint) /
            Math.max(0.01, 1.0 - adaptiveBlackPoint);
          normLum = Math.max(0, Math.min(1, normLum));

          const shimmerStability = 1.0 - cellFacePriority * 0.55;
          const shimmerWave =
            fastNoise2D(col * 0.16 + t * 1.3, row * 0.16 - t * 0.9) *
            0.042 *
            animAmp *
            shimmerStability;
          const animatedLum = Math.max(0.01, Math.min(0.999, normLum + shimmerWave));

          let vx = velX[idx];
          let vy = velY[idx];
          let dx = dispX[idx];
          let dy = dispY[idx];

          if (isPointerInteracting && curSettings.mouseForce > 0) {
            const mdx = basePx + dx - activePointerX;
            const mdy = basePy + dy - activePointerY;
            const distSq = mdx * mdx + mdy * mdy;
            if (distSq < mouseRadiusSq && distSq > 0.01) {
              const dist = Math.sqrt(distSq);
              const falloff = Math.pow(1.0 - dist / mouseRadiusScaled, 1.8);
              const push = falloff * curSettings.mouseForce * 1.45 * dpr;
              const nxDir = mdx / dist;
              const nyDir = mdy / dist;
              vx += nxDir * push + pState.mouseVx * falloff * 0.12;
              vy += nyDir * push + pState.mouseVy * falloff * 0.12;
            }
          }

          if (shockElapsed >= 0 && shockElapsed < 1.15) {
            const sdx = basePx - pState.shockwaveX * dpr;
            const sdy = basePy - pState.shockwaveY * dpr;
            const sDist = Math.sqrt(sdx * sdx + sdy * sdy);
            const waveRadius = shockElapsed * 480 * dpr;
            const ringDelta = Math.abs(sDist - waveRadius);
            const band = 52 * dpr;
            if (ringDelta < band && sDist > 1) {
              const ringPulse =
                (1.0 - ringDelta / band) * (1.0 - shockElapsed / 1.15) * 3.6 * dpr;
              vx += (sdx / sDist) * ringPulse;
              vy += (sdy / sDist) * ringPulse;
            }
          }

          const floatX = fastNoise2D(col * 0.08 + t * 0.5, row * 0.08) * animAmp * 0.95 * dpr;
          const floatY = fastNoise2D(col * 0.08, row * 0.08 + t * 0.5) * animAmp * 0.95 * dpr;

          const springK = 0.14;
          const damping = 0.81;
          vx = (vx - dx * springK) * damping;
          vy = (vy - dy * springK) * damping;
          dx += vx;
          dy += vy;

          velX[idx] = vx;
          velY[idx] = vy;
          dispX[idx] = dx;
          dispY[idx] = dy;

          let glyph = '';
          const dispSpeed = Math.abs(vx) + Math.abs(vy);

          if (dispSpeed > 2.2 * dpr) {
            const kineticPool = '.:+x*#01/;~';
            const kIdx = Math.floor((idx + now * 0.04) % kineticPool.length);
            glyph = kineticPool[kIdx];
          } else if (
            curSettings.edgeGlyphRouting &&
            eMag > 0.34 &&
            animatedLum > 0.14 &&
            animatedLum < 0.78
          ) {
            let tangent = eAngle + Math.PI * 0.5;
            while (tangent < 0) tangent += Math.PI;
            while (tangent >= Math.PI) tangent -= Math.PI;
            const deg = (tangent * 180) / Math.PI;

            if (deg < 22.5 || deg >= 157.5) {
              glyph = animatedLum > 0.45 ? '=' : '-';
            } else if (deg < 67.5) {
              glyph = '/';
            } else if (deg < 112.5) {
              glyph = animatedLum > 0.5 ? 'I' : '|';
            } else {
              glyph = '\\';
            }
          } else {
            const charIndex = Math.min(
              rampLen - 1,
              Math.max(1, Math.floor(animatedLum * (rampLen - 1)))
            );
            glyph = rampChars[charIndex];
          }

          if (glyph === ' ') continue;

          const alpha = Math.min(1.0, Math.max(0.08, Math.pow(animatedLum, 0.82) * 1.08));
          const bucketIdx = Math.min(
            ALPHA_BUCKETS - 1,
            Math.max(0, Math.floor(alpha * ALPHA_BUCKETS))
          );

          bucketChars[bucketIdx].push(glyph);
          bucketX[bucketIdx].push(basePx + dx + floatX);
          bucketY[bucketIdx].push(basePy + dy + floatY);
          activeGlyphCount++;
        }
      }

      for (let b = 0; b < ALPHA_BUCKETS; b++) {
        const chars = bucketChars[b];
        const count = chars.length;
        if (count === 0) continue;

        const alphaVal = ((b + 1) / ALPHA_BUCKETS).toFixed(2);
        ctx.fillStyle = `rgba(255, 255, 255, ${alphaVal})`;

        const xs = bucketX[b];
        const ys = bucketY[b];
        for (let i = 0; i < count; i++) {
          ctx.fillText(chars[i], xs[i], ys[i]);
        }
      }

      pState.mouseVx *= 0.85;
      pState.mouseVy *= 0.85;

      fpsTrackRef.current.frames++;
      if (now - fpsTrackRef.current.lastReport > 450) {
        const elapsed = (now - fpsTrackRef.current.lastReport) / 1000;
        const currentFps = Math.min(60, Math.round(fpsTrackRef.current.frames / elapsed));
        fpsTrackRef.current.fps = currentFps;
        fpsTrackRef.current.frames = 0;
        fpsTrackRef.current.lastReport = now;

        // Adaptive device performance scaling: gently step down grid density on slower hardware (< 42 FPS)
        if (currentFps < 42) {
          lowFpsStreakRef.current++;
          highFpsStreakRef.current = 0;
          if (lowFpsStreakRef.current >= 2 && perfScaleRef.current > 0.76) {
            perfScaleRef.current = Math.max(0.76, Number((perfScaleRef.current - 0.06).toFixed(2)));
            lowFpsStreakRef.current = 0;
          }
        } else if (currentFps >= 57) {
          highFpsStreakRef.current++;
          lowFpsStreakRef.current = 0;
          if (highFpsStreakRef.current >= 6 && perfScaleRef.current < 1.0) {
            perfScaleRef.current = Math.min(1.0, Number((perfScaleRef.current + 0.04).toFixed(2)));
            highFpsStreakRef.current = 0;
          }
        } else {
          lowFpsStreakRef.current = 0;
          highFpsStreakRef.current = 0;
        }

        if (curOnStatsUpdate) {
          curOnStatsUpdate({
            activeGlyphs: activeGlyphCount,
            gridSpec: `${cols} × ${rows}`,
            fps: currentFps,
            activeTrackingSource,
          });
        }
      }

      animationFrameId = requestAnimationFrame(renderLoop);
    };

    animationFrameId = requestAnimationFrame(renderLoop);
    return () => cancelAnimationFrame(animationFrameId);
  }, [canvasRef]);

  // Unified Pointer Events for Desktop Mouse, Single-Finger Mobile Touch Gaze, and Two-Finger Pinch-to-Zoom
  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.setPointerCapture?.(e.pointerId);

    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const pState = pointerStateRef.current;

    pState.activePointers.set(e.pointerId, { x, y });

    if (pState.activePointers.size === 2) {
      // Two-finger pinch-to-zoom gesture start: disable single-finger gaze tracking during pinch
      const pts = Array.from(pState.activePointers.values());
      pState.initialPinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      pState.initialPinchZoom = settings.zoomLevel;
      pState.touchActive = false;
      return;
    }

    if (e.pointerType === 'touch' || e.pointerType === 'pen') {
      pState.touchX = x;
      pState.touchY = y;
      pState.touchActive = true;
    } else {
      pState.mouseX = x;
      pState.mouseY = y;
      pState.mouseActive = true;
      pState.lastMouseMoveMs = performance.now();
      pState.shockwaveX = x;
      pState.shockwaveY = y;
      pState.shockwaveTime = performance.now() * 0.001;
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const pState = pointerStateRef.current;

    if (pState.activePointers.has(e.pointerId)) {
      pState.activePointers.set(e.pointerId, { x, y });
    }

    // Handle two-finger pinch-to-zoom smoothly
    if (pState.activePointers.size === 2 && pState.initialPinchDist && onZoomChange) {
      const pts = Array.from(pState.activePointers.values());
      const currentDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      if (pState.initialPinchDist > 12) {
        const scale = currentDist / pState.initialPinchDist;
        const nextZoom = Math.max(0.75, Math.min(1.85, pState.initialPinchZoom * scale));
        onZoomChange(Number(nextZoom.toFixed(2)));
      }
      return;
    }

    if (e.pointerType === 'touch' || e.pointerType === 'pen') {
      pState.touchX = x;
      pState.touchY = y;
      pState.touchActive = true;
    } else {
      if (pState.mouseActive) {
        pState.mouseVx = x - pState.mouseX;
        pState.mouseVy = y - pState.mouseY;
      }
      pState.mouseX = x;
      pState.mouseY = y;
      pState.mouseActive = true;
      pState.lastMouseMoveMs = performance.now();
    }
  };

  const handlePointerUpOrCancel = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pState = pointerStateRef.current;
    pState.activePointers.delete(e.pointerId);

    if (pState.activePointers.size < 2) {
      pState.initialPinchDist = null;
    }

    if (e.pointerType === 'touch' || e.pointerType === 'pen') {
      if (pState.activePointers.size === 0) {
        pState.touchActive = false;
        pState.lastTouchReleaseMs = performance.now();
      }
    }
  };

  return (
    <canvas
      ref={canvasRef}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUpOrCancel}
      onPointerCancel={handlePointerUpOrCancel}
      className="w-full h-full block bg-black cursor-crosshair select-none touch-none"
      aria-label="Living Portrait AI Interactive Eye-Tracking ASCII Canvas"
    />
  );
};
