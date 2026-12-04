/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { ActiveTrackingSource, TrackingMode } from './asciiEngine';

export interface GazeVector {
  /** Normalized horizontal gaze target (-1.0 = full left, 0 = center, +1.0 = full right) */
  x: number;
  /** Normalized vertical gaze target (-1.0 = full up, 0 = center, +1.0 = full down) */
  y: number;
  /** Current natural eyelid blink closure (0.0 = open, 1.0 = closed) */
  blink: number;
  /** Current active tracking source label */
  activeSource: ActiveTrackingSource;
}

/**
 * Natural Idle & Autonomous Living Behavior Generator.
 * Generates organic, non-repetitive fixation intervals, subtle saccades,
 * moments of direct eye contact, and natural randomized blinking.
 */
export class AutonomousGazeGenerator {
  private targetX = 0;
  private targetY = 0;
  private nextFixationTime = 0;
  private nextBlinkTime = 2.4;
  private blinkStartTime = -10;
  private blinkDuration = 0.16;
  private isDoubleBlink = false;

  public update(nowSeconds: number, blinkEnabled: boolean, idleEnabled: boolean): {
    x: number;
    y: number;
    blink: number;
  } {
    // 1. Natural randomized blinking (intervals between 2.6s and 6.4s, occasional double blink)
    let blink = 0;
    if (blinkEnabled) {
      if (nowSeconds >= this.nextBlinkTime) {
        this.blinkStartTime = nowSeconds;
        this.blinkDuration = 0.15 + Math.random() * 0.05;
        this.isDoubleBlink = Math.random() < 0.22;
        this.nextBlinkTime = nowSeconds + 2.8 + Math.random() * 3.8;
      }

      const elapsed = nowSeconds - this.blinkStartTime;
      if (elapsed >= 0 && elapsed <= this.blinkDuration) {
        const phase = elapsed / this.blinkDuration;
        // Fast close, slightly slower open
        blink = phase < 0.4 ? Math.sin((phase / 0.4) * (Math.PI * 0.5)) : Math.cos(((phase - 0.4) / 0.6) * (Math.PI * 0.5));
      } else if (
        this.isDoubleBlink &&
        elapsed > this.blinkDuration + 0.08 &&
        elapsed <= this.blinkDuration * 2 + 0.08
      ) {
        const phase = (elapsed - (this.blinkDuration + 0.08)) / this.blinkDuration;
        blink = Math.sin(phase * Math.PI);
      }
    }

    if (!idleEnabled) {
      return { x: 0, y: 0, blink };
    }

    // 2. Non-repetitive calm fixation schedule (direct eye contact ~55% of the time, thoughtful glances ~45%)
    if (nowSeconds >= this.nextFixationTime) {
      const roll = Math.random();
      if (roll < 0.55) {
        // Direct calm eye contact with micro-fixation offset
        this.targetX = (Math.random() - 0.5) * 0.12;
        this.targetY = (Math.random() - 0.5) * 0.08;
        this.nextFixationTime = nowSeconds + 2.4 + Math.random() * 3.2;
      } else if (roll < 0.82) {
        // Subtle horizontal or diagonal glance left/right
        const dir = Math.random() < 0.5 ? -1 : 1;
        this.targetX = dir * (0.28 + Math.random() * 0.38);
        this.targetY = (Math.random() - 0.45) * 0.22;
        this.nextFixationTime = nowSeconds + 1.4 + Math.random() * 2.1;
      } else {
        // Brief contemplative downward/upward glance
        this.targetX = (Math.random() - 0.5) * 0.25;
        this.targetY = (Math.random() - 0.35) * 0.32;
        this.nextFixationTime = nowSeconds + 1.3 + Math.random() * 1.8;
      }
    }

    return {
      x: this.targetX,
      y: this.targetY,
      blink,
    };
  }
}

/**
 * Local Front-Camera Face Tracker.
 * Runs 100% locally on the user's device at a throttled 12-15 Hz cadence.
 * Never records, stores, or transmits any video frames.
 * Uses native FaceDetector API when available, combined with an illumination-invariant
 * skin-chromaticity & symmetric facial-centroid tracker so it works reliably across all browsers.
 */
export class LocalCameraFaceTracker {
  private stream: MediaStream | null = null;
  private videoEl: HTMLVideoElement | null = null;
  private detectCanvas: HTMLCanvasElement | null = null;
  private nativeDetector: any = null;
  private isRunning = false;
  private timerId: number | null = null;

  private faceDetected = false;
  private faceX = 0; // Normalized viewer offset (-1 left .. +1 right in viewer space)
  private faceY = 0; // Normalized viewer offset (-1 up .. +1 down in viewer space)
  private lastDetectedTimestamp = 0;

  // Primary tracked face centroid for multi-face stability
  private lockedCenterX = 0.5;
  private lockedCenterY = 0.5;

  public async start(): Promise<void> {
    this.stop();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Camera access requires a supported browser and secure HTTPS context.');
    }

    // Request front-facing video only — never microphone
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: 'user',
        width: { ideal: 320 },
        height: { ideal: 240 },
      },
      audio: false,
    });

    this.stream = stream;
    const video = document.createElement('video');
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    await video.play();
    this.videoEl = video;

    const canvas = document.createElement('canvas');
    canvas.width = 96;
    canvas.height = 72;
    this.detectCanvas = canvas;

    if (typeof window !== 'undefined' && 'FaceDetector' in window) {
      try {
        const FaceDetectorCtor = (window as any).FaceDetector;
        this.nativeDetector = new FaceDetectorCtor({ fastMode: true, maxDetectedFaces: 3 });
      } catch {
        this.nativeDetector = null;
      }
    }

    this.isRunning = true;
    this.scheduleNextDetection();
  }

  public stop(): void {
    this.isRunning = false;
    if (this.timerId !== null) {
      window.clearTimeout(this.timerId);
      this.timerId = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }
    if (this.videoEl) {
      this.videoEl.pause();
      this.videoEl.srcObject = null;
      this.videoEl = null;
    }
    this.faceDetected = false;
    this.faceX = 0;
    this.faceY = 0;
  }

  public isActive(): boolean {
    return this.isRunning && this.stream !== null;
  }

  public getViewerGazeTarget(nowMs: number): { detected: boolean; x: number; y: number } {
    // Grace period of 900ms before smoothly returning to autonomous idle
    const recentlySeen = this.faceDetected || nowMs - this.lastDetectedTimestamp < 900;
    return {
      detected: this.isRunning && recentlySeen,
      x: this.faceX,
      y: this.faceY,
    };
  }

  private scheduleNextDetection = (): void => {
    if (!this.isRunning) return;
    this.timerId = window.setTimeout(async () => {
      await this.detectFrame();
      this.scheduleNextDetection();
    }, 75); // ~13 FPS detection cadence for mobile battery & CPU efficiency
  };

  private async detectFrame(): Promise<void> {
    if (!this.isRunning || !this.videoEl || this.videoEl.readyState < 2 || !this.detectCanvas) {
      return;
    }

    const vw = this.videoEl.videoWidth || 320;
    const vh = this.videoEl.videoHeight || 240;

    // Path A: Hardware-accelerated native FaceDetector API if available
    if (this.nativeDetector) {
      try {
        const faces = await this.nativeDetector.detect(this.videoEl);
        if (faces && faces.length > 0) {
          // Consistently track primary face closest to previous locked center and largest area
          let bestFace = faces[0].boundingBox;
          let bestScore = -1e9;
          for (const f of faces) {
            const box = f.boundingBox;
            const cx = (box.x + box.width * 0.5) / vw;
            const cy = (box.y + box.height * 0.5) / vh;
            const dist = Math.hypot(cx - this.lockedCenterX, cy - this.lockedCenterY);
            const area = (box.width * box.height) / (vw * vh);
            const score = area * 2.5 - dist;
            if (score > bestScore) {
              bestScore = score;
              bestFace = box;
            }
          }

          const rawCx = (bestFace.x + bestFace.width * 0.5) / vw;
          const rawCy = (bestFace.y + bestFace.height * 0.5) / vh;
          this.lockedCenterX = rawCx;
          this.lockedCenterY = rawCy;

          // Front camera is mirrored: when viewer moves to their right (left side of raw camera frame, rawCx < 0.5),
          // the portrait should look right (+X) toward the viewer.
          const mirroredX = (0.5 - rawCx) * 2.6;
          const normalizedY = (rawCy - 0.48) * 2.4;

          this.faceX = Math.max(-1, Math.min(1, mirroredX));
          this.faceY = Math.max(-1, Math.min(1, normalizedY));
          this.faceDetected = true;
          this.lastDetectedTimestamp = performance.now();
          return;
        }
      } catch {
        // Fall through to local YCbCr + facial contrast centroid tracker
      }
    }

    // Path B: Universal local YCbCr skin-tone & facial-feature centroid tracker (works on all desktop & mobile browsers)
    const cw = this.detectCanvas.width;
    const ch = this.detectCanvas.height;
    const ctx = this.detectCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    ctx.drawImage(this.videoEl, 0, 0, cw, ch);
    const img = ctx.getImageData(0, 0, cw, ch).data;

    let sumX = 0;
    let sumY = 0;
    let totalWeight = 0;
    let skinPixelCount = 0;

    for (let y = 4; y < ch - 4; y++) {
      for (let x = 4; x < cw - 4; x++) {
        const p = (y * cw + x) * 4;
        const r = img[p];
        const g = img[p + 1];
        const b = img[p + 2];

        // YCbCr chromaticity conversion for human face detection across diverse skin tones
        const Y = 0.299 * r + 0.587 * g + 0.114 * b;
        const Cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        const Cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;

        const isSkinChroma = Y > 35 && Cb >= 75 && Cb <= 132 && Cr >= 130 && Cr <= 178;
        if (isSkinChroma) {
          // Weight central region and proximity to locked face position
          const nx = x / cw;
          const ny = y / ch;
          const proximity = Math.max(0.25, 1.0 - Math.hypot(nx - this.lockedCenterX, ny - this.lockedCenterY));
          const w = proximity * (Y / 255);
          sumX += nx * w;
          sumY += ny * w;
          totalWeight += w;
          skinPixelCount++;
        }
      }
    }

    const minFacePixels = cw * ch * 0.025;
    if (skinPixelCount >= minFacePixels && totalWeight > 0) {
      const rawCx = sumX / totalWeight;
      const rawCy = sumY / totalWeight;
      this.lockedCenterX = this.lockedCenterX * 0.6 + rawCx * 0.4;
      this.lockedCenterY = this.lockedCenterY * 0.6 + rawCy * 0.4;

      // Mirror front camera X so portrait looks directly toward the viewer's physical position
      const mirroredX = (0.5 - this.lockedCenterX) * 2.8;
      const normalizedY = (this.lockedCenterY - 0.48) * 2.5;

      this.faceX = Math.max(-1, Math.min(1, mirroredX));
      this.faceY = Math.max(-1, Math.min(1, normalizedY));
      this.faceDetected = true;
      this.lastDetectedTimestamp = performance.now();
    } else {
      this.faceDetected = false;
    }
  }
}

/**
 * Device Orientation (Phone Tilt) Tracker with Neutral Calibration, Deadzone, and Orientation Correction.
 */
export class PhoneTiltTracker {
  private supported = false;
  private active = false;
  private hasReceivedData = false;
  private rawGamma = 0; // Left/Right tilt (-90..90)
  private rawBeta = 45; // Front/Back tilt (-180..180)
  private neutralGamma = 0;
  private neutralBeta = 45;
  private needsCalibration = true;

  public async requestPermissionAndStart(): Promise<boolean> {
    if (typeof window === 'undefined' || !('DeviceOrientationEvent' in window)) {
      this.supported = false;
      return false;
    }

    // iOS 13+ requires explicit DeviceOrientationEvent.requestPermission() on user gesture
    const DeviceOrientationCtor = window.DeviceOrientationEvent as any;
    if (typeof DeviceOrientationCtor?.requestPermission === 'function') {
      try {
        const state = await DeviceOrientationCtor.requestPermission();
        if (state !== 'granted') {
          return false;
        }
      } catch {
        return false;
      }
    }

    this.supported = true;
    if (!this.active) {
      window.addEventListener('deviceorientation', this.handleOrientation, { passive: true });
      this.active = true;
      this.needsCalibration = true;
    }
    return true;
  }

  public stop(): void {
    if (this.active && typeof window !== 'undefined') {
      window.removeEventListener('deviceorientation', this.handleOrientation);
      this.active = false;
    }
  }

  public calibrateNeutral(): void {
    this.neutralGamma = this.rawGamma;
    this.neutralBeta = this.rawBeta;
    this.needsCalibration = false;
  }

  public isAvailable(): boolean {
    return this.active && this.hasReceivedData;
  }

  public getTiltGaze(): { x: number; y: number } {
    if (!this.isAvailable()) return { x: 0, y: 0 };

    let dGamma = this.rawGamma - this.neutralGamma;
    let dBeta = this.rawBeta - this.neutralBeta;

    // Account for landscape screen orientation
    const angle =
      typeof window !== 'undefined' && window.screen?.orientation
        ? window.screen.orientation.angle
        : 0;
    if (angle === 90) {
      const tmp = dGamma;
      dGamma = -dBeta;
      dBeta = tmp;
    } else if (angle === -90 || angle === 270) {
      const tmp = dGamma;
      dGamma = dBeta;
      dBeta = -tmp;
    }

    // Small deadzone (1.8 degrees) to eliminate hand tremor jitter
    const deadzone = 1.8;
    const applyDeadzone = (val: number) =>
      Math.abs(val) < deadzone ? 0 : val - Math.sign(val) * deadzone;

    const cleanX = applyDeadzone(dGamma);
    const cleanY = applyDeadzone(dBeta);

    // Map +/- 22 degrees of phone tilt to full normalized [-1..+1] gaze range
    const maxTiltDeg = 22;
    return {
      x: Math.max(-1, Math.min(1, cleanX / maxTiltDeg)),
      y: Math.max(-1, Math.min(1, cleanY / maxTiltDeg)),
    };
  }

  private handleOrientation = (e: DeviceOrientationEvent): void => {
    if (e.gamma === null || e.beta === null) return;
    this.hasReceivedData = true;
    this.rawGamma = e.gamma;
    this.rawBeta = e.beta;

    if (this.needsCalibration) {
      this.neutralGamma = e.gamma;
      this.neutralBeta = e.beta;
      this.needsCalibration = false;
    }
  };
}
