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

export interface CameraDeviceInfo {
  deviceId: string;
  label: string;
  isFrontCandidate: boolean;
}

export class FrontCameraUnconfirmedError extends Error {
  public readonly availableCameras: CameraDeviceInfo[];
  constructor(message: string, availableCameras: CameraDeviceInfo[] = []) {
    super(message);
    this.name = 'FrontCameraUnconfirmedError';
    this.availableCameras = availableCameras;
  }
}

const REAR_CAMERA_LABEL_RE =
  /\b(back|rear|environment|world|telephoto|ultra\s*wide|macro|facing\s*back|camera2\s*0,\s*facing\s*back)\b/i;
const FRONT_CAMERA_LABEL_RE =
  /\b(front|user|selfie|facetime|facing\s*front|camera2\s*1,\s*facing\s*front|integrated|webcam|hd\s*camera|usb\s*camera)\b/i;

/**
 * Helper to verify whether an active MediaStreamTrack is a rear camera or confirmed front/user camera.
 */
export function inspectVideoTrackFacing(
  track: MediaStreamTrack,
  totalVideoDevices: number
): {
  isRear: boolean;
  isConfirmedFront: boolean;
  facingMode: string | undefined;
  deviceId: string | undefined;
  label: string;
} {
  const settings = typeof track.getSettings === 'function' ? track.getSettings() : {};
  const facingMode = settings.facingMode;
  const deviceId = settings.deviceId;
  const label = (track.label || '').trim();

  const isRearBySettings =
    facingMode === 'environment' || facingMode === 'left' || facingMode === 'right';
  const isRearByLabel = REAR_CAMERA_LABEL_RE.test(label) && !FRONT_CAMERA_LABEL_RE.test(label);
  const isRear = isRearBySettings || isRearByLabel;

  const isFrontBySettings = facingMode === 'user';
  const isFrontByLabel = FRONT_CAMERA_LABEL_RE.test(label) && !isRearByLabel;
  // On desktop/laptop systems with a single webcam, getSettings().facingMode is often undefined
  const isSingleDesktopWebcam =
    !isRear &&
    totalVideoDevices === 1 &&
    typeof window !== 'undefined' &&
    !/Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '');

  const isConfirmedFront =
    !isRear && (isFrontBySettings || isFrontByLabel || isSingleDesktopWebcam);

  return {
    isRear,
    isConfirmedFront,
    facingMode,
    deviceId,
    label,
  };
}

/**
 * Local Front-Camera Face Tracker.
 * Runs 100% locally on the user's device at an independent ~15 Hz cadence.
 * Never records, stores, or transmits any video frames.
 * Strictly prioritizes and verifies the front-facing selfie camera (640x480 @ up to 30 FPS)
 * and never silently falls back to a rear camera.
 */
export class LocalCameraFaceTracker {
  private stream: MediaStream | null = null;
  private videoEl: HTMLVideoElement | null = null;
  private detectCanvas: HTMLCanvasElement | null = null;
  private nativeDetector: any = null;
  private isRunning = false;
  private isStarting = false;
  private startSessionId = 0;
  private timerId: number | null = null;

  private faceDetected = false;
  private faceX = 0; // Normalized viewer offset (-1 left .. +1 right in viewer space)
  private faceY = 0; // Normalized viewer offset (-1 up .. +1 down in viewer space)
  private smoothedFaceX = 0;
  private smoothedFaceY = 0;
  private lastDetectedTimestamp = 0;

  // Primary tracked face centroid for multi-face stability
  private lockedCenterX = 0.5;
  private lockedCenterY = 0.5;

  private availableCameras: CameraDeviceInfo[] = [];
  private activeDeviceId: string | null = null;

  public getAvailableCameras(): CameraDeviceInfo[] {
    return this.availableCameras;
  }

  public getActiveDeviceId(): string | null {
    return this.activeDeviceId;
  }

  private async refreshAvailableCameras(): Promise<CameraDeviceInfo[]> {
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.enumerateDevices !== 'function') {
      return [];
    }
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = devices.filter((d) => d.kind === 'videoinput');
      this.availableCameras = videoInputs.map((d, idx) => {
        const rawLabel = (d.label || '').trim();
        const isRear = REAR_CAMERA_LABEL_RE.test(rawLabel) && !FRONT_CAMERA_LABEL_RE.test(rawLabel);
        const isFront =
          !isRear &&
          (FRONT_CAMERA_LABEL_RE.test(rawLabel) ||
            (videoInputs.length === 1 &&
              !/Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '')));
        return {
          deviceId: d.deviceId,
          label: rawLabel || `Camera ${idx + 1}`,
          isFrontCandidate: isFront,
        };
      });
      return this.availableCameras;
    } catch {
      return [];
    }
  }

  public async start(preferredDeviceId?: string): Promise<void> {
    if (this.isStarting) {
      return;
    }
    this.stop();
    this.isStarting = true;
    const sessionId = ++this.startSessionId;

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Camera access requires a supported browser and secure HTTPS context.');
      }

      const baseVideoDims: MediaTrackConstraints = {
        width: { ideal: 640, max: 1280 },
        height: { ideal: 480, max: 720 },
        frameRate: { ideal: 24, max: 30 },
      };

      let stream: MediaStream | null = null;

      if (preferredDeviceId) {
        // Explicit manual camera selection by the user
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            ...baseVideoDims,
            deviceId: { exact: preferredDeviceId },
          },
          audio: false,
        });
      } else {
        // Step 1: Request front-facing camera using facingMode: { ideal: "user" } at 640x480 @ up to 30 FPS
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            ...baseVideoDims,
            facingMode: { ideal: 'user' },
          },
          audio: false,
        });
      }

      // If stop() was called while awaiting getUserMedia, release immediately
      if (sessionId !== this.startSessionId) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }

      const cameras = await this.refreshAvailableCameras();
      let track = stream.getVideoTracks()[0];
      if (!track) {
        stream.getTracks().forEach((t) => t.stop());
        throw new Error('No video track available from camera.');
      }

      let inspection = inspectVideoTrackFacing(track, cameras.length);

      // Step 2: If the browser returned a rear camera or failed to confirm front camera when no manual deviceId was chosen,
      // immediately stop the unconfirmed stream and try exact front-camera constraints or a front-labeled deviceId.
      if (!preferredDeviceId && (inspection.isRear || !inspection.isConfirmedFront)) {
        stream.getTracks().forEach((t) => t.stop());
        stream = null;

        // Try 2A: exact facingMode: "user"
        try {
          const exactUserStream = await navigator.mediaDevices.getUserMedia({
            video: {
              ...baseVideoDims,
              facingMode: { exact: 'user' },
            },
            audio: false,
          });
          const exactTrack = exactUserStream.getVideoTracks()[0];
          if (exactTrack) {
            const exactInspection = inspectVideoTrackFacing(exactTrack, cameras.length);
            if (!exactInspection.isRear) {
              stream = exactUserStream;
              track = exactTrack;
              inspection = {
                ...exactInspection,
                isConfirmedFront: true,
              };
            } else {
              exactUserStream.getTracks().forEach((t) => t.stop());
            }
          }
        } catch {
          // Proceed to Try 2B (explicit front deviceId from enumerateDevices)
        }

        // Try 2B: Pick an explicitly front-labeled camera from enumerateDevices()
        if (!stream) {
          const frontCandidate = cameras.find((c) => c.isFrontCandidate && c.deviceId);
          if (frontCandidate) {
            try {
              const deviceStream = await navigator.mediaDevices.getUserMedia({
                video: {
                  ...baseVideoDims,
                  deviceId: { exact: frontCandidate.deviceId },
                },
                audio: false,
              });
              const devTrack = deviceStream.getVideoTracks()[0];
              if (devTrack) {
                const devInspection = inspectVideoTrackFacing(devTrack, cameras.length);
                if (!devInspection.isRear) {
                  stream = deviceStream;
                  track = devTrack;
                  inspection = {
                    ...devInspection,
                    isConfirmedFront: true,
                  };
                } else {
                  deviceStream.getTracks().forEach((t) => t.stop());
                }
              }
            } catch {
              // Fall through
            }
          }
        }
      }

      // Step 3: Never silently activate a rear camera!
      if (!stream || inspection.isRear || (!preferredDeviceId && !inspection.isConfirmedFront)) {
        if (stream) {
          stream.getTracks().forEach((t) => t.stop());
        }
        throw new FrontCameraUnconfirmedError(
          'Could not confirm the front-facing selfie camera on this device. Rear camera was blocked for your privacy. You can select a camera manually or use touch and cursor tracking.',
          this.availableCameras
        );
      }

      if (sessionId !== this.startSessionId) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }

      this.stream = stream;
      this.activeDeviceId = inspection.deviceId || preferredDeviceId || null;

      track.onended = () => {
        this.stop();
      };

      const video = document.createElement('video');
      video.srcObject = stream;
      video.muted = true;
      video.playsInline = true;
      await video.play();
      this.videoEl = video;

      const canvas = document.createElement('canvas');
      canvas.width = 120;
      canvas.height = 90;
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
    } finally {
      this.isStarting = false;
    }
  }

  public stop(): void {
    this.startSessionId++;
    this.isRunning = false;
    this.isStarting = false;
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
    this.activeDeviceId = null;
    this.faceDetected = false;
    this.faceX = 0;
    this.faceY = 0;
    this.smoothedFaceX = 0;
    this.smoothedFaceY = 0;
  }

  public isActive(): boolean {
    return this.isRunning && this.stream !== null;
  }

  public getViewerGazeTarget(nowMs: number): { detected: boolean; x: number; y: number } {
    // Grace period of 900ms before smoothly returning to autonomous idle
    const recentlySeen = this.faceDetected || nowMs - this.lastDetectedTimestamp < 900;
    return {
      detected: this.isRunning && recentlySeen,
      x: this.smoothedFaceX,
      y: this.smoothedFaceY,
    };
  }

  private scheduleNextDetection = (): void => {
    if (!this.isRunning) return;
    this.timerId = window.setTimeout(async () => {
      await this.detectFrame();
      this.scheduleNextDetection();
    }, 66); // Independent ~15 FPS face tracking loop decoupled from 60 FPS ASCII rendering
  };

  private updateMirroredCoordinates(rawCx: number, rawCy: number): void {
    // Front camera is mirrored: when viewer moves to their physical right (rawCx < 0.5 in raw sensor frame),
    // the portrait looks right (+X) directly toward the viewer.
    const mirroredX = Math.max(-1, Math.min(1, (0.5 - rawCx) * 2.5));
    const normalizedY = Math.max(-1, Math.min(1, (rawCy - 0.48) * 2.3));

    this.faceX = mirroredX;
    this.faceY = normalizedY;
    // Smooth viewer coordinates at the tracker stage to prevent sudden eye jumps
    this.smoothedFaceX += (this.faceX - this.smoothedFaceX) * 0.45;
    this.smoothedFaceY += (this.faceY - this.smoothedFaceY) * 0.45;
    this.faceDetected = true;
    this.lastDetectedTimestamp = performance.now();
  }

  private async detectFrame(): Promise<void> {
    if (!this.isRunning || !this.videoEl || this.videoEl.readyState < 2 || !this.detectCanvas) {
      return;
    }

    const vw = this.videoEl.videoWidth || 640;
    const vh = this.videoEl.videoHeight || 480;

    // Path A: Hardware-accelerated native FaceDetector API if available
    if (this.nativeDetector) {
      try {
        const faces = await this.nativeDetector.detect(this.videoEl);
        if (faces && faces.length > 0) {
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
          this.lockedCenterX = this.lockedCenterX * 0.45 + rawCx * 0.55;
          this.lockedCenterY = this.lockedCenterY * 0.45 + rawCy * 0.55;

          this.updateMirroredCoordinates(this.lockedCenterX, this.lockedCenterY);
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

        const Y = 0.299 * r + 0.587 * g + 0.114 * b;
        const Cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        const Cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;

        const isSkinChroma = Y > 35 && Cb >= 75 && Cb <= 132 && Cr >= 130 && Cr <= 178;
        if (isSkinChroma) {
          const nx = x / cw;
          const ny = y / ch;
          const proximity = Math.max(
            0.25,
            1.0 - Math.hypot(nx - this.lockedCenterX, ny - this.lockedCenterY)
          );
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
      this.lockedCenterX = this.lockedCenterX * 0.55 + rawCx * 0.45;
      this.lockedCenterY = this.lockedCenterY * 0.55 + rawCy * 0.45;

      this.updateMirroredCoordinates(this.lockedCenterX, this.lockedCenterY);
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
