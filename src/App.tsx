/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useRef, useEffect, useCallback } from 'react';
import {
  Camera,
  Upload,
  Film,
  Play,
  Pause,
  Maximize2,
  Minimize2,
  Sliders,
  RotateCcw,
  Eye,
  EyeOff,
  Download,
  RefreshCw,
  AlertCircle,
  ScanFace,
  Sparkles,
  Smartphone,
  MousePointer,
  Hand,
  X,
  ShieldCheck,
  Trash2,
  MessageSquare,
} from 'lucide-react';
import { AsciiPortraitCanvas } from './components/AsciiPortraitCanvas';
import { CameraPermissionModal } from './components/CameraPermissionModal';
import { PrivacyPolicyModal } from './components/PrivacyPolicyModal';
import { FeedbackModal } from './components/FeedbackModal';
import {
  ActiveTrackingSource,
  BackgroundMode,
  EngineSettings,
  GLYPH_RAMPS,
  GlyphRampId,
  SourceMode,
  TrackingMode,
  createProceduralFallbackPortrait,
} from './utils/asciiEngine';
import {
  CameraDeviceInfo,
  FrontCameraUnconfirmedError,
  LocalCameraFaceTracker,
  PhoneTiltTracker,
  inspectVideoTrackFacing,
} from './utils/gazeController';
import { validateAndDecodeImageFile, validateVideoFile } from './utils/securityConfig';
import portraitChiaroscuroUrl from './assets/images/studio_portrait_chiaroscuro_1796294056195.jpg';
import portraitSculpturalUrl from './assets/images/sculptural_portrait_profile_1796294059493.jpg';

interface SamplePortrait {
  id: string;
  label: string;
  src: string;
}

const SAMPLE_PORTRAITS: SamplePortrait[] = [
  {
    id: 'chiaroscuro_study',
    label: 'Portrait I',
    src: portraitChiaroscuroUrl,
  },
  {
    id: 'sculptural_study',
    label: 'Portrait II',
    src: portraitSculpturalUrl,
  },
];

const DEFAULT_SETTINGS: EngineSettings = {
  characterSize: 6.5,
  contrast: 1.55,
  brightness: 0.02,
  gamma: 0.92,
  edgeSharpness: 1.15,
  blackPointThreshold: 0.08,
  animationIntensity: 0.85,
  animationSpeed: 1.0,
  eyeTrackingEnabled: true,
  trackingMode: 'auto',
  eyeSensitivity: 1.15,
  eyeMovementRange: 1.1,
  naturalBlinking: true,
  breathingEnabled: true,
  idleAnimationEnabled: true,
  mouseRadius: 110,
  mouseForce: 0.55,
  zoomLevel: 1.0,
  cinematicZoomDrift: true,
  edgeGlyphRouting: true,
  rampId: 'editorial',
  autoEnhance: true,
  backgroundMode: 'auto_remove',
};

const BACKGROUND_MODES: { id: BackgroundMode; label: string }[] = [
  { id: 'auto_remove', label: 'Auto Remove' },
  { id: 'original', label: 'Original Background' },
  { id: 'dim', label: 'Dim Background' },
];

type MobileSheetType = 'upload' | 'tracking' | 'effects' | 'settings' | null;

export default function App() {
  const [sourceMode, setSourceMode] = useState<SourceMode>('portrait');
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [settings, setSettings] = useState<EngineSettings>(DEFAULT_SETTINGS);
  const [activeSampleId, setActiveSampleId] = useState<string>(SAMPLE_PORTRAITS[0].id);

  const [imageSource, setImageSource] = useState<HTMLImageElement | HTMLCanvasElement | null>(null);
  const [videoElement, setVideoElement] = useState<HTMLVideoElement | null>(null);

  // Desktop right sidebar vs Mobile bottom sheet drawers
  const [showDesktopSidebar, setShowDesktopSidebar] = useState<boolean>(true);
  const [desktopTab, setDesktopTab] = useState<'tracking' | 'appearance'>('tracking');
  const [activeMobileSheet, setActiveMobileSheet] = useState<MobileSheetType>(null);

  // Fullscreen & Presentation mode
  const [hideUI, setHideUI] = useState<boolean>(false);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);
  const [reconstructTrigger, setReconstructTrigger] = useState<number>(0);

  // Notifications, errors, Privacy Policy Modal & Feedback Modal
  const [statusNotice, setStatusNotice] = useState<string | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [isPrivacyModalOpen, setIsPrivacyModalOpen] = useState<boolean>(false);
  const [isFeedbackModalOpen, setIsFeedbackModalOpen] = useState<boolean>(false);
  const [isPreparingPortrait, setIsPreparingPortrait] = useState<boolean>(false);

  // Front-Camera Live Eye Tracking & Phone Tilt states
  const [isCameraModalOpen, setIsCameraModalOpen] = useState<boolean>(false);
  const [isRequestingCamera, setIsRequestingCamera] = useState<boolean>(false);
  const [cameraModalError, setCameraModalError] = useState<string | null>(null);
  const [isCameraTrackingActive, setIsCameraTrackingActive] = useState<boolean>(false);
  const [isTiltTrackingActive, setIsTiltTrackingActive] = useState<boolean>(false);
  const [availableCameras, setAvailableCameras] = useState<CameraDeviceInfo[]>([]);
  const [selectedCameraDeviceId, setSelectedCameraDeviceId] = useState<string>('');

  const [stats, setStats] = useState<{
    activeGlyphs: number;
    gridSpec: string;
    fps: number;
    activeTrackingSource: ActiveTrackingSource;
  }>({
    activeGlyphs: 22400,
    gridSpec: '180 × 125',
    fps: 60,
    activeTrackingSource: 'Natural idle mode',
  });

  // Persistent controller instances for local front-camera face tracking & device orientation tilt
  const cameraTrackerRef = useRef<LocalCameraFaceTracker>(new LocalCameraFaceTracker());
  const tiltTrackerRef = useRef<PhoneTiltTracker>(new PhoneTiltTracker());

  const stageContainerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hiddenVideoRef = useRef<HTMLVideoElement | null>(null);
  const webcamStreamRef = useRef<MediaStream | null>(null);
  const isStartingMirrorRef = useRef<boolean>(false);
  const activeVideoObjectUrlRef = useRef<string | null>(null);
  const photoInputRef = useRef<HTMLInputElement | null>(null);
  const videoInputRef = useRef<HTMLInputElement | null>(null);
  const noticeTimerRef = useRef<number | null>(null);
  const portraitLoadReqIdRef = useRef<number>(0);
  const sampleImageCacheRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const proceduralFallbackRef = useRef<HTMLCanvasElement | null>(null);

  // Touch drag state for swipe-to-dismiss mobile bottom sheet
  const sheetDragStartYRef = useRef<number | null>(null);

  // Prevent unnecessary App re-renders during pointer movement unless stats meaningfully change
  const handleStatsUpdate = useCallback(
    (next: {
      activeGlyphs: number;
      gridSpec: string;
      fps: number;
      activeTrackingSource: ActiveTrackingSource;
    }) => {
      setStats((prev) => {
        if (
          prev.activeTrackingSource === next.activeTrackingSource &&
          prev.gridSpec === next.gridSpec &&
          Math.abs(prev.fps - next.fps) <= 1 &&
          Math.abs(prev.activeGlyphs - next.activeGlyphs) < 150
        ) {
          return prev;
        }
        return next;
      });
    },
    []
  );

  const showBriefNotice = useCallback((msg: string) => {
    setStatusNotice(msg);
    if (noticeTimerRef.current !== null) {
      window.clearTimeout(noticeTimerRef.current);
    }
    noticeTimerRef.current = window.setTimeout(() => {
      setStatusNotice((prev) => (prev === msg ? null : prev));
      noticeTimerRef.current = null;
    }, 3400);
  }, []);

  // Stop live webcam ASCII mirror or uploaded video streams and revoke any active Blob URLs cleanly
  const stopMediaSourceStreams = useCallback(() => {
    isStartingMirrorRef.current = false;
    if (webcamStreamRef.current) {
      webcamStreamRef.current.getTracks().forEach((track) => track.stop());
      webcamStreamRef.current = null;
    }
    if (hiddenVideoRef.current) {
      hiddenVideoRef.current.pause();
      hiddenVideoRef.current.srcObject = null;
      hiddenVideoRef.current.removeAttribute('src');
      hiddenVideoRef.current.load();
    }
    if (activeVideoObjectUrlRef.current) {
      URL.revokeObjectURL(activeVideoObjectUrlRef.current);
      activeVideoObjectUrlRef.current = null;
    }
    setVideoElement(null);
  }, []);

  // Stop front-camera face tracking immediately and release all camera hardware tracks
  const handleDisableCameraTracking = useCallback(() => {
    cameraTrackerRef.current.stop();
    setIsCameraTrackingActive(false);
    setSettings((prev) => ({
      ...prev,
      trackingMode: prev.trackingMode === 'camera' ? 'auto' : prev.trackingMode,
    }));
    showBriefNotice('Camera access stopped.');
  }, [showBriefNotice]);

  // Load a still portrait photograph from a verified internal asset URL and atomically update activeSampleId + imageSource
  const loadPortraitFromAssetUrl = useCallback(
    (url: string, sampleId: string = SAMPLE_PORTRAITS[0].id) => {
      const reqId = ++portraitLoadReqIdRef.current;
      stopMediaSourceStreams();
      setStatusError(null);

      const cached = sampleImageCacheRef.current.get(url);
      if (cached && cached.complete && cached.naturalWidth > 0) {
        setActiveSampleId(sampleId);
        setImageSource(cached);
        setSourceMode('portrait');
        setIsPlaying(true);
        setReconstructTrigger((n) => n + 1);
        return;
      }

      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        sampleImageCacheRef.current.set(url, img);
        if (reqId !== portraitLoadReqIdRef.current) return;
        setActiveSampleId(sampleId);
        setImageSource(img);
        setSourceMode('portrait');
        setIsPlaying(true);
        setReconstructTrigger((n) => n + 1);
      };
      img.onerror = () => {
        if (reqId !== portraitLoadReqIdRef.current) return;
        if (!proceduralFallbackRef.current) {
          proceduralFallbackRef.current = createProceduralFallbackPortrait();
        }
        setActiveSampleId(sampleId);
        setImageSource(proceduralFallbackRef.current);
        setSourceMode('portrait');
        setIsPlaying(true);
        setReconstructTrigger((n) => n + 1);
      };
      img.src = url;
    },
    [stopMediaSourceStreams]
  );

  // Handle Portrait I / Portrait II selection without any page navigation, reload, or settings reset
  const handleSelectSamplePortrait = useCallback(
    (sample: SamplePortrait, e?: React.MouseEvent) => {
      if (e) {
        e.preventDefault();
        e.stopPropagation();
      }
      if (
        sourceMode === 'portrait' &&
        activeSampleId === sample.id &&
        imageSource !== null
      ) {
        return;
      }
      loadPortraitFromAssetUrl(sample.src, sample.id);
    },
    [sourceMode, activeSampleId, imageSource, loadPortraitFromAssetUrl]
  );

  // Stop all active camera usage (whether Live Eye Tracking or Live Camera Mirror)
  const handleStopAllCameras = useCallback(() => {
    if (isCameraTrackingActive) {
      cameraTrackerRef.current.stop();
      setIsCameraTrackingActive(false);
      setSettings((prev) => ({
        ...prev,
        trackingMode: prev.trackingMode === 'camera' ? 'auto' : prev.trackingMode,
      }));
    }
    if (sourceMode === 'webcam') {
      loadPortraitFromAssetUrl(SAMPLE_PORTRAITS[0].src, SAMPLE_PORTRAITS[0].id);
    }
    showBriefNotice('Camera stopped.');
  }, [isCameraTrackingActive, sourceMode, loadPortraitFromAssetUrl, showBriefNotice]);

  // Clear Portrait: safely release custom user photo/video, stop active cameras, and restore default sample portrait without ever blanking the UI
  const handleClearPortrait = useCallback(
    (e?: React.MouseEvent) => {
      if (e) {
        e.preventDefault();
        e.stopPropagation();
      }

      stopMediaSourceStreams();
      if (isCameraTrackingActive) {
        cameraTrackerRef.current.stop();
        setIsCameraTrackingActive(false);
        setSettings((prev) => ({
          ...prev,
          trackingMode: prev.trackingMode === 'camera' ? 'auto' : prev.trackingMode,
        }));
      }

      const defaultSample = SAMPLE_PORTRAITS[0];

      setStatusError(null);
      setIsPreparingPortrait(false);
      setHideUI(false);

      if (photoInputRef.current) photoInputRef.current.value = '';
      if (videoInputRef.current) videoInputRef.current.value = '';

      loadPortraitFromAssetUrl(defaultSample.src, defaultSample.id);

      setActiveMobileSheet(null);
      showBriefNotice('Portrait cleared. Restored default studio portrait.');
    },
    [stopMediaSourceStreams, isCameraTrackingActive, loadPortraitFromAssetUrl, showBriefNotice]
  );

  // Preload both built-in studio sample portraits on startup and clean up all hardware streams on unmount
  useEffect(() => {
    for (const sample of SAMPLE_PORTRAITS) {
      if (!sampleImageCacheRef.current.has(sample.src)) {
        const preloadImg = new Image();
        preloadImg.crossOrigin = 'anonymous';
        preloadImg.onload = () => {
          sampleImageCacheRef.current.set(sample.src, preloadImg);
        };
        preloadImg.src = sample.src;
      }
    }

    loadPortraitFromAssetUrl(SAMPLE_PORTRAITS[0].src, SAMPLE_PORTRAITS[0].id);
    const camTracker = cameraTrackerRef.current;
    const tiltTracker = tiltTrackerRef.current;
    return () => {
      if (noticeTimerRef.current !== null) {
        window.clearTimeout(noticeTimerRef.current);
      }
      stopMediaSourceStreams();
      camTracker.stop();
      tiltTracker.stop();
    };
  }, [loadPortraitFromAssetUrl, stopMediaSourceStreams]);

  // Release camera access when tab becomes hidden or user leaves the page
  useEffect(() => {
    const onVisibilityChange = () => {
      if (document.hidden) {
        if (isCameraTrackingActive) {
          cameraTrackerRef.current.stop();
          setIsCameraTrackingActive(false);
        }
        if (sourceMode === 'webcam') {
          loadPortraitFromAssetUrl(SAMPLE_PORTRAITS[0].src, SAMPLE_PORTRAITS[0].id);
        }
      }
    };
    const onPageHide = () => {
      cameraTrackerRef.current.stop();
      stopMediaSourceStreams();
    };
    document.addEventListener('visibilitychange', onVisibilityChange);
    window.addEventListener('pagehide', onPageHide);
    return () => {
      document.removeEventListener('visibilitychange', onVisibilityChange);
      window.removeEventListener('pagehide', onPageHide);
    };
  }, [isCameraTrackingActive, sourceMode, loadPortraitFromAssetUrl, stopMediaSourceStreams]);

  // Listen to browser fullscreen changes
  useEffect(() => {
    const onFullscreenChange = () => {
      const fs = Boolean(document.fullscreenElement);
      setIsFullscreen(fs);
      if (fs) {
        setHideUI(true);
        setActiveMobileSheet(null);
      }
    };
    document.addEventListener('fullscreenchange', onFullscreenChange);
    return () => document.removeEventListener('fullscreenchange', onFullscreenChange);
  }, []);

  // Open custom privacy-first permission dialog when user chooses Live Eye Tracking
  const handlePromptLiveEyeTracking = () => {
    setCameraModalError(null);
    setIsCameraModalOpen(true);
  };

  // Native browser getUserMedia request — triggered ONLY after user clicks "Enable Eye Tracking" in custom modal
  // Strictly prioritizes and verifies the front-facing selfie camera (640x480 @ up to 30 FPS)
  const handleConfirmEnableCameraTracking = async (overrideDeviceId?: string) => {
    setIsRequestingCamera(true);
    setCameraModalError(null);

    const targetDeviceId =
      typeof overrideDeviceId === 'string' && overrideDeviceId.length > 0
        ? overrideDeviceId
        : selectedCameraDeviceId || undefined;

    try {
      await cameraTrackerRef.current.start(targetDeviceId);
      const cams = cameraTrackerRef.current.getAvailableCameras();
      const activeId = cameraTrackerRef.current.getActiveDeviceId();
      if (cams.length > 0) {
        setAvailableCameras(cams);
      }
      if (activeId) {
        setSelectedCameraDeviceId(activeId);
      }

      setIsCameraTrackingActive(true);
      setSettings((prev) => ({
        ...prev,
        eyeTrackingEnabled: true,
        trackingMode: 'camera',
      }));
      setIsCameraModalOpen(false);
      showBriefNotice('Live Eye Tracking active — front camera following you.');
    } catch (err: unknown) {
      setIsCameraTrackingActive(false);
      const cams = cameraTrackerRef.current.getAvailableCameras();
      if (cams.length > 0) {
        setAvailableCameras(cams);
      }

      let friendlyMsg =
        'Camera tracking unavailable on this device or browser context. Continuing with touch, cursor, and autonomous mode.';

      if (err instanceof FrontCameraUnconfirmedError) {
        friendlyMsg = err.message;
        if (err.availableCameras.length > 0) {
          setAvailableCameras(err.availableCameras);
        }
      } else if (err instanceof Error) {
        const rawMsg = err.message.toLowerCase();
        if (rawMsg.includes('denied') || rawMsg.includes('permission') || rawMsg.includes('notallowed')) {
          friendlyMsg =
            'Camera permission was declined. Continuing with touch, mouse, and autonomous animation. You can retry anytime from Tracking settings.';
        } else if (rawMsg.includes('in use') || rawMsg.includes('notreadable')) {
          friendlyMsg =
            'Camera is currently in use by another application. Continuing with touch, cursor, and autonomous mode.';
        }
      }

      setCameraModalError(friendlyMsg);
      setStatusError(friendlyMsg);
      setIsCameraModalOpen(false);
      setSettings((prev) => ({
        ...prev,
        trackingMode: prev.trackingMode === 'camera' ? 'auto' : prev.trackingMode,
      }));
    } finally {
      setIsRequestingCamera(false);
    }
  };

  // Manual camera device selection when multiple cameras exist or automatic front-camera detection needs user choice
  const handleManualCameraSelect = async (deviceId: string) => {
    setSelectedCameraDeviceId(deviceId);
    if (!deviceId) return;
    await handleConfirmEnableCameraTracking(deviceId);
  };

  const handleDismissCameraModal = () => {
    setIsCameraModalOpen(false);
    setCameraModalError(null);
    if (!isCameraTrackingActive && settings.trackingMode === 'camera') {
      setSettings((prev) => ({ ...prev, trackingMode: 'auto' }));
    }
  };

  // Enable or calibrate Phone Tilt Tracking (with iOS permission gesture support)
  const handleEnableOrCalibrateTilt = async (selectTiltMode: boolean) => {
    const granted = await tiltTrackerRef.current.requestPermissionAndStart();
    if (granted) {
      tiltTrackerRef.current.calibrateNeutral();
      setIsTiltTrackingActive(true);
      if (selectTiltMode) {
        setSettings((prev) => ({
          ...prev,
          eyeTrackingEnabled: true,
          trackingMode: 'tilt',
        }));
      }
      showBriefNotice('Phone tilt sensor calibrated to current holding angle.');
    } else {
      setIsTiltTrackingActive(false);
      showBriefNotice('Motion sensors unavailable — using touch and autonomous gaze.');
      if (selectTiltMode) {
        setSettings((prev) => ({ ...prev, trackingMode: 'auto' }));
      }
    }
  };

  // Handle Tracking Mode selection
  const handleSelectTrackingMode = async (mode: TrackingMode) => {
    if (mode === 'camera') {
      if (isCameraTrackingActive) {
        setSettings((prev) => ({ ...prev, eyeTrackingEnabled: true, trackingMode: 'camera' }));
      } else {
        handlePromptLiveEyeTracking();
      }
      return;
    }

    if (mode === 'tilt') {
      await handleEnableOrCalibrateTilt(true);
      return;
    }

    if (mode === 'off') {
      if (isCameraTrackingActive) {
        handleDisableCameraTracking();
      }
      setSettings((prev) => ({ ...prev, eyeTrackingEnabled: false, trackingMode: 'off' }));
      return;
    }

    setSettings((prev) => ({
      ...prev,
      eyeTrackingEnabled: true,
      trackingMode: mode,
    }));
  };

  // Secure Local Photo Selection (validates size <= 20MB, magic bytes, decodes & downscales locally)
  const handlePhotoUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;

    setStatusError(null);
    const result = await validateAndDecodeImageFile(file);
    if (!result.ok) {
      setStatusError(result.error);
      return;
    }

    stopMediaSourceStreams();

    // Ensure Auto Enhance is enabled by default for newly selected photographs
    setSettings((prev) => ({
      ...prev,
      autoEnhance: true,
    }));
    setActiveSampleId('custom_photo');
    setImageSource(result.canvas);
    setSourceMode('portrait');
    setIsPlaying(true);
    setReconstructTrigger((n) => n + 1);
    setActiveMobileSheet(null);
    showBriefNotice('Portrait enhanced & isolated locally on your device.');
  };

  // Secure Local Video Selection (validates size <= 100MB, MP4/WebM magic bytes, and decoded dimensions)
  const handleVideoUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;

    setStatusError(null);
    const validation = await validateVideoFile(file);
    if (!validation.ok) {
      setStatusError(validation.error);
      return;
    }

    stopMediaSourceStreams();

    const vid = hiddenVideoRef.current;
    if (!vid) {
      URL.revokeObjectURL(validation.objectUrl);
      return;
    }

    activeVideoObjectUrlRef.current = validation.objectUrl;
    vid.srcObject = null;
    vid.src = validation.objectUrl;
    vid.loop = true;
    vid.muted = true;
    vid.playsInline = true;

    vid.onloadeddata = () => {
      if (vid.videoWidth > 4096 || vid.videoHeight > 4096) {
        stopMediaSourceStreams();
        setStatusError('Video resolution exceeds safe 4K (4096px) browser decoding limit.');
        return;
      }
      vid
        .play()
        .then(() => {
          setVideoElement(vid);
          setSourceMode('video');
          setActiveSampleId('custom_video');
          setIsPlaying(true);
          setReconstructTrigger((n) => n + 1);
          setActiveMobileSheet(null);
          showBriefNotice('Video loaded locally on your device.');
        })
        .catch(() => {
          setStatusError('Video playback was blocked by the browser.');
        });
    };

    vid.onerror = () => {
      stopMediaSourceStreams();
      setStatusError('Corrupted or unsupported video stream. Please choose a valid MP4 or WebM file.');
    };
  };

  // Handle Live Camera Mirror (replaces portrait with real-time local ASCII front-camera feed)
  const handleStartLiveAsciiMirror = async () => {
    if (isStartingMirrorRef.current) return;
    stopMediaSourceStreams();
    setStatusError(null);

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatusError('Live Camera requires a supported browser and secure HTTPS connection.');
      return;
    }

    isStartingMirrorRef.current = true;
    try {
      const baseDims: MediaTrackConstraints = {
        width: { ideal: 640, max: 1280 },
        height: { ideal: 480, max: 720 },
        frameRate: { ideal: 24, max: 30 },
      };

      const stream = await navigator.mediaDevices.getUserMedia({
        video: selectedCameraDeviceId
          ? { ...baseDims, deviceId: { exact: selectedCameraDeviceId } }
          : { ...baseDims, facingMode: { ideal: 'user' } },
        audio: false,
      });

      const devices =
        typeof navigator.mediaDevices.enumerateDevices === 'function'
          ? (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput')
          : [];
      const videoTrack = stream.getVideoTracks()[0];

      if (videoTrack) {
        const check = inspectVideoTrackFacing(videoTrack, devices.length);
        // Never silently activate a rear camera
        if (!selectedCameraDeviceId && check.isRear) {
          stream.getTracks().forEach((t) => t.stop());
          setStatusError(
            'Rear camera was blocked to prioritize front-facing selfie mode. Please select your front camera in Tracking settings or use touch/cursor interaction.'
          );
          return;
        }

        videoTrack.onended = () => {
          stopMediaSourceStreams();
          loadPortraitFromAssetUrl(SAMPLE_PORTRAITS[0].src, SAMPLE_PORTRAITS[0].id);
          showBriefNotice('Camera stream ended.');
        };
      }

      webcamStreamRef.current = stream;
      const vid = hiddenVideoRef.current;
      if (!vid) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }

      vid.srcObject = stream;
      vid.muted = true;
      vid.playsInline = true;
      await vid.play();

      setVideoElement(vid);
      setSourceMode('webcam');
      setActiveSampleId('live_camera');
      setIsPlaying(true);
      setReconstructTrigger((n) => n + 1);
      setActiveMobileSheet(null);
    } catch (err: unknown) {
      const rawMsg = err instanceof Error ? err.message : '';
      const friendly =
        rawMsg.toLowerCase().includes('denied') || rawMsg.toLowerCase().includes('permission')
          ? 'Camera permission denied. Continuing in local portrait mode.'
          : 'Front camera unavailable or already in use.';
      setStatusError(friendly);
    } finally {
      isStartingMirrorRef.current = false;
    }
  };

  const handleTogglePlayPause = () => {
    setIsPlaying((prev) => {
      const next = !prev;
      if ((sourceMode === 'video' || sourceMode === 'webcam') && hiddenVideoRef.current) {
        if (next) {
          hiddenVideoRef.current.play().catch(() => {});
        } else {
          hiddenVideoRef.current.pause();
        }
      }
      return next;
    });
  };

  // Fullscreen with viewport-filling presentation fallback on mobile browsers
  const handleToggleFullscreen = async () => {
    setActiveMobileSheet(null);
    try {
      if (!document.fullscreenElement && stageContainerRef.current?.requestFullscreen) {
        await stageContainerRef.current.requestFullscreen();
        setIsFullscreen(true);
        setHideUI(true);
      } else if (document.fullscreenElement && document.exitFullscreen) {
        await document.exitFullscreen();
        setIsFullscreen(false);
        setHideUI(false);
      } else {
        const nextFs = !hideUI;
        setIsFullscreen(nextFs);
        setHideUI(nextFs);
      }
    } catch {
      const nextFs = !hideUI;
      setIsFullscreen(nextFs);
      setHideUI(nextFs);
    }
  };

  const handleExitPresentationMode = async () => {
    setHideUI(false);
    setIsFullscreen(false);
    if (document.fullscreenElement && document.exitFullscreen) {
      try {
        await document.exitFullscreen();
      } catch {
        // ignore
      }
    }
  };

  const handleResetSettings = () => {
    setSettings(DEFAULT_SETTINGS);
    setReconstructTrigger((n) => n + 1);
    showBriefNotice('Settings reset to studio defaults.');
  };

  const handleExportPng = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement('a');
    link.download = `living-portrait-ascii-${Date.now()}.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
  };

  const updateSetting = <K extends keyof EngineSettings>(key: K, value: EngineSettings[K]) => {
    setSettings((prev) => ({ ...prev, [key]: value }));
  };

  // Swipe-down gesture to dismiss mobile bottom drawer
  const handleSheetTouchStart = (e: React.TouchEvent<HTMLDivElement>) => {
    sheetDragStartYRef.current = e.touches[0].clientY;
  };

  const handleSheetTouchEnd = (e: React.TouchEvent<HTMLDivElement>) => {
    if (sheetDragStartYRef.current === null) return;
    const deltaY = e.changedTouches[0].clientY - sheetDragStartYRef.current;
    if (deltaY > 55) {
      setActiveMobileSheet(null);
    }
    sheetDragStartYRef.current = null;
  };

  const isAnyCameraActive = isCameraTrackingActive || sourceMode === 'webcam';

  const TRACKING_MODES: { id: TrackingMode; label: string; icon: React.ReactNode }[] = [
    { id: 'auto', label: 'Auto', icon: <Sparkles className="w-3.5 h-3.5" /> },
    { id: 'mouse', label: 'Mouse', icon: <MousePointer className="w-3.5 h-3.5" /> },
    { id: 'touch', label: 'Touch', icon: <Hand className="w-3.5 h-3.5" /> },
    { id: 'tilt', label: 'Phone Tilt', icon: <Smartphone className="w-3.5 h-3.5" /> },
    { id: 'camera', label: 'Live Eye Tracking', icon: <ScanFace className="w-3.5 h-3.5" /> },
    { id: 'autonomous', label: 'Autonomous', icon: <Eye className="w-3.5 h-3.5" /> },
    { id: 'off', label: 'Off', icon: <EyeOff className="w-3.5 h-3.5" /> },
  ];

  return (
    <div
      ref={stageContainerRef}
      className="h-[100dvh] w-screen max-w-full bg-black text-zinc-100 flex flex-col overflow-hidden select-none relative"
    >
      {/* Hidden media elements with strict MIME accept filters */}
      <video ref={hiddenVideoRef} className="hidden" playsInline muted />
      <input
        ref={photoInputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        onChange={handlePhotoUpload}
        className="hidden"
      />
      <input
        ref={videoInputRef}
        type="file"
        accept="video/mp4,video/webm"
        onChange={handleVideoUpload}
        className="hidden"
      />

      {/* Custom Privacy-First Camera Permission Modal */}
      <CameraPermissionModal
        isOpen={isCameraModalOpen}
        isRequesting={isRequestingCamera}
        errorMessage={cameraModalError}
        onConfirmEnable={() => handleConfirmEnableCameraTracking()}
        onDismissWithoutCamera={handleDismissCameraModal}
      />

      {/* Minimal Privacy Policy Modal */}
      <PrivacyPolicyModal
        isOpen={isPrivacyModalOpen}
        onClose={() => setIsPrivacyModalOpen(false)}
      />

      {/* Dedicated Minimal Feedback Page / Modal */}
      <FeedbackModal
        isOpen={isFeedbackModalOpen}
        onClose={() => setIsFeedbackModalOpen(false)}
      />

      {/* =====================================================================
          TOP NAVIGATION BAR (Responsive Desktop & Compact Mobile Header)
          Non-overlapping flex-wrap layout keeps Portrait I & Portrait II always visible and clickable
          ===================================================================== */}
      {!hideUI && (
        <header className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 px-3.5 md:px-5 py-2.5 border-b border-zinc-900 bg-black/95 backdrop-blur-md z-30 shrink-0">
          {/* Left: Application Name & Dedicated Sample Portrait Switcher */}
          <div className="flex items-center gap-2.5 sm:gap-3 shrink-0 relative z-20">
            <button
              type="button"
              onClick={(e) => {
                e.preventDefault();
                setReconstructTrigger((n) => n + 1);
              }}
              className="text-sm font-semibold tracking-tight text-white whitespace-nowrap shrink-0 cursor-pointer"
            >
              Living Portrait AI
            </button>

            {/* Sample Portrait Switcher — Dedicated non-shrinking pill group, always visible & clickable on desktop and mobile */}
            <div
              role="group"
              aria-label="Sample portraits"
              className="flex items-center gap-1 p-0.5 bg-zinc-950 border border-zinc-800/90 rounded-lg text-xs shrink-0 relative z-20"
            >
              {SAMPLE_PORTRAITS.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  onClick={(e) => handleSelectSamplePortrait(sample, e)}
                  aria-pressed={sourceMode === 'portrait' && activeSampleId === sample.id}
                  className={`px-2.5 py-1 rounded-md font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    sourceMode === 'portrait' && activeSampleId === sample.id
                      ? 'bg-white text-black'
                      : 'text-zinc-400 hover:text-white'
                  }`}
                >
                  {sample.label}
                </button>
              ))}
            </div>

            {/* Visible Camera Active Indicator when camera is running */}
            {isAnyCameraActive && (
              <span className="hidden sm:inline-flex items-center px-2 py-0.5 rounded bg-zinc-900 border border-zinc-700 text-[11px] font-mono text-white whitespace-nowrap shrink-0">
                Camera active
              </span>
            )}
          </div>

          {/* Mobile Compact Quick Actions (Play/Pause & Stop Camera if active) */}
          <div className="flex md:hidden items-center gap-1.5 shrink-0">
            {isAnyCameraActive && (
              <button
                type="button"
                onClick={handleStopAllCameras}
                className="min-h-[36px] px-2.5 py-1 text-[11px] font-medium rounded-lg border border-zinc-700 bg-zinc-900 text-white whitespace-nowrap shrink-0 cursor-pointer"
              >
                Stop Camera
              </button>
            )}
            <button
              type="button"
              onClick={handleTogglePlayPause}
              aria-label={isPlaying ? 'Pause' : 'Play'}
              className="min-h-[36px] min-w-[36px] p-2 rounded-lg border border-zinc-800 bg-zinc-950 text-zinc-200 flex items-center justify-center cursor-pointer"
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            </button>
          </div>

          {/* Desktop Action Toolbar (Wraps cleanly without overlapping Sample Portrait Switcher) */}
          <div className="hidden md:flex flex-wrap items-center justify-end gap-1.5 lg:gap-2 relative z-10">
            <button
              type="button"
              onClick={() => photoInputRef.current?.click()}
              className={`px-2.5 lg:px-3 py-1.5 text-xs font-medium rounded border transition-colors flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer ${
                sourceMode === 'portrait' && activeSampleId === 'custom_photo'
                  ? 'bg-white text-black border-white'
                  : 'bg-zinc-950 text-zinc-200 border-zinc-800 hover:border-zinc-600 hover:text-white'
              }`}
            >
              <Upload className="w-3.5 h-3.5" />
              Choose Photo
            </button>

            <button
              type="button"
              onClick={() => videoInputRef.current?.click()}
              className={`px-2.5 lg:px-3 py-1.5 text-xs font-medium rounded border transition-colors flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer ${
                sourceMode === 'video'
                  ? 'bg-white text-black border-white'
                  : 'bg-zinc-950 text-zinc-200 border-zinc-800 hover:border-zinc-600 hover:text-white'
              }`}
            >
              <Film className="w-3.5 h-3.5" />
              Choose Video
            </button>

            <button
              type="button"
              onClick={
                isCameraTrackingActive ? handleDisableCameraTracking : handlePromptLiveEyeTracking
              }
              className={`px-2.5 lg:px-3 py-1.5 text-xs font-medium rounded border transition-colors flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer ${
                isCameraTrackingActive
                  ? 'bg-white text-black border-white'
                  : 'bg-zinc-950 text-zinc-200 border-zinc-800 hover:border-zinc-600 hover:text-white'
              }`}
            >
              <ScanFace className="w-3.5 h-3.5" />
              {isCameraTrackingActive ? 'Stop Camera' : 'Live Eye Tracking'}
            </button>

            <button
              type="button"
              onClick={
                sourceMode === 'webcam' ? handleStopAllCameras : handleStartLiveAsciiMirror
              }
              className={`px-2.5 lg:px-3 py-1.5 text-xs font-medium rounded border transition-colors flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer ${
                sourceMode === 'webcam'
                  ? 'bg-white text-black border-white'
                  : 'bg-zinc-950 text-zinc-200 border-zinc-800 hover:border-zinc-600 hover:text-white'
              }`}
            >
              <Camera className="w-3.5 h-3.5" />
              {sourceMode === 'webcam' ? 'Stop Camera' : 'Live Camera'}
            </button>

            <button
              type="button"
              onClick={handleTogglePlayPause}
              title={isPlaying ? 'Pause Animation' : 'Play Animation'}
              className="px-2.5 lg:px-3 py-1.5 text-xs font-medium rounded border border-zinc-800 bg-zinc-950 text-zinc-200 hover:border-zinc-600 hover:text-white transition-colors flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              {isPlaying ? 'Pause' : 'Play'}
            </button>

            <button
              type="button"
              onClick={handleToggleFullscreen}
              title={isFullscreen ? 'Exit Fullscreen' : 'Enter Fullscreen'}
              className="p-1.5 text-xs font-medium rounded border border-zinc-800 bg-zinc-950 text-zinc-200 hover:border-zinc-600 hover:text-white transition-colors shrink-0 cursor-pointer"
            >
              {isFullscreen ? (
                <Minimize2 className="w-3.5 h-3.5" />
              ) : (
                <Maximize2 className="w-3.5 h-3.5" />
              )}
            </button>

            <button
              type="button"
              onClick={() => setShowDesktopSidebar((prev) => !prev)}
              title="Toggle Studio Settings Panel"
              className={`px-2.5 lg:px-3 py-1.5 text-xs font-medium rounded border transition-colors flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer ${
                showDesktopSidebar
                  ? 'bg-white text-black border-white'
                  : 'bg-zinc-950 text-zinc-200 border-zinc-800 hover:border-zinc-600 hover:text-white'
              }`}
            >
              <Sliders className="w-3.5 h-3.5" />
              Settings
            </button>

            <button
              type="button"
              onClick={() => setHideUI(true)}
              title="Hide UI Controls"
              className="px-2.5 py-1.5 text-xs font-medium rounded border border-zinc-800 bg-zinc-950 text-zinc-300 hover:border-zinc-600 hover:text-white transition-colors flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <EyeOff className="w-3.5 h-3.5" />
              Hide UI
            </button>
          </div>
        </header>
      )}

      {/* =====================================================================
          MAIN WORKSPACE STAGE (100% Portrait Focus on Mobile, Sidebar on Desktop)
          ===================================================================== */}
      <main className="flex-1 flex relative overflow-hidden bg-black min-h-0">
        {/* Central ASCII Portrait Viewport + Non-Overlapping Bottom Stage Footer */}
        <div className="flex-1 h-full relative overflow-hidden bg-black flex flex-col min-w-0 min-h-0">
          <div className="flex-1 w-full relative overflow-hidden min-h-0">
            <AsciiPortraitCanvas
              sourceMode={sourceMode}
              activeSampleId={activeSampleId}
              isPlaying={isPlaying}
              settings={settings}
              imageSource={imageSource}
              videoElement={videoElement}
              cameraTracker={cameraTrackerRef.current}
              tiltTracker={tiltTrackerRef.current}
              isCameraTrackingActive={isCameraTrackingActive}
              isTiltTrackingActive={isTiltTrackingActive}
              reconstructTrigger={reconstructTrigger}
              onZoomChange={(newZoom) => updateSetting('zoomLevel', newZoom)}
              onProcessingStateChange={setIsPreparingPortrait}
              onStatsUpdate={handleStatsUpdate}
              canvasRef={canvasRef}
            />

            {/* Subtle Local AI Processing Indicator while preparing a newly selected portrait */}
            {isPreparingPortrait && !hideUI && (
              <div
                role="status"
                aria-live="polite"
                className="absolute top-12 left-1/2 -translate-x-1/2 z-30 bg-zinc-950/90 border border-zinc-800 text-zinc-200 px-3 py-1.5 rounded-lg text-[11px] font-mono flex items-center gap-2 shadow-lg pointer-events-none"
              >
                <RefreshCw className="w-3 h-3 animate-spin text-white" />
                <span>Preparing portrait locally…</span>
              </div>
            )}

            {/* Desktop Subtle Telemetry Caption */}
            {!hideUI && (
              <div className="hidden md:flex absolute top-3.5 left-5 z-20 pointer-events-none items-center gap-2 text-[11px] font-mono tabular-nums text-zinc-400">
                <span className="text-zinc-200">
                  {isAnyCameraActive ? 'Camera active' : stats.activeTrackingSource}
                </span>
                <span aria-hidden="true">·</span>
                <span>{stats.activeGlyphs.toLocaleString()} chars</span>
                <span aria-hidden="true">·</span>
                <span>{stats.gridSpec}</span>
                <span aria-hidden="true">·</span>
                <span>{stats.fps} FPS</span>
              </div>
            )}

            {/* Brief Confirmation Toast */}
            {statusNotice && !hideUI && (
              <div className="absolute top-3.5 left-1/2 -translate-x-1/2 z-30 bg-zinc-950/95 border border-zinc-800 text-zinc-200 px-3.5 py-2 rounded-lg text-xs font-mono shadow-lg animate-fadeIn whitespace-nowrap">
                {statusNotice}
              </div>
            )}

            {/* Friendly Validation / Camera Error Banner */}
            {statusError && !hideUI && (
              <div className="absolute top-12 left-4 right-4 md:left-5 md:right-auto max-w-md z-30 bg-zinc-950 border border-zinc-700 text-zinc-200 px-3.5 py-2.5 rounded-xl flex items-start gap-2.5 shadow-xl">
                <AlertCircle className="w-4 h-4 text-zinc-300 shrink-0 mt-0.5" />
                <div className="text-xs leading-relaxed">
                  <p className="text-zinc-300">{statusError}</p>
                </div>
                <button
                  type="button"
                  onClick={() => setStatusError(null)}
                  className="ml-auto text-xs text-zinc-400 hover:text-white cursor-pointer p-1"
                >
                  ✕
                </button>
              </div>
            )}

            {/* Subtle Floating Restore Controls Button in Fullscreen / Presentation Mode */}
            {hideUI && (
              <button
                type="button"
                onClick={handleExitPresentationMode}
                className="absolute top-4 right-4 z-40 min-h-[40px] px-3.5 py-2 text-xs font-medium rounded-xl border border-zinc-800/90 bg-black/75 backdrop-blur-md text-zinc-300 hover:text-white hover:border-zinc-600 transition-colors flex items-center gap-1.5 cursor-pointer"
              >
                <Eye className="w-3.5 h-3.5" />
                Restore Controls
              </button>
            )}
          </div>

          {/* Dedicated Non-Overlapping Website Footer Bar (Private by Design, Privacy Policy & Feedback) */}
          {!hideUI && (
            <footer
              aria-label="Site footer"
              className="shrink-0 border-t border-zinc-900 bg-black/95 px-3.5 md:px-5 py-1.5 z-20 flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[11px] text-zinc-400"
            >
              <button
                type="button"
                onClick={() => setIsPrivacyModalOpen(true)}
                title="Your photos stay on your device. No cloud uploads. No photo storage."
                className="inline-flex items-center gap-1.5 text-zinc-400 hover:text-zinc-200 transition-colors cursor-pointer"
              >
                <ShieldCheck className="w-3.5 h-3.5 text-zinc-300 shrink-0" />
                <span>Private by design — 100% local browser processing</span>
              </button>

              <div className="flex items-center gap-2.5">
                <button
                  type="button"
                  onClick={() => setIsPrivacyModalOpen(true)}
                  className="hover:text-zinc-200 transition-colors cursor-pointer"
                >
                  Privacy Policy
                </button>
                <span className="text-zinc-700" aria-hidden="true">
                  ·
                </span>
                <button
                  type="button"
                  onClick={() => setIsFeedbackModalOpen(true)}
                  className="hover:text-zinc-200 transition-colors cursor-pointer"
                >
                  Feedback
                </button>
              </div>
            </footer>
          )}
        </div>

        {/* =====================================================================
            DESKTOP RIGHT SIDEBAR (Only visible on >= 768px)
            ===================================================================== */}
        {!hideUI && showDesktopSidebar && (
          <aside className="hidden md:flex w-80 border-l border-zinc-900 bg-zinc-950/95 p-5 flex-col gap-4 overflow-y-auto shrink-0 z-20">
            {/* Local Privacy Assurance Block near Media Controls */}
            <div className="p-3 rounded-xl bg-zinc-900/50 border border-zinc-800/80 flex flex-col gap-1.5">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-1.5 text-xs font-medium text-white">
                  <ShieldCheck className="w-3.5 h-3.5 text-zinc-200 shrink-0" />
                  <span>Private by design</span>
                </div>
                <span className="text-[10px] font-mono text-zinc-500">JPG, PNG, WEBP · ≤20 MB</span>
              </div>
              <p className="text-[11px] text-zinc-400 leading-relaxed">
                Your photos stay on your device. No cloud uploads. No photo storage.
              </p>
            </div>

            {/* Segmented Tab Switcher: Eye Tracking vs Portrait Appearance */}
            <div className="grid grid-cols-2 gap-1 p-1 bg-zinc-900 rounded-lg border border-zinc-800">
              <button
                onClick={() => setDesktopTab('tracking')}
                className={`py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                  desktopTab === 'tracking'
                    ? 'bg-white text-black'
                    : 'text-zinc-400 hover:text-white'
                }`}
              >
                Eye Tracking
              </button>
              <button
                onClick={() => setDesktopTab('appearance')}
                className={`py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                  desktopTab === 'appearance'
                    ? 'bg-white text-black'
                    : 'text-zinc-400 hover:text-white'
                }`}
              >
                ASCII & Optics
              </button>
            </div>

            {desktopTab === 'tracking' ? (
              <div className="flex flex-col gap-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-white">Intelligent Gaze Engine</span>
                  <span className="text-[11px] font-mono text-zinc-400">
                    {isAnyCameraActive ? 'Camera active' : stats.activeTrackingSource}
                  </span>
                </div>

                {/* Master Eye Tracking On/Off */}
                <div className="flex items-center justify-between text-xs">
                  <span className="text-zinc-300">Eye Tracking</span>
                  <button
                    onClick={() =>
                      updateSetting('eyeTrackingEnabled', !settings.eyeTrackingEnabled)
                    }
                    className={`px-3 py-1 rounded border font-mono text-[11px] cursor-pointer transition-colors ${
                      settings.eyeTrackingEnabled
                        ? 'bg-white text-black border-white'
                        : 'bg-black text-zinc-400 border-zinc-800'
                    }`}
                  >
                    {settings.eyeTrackingEnabled ? 'On' : 'Off'}
                  </button>
                </div>

                {/* Tracking Mode Selector */}
                <div className="flex flex-col gap-1.5">
                  <span className="text-xs text-zinc-400">Tracking Mode</span>
                  <div className="grid grid-cols-2 gap-1.5">
                    {TRACKING_MODES.map((m) => (
                      <button
                        key={m.id}
                        onClick={() => handleSelectTrackingMode(m.id)}
                        className={`px-2.5 py-2 text-xs font-medium rounded-lg border flex items-center gap-1.5 truncate cursor-pointer transition-colors ${
                          settings.trackingMode === m.id
                            ? 'bg-white text-black border-white'
                            : 'bg-black text-zinc-300 border-zinc-800 hover:border-zinc-700'
                        }`}
                      >
                        {m.icon}
                        <span className="truncate">{m.label}</span>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Gaze Sensitivity */}
                <div className="flex flex-col gap-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-zinc-400">Gaze Sensitivity</span>
                    <span className="font-mono tabular-nums text-white">
                      {Math.round(settings.eyeSensitivity * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.4}
                    max={2.0}
                    step={0.05}
                    value={settings.eyeSensitivity}
                    onChange={(e) => updateSetting('eyeSensitivity', Number(e.target.value))}
                  />
                </div>

                {/* Eye Movement Range */}
                <div className="flex flex-col gap-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-zinc-400">Eye Movement Range</span>
                    <span className="font-mono tabular-nums text-white">
                      {Math.round(settings.eyeMovementRange * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.4}
                    max={1.7}
                    step={0.05}
                    value={settings.eyeMovementRange}
                    onChange={(e) => updateSetting('eyeMovementRange', Number(e.target.value))}
                  />
                </div>

                {/* Natural Blinking, Breathing & Idle Animation Toggles */}
                <div className="flex flex-col gap-2.5 pt-2 border-t border-zinc-900">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-zinc-400">Natural Blinking</span>
                    <button
                      onClick={() => updateSetting('naturalBlinking', !settings.naturalBlinking)}
                      className={`px-2.5 py-1 rounded border font-mono text-[11px] cursor-pointer transition-colors ${
                        settings.naturalBlinking
                          ? 'bg-white text-black border-white'
                          : 'bg-black text-zinc-400 border-zinc-800'
                      }`}
                    >
                      {settings.naturalBlinking ? 'On' : 'Off'}
                    </button>
                  </div>

                  <div className="flex items-center justify-between text-xs">
                    <span className="text-zinc-400">Breathing Animation</span>
                    <button
                      onClick={() => updateSetting('breathingEnabled', !settings.breathingEnabled)}
                      className={`px-2.5 py-1 rounded border font-mono text-[11px] cursor-pointer transition-colors ${
                        settings.breathingEnabled
                          ? 'bg-white text-black border-white'
                          : 'bg-black text-zinc-400 border-zinc-800'
                      }`}
                    >
                      {settings.breathingEnabled ? 'On' : 'Off'}
                    </button>
                  </div>

                  <div className="flex items-center justify-between text-xs">
                    <span className="text-zinc-400">Autonomous Idle Gaze</span>
                    <button
                      onClick={() =>
                        updateSetting('idleAnimationEnabled', !settings.idleAnimationEnabled)
                      }
                      className={`px-2.5 py-1 rounded border font-mono text-[11px] cursor-pointer transition-colors ${
                        settings.idleAnimationEnabled
                          ? 'bg-white text-black border-white'
                          : 'bg-black text-zinc-400 border-zinc-800'
                      }`}
                    >
                      {settings.idleAnimationEnabled ? 'On' : 'Off'}
                    </button>
                  </div>
                </div>

                {/* Camera Tracking & Phone Tilt Calibration Actions */}
                <div className="flex flex-col gap-2 pt-2 border-t border-zinc-900">
                  {isCameraTrackingActive ? (
                    <button
                      type="button"
                      onClick={handleDisableCameraTracking}
                      className="w-full py-2 px-3 text-xs font-medium text-white bg-zinc-900 hover:bg-zinc-800 border border-zinc-700 rounded-lg transition-colors flex items-center justify-center gap-1.5 cursor-pointer"
                    >
                      <EyeOff className="w-3.5 h-3.5" />
                      Stop Camera
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={handlePromptLiveEyeTracking}
                      className="w-full py-2 px-3 text-xs font-medium text-black bg-white hover:bg-zinc-200 rounded-lg transition-colors flex items-center justify-center gap-1.5 cursor-pointer"
                    >
                      <ScanFace className="w-3.5 h-3.5" />
                      Enable Camera Tracking
                    </button>
                  )}

                  {availableCameras.length > 1 && (
                    <div className="flex flex-col gap-1 pt-1">
                      <label htmlFor="desktop-camera-select" className="text-[11px] text-zinc-400">
                        Camera Source (Front Selfie Preferred)
                      </label>
                      <select
                        id="desktop-camera-select"
                        value={selectedCameraDeviceId}
                        onChange={(e) => handleManualCameraSelect(e.target.value)}
                        className="w-full px-2.5 py-1.5 text-xs bg-black text-zinc-200 border border-zinc-800 rounded-lg focus:outline-none focus:border-zinc-600"
                      >
                        <option value="">Auto Front Camera (Selfie)</option>
                        {availableCameras.map((cam) => (
                          <option key={cam.deviceId} value={cam.deviceId}>
                            {cam.label}
                            {cam.isFrontCandidate ? ' (Front)' : ''}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}

                  <button
                    type="button"
                    onClick={() => handleEnableOrCalibrateTilt(false)}
                    className="w-full py-2 px-3 text-xs font-medium text-zinc-300 bg-zinc-950 hover:text-white border border-zinc-800 rounded-lg transition-colors flex items-center justify-center gap-1.5 cursor-pointer"
                  >
                    <Smartphone className="w-3.5 h-3.5" />
                    Calibrate Phone Tilt
                  </button>
                </div>
              </div>
            ) : (
              <div className="flex flex-col gap-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-white">Portrait Optics</span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setReconstructTrigger((n) => n + 1)}
                      className="text-[11px] text-zinc-400 hover:text-white flex items-center gap-1 cursor-pointer"
                    >
                      <RefreshCw className="w-3 h-3" />
                      Reconstruct
                    </button>
                    <span className="text-zinc-700">·</span>
                    <button
                      type="button"
                      onClick={handleResetSettings}
                      className="text-[11px] text-zinc-400 hover:text-white flex items-center gap-1 cursor-pointer"
                    >
                      <RotateCcw className="w-3 h-3" />
                      Reset
                    </button>
                  </div>
                </div>

                {/* Auto Enhance & Background Mode Controls */}
                <div className="p-3 rounded-xl bg-zinc-900/45 border border-zinc-800/80 flex flex-col gap-3">
                  <div className="flex items-center justify-between text-xs">
                    <div className="flex flex-col">
                      <span className="text-zinc-200 font-medium">Auto Enhance</span>
                      <span className="text-[10px] text-zinc-500">
                        Adaptive local facial lighting & detail
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => updateSetting('autoEnhance', !settings.autoEnhance)}
                      className={`px-3 py-1 rounded border font-mono text-[11px] cursor-pointer transition-colors ${
                        settings.autoEnhance
                          ? 'bg-white text-black border-white'
                          : 'bg-black text-zinc-400 border-zinc-800'
                      }`}
                    >
                      {settings.autoEnhance ? 'On' : 'Off'}
                    </button>
                  </div>

                  <div className="flex flex-col gap-1.5">
                    <span className="text-xs text-zinc-400">Background Mode</span>
                    <div className="grid grid-cols-1 gap-1">
                      {BACKGROUND_MODES.map((bm) => (
                        <button
                          key={bm.id}
                          type="button"
                          onClick={() => updateSetting('backgroundMode', bm.id)}
                          className={`px-2.5 py-1.5 text-xs font-medium rounded-lg border text-left transition-colors cursor-pointer flex items-center justify-between ${
                            settings.backgroundMode === bm.id
                              ? 'bg-white text-black border-white'
                              : 'bg-black text-zinc-300 border-zinc-800 hover:border-zinc-700'
                          }`}
                        >
                          <span>{bm.label}</span>
                          {bm.id === 'auto_remove' && (
                            <span
                              className={`text-[10px] font-mono ${
                                settings.backgroundMode === bm.id ? 'text-zinc-700' : 'text-zinc-500'
                              }`}
                            >
                              Default
                            </span>
                          )}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Character Detail (Size) */}
                <div className="flex flex-col gap-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-zinc-400">Character Detail</span>
                    <span className="font-mono tabular-nums text-white">
                      {settings.characterSize.toFixed(1)} px
                    </span>
                  </div>
                  <input
                    type="range"
                    min={4.5}
                    max={13.0}
                    step={0.5}
                    value={settings.characterSize}
                    onChange={(e) => updateSetting('characterSize', Number(e.target.value))}
                  />
                </div>

                {/* Brightness */}
                <div className="flex flex-col gap-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-zinc-400">Brightness</span>
                    <span className="font-mono tabular-nums text-white">
                      {settings.brightness >= 0
                        ? `+${Math.round(settings.brightness * 100)}`
                        : Math.round(settings.brightness * 100)}
                      %
                    </span>
                  </div>
                  <input
                    type="range"
                    min={-0.3}
                    max={0.35}
                    step={0.01}
                    value={settings.brightness}
                    onChange={(e) => updateSetting('brightness', Number(e.target.value))}
                  />
                </div>

                {/* Contrast */}
                <div className="flex flex-col gap-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-zinc-400">Contrast</span>
                    <span className="font-mono tabular-nums text-white">
                      {settings.contrast.toFixed(2)}×
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.85}
                    max={2.45}
                    step={0.05}
                    value={settings.contrast}
                    onChange={(e) => updateSetting('contrast', Number(e.target.value))}
                  />
                </div>

                {/* Motion Intensity */}
                <div className="flex flex-col gap-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-zinc-400">Motion Intensity</span>
                    <span className="font-mono tabular-nums text-white">
                      {Math.round(settings.animationIntensity * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1.6}
                    step={0.05}
                    value={settings.animationIntensity}
                    onChange={(e) => updateSetting('animationIntensity', Number(e.target.value))}
                  />
                </div>

                {/* Animation Speed */}
                <div className="flex flex-col gap-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-zinc-400">Animation Speed</span>
                    <span className="font-mono tabular-nums text-white">
                      {settings.animationSpeed.toFixed(1)}×
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.4}
                    max={2.0}
                    step={0.1}
                    value={settings.animationSpeed}
                    onChange={(e) => updateSetting('animationSpeed', Number(e.target.value))}
                  />
                </div>

                {/* Zoom */}
                <div className="flex flex-col gap-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-zinc-400">Zoom</span>
                    <span className="font-mono tabular-nums text-white">
                      {Math.round(settings.zoomLevel * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.75}
                    max={1.85}
                    step={0.02}
                    value={settings.zoomLevel}
                    onChange={(e) => updateSetting('zoomLevel', Number(e.target.value))}
                  />
                </div>

                {/* Optional Particle Repulsion */}
                <div className="flex flex-col gap-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-zinc-400">Character Displacement</span>
                    <span className="font-mono tabular-nums text-white">
                      {Math.round(settings.mouseForce * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={2.0}
                    step={0.05}
                    value={settings.mouseForce}
                    onChange={(e) => updateSetting('mouseForce', Number(e.target.value))}
                  />
                </div>

                {/* Character Palette */}
                <div className="flex flex-col gap-1.5">
                  <span className="text-xs text-zinc-400">Character Palette</span>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(Object.keys(GLYPH_RAMPS) as GlyphRampId[]).map((rampKey) => (
                      <button
                        key={rampKey}
                        type="button"
                        onClick={() => updateSetting('rampId', rampKey)}
                        className={`px-2.5 py-1.5 text-xs font-medium rounded border text-left truncate cursor-pointer transition-colors ${
                          settings.rampId === rampKey
                            ? 'bg-white text-black border-white'
                            : 'bg-black text-zinc-400 border-zinc-800 hover:border-zinc-700'
                        }`}
                      >
                        {GLYPH_RAMPS[rampKey].name}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {/* Bottom Actions: Clear Portrait, Export PNG & Privacy Policy Link */}
            <div className="mt-auto pt-3 border-t border-zinc-900 flex flex-col gap-2">
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={handleClearPortrait}
                  title="Release selected media and restore sample portrait"
                  className="py-2 px-2.5 text-xs font-medium text-zinc-300 bg-zinc-900 hover:bg-zinc-800 hover:text-white border border-zinc-800 rounded-lg transition-colors flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Clear Portrait
                </button>

                <button
                  type="button"
                  onClick={handleExportPng}
                  className="py-2 px-2.5 text-xs font-medium text-black bg-white hover:bg-zinc-200 rounded-lg transition-colors flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Export PNG
                </button>
              </div>

              <div className="pt-1 flex items-center justify-center gap-2.5 text-[11px] text-zinc-500">
                <button
                  type="button"
                  onClick={() => setIsPrivacyModalOpen(true)}
                  className="hover:text-zinc-200 transition-colors flex items-center gap-1 cursor-pointer"
                >
                  <ShieldCheck className="w-3 h-3" />
                  <span>Privacy Policy</span>
                </button>
                <span className="text-zinc-700" aria-hidden="true">
                  ·
                </span>
                <button
                  type="button"
                  onClick={() => setIsFeedbackModalOpen(true)}
                  className="hover:text-zinc-200 transition-colors flex items-center gap-1 cursor-pointer"
                >
                  <MessageSquare className="w-3 h-3" />
                  <span>Feedback</span>
                </button>
              </div>
            </div>
          </aside>
        )}
      </main>

      {/* =====================================================================
          MOBILE NON-OVERLAPPING BOTTOM TOOLBAR (Only on screens < 768px)
          Five comfortable 44px+ touch actions: Choose Media, Tracking, Effects, Settings, Fullscreen
          ===================================================================== */}
      {!hideUI && (
        <nav
          aria-label="Mobile Portrait Controls"
          className="md:hidden shrink-0 z-30 bg-zinc-950 border-t border-zinc-900 px-2.5 py-1.5"
          style={{ paddingBottom: 'max(0.375rem, env(safe-area-inset-bottom))' }}
        >
          <div className="grid grid-cols-5 gap-1">
            <button
              type="button"
              onClick={() =>
                setActiveMobileSheet((prev) => (prev === 'upload' ? null : 'upload'))
              }
              className={`min-h-[46px] rounded-xl flex flex-col items-center justify-center gap-0.5 transition-colors cursor-pointer ${
                activeMobileSheet === 'upload'
                  ? 'bg-white text-black'
                  : 'text-zinc-300 hover:text-white'
              }`}
            >
              <Upload className="w-4 h-4" />
              <span className="text-[10px] font-medium">Choose Media</span>
            </button>

            <button
              type="button"
              onClick={() =>
                setActiveMobileSheet((prev) => (prev === 'tracking' ? null : 'tracking'))
              }
              className={`min-h-[46px] rounded-xl flex flex-col items-center justify-center gap-0.5 transition-colors cursor-pointer ${
                activeMobileSheet === 'tracking' || isCameraTrackingActive
                  ? 'bg-white text-black'
                  : 'text-zinc-300 hover:text-white'
              }`}
            >
              <ScanFace className="w-4 h-4" />
              <span className="text-[10px] font-medium">Tracking</span>
            </button>

            <button
              type="button"
              onClick={() =>
                setActiveMobileSheet((prev) => (prev === 'effects' ? null : 'effects'))
              }
              className={`min-h-[46px] rounded-xl flex flex-col items-center justify-center gap-0.5 transition-colors cursor-pointer ${
                activeMobileSheet === 'effects'
                  ? 'bg-white text-black'
                  : 'text-zinc-300 hover:text-white'
              }`}
            >
              <Sparkles className="w-4 h-4" />
              <span className="text-[10px] font-medium">Effects</span>
            </button>

            <button
              type="button"
              onClick={() =>
                setActiveMobileSheet((prev) => (prev === 'settings' ? null : 'settings'))
              }
              className={`min-h-[46px] rounded-xl flex flex-col items-center justify-center gap-0.5 transition-colors cursor-pointer ${
                activeMobileSheet === 'settings'
                  ? 'bg-white text-black'
                  : 'text-zinc-300 hover:text-white'
              }`}
            >
              <Sliders className="w-4 h-4" />
              <span className="text-[10px] font-medium">Settings</span>
            </button>

            <button
              type="button"
              onClick={handleToggleFullscreen}
              className="min-h-[46px] rounded-xl flex flex-col items-center justify-center gap-0.5 text-zinc-300 hover:text-white transition-colors cursor-pointer"
            >
              <Maximize2 className="w-4 h-4" />
              <span className="text-[10px] font-medium">Fullscreen</span>
            </button>
          </div>
        </nav>
      )}

      {/* =====================================================================
          MOBILE SLIDING BOTTOM SHEETS (Choose Media, Tracking, Effects, Settings)
          Supports internal scrolling, swipe-to-dismiss, and a clear Done button
          ===================================================================== */}
      {!hideUI && activeMobileSheet !== null && (
        <div className="md:hidden fixed inset-0 z-40 flex flex-col justify-end bg-black/65 backdrop-blur-xs animate-fadeIn">
          {/* Backdrop click to dismiss */}
          <div
            className="flex-1"
            onClick={() => setActiveMobileSheet(null)}
            aria-hidden="true"
          />

          <div
            onTouchStart={handleSheetTouchStart}
            onTouchEnd={handleSheetTouchEnd}
            className="w-full max-h-[78dvh] bg-zinc-950 border-t border-zinc-800 rounded-t-2xl flex flex-col shadow-2xl overflow-hidden"
            style={{ paddingBottom: 'max(1rem, env(safe-area-inset-bottom))' }}
          >
            {/* Drag Handle & Sheet Header */}
            <div className="pt-2.5 pb-3 px-5 border-b border-zinc-900 flex flex-col gap-2 shrink-0">
              <div className="w-10 h-1 bg-zinc-700 rounded-full mx-auto" />
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-white">
                  {activeMobileSheet === 'upload' && 'Bring your portrait to life.'}
                  {activeMobileSheet === 'tracking' && 'Intelligent Eye Tracking'}
                  {activeMobileSheet === 'effects' && 'Living Motion & Effects'}
                  {activeMobileSheet === 'settings' && 'Portrait Settings'}
                </h2>
                <button
                  type="button"
                  onClick={() => setActiveMobileSheet(null)}
                  className="min-h-[36px] px-3 py-1 text-xs font-medium text-black bg-white rounded-lg cursor-pointer"
                >
                  Done
                </button>
              </div>
            </div>

            {/* Scrollable Sheet Body */}
            <div className="p-5 overflow-y-auto flex flex-col gap-5">
              {/* SHEET 1: CHOOSE MEDIA & SAMPLE PORTRAITS */}
              {activeMobileSheet === 'upload' && (
                <>
                  <p className="text-xs text-zinc-400 -mt-2">
                    Choose a photograph and transform it into living digital art.
                  </p>

                  <div className="grid grid-cols-2 gap-2.5">
                    <button
                      type="button"
                      onClick={() => photoInputRef.current?.click()}
                      className="min-h-[48px] px-3 py-2.5 text-xs font-medium rounded-xl bg-white text-black flex items-center justify-center gap-2 cursor-pointer"
                    >
                      <Upload className="w-4 h-4" />
                      Choose Photo
                    </button>
                    <button
                      type="button"
                      onClick={() => videoInputRef.current?.click()}
                      className="min-h-[48px] px-3 py-2.5 text-xs font-medium rounded-xl bg-zinc-900 text-white border border-zinc-800 flex items-center justify-center gap-2 cursor-pointer"
                    >
                      <Film className="w-4 h-4" />
                      Choose Video
                    </button>
                  </div>

                  {/* Private by Design Notice */}
                  <div className="p-3.5 rounded-xl bg-zinc-900/60 border border-zinc-800 flex flex-col gap-1.5">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-1.5 text-xs font-medium text-white">
                        <ShieldCheck className="w-4 h-4 text-zinc-200 shrink-0" />
                        <span>Private by design</span>
                      </div>
                      <span className="text-[10px] font-mono text-zinc-400">
                        JPG, PNG, WEBP · Up to 20 MB
                      </span>
                    </div>
                    <p className="text-[11px] text-zinc-400 leading-relaxed">
                      Your photos stay on your device. No cloud uploads. No photo storage.
                    </p>
                  </div>

                  <button
                    type="button"
                    onClick={
                      sourceMode === 'webcam' ? handleStopAllCameras : handleStartLiveAsciiMirror
                    }
                    className="min-h-[46px] w-full px-3 py-2.5 text-xs font-medium rounded-xl bg-zinc-900 text-zinc-200 border border-zinc-800 flex items-center justify-center gap-2 cursor-pointer"
                  >
                    <Camera className="w-4 h-4" />
                    {sourceMode === 'webcam' ? 'Stop Camera Mirror' : 'Live ASCII Camera Mirror'}
                  </button>

                  <div className="flex flex-col gap-2">
                    <span className="text-xs text-zinc-400">Studio Sample Portraits</span>
                    <div className="grid grid-cols-2 gap-2">
                      {SAMPLE_PORTRAITS.map((sample) => (
                        <button
                          key={sample.id}
                          type="button"
                          onClick={(e) => {
                            handleSelectSamplePortrait(sample, e);
                            setActiveMobileSheet(null);
                          }}
                          className={`min-h-[44px] px-3 py-2 text-xs font-medium rounded-xl border transition-colors cursor-pointer ${
                            sourceMode === 'portrait' && activeSampleId === sample.id
                              ? 'bg-white text-black border-white'
                              : 'bg-black text-zinc-300 border-zinc-800'
                          }`}
                        >
                          {sample.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      onClick={handleClearPortrait}
                      className="min-h-[46px] px-3 py-2.5 text-xs font-medium rounded-xl bg-zinc-900 text-zinc-300 border border-zinc-800 flex items-center justify-center gap-1.5 cursor-pointer"
                    >
                      <Trash2 className="w-4 h-4" />
                      Clear Portrait
                    </button>
                    <button
                      type="button"
                      onClick={handleExportPng}
                      className="min-h-[46px] px-3 py-2.5 text-xs font-medium rounded-xl bg-zinc-900 text-zinc-200 border border-zinc-800 flex items-center justify-center gap-1.5 cursor-pointer"
                    >
                      <Download className="w-4 h-4" />
                      Export PNG
                    </button>
                  </div>
                </>
              )}

              {/* SHEET 2: TRACKING */}
              {activeMobileSheet === 'tracking' && (
                <>
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-zinc-400">Active Status</span>
                    <span className="font-mono text-white">
                      {isAnyCameraActive ? 'Camera active' : stats.activeTrackingSource}
                    </span>
                  </div>

                  {/* Primary Live Camera Face Tracking CTA */}
                  {isCameraTrackingActive ? (
                    <button
                      type="button"
                      onClick={handleDisableCameraTracking}
                      className="min-h-[46px] w-full py-2.5 px-4 text-xs font-medium text-white bg-zinc-900 border border-zinc-700 rounded-xl flex items-center justify-center gap-2 cursor-pointer"
                    >
                      <X className="w-4 h-4" />
                      Stop Camera
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => {
                        setActiveMobileSheet(null);
                        handlePromptLiveEyeTracking();
                      }}
                      className="min-h-[46px] w-full py-2.5 px-4 text-xs font-medium text-black bg-white rounded-xl flex items-center justify-center gap-2 cursor-pointer"
                    >
                      <ScanFace className="w-4 h-4" />
                      Enable Live Eye Tracking (Front Camera)
                    </button>
                  )}

                  {availableCameras.length > 1 && (
                    <div className="flex flex-col gap-1.5">
                      <label htmlFor="mobile-camera-select" className="text-xs text-zinc-400">
                        Camera Source (Front Selfie Preferred)
                      </label>
                      <select
                        id="mobile-camera-select"
                        value={selectedCameraDeviceId}
                        onChange={(e) => handleManualCameraSelect(e.target.value)}
                        className="min-h-[44px] w-full px-3 py-2 text-xs bg-black text-zinc-200 border border-zinc-800 rounded-xl focus:outline-none focus:border-zinc-600"
                      >
                        <option value="">Auto Front Camera (Selfie)</option>
                        {availableCameras.map((cam) => (
                          <option key={cam.deviceId} value={cam.deviceId}>
                            {cam.label}
                            {cam.isFrontCandidate ? ' (Front)' : ''}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}

                  {/* Tracking Mode Grid */}
                  <div className="flex flex-col gap-2">
                    <span className="text-xs text-zinc-400">Tracking Mode</span>
                    <div className="grid grid-cols-2 gap-2">
                      {TRACKING_MODES.map((m) => (
                        <button
                          key={m.id}
                          type="button"
                          onClick={() => handleSelectTrackingMode(m.id)}
                          className={`min-h-[44px] px-3 py-2 text-xs font-medium rounded-xl border flex items-center gap-2 cursor-pointer ${
                            settings.trackingMode === m.id
                              ? 'bg-white text-black border-white'
                              : 'bg-black text-zinc-300 border-zinc-800'
                          }`}
                        >
                          {m.icon}
                          <span className="truncate">{m.label}</span>
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Phone Tilt Calibration */}
                  <button
                    onClick={() => handleEnableOrCalibrateTilt(true)}
                    className="min-h-[44px] w-full py-2 px-3 text-xs font-medium text-zinc-200 bg-zinc-900 border border-zinc-800 rounded-xl flex items-center justify-center gap-2 cursor-pointer"
                  >
                    <Smartphone className="w-4 h-4" />
                    Calibrate Phone Tilt Neutral Position
                  </button>

                  {/* Eye Movement Sensitivity */}
                  <div className="flex flex-col gap-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-zinc-400">Eye Movement Sensitivity</span>
                      <span className="font-mono tabular-nums text-white">
                        {Math.round(settings.eyeSensitivity * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.4}
                      max={2.0}
                      step={0.05}
                      value={settings.eyeSensitivity}
                      onChange={(e) => updateSetting('eyeSensitivity', Number(e.target.value))}
                    />
                  </div>

                  {/* Eye Movement Range */}
                  <div className="flex flex-col gap-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-zinc-400">Eye Movement Range</span>
                      <span className="font-mono tabular-nums text-white">
                        {Math.round(settings.eyeMovementRange * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.4}
                      max={1.7}
                      step={0.05}
                      value={settings.eyeMovementRange}
                      onChange={(e) => updateSetting('eyeMovementRange', Number(e.target.value))}
                    />
                  </div>
                </>
              )}

              {/* SHEET 3: EFFECTS */}
              {activeMobileSheet === 'effects' && (
                <>
                  {/* Auto Enhance Toggle */}
                  <div className="flex items-center justify-between text-xs p-3 rounded-xl bg-zinc-900/50 border border-zinc-800">
                    <div className="flex flex-col">
                      <span className="text-white font-medium">Auto Enhance</span>
                      <span className="text-[11px] text-zinc-400">
                        Adaptive local shadow, highlight & face clarity
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => updateSetting('autoEnhance', !settings.autoEnhance)}
                      className={`min-h-[36px] px-3.5 py-1.5 rounded-lg border font-mono text-xs cursor-pointer ${
                        settings.autoEnhance
                          ? 'bg-white text-black border-white'
                          : 'bg-black text-zinc-400 border-zinc-800'
                      }`}
                    >
                      {settings.autoEnhance ? 'On' : 'Off'}
                    </button>
                  </div>

                  {/* Background Mode Selector */}
                  <div className="flex flex-col gap-2">
                    <span className="text-xs text-zinc-400">Background Mode</span>
                    <div className="grid grid-cols-3 gap-1.5">
                      {BACKGROUND_MODES.map((bm) => (
                        <button
                          key={bm.id}
                          type="button"
                          onClick={() => updateSetting('backgroundMode', bm.id)}
                          className={`min-h-[44px] px-2 py-2 text-[11px] font-medium rounded-xl border text-center cursor-pointer ${
                            settings.backgroundMode === bm.id
                              ? 'bg-white text-black border-white'
                              : 'bg-black text-zinc-300 border-zinc-800'
                          }`}
                        >
                          {bm.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex flex-col gap-2">
                    <span className="text-xs text-zinc-400">Character Palette</span>
                    <div className="grid grid-cols-2 gap-2">
                      {(Object.keys(GLYPH_RAMPS) as GlyphRampId[]).map((rampKey) => (
                        <button
                          key={rampKey}
                          onClick={() => updateSetting('rampId', rampKey)}
                          className={`min-h-[44px] px-3 py-2 text-xs font-medium rounded-xl border text-left truncate cursor-pointer ${
                            settings.rampId === rampKey
                              ? 'bg-white text-black border-white'
                              : 'bg-black text-zinc-300 border-zinc-800'
                          }`}
                        >
                          {GLYPH_RAMPS[rampKey].name}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex flex-col gap-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-zinc-400">Facial Detail Sharpness</span>
                      <span className="font-mono tabular-nums text-white">
                        {Math.round(settings.edgeSharpness * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={2.0}
                      step={0.05}
                      value={settings.edgeSharpness}
                      onChange={(e) => updateSetting('edgeSharpness', Number(e.target.value))}
                    />
                  </div>

                  <div className="flex flex-col gap-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-zinc-400">Touch Character Displacement</span>
                      <span className="font-mono tabular-nums text-white">
                        {Math.round(settings.mouseForce * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={2.0}
                      step={0.05}
                      value={settings.mouseForce}
                      onChange={(e) => updateSetting('mouseForce', Number(e.target.value))}
                    />
                  </div>

                  <button
                    onClick={() => {
                      setReconstructTrigger((n) => n + 1);
                      setActiveMobileSheet(null);
                    }}
                    className="min-h-[44px] w-full py-2 px-3 text-xs font-medium text-white bg-zinc-900 border border-zinc-800 rounded-xl flex items-center justify-center gap-2 cursor-pointer"
                  >
                    <RefreshCw className="w-4 h-4" />
                    Trigger Character Reconstruction Wave
                  </button>
                </>
              )}

              {/* SHEET 4: COMPLETE MOBILE SETTINGS DRAWER */}
              {activeMobileSheet === 'settings' && (
                <>
                  {/* Auto Enhance & Background Mode Quick Controls */}
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-zinc-300">Auto Enhance</span>
                    <button
                      type="button"
                      onClick={() => updateSetting('autoEnhance', !settings.autoEnhance)}
                      className={`min-h-[36px] px-3.5 py-1 rounded-lg border font-mono text-xs cursor-pointer ${
                        settings.autoEnhance
                          ? 'bg-white text-black border-white'
                          : 'bg-black text-zinc-400 border-zinc-800'
                      }`}
                    >
                      {settings.autoEnhance ? 'On' : 'Off'}
                    </button>
                  </div>

                  <div className="flex flex-col gap-1.5">
                    <span className="text-xs text-zinc-400">Background Mode</span>
                    <div className="grid grid-cols-3 gap-1.5">
                      {BACKGROUND_MODES.map((bm) => (
                        <button
                          key={bm.id}
                          type="button"
                          onClick={() => updateSetting('backgroundMode', bm.id)}
                          className={`min-h-[40px] px-2 py-1.5 text-[11px] font-medium rounded-lg border truncate cursor-pointer ${
                            settings.backgroundMode === bm.id
                              ? 'bg-white text-black border-white'
                              : 'bg-black text-zinc-300 border-zinc-800'
                          }`}
                        >
                          {bm.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Character Detail */}
                  <div className="flex flex-col gap-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-zinc-400">Character Detail</span>
                      <span className="font-mono tabular-nums text-white">
                        {settings.characterSize.toFixed(1)} px
                      </span>
                    </div>
                    <input
                      type="range"
                      min={4.5}
                      max={13.0}
                      step={0.5}
                      value={settings.characterSize}
                      onChange={(e) => updateSetting('characterSize', Number(e.target.value))}
                    />
                  </div>

                  {/* Brightness */}
                  <div className="flex flex-col gap-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-zinc-400">Brightness</span>
                      <span className="font-mono tabular-nums text-white">
                        {settings.brightness >= 0
                          ? `+${Math.round(settings.brightness * 100)}`
                          : Math.round(settings.brightness * 100)}
                        %
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-0.3}
                      max={0.35}
                      step={0.01}
                      value={settings.brightness}
                      onChange={(e) => updateSetting('brightness', Number(e.target.value))}
                    />
                  </div>

                  {/* Contrast */}
                  <div className="flex flex-col gap-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-zinc-400">Contrast</span>
                      <span className="font-mono tabular-nums text-white">
                        {settings.contrast.toFixed(2)}×
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.85}
                      max={2.45}
                      step={0.05}
                      value={settings.contrast}
                      onChange={(e) => updateSetting('contrast', Number(e.target.value))}
                    />
                  </div>

                  {/* Motion Intensity */}
                  <div className="flex flex-col gap-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-zinc-400">Motion Intensity</span>
                      <span className="font-mono tabular-nums text-white">
                        {Math.round(settings.animationIntensity * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={1.6}
                      step={0.05}
                      value={settings.animationIntensity}
                      onChange={(e) => updateSetting('animationIntensity', Number(e.target.value))}
                    />
                  </div>

                  {/* Eye Movement Sensitivity */}
                  <div className="flex flex-col gap-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-zinc-400">Eye Movement Sensitivity</span>
                      <span className="font-mono tabular-nums text-white">
                        {Math.round(settings.eyeSensitivity * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.4}
                      max={2.0}
                      step={0.05}
                      value={settings.eyeSensitivity}
                      onChange={(e) => updateSetting('eyeSensitivity', Number(e.target.value))}
                    />
                  </div>

                  {/* Zoom */}
                  <div className="flex flex-col gap-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-zinc-400">Zoom</span>
                      <span className="font-mono tabular-nums text-white">
                        {Math.round(settings.zoomLevel * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.75}
                      max={1.85}
                      step={0.02}
                      value={settings.zoomLevel}
                      onChange={(e) => updateSetting('zoomLevel', Number(e.target.value))}
                    />
                  </div>

                  {/* Animation Speed */}
                  <div className="flex flex-col gap-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-zinc-400">Animation Speed</span>
                      <span className="font-mono tabular-nums text-white">
                        {settings.animationSpeed.toFixed(1)}×
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.4}
                      max={2.0}
                      step={0.1}
                      value={settings.animationSpeed}
                      onChange={(e) => updateSetting('animationSpeed', Number(e.target.value))}
                    />
                  </div>

                  {/* Tracking Mode Quick Selector */}
                  <div className="flex flex-col gap-1.5">
                    <span className="text-xs text-zinc-400">Tracking Mode</span>
                    <div className="grid grid-cols-3 gap-1.5">
                      {TRACKING_MODES.map((m) => (
                        <button
                          key={m.id}
                          onClick={() => handleSelectTrackingMode(m.id)}
                          className={`min-h-[40px] px-2 py-1.5 text-[11px] font-medium rounded-lg border truncate cursor-pointer ${
                            settings.trackingMode === m.id
                              ? 'bg-white text-black border-white'
                              : 'bg-black text-zinc-300 border-zinc-800'
                          }`}
                        >
                          {m.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Automatic Blinking & Breathing Animation Toggles */}
                  <div className="grid grid-cols-2 gap-2 pt-1">
                    <button
                      onClick={() => updateSetting('naturalBlinking', !settings.naturalBlinking)}
                      className={`min-h-[44px] px-3 py-2 text-xs font-medium rounded-xl border cursor-pointer ${
                        settings.naturalBlinking
                          ? 'bg-white text-black border-white'
                          : 'bg-black text-zinc-400 border-zinc-800'
                      }`}
                    >
                      Blinking: {settings.naturalBlinking ? 'On' : 'Off'}
                    </button>

                    <button
                      onClick={() => updateSetting('breathingEnabled', !settings.breathingEnabled)}
                      className={`min-h-[44px] px-3 py-2 text-xs font-medium rounded-xl border cursor-pointer ${
                        settings.breathingEnabled
                          ? 'bg-white text-black border-white'
                          : 'bg-black text-zinc-400 border-zinc-800'
                      }`}
                    >
                      Breathing: {settings.breathingEnabled ? 'On' : 'Off'}
                    </button>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <button
                      onClick={handleClearPortrait}
                      className="min-h-[44px] py-2 px-3 text-xs font-medium text-zinc-300 bg-zinc-900 border border-zinc-800 rounded-xl flex items-center justify-center gap-1.5 cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                      Clear Portrait
                    </button>

                    <button
                      onClick={handleResetSettings}
                      className="min-h-[44px] py-2 px-3 text-xs font-medium text-zinc-300 bg-zinc-900 border border-zinc-800 rounded-xl flex items-center justify-center gap-1.5 cursor-pointer"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      Reset Settings
                    </button>
                  </div>

                  <div className="pt-1 flex items-center justify-center gap-4 text-xs text-zinc-400">
                    <button
                      type="button"
                      onClick={() => {
                        setActiveMobileSheet(null);
                        setIsPrivacyModalOpen(true);
                      }}
                      className="min-h-[40px] py-2 hover:text-white flex items-center justify-center gap-1.5 cursor-pointer"
                    >
                      <ShieldCheck className="w-3.5 h-3.5" />
                      <span>Privacy Policy</span>
                    </button>
                    <span className="text-zinc-700" aria-hidden="true">
                      ·
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        setActiveMobileSheet(null);
                        setIsFeedbackModalOpen(true);
                      }}
                      className="min-h-[40px] py-2 hover:text-white flex items-center justify-center gap-1.5 cursor-pointer"
                    >
                      <MessageSquare className="w-3.5 h-3.5" />
                      <span>Feedback</span>
                    </button>
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
