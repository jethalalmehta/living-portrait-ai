/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Centralized security, file-size, and decoded-resolution limits.
 * Prevents zip-bomb / decompression-bomb memory exhaustion and rejects unsafe file formats.
 */
export const SECURITY_LIMITS = {
  MAX_IMAGE_BYTES: 20 * 1024 * 1024, // 20 MB maximum image file size
  MAX_VIDEO_BYTES: 100 * 1024 * 1024, // 100 MB maximum video file size
  MAX_DECODED_IMAGE_DIMENSION: 8192, // 8192 px max single edge before downscaling
  MAX_DECODED_IMAGE_PIXELS: 36_000_000, // 36 MP max decoded pixel count
  SAFE_WORKING_IMAGE_DIMENSION: 1600, // Downscale oversized photographs to 1600px max edge for fast local processing
  MAX_VIDEO_DIMENSION: 4096, // 4K max video dimension
  ALLOWED_IMAGE_MIMES: ['image/jpeg', 'image/png', 'image/webp'] as const,
  ALLOWED_VIDEO_MIMES: ['video/mp4', 'video/webm'] as const,
};

export interface ValidatedImageResult {
  ok: true;
  canvas: HTMLCanvasElement;
  width: number;
  height: number;
}

export interface ValidatedVideoResult {
  ok: true;
  objectUrl: string;
}

export interface ValidationFailure {
  ok: false;
  error: string;
}

/**
 * Reads the first N bytes of a File to verify cryptographic magic-byte file signatures
 * rather than trusting the filename extension or browser-reported MIME type alone.
 */
async function readMagicBytes(file: File, length = 16): Promise<Uint8Array> {
  const slice = file.slice(0, length);
  const buffer = await slice.arrayBuffer();
  return new Uint8Array(buffer);
}

/**
 * Inspects binary magic bytes to verify genuine JPEG, PNG, or WebP signatures.
 * Strictly blocks SVG, HTML, XML, executable binaries (MZ/ELF), or scripts disguised as images.
 */
function hasValidImageSignature(bytes: Uint8Array): boolean {
  if (bytes.length < 12) return false;

  // JPEG: FF D8 FF
  const isJpeg = bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
  if (isJpeg) return true;

  // PNG: 89 50 4E 47 0D 0A 1A 0A
  const isPng =
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47 &&
    bytes[4] === 0x0d &&
    bytes[5] === 0x0a &&
    bytes[6] === 0x1a &&
    bytes[7] === 0x0a;
  if (isPng) return true;

  // WebP: "RIFF" (52 49 46 46) at 0..3 and "WEBP" (57 45 42 50) at 8..11
  const isWebp =
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45 &&
    bytes[10] === 0x42 &&
    bytes[11] === 0x50;
  if (isWebp) return true;

  return false;
}

/**
 * Inspects binary magic bytes to verify genuine MP4 (ISO BMFF 'ftyp') or WebM (EBML 1A 45 DF A3) containers.
 */
function hasValidVideoSignature(bytes: Uint8Array): boolean {
  if (bytes.length < 12) return false;

  // WebM / Matroska EBML header: 1A 45 DF A3
  const isWebm =
    bytes[0] === 0x1a &&
    bytes[1] === 0x45 &&
    bytes[2] === 0xdf &&
    bytes[3] === 0xa3;
  if (isWebm) return true;

  // MP4 ISO Base Media File Format: bytes 4..7 equal 'ftyp' (66 74 79 70)
  const isMp4 =
    bytes[4] === 0x66 &&
    bytes[5] === 0x74 &&
    bytes[6] === 0x79 &&
    bytes[7] === 0x70;
  if (isMp4) return true;

  return false;
}

/**
 * Validates and safely decodes a user-selected photograph locally in the browser:
 * 1. Enforces the 20 MB file size limit.
 * 2. Rejects SVG, HTML, executables, and unsupported MIME types.
 * 3. Verifies binary magic-byte signatures (JPEG, PNG, WebP).
 * 4. Verifies decoded pixel dimensions against decompression-bomb thresholds.
 * 5. Downscales high-resolution images onto a clean in-memory canvas and revokes the temporary Blob URL immediately.
 */
export async function validateAndDecodeImageFile(
  file: File
): Promise<ValidatedImageResult | ValidationFailure> {
  if (!file) {
    return { ok: false, error: 'No image file was selected.' };
  }

  if (file.size === 0) {
    return { ok: false, error: 'The selected image file is empty.' };
  }

  if (file.size > SECURITY_LIMITS.MAX_IMAGE_BYTES) {
    return {
      ok: false,
      error: 'Image exceeds the 20 MB limit. Please choose a JPG, PNG, or WEBP file under 20 MB.',
    };
  }

  const lowerName = file.name.toLowerCase();
  if (
    lowerName.endsWith('.svg') ||
    lowerName.endsWith('.html') ||
    lowerName.endsWith('.htm') ||
    lowerName.endsWith('.js') ||
    lowerName.endsWith('.exe') ||
    file.type === 'image/svg+xml' ||
    file.type === 'text/html'
  ) {
    return {
      ok: false,
      error: 'Unsupported format. For security, only JPG, PNG, and WEBP photographs are allowed.',
    };
  }

  if (
    file.type &&
    !(SECURITY_LIMITS.ALLOWED_IMAGE_MIMES as readonly string[]).includes(file.type)
  ) {
    return {
      ok: false,
      error: 'Unsupported image format. Please choose a valid JPG, PNG, or WEBP photograph.',
    };
  }

  try {
    const headerBytes = await readMagicBytes(file, 16);
    if (!hasValidImageSignature(headerBytes)) {
      return {
        ok: false,
        error: 'File signature check failed. The file does not appear to be a valid JPG, PNG, or WEBP image.',
      };
    }
  } catch {
    return {
      ok: false,
      error: 'Could not read the selected image file.',
    };
  }

  const tempUrl = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Image decoding failed'));
      el.src = tempUrl;
    });

    const rawW = img.naturalWidth;
    const rawH = img.naturalHeight;

    if (rawW <= 0 || rawH <= 0) {
      return { ok: false, error: 'The selected photograph has invalid dimensions.' };
    }

    if (
      rawW > SECURITY_LIMITS.MAX_DECODED_IMAGE_DIMENSION ||
      rawH > SECURITY_LIMITS.MAX_DECODED_IMAGE_DIMENSION ||
      rawW * rawH > SECURITY_LIMITS.MAX_DECODED_IMAGE_PIXELS
    ) {
      return {
        ok: false,
        error: `Image resolution (${rawW}×${rawH}) exceeds safe browser memory limits (max 8192px / 36MP).`,
      };
    }

    // Downscale high-resolution photographs to safe working resolution while preserving exact aspect ratio
    const maxEdge = Math.max(rawW, rawH);
    const scale =
      maxEdge > SECURITY_LIMITS.SAFE_WORKING_IMAGE_DIMENSION
        ? SECURITY_LIMITS.SAFE_WORKING_IMAGE_DIMENSION / maxEdge
        : 1;

    const targetW = Math.max(64, Math.round(rawW * scale));
    const targetH = Math.max(64, Math.round(rawH * scale));

    const safeCanvas = document.createElement('canvas');
    safeCanvas.width = targetW;
    safeCanvas.height = targetH;
    const ctx = safeCanvas.getContext('2d');
    if (!ctx) {
      return { ok: false, error: 'Browser canvas context unavailable.' };
    }

    ctx.drawImage(img, 0, 0, targetW, targetH);
    return {
      ok: true,
      canvas: safeCanvas,
      width: targetW,
      height: targetH,
    };
  } catch {
    return {
      ok: false,
      error: 'Corrupted or unreadable image file. Please choose another JPG, PNG, or WEBP photograph.',
    };
  } finally {
    // Always revoke temporary Blob URL immediately after decoding into the safe canvas buffer
    URL.revokeObjectURL(tempUrl);
  }
}

/**
 * Validates a user-selected video file locally before playback:
 * 1. Enforces the 100 MB file size limit.
 * 2. Allows only MP4 and WebM MIME types and verifies binary magic-byte signatures.
 */
export async function validateVideoFile(
  file: File
): Promise<ValidatedVideoResult | ValidationFailure> {
  if (!file) {
    return { ok: false, error: 'No video file was selected.' };
  }

  if (file.size === 0) {
    return { ok: false, error: 'The selected video file is empty.' };
  }

  if (file.size > SECURITY_LIMITS.MAX_VIDEO_BYTES) {
    return {
      ok: false,
      error: 'Video exceeds the 100 MB limit. Please choose an MP4 or WebM video under 100 MB.',
    };
  }

  if (
    file.type &&
    !(SECURITY_LIMITS.ALLOWED_VIDEO_MIMES as readonly string[]).includes(file.type)
  ) {
    return {
      ok: false,
      error: 'Unsupported video format. Please choose a valid MP4 or WebM video.',
    };
  }

  try {
    const headerBytes = await readMagicBytes(file, 16);
    if (!hasValidVideoSignature(headerBytes)) {
      return {
        ok: false,
        error: 'Video signature check failed. Please select a genuine MP4 or WebM video file.',
      };
    }
  } catch {
    return {
      ok: false,
      error: 'Could not read the selected video file.',
    };
  }

  const objectUrl = URL.createObjectURL(file);
  return {
    ok: true,
    objectUrl,
  };
}
