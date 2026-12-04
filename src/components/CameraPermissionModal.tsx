/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React from 'react';
import { ScanFace, ShieldCheck, Lock, EyeOff } from 'lucide-react';

interface CameraPermissionModalProps {
  isOpen: boolean;
  isRequesting: boolean;
  errorMessage: string | null;
  onConfirmEnable: () => void;
  onDismissWithoutCamera: () => void;
}

export const CameraPermissionModal: React.FC<CameraPermissionModalProps> = ({
  isOpen,
  isRequesting,
  errorMessage,
  onConfirmEnable,
  onDismissWithoutCamera,
}) => {
  if (!isOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/85 backdrop-blur-md animate-fadeIn"
      role="dialog"
      aria-modal="true"
      aria-labelledby="camera-permission-heading"
    >
      <div className="w-full max-w-md bg-zinc-950 border border-zinc-800 rounded-2xl p-6 sm:p-7 text-zinc-100 shadow-2xl flex flex-col gap-5">
        {/* Minimal Face-Scanning Icon */}
        <div className="w-11 h-11 rounded-xl bg-zinc-900 border border-zinc-800 flex items-center justify-center text-white">
          <ScanFace className="w-5 h-5" />
        </div>

        {/* Exact Heading & Description */}
        <div className="flex flex-col gap-2">
          <h2
            id="camera-permission-heading"
            className="text-lg sm:text-xl font-semibold tracking-tight text-white"
          >
            Let your portrait see you.
          </h2>
          <p className="text-xs sm:text-sm text-zinc-400 leading-relaxed">
            Enable your camera to allow the portrait to follow your movements and look toward you
            in real time.
          </p>
        </div>

        {/* Supporting Privacy Information */}
        <div className="flex flex-col gap-2.5 py-3.5 px-4 rounded-xl bg-zinc-900/50 border border-zinc-800/80 text-xs text-zinc-300">
          <div className="flex items-center gap-2.5">
            <ScanFace className="w-4 h-4 text-zinc-400 shrink-0" />
            <span>Real-time face tracking.</span>
          </div>
          <div className="flex items-center gap-2.5">
            <Lock className="w-4 h-4 text-zinc-400 shrink-0" />
            <span>Camera processing happens on your device.</span>
          </div>
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="w-4 h-4 text-zinc-400 shrink-0" />
            <span>No camera recording, storage or uploads.</span>
          </div>
        </div>

        {errorMessage && (
          <div className="p-3 rounded-lg bg-zinc-900 border border-zinc-700 text-xs text-zinc-300 leading-relaxed">
            {errorMessage}
          </div>
        )}

        {/* Primary & Secondary Actions */}
        <div className="flex flex-col gap-2.5 pt-1">
          <button
            onClick={onConfirmEnable}
            disabled={isRequesting}
            className="w-full min-h-[44px] py-2.5 px-4 text-xs sm:text-sm font-medium text-black bg-white hover:bg-zinc-200 disabled:opacity-60 rounded-xl transition-colors cursor-pointer"
          >
            {isRequesting ? 'Requesting Camera Access...' : 'Enable Eye Tracking'}
          </button>

          <button
            onClick={onDismissWithoutCamera}
            className="w-full min-h-[44px] py-2.5 px-4 text-xs sm:text-sm font-medium text-zinc-300 bg-zinc-900/80 hover:bg-zinc-900 hover:text-white border border-zinc-800 rounded-xl transition-colors cursor-pointer flex items-center justify-center gap-1.5"
          >
            <EyeOff className="w-3.5 h-3.5" />
            Continue without camera
          </button>
        </div>

        {/* Exact Footer */}
        <p className="text-[11px] text-zinc-500 text-center">
          You can disable camera access at any time.
        </p>
      </div>
    </div>
  );
};
