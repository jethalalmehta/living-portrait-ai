/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React from 'react';
import { ShieldCheck, X, Mail } from 'lucide-react';

interface PrivacyPolicyModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const PrivacyPolicyModal: React.FC<PrivacyPolicyModalProps> = ({ isOpen, onClose }) => {
  if (!isOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/85 backdrop-blur-md animate-fadeIn"
      role="dialog"
      aria-modal="true"
      aria-labelledby="privacy-policy-heading"
    >
      <div className="w-full max-w-2xl max-h-[85dvh] bg-zinc-950 border border-zinc-800 rounded-2xl text-zinc-200 shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-zinc-900 shrink-0">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="w-4 h-4 text-white" />
            <h2
              id="privacy-policy-heading"
              className="text-sm sm:text-base font-semibold tracking-tight text-white"
            >
              Privacy & Local Processing Notice
            </h2>
          </div>
          <button
            onClick={onClose}
            aria-label="Close Privacy Notice"
            className="p-1.5 rounded-lg text-zinc-400 hover:text-white hover:bg-zinc-900 transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Scrollable Content */}
        <div className="p-6 overflow-y-auto flex flex-col gap-5 text-xs sm:text-sm text-zinc-300 leading-relaxed">
          <section className="flex flex-col gap-1.5">
            <h3 className="text-xs font-semibold text-white">
              1. Local AI Background Removal, Portrait Framing & Image Enhancement
            </h3>
            <p className="text-zinc-400">
              All photographs and videos you select are decoded, framed, enhanced, and converted
              into ASCII portraits locally inside your web browser. Local AI-powered person
              segmentation (background removal), intelligent face-centered portrait framing, and
              adaptive tonal image enhancement (shadow recovery, highlight compression, local
              contrast, and noise reduction) run entirely on your device using self-hosted WebAssembly
              (<code className="font-mono text-zinc-300">WASM</code>) and Canvas buffers. Your
              personal photographs, videos, processed images, and segmentation masks are never
              uploaded to our servers, cloud storage buckets, or external AI APIs.
            </p>
          </section>

          <section className="flex flex-col gap-1.5">
            <h3 className="text-xs font-semibold text-white">2. Optional Camera Access</h3>
            <p className="text-zinc-400">
              Camera access is strictly optional and is requested only when you explicitly enable
              Live Eye Tracking or Live Camera Mirror. When Live Eye Tracking is active, video
              frames from your front-facing camera are analyzed locally in device memory to
              estimate your face position so the displayed portrait can look toward you. Camera
              footage is never recorded, stored, or transmitted over the network, and microphone
              access is never requested.
            </p>
          </section>

          <section className="flex flex-col gap-1.5">
            <h3 className="text-xs font-semibold text-white">
              3. Local Facial Landmark Detection & No Identity Recognition
            </h3>
            <p className="text-zinc-400">
              Temporary facial coordinate estimates (such as face bounding boxes, eye sockets, and
              iris regions) are computed locally on your device and exist only in volatile
              application memory (<code className="font-mono text-zinc-300">RAM</code>) to center
              the portrait and drive real-time gaze and blinking animations. The application
              performs no facial identity recognition, does not identify individuals, does not create
              biometric templates or profiles, and never saves photographs, segmentation masks, or
              landmarks to persistent browser storage (<code className="font-mono text-zinc-300">localStorage</code>,{' '}
              <code className="font-mono text-zinc-300">IndexedDB</code>, or cookies).
            </p>
          </section>

          <section className="flex flex-col gap-1.5">
            <h3 className="text-xs font-semibold text-white">
              4. User Controls, Temporary In-Memory Processing & Clearing Your Portrait
            </h3>
            <p className="text-zinc-400">
              You can customize or disable local preprocessing at any time using the{' '}
              <strong>Auto Enhance</strong> toggle and <strong>Background Mode</strong> controls
              (<em>Auto Remove</em>, <em>Original Background</em>, or <em>Dim Background</em>). You
              can stop camera access at any time using the <strong>Stop Camera</strong> button, and
              you can select <strong>Clear Portrait</strong> at any time to release your selected
              photograph or video, revoke active Blob URLs, clear temporary in-memory segmentation
              and landmark buffers, and restore the built-in studio sample portrait. Closing or
              refreshing the browser tab also releases all temporary in-memory media buffers.
            </p>
          </section>

          <section className="flex flex-col gap-1.5">
            <h3 className="text-xs font-semibold text-white">5. Cookies and Analytics</h3>
            <p className="text-zinc-400">
              This application does not use tracking cookies, advertising pixels, third-party
              analytics scripts, session recording, or browser fingerprinting.
            </p>
          </section>

          <section className="flex flex-col gap-1.5">
            <h3 className="text-xs font-semibold text-white">
              6. Hosting Provider, Self-Hosted AI Models & Technical Request Logs
            </h3>
            <p className="text-zinc-400">
              When deployed on Vercel (or your chosen static hosting provider) to deliver the
              application files to your browser, the hosting infrastructure may process standard
              technical HTTP request metadata such as your IP address, browser user-agent string,
              request timestamps, and access logs for security and network delivery purposes. All AI
              segmentation and face-detection models (<code className="font-mono text-zinc-300">MediaPipe TFLite</code> and{' '}
              <code className="font-mono text-zinc-300">WASM</code> runtimes) as well as application
              typography (<code className="font-mono text-zinc-300">Plus Jakarta Sans</code> and{' '}
              <code className="font-mono text-zinc-300">JetBrains Mono</code> local{' '}
              <code className="font-mono text-zinc-300">WOFF2</code> files) are self-hosted directly
              within the application bundle so your browser makes no runtime requests to Google
              Fonts or external AI CDNs.
            </p>
          </section>

          <section className="flex flex-col gap-1.5">
            <h3 className="text-xs font-semibold text-white">7. Responsible Use & Voluntary Email Communication</h3>
            <p className="text-zinc-400">
              Please only select photographs or videos that you own or have permission to use. If
              you choose to contact us or submit feedback via email, your message is prepared
              locally using a standard <code className="font-mono text-zinc-300">mailto:</code> link
              that opens your own email application. No photographs, videos, camera frames, or
              facial landmarks are ever attached or transmitted by the feedback form, and any email
              you choose to send is shared voluntarily through your email provider.
            </p>
          </section>

          <section className="flex flex-col gap-2 p-4 rounded-xl bg-zinc-900/50 border border-zinc-800/80">
            <h3 className="text-xs font-semibold text-white flex items-center gap-1.5">
              <Mail className="w-3.5 h-3.5 text-zinc-300" />
              8. Contact Information
            </h3>
            <div className="text-xs text-zinc-300 flex flex-col gap-1">
              <p>
                <span className="text-zinc-400">Website Name:</span>{' '}
                <strong className="text-white font-medium">Living Portrait AI</strong>
              </p>
              <p>
                <span className="text-zinc-400">Privacy Contact Email:</span>{' '}
                <a
                  href="mailto:01.minnions.01@gmail.com"
                  className="text-white underline underline-offset-4 hover:text-zinc-300 transition-colors font-mono"
                >
                  01.minnions.01@gmail.com
                </a>
              </p>
              <p className="text-zinc-400 mt-1">
                Living Portrait AI is an independently operated web application.
              </p>
            </div>
            <p className="text-zinc-400 text-xs mt-1">
              If you have any questions, concerns, or issues regarding your privacy, data
              protection, or the security of this application, please contact us at{' '}
              <a
                href="mailto:01.minnions.01@gmail.com"
                className="text-white underline underline-offset-4 hover:text-zinc-300 transition-colors font-mono"
              >
                01.minnions.01@gmail.com
              </a>
              .
            </p>
          </section>
        </div>

        {/* Footer */}
        <div className="px-6 py-3.5 border-t border-zinc-900 bg-black/60 flex items-center justify-between shrink-0">
          <span className="text-[11px] text-zinc-500">
            Local client-side processing · Zero personal media uploads
          </span>
          <button
            onClick={onClose}
            className="px-4 py-1.5 text-xs font-medium text-black bg-white hover:bg-zinc-200 rounded-lg transition-colors cursor-pointer"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
};
