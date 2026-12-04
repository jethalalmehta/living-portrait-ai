/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState } from 'react';
import { MessageSquare, Star, X, ShieldCheck, Mail } from 'lucide-react';

export type FeedbackCategory =
  | 'General Feedback'
  | 'Feature Suggestion'
  | 'Bug Report'
  | 'Privacy Concern';

const FEEDBACK_CATEGORIES: FeedbackCategory[] = [
  'General Feedback',
  'Feature Suggestion',
  'Bug Report',
  'Privacy Concern',
];

const MAX_NAME_LENGTH = 80;
const MAX_MESSAGE_LENGTH = 1500;
const CONTACT_EMAIL = '01.minnions.01@gmail.com';

interface FeedbackModalProps {
  isOpen: boolean;
  onClose: () => void;
}

/**
 * Strips control characters (except standard newlines in messages) and trims whitespace
 * so untrusted user input is safely sanitized before URI encoding.
 */
function sanitizePlainText(input: string, allowNewlines: boolean, maxLength: number): string {
  const cleaned = allowNewlines
    ? input.replace(/[^\P{C}\n\r\t]/gu, '')
    : input.replace(/\p{C}/gu, '');
  return cleaned.trim().slice(0, maxLength);
}

export const FeedbackModal: React.FC<FeedbackModalProps> = ({ isOpen, onClose }) => {
  const [name, setName] = useState<string>('');
  const [rating, setRating] = useState<number>(0);
  const [hoveredStar, setHoveredStar] = useState<number>(0);
  const [category, setCategory] = useState<FeedbackCategory>('General Feedback');
  const [message, setMessage] = useState<string>('');
  const [validationError, setValidationError] = useState<string | null>(null);
  const [draftOpenedNotice, setDraftOpenedNotice] = useState<boolean>(false);

  if (!isOpen) return null;

  // Build validated, URL-encoded mailto URI on demand
  const buildMailtoHref = (): string | null => {
    const safeMessage = sanitizePlainText(message, true, MAX_MESSAGE_LENGTH);
    if (!safeMessage) return null;

    const safeName = sanitizePlainText(name, false, MAX_NAME_LENGTH);
    const safeCategory = FEEDBACK_CATEGORIES.includes(category) ? category : 'General Feedback';
    const safeRating = rating >= 1 && rating <= 5 ? `${rating} / 5 stars` : 'Not specified';

    const subject = `[Living Portrait AI] ${safeCategory}${safeName ? ` — from ${safeName}` : ''}`;
    const bodyLines = [
      `Category: ${safeCategory}`,
      `Rating: ${safeRating}`,
      `Name: ${safeName || 'Anonymous'}`,
      '',
      'Feedback Message:',
      safeMessage,
    ];

    const encodedSubject = encodeURIComponent(subject);
    const encodedBody = encodeURIComponent(bodyLines.join('\r\n'));
    return `mailto:${CONTACT_EMAIL}?subject=${encodedSubject}&body=${encodedBody}`;
  };

  const handleSubmit = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setValidationError(null);

    const mailtoHref = buildMailtoHref();
    if (!mailtoHref) {
      setValidationError('Please enter a feedback message before opening your email client.');
      return;
    }

    // Trigger user's local email application via standard mailto anchor click
    const anchor = document.createElement('a');
    anchor.href = mailtoHref;
    anchor.rel = 'noopener noreferrer';
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);

    // Inform user honestly that their email draft was prepared and must be sent in their email app
    setDraftOpenedNotice(true);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/85 backdrop-blur-md animate-fadeIn"
      role="dialog"
      aria-modal="true"
      aria-labelledby="feedback-modal-heading"
    >
      <div className="w-full max-w-lg max-h-[88dvh] bg-zinc-950 border border-zinc-800 rounded-2xl text-zinc-100 shadow-2xl flex flex-col overflow-hidden">
        {/* Top Bar */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-zinc-900 shrink-0">
          <div className="flex items-center gap-2.5">
            <MessageSquare className="w-4 h-4 text-white" />
            <span className="text-xs font-mono text-zinc-400">Living Portrait AI · Feedback</span>
          </div>
          <button
            onClick={onClose}
            aria-label="Close Feedback Page"
            className="p-1.5 rounded-lg text-zinc-400 hover:text-white hover:bg-zinc-900 transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Scrollable Form Content */}
        <form onSubmit={handleSubmit} className="p-6 overflow-y-auto flex flex-col gap-5">
          {/* Exact Heading & Supporting Message */}
          <div className="flex flex-col gap-2">
            <h2
              id="feedback-modal-heading"
              className="text-lg sm:text-xl font-semibold tracking-tight text-white"
            >
              Your feedback matters.
            </h2>
            <p className="text-xs sm:text-sm text-zinc-400 leading-relaxed">
              Enjoying Living Portrait AI? If you like my work, I&apos;d love to hear from you. Your
              feedback, suggestions, and ideas help me improve this experience and create something
              even better.
            </p>
          </div>

          {/* Feedback Category */}
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-zinc-300">Feedback Category</label>
            <div className="grid grid-cols-2 gap-2">
              {FEEDBACK_CATEGORIES.map((cat) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => {
                    setCategory(cat);
                    setDraftOpenedNotice(false);
                  }}
                  className={`min-h-[40px] px-3 py-2 text-xs font-medium rounded-xl border text-left truncate transition-colors cursor-pointer ${
                    category === cat
                      ? 'bg-white text-black border-white'
                      : 'bg-black text-zinc-300 border-zinc-800 hover:border-zinc-700'
                  }`}
                >
                  {cat}
                </button>
              ))}
            </div>
          </div>

          {/* Optional Name & Optional 5-Star Rating Row */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="flex flex-col gap-1.5">
              <label htmlFor="feedback-name" className="text-xs font-medium text-zinc-300">
                Name <span className="text-zinc-500 font-normal">(optional)</span>
              </label>
              <input
                id="feedback-name"
                type="text"
                maxLength={MAX_NAME_LENGTH}
                value={name}
                onChange={(e) => {
                  setName(e.target.value);
                  setDraftOpenedNotice(false);
                }}
                placeholder="Your name"
                className="min-h-[42px] px-3.5 py-2 text-xs text-white bg-black border border-zinc-800 rounded-xl focus:outline-none focus:border-zinc-500 placeholder:text-zinc-600"
              />
            </div>

            <div className="flex flex-col gap-1.5">
              <span className="text-xs font-medium text-zinc-300">
                Rating <span className="text-zinc-500 font-normal">(optional)</span>
              </span>
              <div className="min-h-[42px] px-3 bg-black border border-zinc-800 rounded-xl flex items-center justify-between">
                <div className="flex items-center gap-1">
                  {[1, 2, 3, 4, 5].map((star) => {
                    const active = (hoveredStar || rating) >= star;
                    return (
                      <button
                        key={star}
                        type="button"
                        onClick={() => {
                          setRating((prev) => (prev === star ? 0 : star));
                          setDraftOpenedNotice(false);
                        }}
                        onMouseEnter={() => setHoveredStar(star)}
                        onMouseLeave={() => setHoveredStar(0)}
                        aria-label={`Rate ${star} out of 5 stars`}
                        className="p-1 text-zinc-500 hover:text-white transition-colors cursor-pointer"
                      >
                        <Star
                          className={`w-4 h-4 ${
                            active ? 'fill-white text-white' : 'text-zinc-600'
                          }`}
                        />
                      </button>
                    );
                  })}
                </div>
                {rating > 0 && (
                  <span className="text-[11px] font-mono text-zinc-400">{rating}/5</span>
                )}
              </div>
            </div>
          </div>

          {/* Feedback Message Field */}
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between">
              <label htmlFor="feedback-message" className="text-xs font-medium text-zinc-300">
                Your Message
              </label>
              <span className="text-[11px] font-mono tabular-nums text-zinc-500">
                {message.length} / {MAX_MESSAGE_LENGTH}
              </span>
            </div>
            <textarea
              id="feedback-message"
              rows={4}
              maxLength={MAX_MESSAGE_LENGTH}
              value={message}
              onChange={(e) => {
                setMessage(e.target.value);
                setValidationError(null);
                setDraftOpenedNotice(false);
              }}
              placeholder="Share your thoughts, feature suggestions, or report an issue..."
              className="w-full p-3.5 text-xs text-white bg-black border border-zinc-800 rounded-xl focus:outline-none focus:border-zinc-500 placeholder:text-zinc-600 resize-y leading-relaxed"
            />
          </div>

          {validationError && (
            <div className="p-3 rounded-xl bg-zinc-900 border border-zinc-700 text-xs text-zinc-200">
              {validationError}
            </div>
          )}

          {draftOpenedNotice && (
            <div className="p-3.5 rounded-xl bg-zinc-900/90 border border-zinc-700 text-xs text-zinc-200 leading-relaxed flex flex-col gap-1">
              <p className="font-medium text-white">Email draft prepared in your email app.</p>
              <p className="text-zinc-400">
                Please review and click <strong>Send</strong> inside your email application to
                deliver your message to{' '}
                <a
                  href={`mailto:${CONTACT_EMAIL}`}
                  className="text-white underline underline-offset-4 font-mono"
                >
                  {CONTACT_EMAIL}
                </a>
                .
              </p>
            </div>
          )}

          {/* Small Privacy Notice */}
          <div className="p-3.5 rounded-xl bg-zinc-900/50 border border-zinc-800/80 flex items-start gap-2.5 text-[11px] text-zinc-400 leading-relaxed">
            <ShieldCheck className="w-4 h-4 text-zinc-300 shrink-0 mt-0.5" />
            <p>
              Feedback is voluntarily shared through your own email application addressed to{' '}
              <a
                href={`mailto:${CONTACT_EMAIL}`}
                className="text-zinc-200 underline underline-offset-4 font-mono"
              >
                {CONTACT_EMAIL}
              </a>
              . No photographs, videos, camera footage, or facial landmarks are ever attached or
              transmitted.
            </p>
          </div>

          {/* Primary Send Feedback Button */}
          <div className="flex items-center justify-end gap-2.5 pt-1">
            <button
              type="button"
              onClick={onClose}
              className="min-h-[44px] px-4 py-2 text-xs font-medium text-zinc-300 bg-zinc-900 hover:bg-zinc-800 hover:text-white border border-zinc-800 rounded-xl transition-colors cursor-pointer"
            >
              Cancel
            </button>
            <button
              type="submit"
              className="min-h-[44px] px-5 py-2 text-xs font-medium text-black bg-white hover:bg-zinc-200 rounded-xl transition-colors flex items-center justify-center gap-2 cursor-pointer"
            >
              <Mail className="w-3.5 h-3.5" />
              Send Feedback
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
