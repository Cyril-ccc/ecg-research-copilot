import React from "react";

interface IconProps {
  size?: number;
  className?: string;
}

export function EcgBrandLogo({ size = 34 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="ecgLogoGrad" x1="4" y1="4" x2="36" y2="36" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#0D9488" />
          <stop offset="100%" stopColor="#0284C7" />
        </linearGradient>
      </defs>
      <rect x="2" y="2" width="36" height="36" rx="10" fill="url(#ecgLogoGrad)" />
      <rect x="3" y="3" width="34" height="34" rx="9" stroke="rgba(255,255,255,0.22)" strokeWidth="1.2" />
      <path
        d="M6.5 21.5H12L14.8 14.5L18.4 28.5L22.2 10.5L25.4 23.5L27.6 19.5H33.5"
        stroke="#FFFFFF"
        strokeWidth="2.3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="33.5" cy="19.5" r="2" fill="#99F6E4" />
    </svg>
  );
}

export function HeartWaveformIllustration({ width = 180 }: { width?: number }) {
  const height = Math.round(width * 0.62);
  return (
    <svg
      width={width}
      height={height}
      viewBox="0 0 220 136"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <rect x="10" y="14" width="200" height="108" rx="16" fill="#F0FDFA" stroke="#CCFBF1" strokeWidth="1.5" />
      <path d="M24 44H196M24 68H196M24 92H196" stroke="#E2E8F0" strokeWidth="1" strokeDasharray="3 4" />
      <path d="M58 26V110M110 26V110M162 26V110" stroke="#E2E8F0" strokeWidth="1" strokeDasharray="3 4" />
      <path
        d="M24 72H60L69 54L79 90L90 36L101 86L109 64H134"
        stroke="#0D9488"
        strokeWidth="2.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="134" cy="64" r="4" fill="#0D9488" />
      <path
        d="M164 42L184 50V66C184 79 175 89.5 164 94C153 89.5 144 79 144 66V50L164 42Z"
        fill="#FFFFFF"
        stroke="#0284C7"
        strokeWidth="2"
      />
      <path
        d="M156 67L161.5 72.5L173 61"
        stroke="#059669"
        strokeWidth="2.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function ShieldCheckIcon({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path
        d="M10 2.2L16.5 4.8V9.6C16.5 13.7 13.7 17.1 10 18.2C6.3 17.1 3.5 13.7 3.5 9.6V4.8L10 2.2Z"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinejoin="round"
      />
      <path d="M7.1 10.2L9.1 12.2L13.1 8.1" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function ShieldAlertIcon({ size = 18, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path
        d="M10 2.2L16.5 4.8V9.6C16.5 13.7 13.7 17.1 10 18.2C6.3 17.1 3.5 13.7 3.5 9.6V4.8L10 2.2Z"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinejoin="round"
      />
      <path d="M10 6.8V10.6" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
      <circle cx="10" cy="13.4" r="1" fill="currentColor" />
    </svg>
  );
}

export function PulseActivityIcon({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path
        d="M2.5 10H5.8L7.7 5.2L10.3 15.2L12.6 8.1L14.2 10H17.5"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function DatabaseIcon({ size = 15, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <ellipse cx="10" cy="5" rx="6.2" ry="2.4" stroke="currentColor" strokeWidth="1.6" />
      <path d="M3.8 5V10C3.8 11.3 6.6 12.4 10 12.4C13.4 12.4 16.2 11.3 16.2 10V5" stroke="currentColor" strokeWidth="1.6" />
      <path d="M3.8 10V15C3.8 16.3 6.6 17.4 10 17.4C13.4 17.4 16.2 16.3 16.2 15V10" stroke="currentColor" strokeWidth="1.6" />
    </svg>
  );
}

export function SqlCodeIcon({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <rect x="2.5" y="3.5" width="15" height="13" rx="2.5" stroke="currentColor" strokeWidth="1.6" />
      <path d="M7.5 8L5.2 10L7.5 12" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M12.5 8L14.8 10L12.5 12" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M10.8 7.5L9.2 12.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  );
}

export function SparkPlanIcon({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path
        d="M10 2.5L11.7 7.3L16.5 9L11.7 10.7L10 15.5L8.3 10.7L3.5 9L8.3 7.3L10 2.5Z"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinejoin="round"
      />
      <path d="M15.8 13.8L16.4 15.4L18 16L16.4 16.6L15.8 18.2L15.2 16.6L13.6 16L15.2 15.4L15.8 13.8Z" fill="currentColor" />
    </svg>
  );
}

export function ChartBarIcon({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path d="M3 16.5H17" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
      <rect x="4.5" y="10" width="2.8" height="4.5" rx="0.8" stroke="currentColor" strokeWidth="1.5" />
      <rect x="8.8" y="6.2" width="2.8" height="8.3" rx="0.8" stroke="currentColor" strokeWidth="1.5" />
      <rect x="13.1" y="3.8" width="2.8" height="10.7" rx="0.8" stroke="currentColor" strokeWidth="1.5" />
    </svg>
  );
}

export function SlidersIcon({ size = 15, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path d="M3.5 6H16.5M3.5 14H16.5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
      <circle cx="7.5" cy="6" r="2" fill="#fff" stroke="currentColor" strokeWidth="1.6" />
      <circle cx="12.5" cy="14" r="2" fill="#fff" stroke="currentColor" strokeWidth="1.6" />
    </svg>
  );
}

export function CopyIcon({ size = 15, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <rect x="7" y="7" width="9.5" height="9.5" rx="2" stroke="currentColor" strokeWidth="1.6" />
      <path d="M13 7V5.2C13 4.2 12.2 3.5 11.2 3.5H5.2C4.2 3.5 3.5 4.2 3.5 5.2V11.2C3.5 12.2 4.2 13 5.2 13H7" stroke="currentColor" strokeWidth="1.6" />
    </svg>
  );
}

export function RefreshIcon({ size = 15, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path
        d="M16.2 9.5C16.2 13.1 13.4 16 9.8 16C6.9 16 4.5 14.1 3.7 11.5M3.8 10.5C3.8 6.9 6.6 4 10.2 4C12.7 4 14.9 5.5 15.9 7.6"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
      />
      <path d="M16.4 4.8V7.8H13.4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function ClockIcon({ size = 15, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <circle cx="10" cy="10" r="7" stroke="currentColor" strokeWidth="1.6" />
      <path d="M10 6.2V10.3L12.7 12" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function SendArrowIcon({ size = 15, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path
        d="M3.2 10L16.8 3.6L13.5 16.8L9.6 11.6L3.2 10Z"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function FileDocIcon({ size = 15, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path
        d="M5 3.2H11.5L15 6.7V16.8H5V3.2Z"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinejoin="round"
      />
      <path d="M11.3 3.4V7H14.8" stroke="currentColor" strokeWidth="1.5" />
      <path d="M7.5 10.5H12.5M7.5 13.3H11" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  );
}

export function CloseIcon({ size = 16, className }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className} aria-hidden="true">
      <path d="M5.5 5.5L14.5 14.5M14.5 5.5L5.5 14.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}
