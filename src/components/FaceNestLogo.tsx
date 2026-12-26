interface FaceNestLogoProps {
  size?: number;
  className?: string;
}

export function FaceNestLogo({ size = 40, className = '' }: FaceNestLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="FaceNest logo"
      role="img"
    >
      <defs>
        <linearGradient id="fn-grad-primary" x1="8" y1="8" x2="56" y2="56" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#7C3AED" />
          <stop offset="55%" stopColor="#6366F1" />
          <stop offset="100%" stopColor="#06B6D4" />
        </linearGradient>
        <linearGradient id="fn-grad-face" x1="24" y1="26" x2="44" y2="48" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#C4B5FD" />
          <stop offset="100%" stopColor="#22D3EE" />
        </linearGradient>
        <filter id="fn-glow" x="-30%" y="-30%" width="160%" height="160%">
          <feGaussianBlur stdDeviation="2.4" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
      </defs>

      {/* Deep navy rounded square backdrop */}
      <rect width="64" height="64" rx="16" fill="#070B16" />
      <rect
        x="0.75"
        y="0.75"
        width="62.5"
        height="62.5"
        rx="15.25"
        stroke="url(#fn-grad-primary)"
        strokeOpacity="0.35"
        strokeWidth="1.5"
      />

      {/* Back overlapping rounded frame (folder back left) */}
      <rect
        x="9"
        y="17"
        width="32"
        height="31"
        rx="7.5"
        fill="#1E1B4B"
        fillOpacity="0.55"
        stroke="#7C3AED"
        strokeOpacity="0.6"
        strokeWidth="2"
      />

      {/* Middle overlapping rounded frame (folder tab elevated center) */}
      <rect
        x="16"
        y="12"
        width="34"
        height="33"
        rx="8"
        fill="#0F172A"
        fillOpacity="0.7"
        stroke="#818CF8"
        strokeOpacity="0.72"
        strokeWidth="2"
      />

      {/* Front overlapping rounded frame (folder body right) */}
      <rect
        x="13"
        y="21"
        width="40"
        height="31"
        rx="8.5"
        fill="#0B1120"
        fillOpacity="0.92"
        stroke="url(#fn-grad-primary)"
        strokeWidth="2.4"
      />

      {/* Glowing minimalist face outline inside the front folder frame */}
      <g filter="url(#fn-glow)">
        <path
          d="M26 30.5V35.2C26 39.8 29.1 43.2 33 43.2C36.9 43.2 40 39.8 40 35.2V30.5"
          stroke="url(#fn-grad-face)"
          strokeWidth="2.3"
          strokeLinecap="round"
        />
        <path
          d="M33 32.5V36.8L31.4 37.8"
          stroke="url(#fn-grad-face)"
          strokeWidth="1.9"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <circle cx="29.4" cy="32.2" r="1.45" fill="#C4B5FD" />
        <circle cx="36.6" cy="32.2" r="1.45" fill="#22D3EE" />
        <path
          d="M29.8 39.6C30.8 40.6 31.8 41 33 41C34.2 41 35.2 40.6 36.2 39.6"
          stroke="#22D3EE"
          strokeWidth="1.8"
          strokeLinecap="round"
        />
      </g>
    </svg>
  );
}
