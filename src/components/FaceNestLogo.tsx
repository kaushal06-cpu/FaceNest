interface FaceNestLogoProps {
  size?: number;
  className?: string;
}

/**
 * Clean flat single-color vector mark: three uneven strokes woven into a nest
 * around a simple oval face. Legible at 24px.
 */
export function FaceNestLogo({ size = 24, className = '' }: FaceNestLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="FaceNest"
      role="img"
    >
      {/* Three uneven strokes woven into a nest */}
      <path
        d="M3 11.4C3.4 18.6 10 21.4 17.6 19.1C20.2 18.2 21.2 15.8 20.9 13"
        stroke="currentColor"
        strokeWidth="1.75"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M20.1 10.2C19.5 4.4 13.4 2.3 7.2 4.4C4.2 5.4 2.8 8.2 3.5 11.2"
        stroke="currentColor"
        strokeWidth="1.75"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M5.6 16.6C8.8 19.1 15.4 18.7 18.7 15C20.1 13.4 20.5 11.4 19.7 9.6"
        stroke="currentColor"
        strokeWidth="1.35"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      {/* Simple oval face inside */}
      <ellipse
        cx="12"
        cy="11.4"
        rx="3.7"
        ry="4.6"
        stroke="currentColor"
        strokeWidth="1.6"
      />
    </svg>
  );
}
