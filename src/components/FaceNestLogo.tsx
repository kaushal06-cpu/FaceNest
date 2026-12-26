import type { LogoVariant } from '../types/facenest';

interface FaceNestLogoProps {
  size?: number;
  variant?: LogoVariant;
  className?: string;
}

/**
 * Three hand-drawn-style single-color SVG logo options: a nest of uneven ink
 * strokes around an oval face. All three stay crisp at 24px in both Light and
 * Dark themes with zero gradients, glow, or fills.
 */
export function FaceNestLogo({ size = 24, variant = 'woven', className = '' }: FaceNestLogoProps) {
  if (variant === 'brush') {
    // Option B: bold calligraphic ink cradle with open top edge
    return (
      <svg
        width={size}
        height={size}
        viewBox="0 0 24 24"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className={className}
        aria-label="FaceNest mark — Brush"
        role="img"
      >
        <path
          d="M2.6 10.6C2.4 17.3 6.9 21.3 12.7 21C18.1 20.7 21.7 16.5 21.3 10.4"
          stroke="currentColor"
          strokeWidth="2.1"
          strokeLinecap="round"
        />
        <path
          d="M4.2 8.2C6.4 4.1 11.4 2.4 16.4 3.9C18.4 4.5 19.8 5.6 20.5 7.2"
          stroke="currentColor"
          strokeWidth="1.5"
          strokeLinecap="round"
        />
        <path
          d="M4.9 14.5C7.9 18.6 15.8 18.9 19.4 14.4"
          stroke="currentColor"
          strokeWidth="1.2"
          strokeLinecap="round"
        />
        <path
          d="M12.1 6.7C9.6 6.8 8 8.9 8.1 11.6C8.2 14.3 9.9 16.2 12 16.1C14.2 16 15.9 14 15.9 11.3C15.9 8.6 14.4 6.6 12.1 6.7Z"
          stroke="currentColor"
          strokeWidth="1.65"
          strokeLinecap="round"
        />
      </svg>
    );
  }

  if (variant === 'etched') {
    // Option C: dry-pen cross-woven nest of four uneven strokes
    return (
      <svg
        width={size}
        height={size}
        viewBox="0 0 24 24"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className={className}
        aria-label="FaceNest mark — Etched"
        role="img"
      >
        <path
          d="M2.8 12.6C3.5 18.1 8.4 21 14.8 19.8C18.9 19 21.1 16.2 21.2 12.4"
          stroke="currentColor"
          strokeWidth="1.4"
          strokeLinecap="round"
        />
        <path
          d="M20.6 9.8C19.3 4.6 14.4 2.5 8.8 3.8C5.4 4.6 3.2 7.1 2.9 10.1"
          stroke="currentColor"
          strokeWidth="1.4"
          strokeLinecap="round"
        />
        <path
          d="M4.1 15.6C7.6 18.8 14.9 19.6 19.2 15.8"
          stroke="currentColor"
          strokeWidth="1.15"
          strokeLinecap="round"
        />
        <path
          d="M6.4 5.7C10.1 3.7 15.2 4.3 18.3 7.6"
          stroke="currentColor"
          strokeWidth="1.1"
          strokeLinecap="round"
        />
        <ellipse
          cx="12"
          cy="11.6"
          rx="3.6"
          ry="4.8"
          transform="rotate(-5 12 11.6)"
          stroke="currentColor"
          strokeWidth="1.55"
        />
      </svg>
    );
  }

  // Option A (default): Woven hand-inked twigs cradling an oval face
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="FaceNest mark — Woven"
      role="img"
    >
      <path
        d="M3 11.5C3.5 18.7 10.1 21.4 17.7 19.1C20.2 18.3 21.2 15.9 20.9 13"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
      <path
        d="M20.2 10.2C19.5 4.4 13.5 2.4 7.3 4.5C4.2 5.5 2.8 8.3 3.5 11.2"
        stroke="currentColor"
        strokeWidth="1.65"
        strokeLinecap="round"
      />
      <path
        d="M5.5 16.5C8.8 19.2 15.4 18.7 18.7 15C20.1 13.4 20.5 11.5 19.7 9.6"
        stroke="currentColor"
        strokeWidth="1.25"
        strokeLinecap="round"
      />
      <path
        d="M11.8 6.9C9.7 7.1 8.3 9.1 8.4 11.6C8.5 14 10 15.9 12.1 15.9C14.1 15.8 15.5 13.9 15.5 11.4C15.5 8.8 13.9 6.8 11.8 6.9Z"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
      />
    </svg>
  );
}

export const LOGO_OPTIONS: Array<{
  id: LogoVariant;
  code: string;
  name: string;
  note: string;
}> = [
  {
    id: 'woven',
    code: 'Option A',
    name: 'Woven Twigs',
    note: 'Three uneven overlapping arcs wrapping a hand-drawn oval face.',
  },
  {
    id: 'brush',
    code: 'Option B',
    name: 'Calligraphic Cradle',
    note: 'A heavier lower ink cradle balanced with fine open crown strokes.',
  },
  {
    id: 'etched',
    code: 'Option C',
    name: 'Etched Field Mark',
    note: 'Four dry-pen strokes around a slightly tilted portrait oval.',
  },
];
