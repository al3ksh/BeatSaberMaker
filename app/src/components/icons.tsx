import type React from "react";

/** The things of a map, drawn in the line style of the Lucide icons. */
function icon(children: React.ReactNode) {
  return function MapIcon(props: React.SVGProps<SVGSVGElement>) {
    return (
      <svg
        viewBox="0 0 24 24"
        width="24"
        height="24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
        {...props}
      >
        {children}
      </svg>
    );
  };
}

export const NoteIcon = icon(
  <>
    <rect x="3" y="3" width="18" height="18" rx="4" />
    <path d="M7.5 7.5h9L12 12z" fill="currentColor" />
  </>,
);

export const WallIcon = icon(<path d="M9 3h10v14H9zM9 3 5 7v14l4-4M5 21h10l4-4" />);

export const ArcIcon = icon(
  <>
    <path d="M5.5 16C6 6 18 18 18.5 8" />
    <rect x="3" y="16" width="5" height="5" rx="1.2" />
    <rect x="16" y="3" width="5" height="5" rx="1.2" />
  </>,
);

export const BombIcon = icon(
  <>
    <circle cx="12" cy="12" r="4.5" />
    <path d="M12 2.5v5M12 16.5v5M2.5 12h5M16.5 12h5M5.3 5.3l3.5 3.5M15.2 15.2l3.5 3.5M18.7 5.3l-3.5 3.5M8.8 15.2l-3.5 3.5" />
  </>,
);
