import type { SVGProps } from "react";

type IconProps = SVGProps<SVGSVGElement>;

export function IconSpark(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.7" {...props}>
      <path d="M10 2.5L12.1 7.9L17.5 10L12.1 12.1L10 17.5L7.9 12.1L2.5 10L7.9 7.9L10 2.5Z" strokeLinejoin="round" />
    </svg>
  );
}

export function IconZoomIn(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.7" {...props}>
      <circle cx="9" cy="9" r="5.5" />
      <path d="M13.2 13.2L17 17M9 6.5V11.5M6.5 9H11.5" strokeLinecap="round" />
    </svg>
  );
}

export function IconZoomOut(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.7" {...props}>
      <circle cx="9" cy="9" r="5.5" />
      <path d="M13.2 13.2L17 17M6.5 9H11.5" strokeLinecap="round" />
    </svg>
  );
}

export function IconCopy(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" {...props}>
      <rect x="7" y="7" width="9.5" height="9.5" rx="2" />
      <path d="M13 7V5a1.5 1.5 0 0 0-1.5-1.5H5A1.5 1.5 0 0 0 3.5 5v6.5A1.5 1.5 0 0 0 5 13h2" />
    </svg>
  );
}

export function IconSave(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" {...props}>
      <path d="M10 3.5V12.5M10 12.5L6.5 9M10 12.5L13.5 9" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M3.5 13.5V15.5A1.5 1.5 0 0 0 5 17H15A1.5 1.5 0 0 0 16.5 15.5V13.5" strokeLinecap="round" />
    </svg>
  );
}

export function IconTrash(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" {...props}>
      <path d="M3.5 5.5H16.5M8 3.5H12M5.5 5.5L6.2 15.8A1.5 1.5 0 0 0 7.7 17.2H12.3A1.5 1.5 0 0 0 13.8 15.8L14.5 5.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function IconRefresh(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" {...props}>
      <path d="M16 10A6 6 0 1 1 14.2 5.7M16 3.5V6.5H13" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function IconDice(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" {...props}>
      <rect x="3.5" y="3.5" width="13" height="13" rx="2.5" />
      <circle cx="7.5" cy="7.5" r="0.9" fill="currentColor" stroke="none" />
      <circle cx="12.5" cy="7.5" r="0.9" fill="currentColor" stroke="none" />
      <circle cx="10" cy="10" r="0.9" fill="currentColor" stroke="none" />
      <circle cx="7.5" cy="12.5" r="0.9" fill="currentColor" stroke="none" />
      <circle cx="12.5" cy="12.5" r="0.9" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconWorkflow(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" {...props}>
      <rect x="2.5" y="7" width="4.5" height="6" rx="1.2" />
      <rect x="13" y="3" width="4.5" height="5" rx="1.2" />
      <rect x="13" y="12" width="4.5" height="5" rx="1.2" />
      <path d="M7 10H10M10 10V5.5H13M10 10V14.5H13" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function IconImage(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" {...props}>
      <rect x="3" y="4" width="14" height="12" rx="2" />
      <circle cx="7.5" cy="8" r="1.2" />
      <path d="M4.5 14.5L8.5 10.8L11.5 13.5L13.5 11.8L16.5 14.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function IconSwap(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" {...props}>
      <path d="M4 7.5H15.5M15.5 7.5L12.5 4.5M16 12.5H4.5M4.5 12.5L7.5 15.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function IconClose(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.8" {...props}>
      <path d="M5 5L15 15M15 5L5 15" strokeLinecap="round" />
    </svg>
  );
}

export function IconChevronLeft(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.8" {...props}>
      <path d="M12.5 4.5L7 10L12.5 15.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function IconChevronRight(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.8" {...props}>
      <path d="M7.5 4.5L13 10L7.5 15.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function IconSliders(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" {...props}>
      <path d="M3.5 6H16.5M3.5 14H16.5" strokeLinecap="round" />
      <circle cx="7.5" cy="6" r="2" fill="currentColor" />
      <circle cx="12.5" cy="14" r="2" fill="currentColor" />
    </svg>
  );
}

export function IconSplit(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" {...props}>
      <rect x="3" y="4" width="14" height="12" rx="2" />
      <path d="M10 4V16" />
    </svg>
  );
}

export function IconReuse(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" {...props}>
      <path d="M4.5 10A5.5 5.5 0 0 1 14.2 6.5M14.5 3.5V6.8H11.2M15.5 10A5.5 5.5 0 0 1 5.8 13.5M5.5 16.5V13.2H8.8" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function IconInfo(props: IconProps) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" {...props}>
      <circle cx="10" cy="10" r="7" />
      <path d="M10 9V13.5" strokeLinecap="round" />
      <circle cx="10" cy="6.6" r="0.8" fill="currentColor" stroke="none" />
    </svg>
  );
}
