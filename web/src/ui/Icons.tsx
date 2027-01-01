import type { SVGProps } from "react";

type IconProps = SVGProps<SVGSVGElement> & { size?: number };

function BaseIcon({
  size = 15,
  children,
  ...rest
}: IconProps & { children: React.ReactNode }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      style={{ flexShrink: 0, ...rest.style }}
      {...rest}
    >
      {children}
    </svg>
  );
}

export function IconSpark(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M12 3l1.9 5.3L19 10.2l-5.1 1.9L12 17.5l-1.9-5.4L5 10.2l5.1-1.9L12 3z" />
      <path d="M19 3l.6 1.7L21.3 5.3l-1.7.6L19 7.6l-.6-1.7-1.7-.6 1.7-.6L19 3z" />
    </BaseIcon>
  );
}

export function IconStop(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <rect x="6" y="6" width="12" height="12" rx="2.5" fill="currentColor" stroke="none" />
    </BaseIcon>
  );
}

export function IconSliders(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M2 14h4M10 8h4M18 16h4" />
    </BaseIcon>
  );
}

export function IconWorkflow(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <rect x="3" y="4" width="6" height="5" rx="1.5" />
      <rect x="15" y="4" width="6" height="5" rx="1.5" />
      <rect x="9" y="15" width="6" height="5" rx="1.5" />
      <path d="M9 6.5h6M12 9v6" />
    </BaseIcon>
  );
}

export function IconSidebar(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <rect x="3" y="4" width="18" height="16" rx="2.5" />
      <path d="M9 4v16" />
    </BaseIcon>
  );
}

export function IconSun(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2.5M12 19.5V22M4.93 4.93l1.77 1.77M17.3 17.3l1.77 1.77M2 12h2.5M19.5 12H22M4.93 19.07l1.77-1.77M17.3 6.7l1.77-1.77" />
    </BaseIcon>
  );
}

export function IconMoon(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M21 12.8A8.5 8.5 0 1 1 11.2 3a6.6 6.6 0 0 0 9.8 9.8z" />
    </BaseIcon>
  );
}

export function IconMonitor(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <rect x="3" y="4" width="18" height="12" rx="2" />
      <path d="M8 20h8M12 16v4" />
    </BaseIcon>
  );
}

export function IconGlobe(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <circle cx="12" cy="12" r="9" />
      <path d="M3 12h18M12 3a13.5 13.5 0 0 1 0 18M12 3a13.5 13.5 0 0 0 0 18" />
    </BaseIcon>
  );
}

export function IconMore(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <circle cx="5" cy="12" r="1.4" fill="currentColor" stroke="none" />
      <circle cx="12" cy="12" r="1.4" fill="currentColor" stroke="none" />
      <circle cx="19" cy="12" r="1.4" fill="currentColor" stroke="none" />
    </BaseIcon>
  );
}

export function IconChevronUp(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M18 15l-6-6-6 6" />
    </BaseIcon>
  );
}

export function IconChevronDown(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M6 9l6 6 6-6" />
    </BaseIcon>
  );
}

export function IconChevronLeft(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M15 18l-6-6 6-6" />
    </BaseIcon>
  );
}

export function IconChevronRight(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M9 18l6-6-6-6" />
    </BaseIcon>
  );
}

export function IconCheck(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M5 12.5l4.5 4.5L19 7.5" />
    </BaseIcon>
  );
}

export function IconClose(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M18 6L6 18M6 6l12 12" />
    </BaseIcon>
  );
}

export function IconPlus(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M12 5v14M5 12h14" />
    </BaseIcon>
  );
}

export function IconMinus(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M5 12h14" />
    </BaseIcon>
  );
}

export function IconDice(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <rect x="3" y="3" width="18" height="18" rx="3.5" />
      <circle cx="8.5" cy="8.5" r="1" fill="currentColor" stroke="none" />
      <circle cx="15.5" cy="8.5" r="1" fill="currentColor" stroke="none" />
      <circle cx="12" cy="12" r="1" fill="currentColor" stroke="none" />
      <circle cx="8.5" cy="15.5" r="1" fill="currentColor" stroke="none" />
      <circle cx="15.5" cy="15.5" r="1" fill="currentColor" stroke="none" />
    </BaseIcon>
  );
}

export function IconSwap(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M7 10l-3 3 3 3M4 13h11M17 14l3-3-3-3M20 11H9" />
    </BaseIcon>
  );
}

export function IconCopy(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <rect x="9" y="9" width="11" height="11" rx="2" />
      <path d="M5 15H4a1.5 1.5 0 0 1-1.5-1.5V4A1.5 1.5 0 0 1 4 2.5h9.5A1.5 1.5 0 0 1 15 4v1" />
    </BaseIcon>
  );
}

export function IconDownload(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M12 3v12M7.5 10.5L12 15l4.5-4.5M4 18.5h16" />
    </BaseIcon>
  );
}

export function IconUpload(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M12 15V3M7.5 7.5L12 3l4.5 4.5M4 18.5h16" />
    </BaseIcon>
  );
}

export function IconTrash(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M4 6h16M9 6V4h6v2M7 6l.8 13.2A1.5 1.5 0 0 0 9.3 20.5h5.4a1.5 1.5 0 0 0 1.5-1.3L17 6" />
    </BaseIcon>
  );
}

export function IconZoomIn(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <circle cx="11" cy="11" r="7" />
      <path d="M20 20l-4.2-4.2M11 8v6M8 11h6" />
    </BaseIcon>
  );
}

export function IconZoomOut(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <circle cx="11" cy="11" r="7" />
      <path d="M20 20l-4.2-4.2M8 11h6" />
    </BaseIcon>
  );
}

export function IconMaximize(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7" />
    </BaseIcon>
  );
}

export function IconRefresh(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M20 12a8 8 0 1 1-2.3-5.7L20 8.5M20 4v4.5h-4.5" />
    </BaseIcon>
  );
}

export function IconReuse(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M4 12a8 8 0 0 1 13.7-5.6L20 8.5M20 4v4.5h-4.5M20 12a8 8 0 0 1-13.7 5.6L4 15.5M4 20v-4.5h4.5" />
    </BaseIcon>
  );
}

export function IconInfo(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 16v-4.5M12 8h.01" />
    </BaseIcon>
  );
}

export function IconHelp(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <circle cx="12" cy="12" r="9" />
      <path d="M9.5 9.2a2.5 2.5 0 0 1 4.8.9c0 1.6-2.3 2.1-2.3 3.4M12 17h.01" />
    </BaseIcon>
  );
}

export function IconImage(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <rect x="3" y="4" width="18" height="16" rx="2.5" />
      <circle cx="8.5" cy="9.5" r="1.5" />
      <path d="M21 15.5l-4.8-4.5-6.2 6-3-2.5L3 18" />
    </BaseIcon>
  );
}

export function IconLayers(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M12 3l9 4.5-9 4.5-9-4.5L12 3z" />
      <path d="M3 12l9 4.5 9-4.5" />
      <path d="M3 16.5L12 21l9-4.5" />
    </BaseIcon>
  );
}

export function IconFilmstrip(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <rect x="3" y="5" width="18" height="14" rx="2" />
      <path d="M3 9h18M3 15h18M8 5v14M16 5v14" />
    </BaseIcon>
  );
}

export function IconGrid(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <rect x="3.5" y="3.5" width="7" height="7" rx="1.5" />
      <rect x="13.5" y="3.5" width="7" height="7" rx="1.5" />
      <rect x="3.5" y="13.5" width="7" height="7" rx="1.5" />
      <rect x="13.5" y="13.5" width="7" height="7" rx="1.5" />
    </BaseIcon>
  );
}

export function IconMinimize(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M4 14h6v6M20 10h-6V4M14 10l7-7M10 14l-7 7" />
    </BaseIcon>
  );
}

export function IconHeart({
  filled = false,
  ...p
}: IconProps & { filled?: boolean }) {
  return (
    <BaseIcon {...p}>
      <path
        d="M12 20.4l-1.35-1.23C5.6 14.6 2.5 11.78 2.5 8.35 2.5 5.54 4.7 3.4 7.45 3.4c1.62 0 3.17.76 4.55 2.02C13.38 4.16 14.93 3.4 16.55 3.4 19.3 3.4 21.5 5.54 21.5 8.35c0 3.43-3.1 6.25-8.15 10.82L12 20.4z"
        fill={filled ? "currentColor" : "none"}
      />
    </BaseIcon>
  );
}

export function IconStar({
  filled = false,
  ...p
}: IconProps & { filled?: boolean }) {
  return (
    <BaseIcon {...p}>
      <path
        d="M12 3.2l2.68 5.43 6 .87-4.34 4.23 1.02 5.97L12 16.88 6.64 19.7l1.02-5.97L3.32 9.5l6-.87L12 3.2z"
        fill={filled ? "currentColor" : "none"}
      />
    </BaseIcon>
  );
}

export function IconCheckSquare(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <rect x="3.5" y="3.5" width="17" height="17" rx="3" />
      <path d="M8 12.2l2.7 2.8 5.5-5.8" />
    </BaseIcon>
  );
}

export function IconSearch(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <circle cx="11" cy="11" r="7" />
      <path d="M20 20l-4.2-4.2" />
    </BaseIcon>
  );
}

export function IconQueue(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <path d="M4 6h16M4 12h11M4 18h8" />
      <path d="M17.5 13.5l3 2.25-3 2.25v-4.5z" fill="currentColor" stroke="none" />
    </BaseIcon>
  );
}

export function IconGrip(p: IconProps) {
  return (
    <BaseIcon {...p}>
      <circle cx="9" cy="6" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="15" cy="6" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="9" cy="12" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="15" cy="12" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="9" cy="18" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="15" cy="18" r="1.2" fill="currentColor" stroke="none" />
    </BaseIcon>
  );
}
