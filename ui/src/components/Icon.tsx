// Small stroke icon set (24×24 grid), drawn for this app.
const P: Record<string, string> = {
  cube: "M12 3 3 7.5v9L12 21l9-4.5v-9L12 3Zm0 0v0M3 7.5l9 4.5 9-4.5M12 12v9",
  camera: "M4 8h3l2-3h6l2 3h3v11H4V8Zm8 9a4 4 0 1 0 0-8 4 4 0 0 0 0 8Z",
  sparkles: "M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M6 18l2.5-2.5M15.5 8.5 18 6",
  shapes: "M4 14h7v7H4zM17.5 3 22 11h-9zM17.5 14a3.5 3.5 0 1 1 0 7 3.5 3.5 0 0 1 0-7Z",
  glasses: "M2 13a4 4 0 1 0 8 0 4 4 0 0 0-8 0Zm12 0a4 4 0 1 0 8 0 4 4 0 0 0-8 0ZM10 13c1-1 3-1 4 0M2 13 4 6M22 13l-2-7",
  film: "M4 4h16v16H4zM8 4v16M16 4v16M4 9h4M4 15h4M16 9h4M16 15h4",
  ruler: "m3 17 14-14 4 4L7 21l-4-4Zm4-4 2 2m1-5 2 2m1-5 2 2",
  code: "m8 8-5 4 5 4M16 8l5 4-5 4M14 4l-4 16",
  gamepad: "M6 8h12a4 4 0 0 1 4 4l-1 5a2 2 0 0 1-3.6 1L15 16H9l-2.4 2A2 2 0 0 1 3 17l-1-5a4 4 0 0 1 4-4Zm2 2v4m-2-2h4m6-1h.01M18 13h.01",
  bone: "M8 4a2.5 2.5 0 0 0-4 2.9A2.5 2.5 0 0 0 7 10.5l6.5 6.5a2.5 2.5 0 0 0 3.6 3 2.5 2.5 0 0 0 2.9-4 2.5 2.5 0 0 0-3.5-3L10 7A2.5 2.5 0 0 0 8 4Z",
  diamond: "M6 3h12l4 6-10 12L2 9l4-6Zm-4 6h20M12 21 8 9l4-6 4 6-4 12",
  play: "M7 4v16l13-8L7 4Z",
  folder: "M3 6a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6Z",
  file: "M6 2h8l5 5v15H6V2Zm8 0v5h5",
  download: "M12 3v12m0 0-5-5m5 5 5-5M4 19h16",
  trash: "M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13",
  gear: "M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6Zm7.4-1.5 1.6 1.2-2 3.4-1.9-.7a7 7 0 0 1-2.1 1.2L14.7 21h-4l-.3-2.4a7 7 0 0 1-2.1-1.2l-1.9.7-2-3.4 1.6-1.2a7 7 0 0 1 0-2.6L4.4 9.7l2-3.4 1.9.7a7 7 0 0 1 2.1-1.2L10.7 3h4l.3 2.4a7 7 0 0 1 2.1 1.2l1.9-.7 2 3.4-1.6 1.2a7 7 0 0 1 0 2.6Z",
  eye: "M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12Zm10 3a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z",
  x: "M6 6l12 12M18 6 6 18",
  check: "m5 12 5 5L20 7",
  alert: "M12 3 2 20h20L12 3Zm0 6v5m0 3h.01",
  refresh: "M20 11a8 8 0 0 0-14.9-3M4 4v4h4M4 13a8 8 0 0 0 14.9 3M20 20v-4h-4",
  list: "M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01",
  plus: "M12 5v14M5 12h14",
  stop: "M6 6h12v12H6z",
  box: "M21 8 12 3 3 8m18 0v8l-9 5m9-13-9 5m0 8-9-5V8m9 13v-8M3 8l9 5",
  info: "M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20Zm0-14h.01M11 12h1v5h1",
  link: "M10 14a5 5 0 0 0 7 0l3-3a5 5 0 0 0-7-7l-1 1M14 10a5 5 0 0 0-7 0l-3 3a5 5 0 0 0 7 7l1-1",
  chip: "M7 7h10v10H7zM10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4",
};

export function Icon({ name, size = 16, color }: { name: string; size?: number; color?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke={color || "currentColor"} stroke-width="1.7"
      stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" style={{ flex: "none" }}>
      <path d={P[name] || P.cube} />
    </svg>
  );
}
