# shadcn-gpu

68 ShadCN UI components for React and Next.js backed by `next-use-gpu`.

Live gallery: https://next-use-gpu-preview.vercel.app

## What is accelerated

- **13 compute-heavy components (GPU or Wasm):** `DataTable`, `Chart`, `Command`, `Calendar`, `ScrollArea`, `Slider`, `Carousel`, `Progress`, `Resizable`, `Combobox`, `DatePicker`, `MessageScroller`, and `Trace`. Their inner loops (row updates, filtering, fuzzy ranking, waveform generation, scroll offset sums, and 2D filters) compile to WebGPU WGSL and SIMD WebAssembly.
- **55 standard UI components (plain React and DOM):** Buttons, dialogs, forms, menus, tabs, alerts, and layout primitives stay in plain React and DOM with no GPU or Wasm overhead.

## Install

```bash
npm install next-use-gpu shadcn-gpu
```

## Quick start

Import the stylesheet once in your Tailwind v4 CSS file:

```css
/* src/app/globals.css */
@import "tailwindcss";
@import "shadcn-gpu/styles.css";
```

Then render any component:

```tsx
import { DataTable, Button } from "shadcn-gpu";

export default function App() {
  return <DataTable rowCount={100_000} visibleRows={14} />;
}
```

## Tailwind CSS configuration

Because Tailwind does not scan `node_modules` by default, register `shadcn-gpu` once:

- **Tailwind CSS v4:** Import `shadcn-gpu/styles.css` in `globals.css` or `layout.tsx`, or add `@source "../node_modules/shadcn-gpu/dist";` to your CSS file.
- **Tailwind CSS v3:** Add `"./node_modules/shadcn-gpu/dist/**/*.js"` to `content` in `tailwind.config.ts`.

## License

MIT
