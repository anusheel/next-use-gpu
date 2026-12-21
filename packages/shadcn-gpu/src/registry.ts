import type { ShadcnKernelName } from "./kernels.js";

export type ShadcnExecutionTarget = "gpu" | "wasm" | "auto-gpu" | "auto-wasm" | "dom";

export type ShadcnComponentCategory =
  | "data"
  | "visualization"
  | "navigation"
  | "overlay"
  | "form"
  | "layout"
  | "feedback"
  | "ai-chat"
  | "typography";

export interface ShadcnRegistryEntry {
  name: string;
  category: ShadcnComponentCategory;
  target: ShadcnExecutionTarget;
  kernelName: ShadcnKernelName | null;
  rationale: string;
}

const accel = (
  name: string,
  category: ShadcnComponentCategory,
  target: Exclude<ShadcnExecutionTarget, "dom">,
  kernelName: ShadcnKernelName,
  rationale: string
): ShadcnRegistryEntry => ({ name, category, target, kernelName, rationale });

const dom = (
  name: string,
  category: ShadcnComponentCategory,
  rationale: string
): ShadcnRegistryEntry => ({ name, category, target: "dom", kernelName: null, rationale });

/**
 * Registry of all 68 components: 13 compute-heavy components backed by GPU/Wasm kernels
 * and 55 standard UI components kept in plain React and DOM.
 */
export const SHADCN_GPU_REGISTRY: readonly ShadcnRegistryEntry[] = [
  // 13 accelerated components
  accel("DataTable", "data", "gpu", "stepFinancialBlotter", "Updates and filters up to 1M table rows on GPU and computes weighted averages in Wasm."),
  accel("Chart", "visualization", "gpu", "rasterizeChartPoints", "Computes 100K waveform points in parallel on GPU."),
  accel("Command", "navigation", "wasm", "scoreFuzzyCommand", "Ranks up to 250K commands by character mask and prefix match in Wasm."),
  accel("Calendar", "data", "auto-gpu", "aggregateCalendarHeatmap", "Normalizes daily activity counts on GPU when large enough to benefit."),
  accel("ScrollArea", "layout", "auto-wasm", "computeScrollOffsets", "Computes variable row-height scroll offsets in Wasm."),
  accel("Slider", "form", "gpu", "stepWaveSobel2D", "Drives live 2D shader parameters on GPU."),
  accel("Carousel", "visualization", "gpu", "stepWaveSobel2D", "Renders interactive 2D shader slides on GPU."),
  accel("Progress", "feedback", "wasm", "computeBlotterVwap", "Aggregates high-frequency progress metrics in Wasm."),
  accel("Resizable", "layout", "auto-wasm", "computeScrollOffsets", "Computes pane split offsets in Wasm."),
  accel("Combobox", "form", "wasm", "scoreFuzzyCommand", "Filters and ranks large option lists in Wasm."),
  accel("DatePicker", "form", "auto-gpu", "aggregateCalendarHeatmap", "Wraps the GPU-backed calendar activity heatmap."),
  accel("MessageScroller", "ai-chat", "auto-wasm", "computeScrollOffsets", "Computes virtualized chat scroll offsets in Wasm."),
  accel("Trace", "ai-chat", "auto-wasm", "computeScrollOffsets", "Indexes large execution timelines by row offset in Wasm."),

  // 55 plain React / DOM components
  dom("Accordion", "layout", "Expandable disclosure sections; minimal state update."),
  dom("Alert", "feedback", "Static ARIA alert banner."),
  dom("AlertDialog", "overlay", "Modal confirmation dialog with focus management."),
  dom("AspectRatio", "layout", "CSS aspect-ratio container."),
  dom("Attachment", "ai-chat", "File attachment chip and metadata preview."),
  dom("Avatar", "feedback", "Image avatar with initials fallback."),
  dom("Badge", "feedback", "Inline status pill; small scalar formatting stays in JS."),
  dom("Breadcrumb", "navigation", "Semantic navigation trail."),
  dom("Bubble", "ai-chat", "Chat message bubble container."),
  dom("Button", "form", "Native button with size and style variants."),
  dom("ButtonGroup", "form", "Segmented button group styled with CSS flex."),
  dom("Card", "layout", "Surface container with header, content, and footer slots."),
  dom("Checkbox", "form", "Accessible boolean toggle control."),
  dom("CodeBlock", "typography", "Monospace code block display."),
  dom("Collapsible", "layout", "Single-panel expand and collapse control."),
  dom("ContextMenu", "overlay", "Right-click action menu."),
  dom("Dialog", "overlay", "Accessible modal dialog with Escape dismissal."),
  dom("Direction", "layout", "RTL and LTR text direction wrapper."),
  dom("Drawer", "overlay", "Bottom slide-over sheet."),
  dom("DropdownMenu", "overlay", "Anchored menu popover."),
  dom("Empty", "feedback", "Empty-state placeholder layout."),
  dom("Field", "form", "Form field wrapper with label, help text, and error."),
  dom("Form", "form", "Structured form container."),
  dom("HoverCard", "overlay", "Hover-triggered preview card."),
  dom("Input", "form", "Single-line text input."),
  dom("InputGroup", "form", "Text input with leading or trailing addons."),
  dom("InputOTP", "form", "Segmented verification code input with slot focus."),
  dom("Item", "layout", "List or media row container."),
  dom("Kbd", "typography", "Keyboard shortcut keycap."),
  dom("Label", "form", "Form control label."),
  dom("Marker", "ai-chat", "Inline citation or timeline badge."),
  dom("Menubar", "navigation", "Horizontal application menu bar."),
  dom("Message", "ai-chat", "Chat turn container with author and content slots."),
  dom("NativeSelect", "form", "Styled native HTML select element."),
  dom("NavigationMenu", "navigation", "Top-level navigation links."),
  dom("Pagination", "navigation", "Page navigation controls."),
  dom("Popover", "overlay", "Anchored floating panel."),
  dom("Questionnaire", "ai-chat", "Structured choice prompt."),
  dom("RadioGroup", "form", "Single-choice radio group."),
  dom("Select", "form", "Accessible listbox select."),
  dom("Separator", "layout", "Horizontal or vertical divider."),
  dom("Sheet", "overlay", "Edge-docked side panel."),
  dom("Sidebar", "navigation", "Workspace navigation rail."),
  dom("Skeleton", "feedback", "Loading placeholder block."),
  dom("Sonner", "feedback", "Stacked toast notification region."),
  dom("Spinner", "feedback", "Accessible loading spinner."),
  dom("Switch", "form", "ARIA switch toggle."),
  dom("Table", "data", "Semantic HTML table for small datasets."),
  dom("Tabs", "navigation", "ARIA tablist and panels with keyboard navigation."),
  dom("Textarea", "form", "Multiline text input."),
  dom("Toast", "feedback", "Transient status notification."),
  dom("Toggle", "form", "Two-state pressed button."),
  dom("ToggleGroup", "form", "Grouped toggle controls."),
  dom("Tooltip", "overlay", "Hover and focus hint label."),
  dom("Typography", "typography", "Text scale variants styled with CSS."),
] as const;
