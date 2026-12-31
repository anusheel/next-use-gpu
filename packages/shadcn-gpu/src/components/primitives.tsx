"use client";

import * as React from "react";
import { useControllableState } from "../hooks.js";
import { cn, composeEventHandlers } from "../utils.js";

// --- Shared internal helpers ---

interface DisclosureCtx { open: boolean; setOpen: (next: boolean) => void; }
interface ValueCtx { value: string; setValue: (next: string) => void; }
interface ModalDialogCtx extends DisclosureCtx { titleId: string; descriptionId: string; }

const FOCUS_RING = "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#2563EB]";
const activeOverlayStack: Array<() => void> = [];
let escapeListenerAttached = false;

function handleGlobalOverlayKeyDown(e: KeyboardEvent): void {
  if (e.key !== "Escape") return;
  const top = activeOverlayStack[activeOverlayStack.length - 1];
  if (top) { e.stopPropagation(); top(); }
}

function registerOverlayClose(closeFn: () => void): () => void {
  activeOverlayStack.push(closeFn);
  if (!escapeListenerAttached && typeof window !== "undefined") {
    window.addEventListener("keydown", handleGlobalOverlayKeyDown);
    escapeListenerAttached = true;
  }
  return () => {
    const idx = activeOverlayStack.lastIndexOf(closeFn);
    if (idx !== -1) activeOverlayStack.splice(idx, 1);
    if (activeOverlayStack.length === 0 && escapeListenerAttached && typeof window !== "undefined") {
      window.removeEventListener("keydown", handleGlobalOverlayKeyDown);
      escapeListenerAttached = false;
    }
  };
}

function useEscapeClose(open: boolean, onClose: () => void): void {
  const ref = React.useRef(onClose);
  ref.current = onClose;
  React.useEffect(() => (open ? registerOverlayClose(() => ref.current()) : undefined), [open]);
}

function makeEl<T extends keyof React.JSX.IntrinsicElements>(
  tag: T,
  baseClass: string,
  displayName: string,
  defaults?: Record<string, unknown>
): React.FC<React.ComponentPropsWithoutRef<T>> {
  const Comp: React.FC<React.ComponentPropsWithoutRef<T>> = (props) => {
    const p = props as unknown as Record<string, unknown>;
    return React.createElement(tag as React.ElementType, { ...defaults, ...p, className: cn(baseClass, p.className as string | undefined) });
  };
  Comp.displayName = displayName;
  return Comp;
}

function makeRefEl<E extends HTMLElement, P extends { className?: string }>(
  tag: keyof React.JSX.IntrinsicElements,
  baseClass: string,
  displayName: string,
  defaults?: Record<string, unknown>
): React.ForwardRefExoticComponent<React.PropsWithoutRef<P> & React.RefAttributes<E>> {
  const Comp = React.forwardRef<E, P>((props, ref) => {
    const p = props as unknown as Record<string, unknown>;
    return React.createElement(tag as React.ElementType, { ...defaults, ...p, ref, className: cn(baseClass, p.className as string | undefined) });
  });
  Comp.displayName = displayName;
  return Comp;
}

function makeVariant<K extends string, P extends { className?: string }>(
  tag: keyof React.JSX.IntrinsicElements,
  baseClass: string,
  propKey: keyof P & string,
  defaultVal: K,
  variants: Record<K, string>,
  displayName: string,
  defaults?: Record<string, unknown>
): React.FC<P> {
  const Comp: React.FC<P> = (props) => {
    const rest = { ...(props as unknown as Record<string, unknown>) };
    const key = (rest[propKey] ?? defaultVal) as K;
    delete rest[propKey];
    return React.createElement(tag as React.ElementType, { ...defaults, ...rest, className: cn(baseClass, variants[key], rest.className as string | undefined) });
  };
  Comp.displayName = displayName;
  return Comp;
}

function makeValueGroup(
  Ctx: React.Context<ValueCtx | null>,
  baseClass: string,
  displayName: string,
  role?: string
): React.FC<RadioGroupProps> {
  const Comp: React.FC<RadioGroupProps> = ({ value, defaultValue = "", onValueChange, className, children, ...props }) => {
    const [val, setVal] = useControllableState(value, defaultValue, onValueChange);
    return <Ctx.Provider value={{ value: val, setValue: setVal }}><div role={role} className={cn(baseClass, className)} {...props}>{children}</div></Ctx.Provider>;
  };
  Comp.displayName = displayName;
  return Comp;
}

function makeDisclosureContent(
  Ctx: React.Context<DisclosureCtx | null>,
  baseClass: string,
  displayName: string,
  role?: string
): React.FC<React.HTMLAttributes<HTMLDivElement>> {
  const Comp: React.FC<React.HTMLAttributes<HTMLDivElement>> = ({ className, ...props }) => {
    if (!React.useContext(Ctx)?.open) return null;
    return <div role={role} className={cn(baseClass, className)} {...props} />;
  };
  Comp.displayName = displayName;
  return Comp;
}

function makeDisclosureButton(
  Ctx: React.Context<DisclosureCtx | null>,
  baseClass: string,
  displayName: string,
  role?: string
): React.FC<React.ButtonHTMLAttributes<HTMLButtonElement>> {
  const Comp: React.FC<React.ButtonHTMLAttributes<HTMLButtonElement>> = ({ onClick, className, ...props }) => {
    const ctx = React.useContext(Ctx);
    return <button type="button" role={role} aria-expanded={ctx?.open ?? false} className={cn(baseClass, className)} {...props} onClick={composeEventHandlers(onClick, () => ctx?.setOpen(!ctx.open))} />;
  };
  Comp.displayName = displayName;
  return Comp;
}

// --- 1. Button & ButtonGroup ---

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "default" | "secondary" | "outline" | "ghost" | "destructive" | "accent" | "link";
  size?: "sm" | "default" | "lg" | "icon";
}

const BUTTON_VARIANTS: Record<NonNullable<ButtonProps["variant"]>, string> = {
  default: "bg-[#0D0D0D] text-[#FFFFFF] hover:bg-[#2A2A2A]",
  accent: "bg-[#2563EB] text-[#FFFFFF] hover:bg-[#1D4ED8]",
  secondary: "bg-[#F7F7F8] text-[#0D0D0D] border border-[#E5E5E5] hover:bg-[#ECECF1]",
  outline: "bg-[#FFFFFF] text-[#0D0D0D] border border-[#E5E5E5] hover:bg-[#F7F7F8]",
  ghost: "bg-transparent text-[#0D0D0D] hover:bg-[#F7F7F8]",
  destructive: "bg-[#DC2626] text-[#FFFFFF] hover:bg-[#B91C1C]",
  link: "bg-transparent text-[#0284C7] underline-offset-4 hover:underline",
};

const BUTTON_SIZES: Record<NonNullable<ButtonProps["size"]>, string> = {
  sm: "h-8 px-3 text-xs",
  default: "h-9 px-4 text-sm",
  lg: "h-10 px-5 text-sm",
  icon: "h-9 w-9 p-0",
};

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant = "default", size = "default", type = "button", ...props }, ref) => (
    <button
      ref={ref}
      type={type}
      className={cn("inline-flex items-center justify-center gap-2 rounded-lg font-medium transition-colors disabled:pointer-events-none disabled:opacity-50", FOCUS_RING, BUTTON_VARIANTS[variant], BUTTON_SIZES[size], className)}
      {...props}
    />
  )
);
Button.displayName = "Button";

export const ButtonGroup = makeEl("div", "inline-flex items-center -space-x-px [&>button]:rounded-none [&>button:first-child]:rounded-l-lg [&>button:last-child]:rounded-r-lg", "ButtonGroup", { role: "group" });

// --- 2. Badge, Kbd, Marker, Typography ---

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?: "default" | "secondary" | "outline" | "gpu" | "wasm" | "dom" | "destructive";
}
export const Badge = makeVariant<NonNullable<BadgeProps["variant"]>, BadgeProps>(
  "span",
  "inline-flex shrink-0 items-center whitespace-nowrap rounded-full px-2.5 py-0.5 text-xs font-medium tracking-tight",
  "variant",
  "default",
  {
    default: "bg-[#0D0D0D] text-[#FFFFFF]",
    secondary: "bg-[#F7F7F8] text-[#0D0D0D] border border-[#E5E5E5]",
    outline: "bg-[#FFFFFF] text-[#0D0D0D] border border-[#E5E5E5]",
    gpu: "bg-[#EFF6FF] text-[#1D4ED8] border border-[#BFDBFE]",
    wasm: "bg-[#F5F3FF] text-[#6D28D9] border border-[#DDD6FE]",
    dom: "bg-[#F7F7F8] text-[#4B5563] border border-[#E5E5E5]",
    destructive: "bg-[#FEF2F2] text-[#B91C1C] border border-[#FECACA]",
  },
  "Badge"
);

export const Kbd = makeEl("kbd", "inline-flex h-5 min-w-5 items-center justify-center rounded border border-[#E5E5E5] bg-[#F7F7F8] px-1.5 font-mono text-[11px] font-medium text-[#0D0D0D]", "Kbd");

export interface MarkerProps extends React.HTMLAttributes<HTMLSpanElement> { tone?: "emerald" | "sky" | "neutral"; }
export const Marker = makeVariant<NonNullable<MarkerProps["tone"]>, MarkerProps>(
  "span",
  "inline-flex h-5 min-w-5 items-center justify-center rounded-full px-1.5 font-mono text-[10px] font-semibold",
  "tone",
  "emerald",
  { emerald: "bg-[#2563EB] text-[#FFFFFF]", sky: "bg-[#0284C7] text-[#FFFFFF]", neutral: "bg-[#E5E5E5] text-[#0D0D0D]" },
  "Marker"
);

export interface TypographyProps extends React.HTMLAttributes<HTMLElement> { variant?: "h1" | "h2" | "h3" | "h4" | "p" | "lead" | "muted" | "code"; }
const TYPOGRAPHY_STYLES: Record<NonNullable<TypographyProps["variant"]>, { tag: React.ElementType; cls: string }> = {
  h1: { tag: "h1", cls: "text-3xl font-semibold tracking-tight text-[#0D0D0D]" },
  h2: { tag: "h2", cls: "text-2xl font-semibold tracking-tight text-[#0D0D0D]" },
  h3: { tag: "h3", cls: "text-lg font-semibold tracking-tight text-[#0D0D0D]" },
  h4: { tag: "h4", cls: "text-base font-medium text-[#0D0D0D]" },
  p: { tag: "p", cls: "text-sm leading-6 text-[#0D0D0D]" },
  lead: { tag: "p", cls: "text-base leading-7 text-[#4B5563]" },
  muted: { tag: "p", cls: "text-xs leading-5 text-[#6E6E80]" },
  code: { tag: "code", cls: "rounded bg-[#F7F7F8] px-1.5 py-0.5 font-mono text-xs text-[#0D0D0D] border border-[#E5E5E5]" },
};
export function Typography({ variant = "p", className, ...props }: TypographyProps) {
  const { tag, cls } = TYPOGRAPHY_STYLES[variant];
  return React.createElement(tag, { ...props, className: cn(cls, className) });
}

// --- 3. Card, Separator, AspectRatio, Direction, Item, Empty ---

export const Card = makeEl("div", "rounded-xl border border-[#E5E5E5] bg-[#FFFFFF] text-[#0D0D0D] shadow-xs", "Card");
export const CardHeader = makeEl("div", "flex flex-col space-y-1.5 p-5", "CardHeader");
export const CardTitle = makeEl("h3", "text-base font-semibold leading-none tracking-tight text-[#0D0D0D]", "CardTitle");
export const CardDescription = makeEl("p", "text-xs text-[#6E6E80]", "CardDescription");
export const CardContent = makeEl("div", "p-5 pt-0", "CardContent");
export const CardFooter = makeEl("div", "flex items-center p-5 pt-0", "CardFooter");

export interface SeparatorProps extends React.HTMLAttributes<HTMLDivElement> { orientation?: "horizontal" | "vertical"; }
export function Separator({ orientation = "horizontal", className, ...props }: SeparatorProps) {
  return <div role="separator" aria-orientation={orientation} className={cn("shrink-0 bg-[#E5E5E5]", orientation === "horizontal" ? "h-px w-full" : "h-full w-px", className)} {...props} />;
}

export interface AspectRatioProps extends React.HTMLAttributes<HTMLDivElement> { ratio?: number; }
export function AspectRatio({ ratio = 16 / 9, className, style, ...props }: AspectRatioProps) {
  return <div className={cn("relative w-full overflow-hidden rounded-lg", className)} style={{ aspectRatio: String(ratio), ...style }} {...props} />;
}

export interface DirectionProps extends React.HTMLAttributes<HTMLDivElement> { dir?: "ltr" | "rtl"; }
export function Direction({ dir = "ltr", className, ...props }: DirectionProps) {
  return <div dir={dir} className={cn(className)} {...props} />;
}

export const Item = makeEl("div", "flex items-center justify-between gap-3 rounded-lg border border-[#E5E5E5] bg-[#FFFFFF] px-3.5 py-2.5 text-sm text-[#0D0D0D]", "Item");
export const ItemTitle = makeEl("div", "font-medium text-[#0D0D0D]", "ItemTitle");
export const ItemDescription = makeEl("div", "text-xs text-[#6E6E80]", "ItemDescription");

export interface EmptyProps extends React.HTMLAttributes<HTMLDivElement> { title?: string; description?: string; }
export function Empty({ title = "No results", description, className, children, ...props }: EmptyProps) {
  return (
    <div className={cn("flex flex-col items-center justify-center rounded-xl border border-dashed border-[#E5E5E5] bg-[#F7F7F8] p-8 text-center", className)} {...props}>
      <p className="text-sm font-medium text-[#0D0D0D]">{title}</p>
      {description ? <p className="mt-1 text-xs text-[#6E6E80]">{description}</p> : null}
      {children ? <div className="mt-4">{children}</div> : null}
    </div>
  );
}

// --- 4. Alert, Avatar, Skeleton, Spinner, Toast, Sonner ---

export interface AlertProps extends React.HTMLAttributes<HTMLDivElement> { variant?: "default" | "destructive" | "success"; }
export const Alert = makeVariant<NonNullable<AlertProps["variant"]>, AlertProps>(
  "div", "rounded-xl border px-4 py-3 text-sm", "variant", "default",
  { default: "border-[#E5E5E5] bg-[#F7F7F8] text-[#0D0D0D]", destructive: "border-[#FECACA] bg-[#FEF2F2] text-[#991B1B]", success: "border-[#2563EB]/30 bg-[#2563EB]/10 text-[#1E40AF]" },
  "Alert", { role: "alert" }
);
export const AlertTitle = makeEl("h5", "mb-1 font-medium leading-none tracking-tight", "AlertTitle");
export const AlertDescription = makeEl("div", "text-xs opacity-90", "AlertDescription");

export const Avatar = makeEl("span", "relative inline-flex h-9 w-9 shrink-0 overflow-hidden rounded-full border border-[#E5E5E5] bg-[#F7F7F8]", "Avatar");
export const AvatarImage = makeEl("img", "h-full w-full object-cover", "AvatarImage", { alt: "" });
export const AvatarFallback = makeEl("span", "flex h-full w-full items-center justify-center text-xs font-medium text-[#0D0D0D]", "AvatarFallback");
export const Skeleton = makeEl("div", "animate-pulse rounded-md bg-[#ECECF1]", "Skeleton", { "aria-hidden": "true" });

export interface SpinnerProps extends React.HTMLAttributes<HTMLSpanElement> { size?: "sm" | "md" | "lg"; }
export const Spinner = makeVariant<NonNullable<SpinnerProps["size"]>, SpinnerProps>(
  "span", "inline-block animate-spin rounded-full border-2 border-[#E5E5E5] border-t-[#2563EB]", "size", "md",
  { sm: "h-4 w-4", md: "h-5 w-5", lg: "h-7 w-7" },
  "Spinner", { role: "status", "aria-label": "Loading" }
);

export interface ToastProps extends React.HTMLAttributes<HTMLDivElement> { variant?: "default" | "success" | "destructive"; }
export const Toast = makeVariant<NonNullable<ToastProps["variant"]>, ToastProps>(
  "div", "flex flex-col gap-1 rounded-xl border px-4 py-3 text-sm shadow-sm", "variant", "default",
  { default: "border-[#E5E5E5] bg-[#FFFFFF] text-[#0D0D0D]", success: "border-[#2563EB]/40 bg-[#FFFFFF]", destructive: "border-[#FECACA] bg-[#FEF2F2] text-[#991B1B]" },
  "Toast", { role: "status", "aria-live": "polite" }
);
export const ToastTitle = makeEl("div", "font-medium text-[#0D0D0D]", "ToastTitle");
export const ToastDescription = makeEl("div", "text-xs text-[#6E6E80]", "ToastDescription");

export interface SonnerProps extends React.HTMLAttributes<HTMLDivElement> { items?: Array<{ id: string; title: string; description?: string }>; }
export function Sonner({ items = [], className, children, ...props }: SonnerProps) {
  return (
    <div role="region" aria-label="Notifications" className={cn("flex flex-col gap-2", className)} {...props}>
      {items.map((item) => (
        <Toast key={item.id}><ToastTitle>{item.title}</ToastTitle>{item.description ? <ToastDescription>{item.description}</ToastDescription> : null}</Toast>
      ))}
      {children}
    </div>
  );
}

// --- 5. Form Controls ---

export const Label = makeEl("label", "text-xs font-medium text-[#0D0D0D]", "Label");
export const Input = makeRefEl<HTMLInputElement, React.InputHTMLAttributes<HTMLInputElement>>(
  "input", cn("flex h-9 w-full rounded-lg border border-[#E5E5E5] bg-[#FFFFFF] px-3 py-1 text-sm text-[#0D0D0D] placeholder:text-[#6E6E80] disabled:cursor-not-allowed disabled:opacity-50", FOCUS_RING), "Input", { type: "text" }
);
export const InputGroup = makeEl("div", "flex w-full items-center overflow-hidden rounded-lg border border-[#E5E5E5] bg-[#FFFFFF] focus-within:ring-2 focus-within:ring-[#2563EB] [&>input]:border-0 [&>input]:focus-visible:ring-0", "InputGroup");
export const InputGroupAddon = makeEl("span", "inline-flex h-9 items-center bg-[#F7F7F8] px-3 text-xs text-[#6E6E80]", "InputGroupAddon");

export interface InputOTPProps extends Omit<React.HTMLAttributes<HTMLDivElement>, "onChange"> { maxLength?: number; value?: string; onChange?: (value: string) => void; }
export function updateOtpSlot(code: string, maxLength: number, idx: number, ch: string): string {
  const clean = ch.replace(/\s+/g, "").slice(-1);
  const slots = Array.from({ length: maxLength }, (_, i) => (code[i] && code[i] !== " " ? code[i]! : " "));
  if (idx >= 0 && idx < maxLength) slots[idx] = clean || " ";
  return slots.join("").replace(/\s+$/, "");
}
export function InputOTP({ maxLength = 6, value, onChange, className, children, ...props }: InputOTPProps) {
  const [code, setCode] = useControllableState(value, "", onChange);
  const refs = React.useRef<Array<HTMLInputElement | null>>([]);
  const digits = Array.from({ length: maxLength }, (_, i) => (code[i] && code[i] !== " " ? code[i]! : ""));
  const updateAt = (idx: number, ch: string) => {
    const clean = ch.replace(/\s+/g, "").slice(-1);
    setCode(updateOtpSlot(code, maxLength, idx, clean));
    if (clean && idx + 1 < maxLength) refs.current[idx + 1]?.focus();
  };
  return (
    <div className={cn("inline-flex items-center gap-1.5", className)} {...props}>
      {children ?? digits.map((digit, idx) => (
        <input key={idx} ref={(el) => { refs.current[idx] = el; }} inputMode="numeric" maxLength={1} aria-label={`Digit ${idx + 1}`} value={digit} onChange={(e) => updateAt(idx, e.target.value)} className={cn("h-9 w-9 rounded-lg border border-[#E5E5E5] bg-[#FFFFFF] text-center font-mono text-sm text-[#0D0D0D]", FOCUS_RING)} />
      ))}
    </div>
  );
}
export const InputOTPGroup = makeEl("div", "inline-flex items-center gap-1.5", "InputOTPGroup");
export const InputOTPSlot = makeEl("div", "flex h-9 w-9 items-center justify-center rounded-lg border border-[#E5E5E5] bg-[#FFFFFF] font-mono text-sm text-[#0D0D0D]", "InputOTPSlot");
export const Textarea = makeRefEl<HTMLTextAreaElement, React.TextareaHTMLAttributes<HTMLTextAreaElement>>(
  "textarea", cn("flex min-h-[80px] w-full rounded-lg border border-[#E5E5E5] bg-[#FFFFFF] px-3 py-2 text-sm text-[#0D0D0D] placeholder:text-[#6E6E80] disabled:cursor-not-allowed disabled:opacity-50", FOCUS_RING), "Textarea"
);

export interface CheckboxProps extends Omit<React.ButtonHTMLAttributes<HTMLButtonElement>, "onChange"> {
  checked?: boolean;
  defaultChecked?: boolean;
  onCheckedChange?: (checked: boolean) => void;
}
export function Checkbox({ checked, defaultChecked = false, onCheckedChange, onClick, className, ...props }: CheckboxProps) {
  const [on, setOn] = useControllableState(checked, defaultChecked, onCheckedChange);
  return (
    <button type="button" role="checkbox" aria-checked={on} className={cn("inline-flex h-4 w-4 items-center justify-center rounded border transition-colors", FOCUS_RING, on ? "border-[#2563EB] bg-[#2563EB] text-[#FFFFFF]" : "border-[#D4D4D8] bg-[#FFFFFF]", className)} {...props} onClick={composeEventHandlers(onClick, () => setOn(!on))}>
      {on ? <span className="text-[10px] leading-none">✓</span> : null}
    </button>
  );
}

export interface SwitchProps extends CheckboxProps {}
export function Switch({ checked, defaultChecked = false, onCheckedChange, onClick, className, ...props }: SwitchProps) {
  const [on, setOn] = useControllableState(checked, defaultChecked, onCheckedChange);
  return (
    <button type="button" role="switch" aria-checked={on} className={cn("relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors", FOCUS_RING, on ? "bg-[#2563EB]" : "bg-[#E5E5E5]", className)} {...props} onClick={composeEventHandlers(onClick, () => setOn(!on))}>
      <span className={cn("block h-4 w-4 rounded-full bg-[#FFFFFF] shadow-xs transition-transform", on ? "translate-x-4" : "translate-x-0.5")} />
    </button>
  );
}

const RadioCtx = React.createContext<ValueCtx | null>(null);
export interface RadioGroupProps extends React.HTMLAttributes<HTMLDivElement> { value?: string; defaultValue?: string; onValueChange?: (value: string) => void; }
export const RadioGroup = makeValueGroup(RadioCtx, "grid gap-2", "RadioGroup", "radiogroup");
export interface RadioGroupItemProps extends React.ButtonHTMLAttributes<HTMLButtonElement> { value: string; }
export function RadioGroupItem({ value, onClick, className, ...props }: RadioGroupItemProps) {
  const ctx = React.useContext(RadioCtx);
  const checked = ctx?.value === value;
  return (
    <button type="button" role="radio" aria-checked={checked} className={cn("inline-flex h-4 w-4 items-center justify-center rounded-full border transition-colors", FOCUS_RING, checked ? "border-[#2563EB]" : "border-[#D4D4D8] bg-[#FFFFFF]", className)} {...props} onClick={composeEventHandlers(onClick, () => ctx?.setValue(value))}>
      {checked ? <span className="h-2 w-2 rounded-full bg-[#2563EB]" /> : null}
    </button>
  );
}

const SelectCtx = React.createContext<(ValueCtx & DisclosureCtx & { listboxId: string }) | null>(null);
export interface SelectProps { value?: string; defaultValue?: string; onValueChange?: (value: string) => void; children?: React.ReactNode; }
export function Select({ value, defaultValue = "", onValueChange, children }: SelectProps) {
  const [val, setVal] = useControllableState(value, defaultValue, onValueChange);
  const [open, setOpen] = React.useState(false);
  const listboxId = React.useId();
  useEscapeClose(open, () => setOpen(false));
  return <SelectCtx.Provider value={{ value: val, setValue: setVal, open, setOpen, listboxId }}><div className="relative inline-block w-full">{children}</div></SelectCtx.Provider>;
}
export function SelectTrigger({ className, onClick, children, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  const ctx = React.useContext(SelectCtx);
  return (
    <button type="button" aria-haspopup="listbox" aria-expanded={ctx?.open ?? false} aria-controls={ctx?.listboxId} className={cn("flex h-9 w-full items-center justify-between rounded-lg border border-[#E5E5E5] bg-[#FFFFFF] px-3 text-sm text-[#0D0D0D]", FOCUS_RING, className)} {...props} onClick={composeEventHandlers(onClick, () => ctx?.setOpen(!ctx.open))}>
      {children}<span className="text-xs text-[#6E6E80]">▾</span>
    </button>
  );
}
export function SelectValue({ placeholder = "Select..." }: { placeholder?: string }) {
  const ctx = React.useContext(SelectCtx);
  return <span>{ctx?.value ? ctx.value : placeholder}</span>;
}
export function SelectContent({ id, className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  const ctx = React.useContext(SelectCtx);
  if (!ctx?.open) return null;
  return <div id={id ?? ctx.listboxId} role="listbox" className={cn("absolute z-50 mt-1 max-h-60 w-full overflow-auto rounded-lg border border-[#E5E5E5] bg-[#FFFFFF] p-1 shadow-md", className)} {...props} />;
}
export interface SelectItemProps extends React.ButtonHTMLAttributes<HTMLButtonElement> { value: string; }
export function SelectItem({ value, onClick, className, ...props }: SelectItemProps) {
  const ctx = React.useContext(SelectCtx);
  const selected = ctx?.value === value;
  return <button type="button" role="option" aria-selected={selected} className={cn("flex w-full items-center rounded-md px-2.5 py-1.5 text-left text-sm transition-colors hover:bg-[#F7F7F8]", selected && "bg-[#F7F7F8] font-medium text-[#2563EB]", className)} {...props} onClick={composeEventHandlers(onClick, () => { ctx?.setValue(value); ctx?.setOpen(false); })} />;
}

export const NativeSelect = makeRefEl<HTMLSelectElement, React.SelectHTMLAttributes<HTMLSelectElement>>(
  "select", cn("flex h-9 w-full rounded-lg border border-[#E5E5E5] bg-[#FFFFFF] px-3 py-1 text-sm text-[#0D0D0D]", FOCUS_RING), "NativeSelect"
);

export interface ToggleProps extends React.ButtonHTMLAttributes<HTMLButtonElement> { pressed?: boolean; defaultPressed?: boolean; onPressedChange?: (pressed: boolean) => void; }
export function Toggle({ pressed, defaultPressed = false, onPressedChange, onClick, className, ...props }: ToggleProps) {
  const [on, setOn] = useControllableState(pressed, defaultPressed, onPressedChange);
  return <button type="button" aria-pressed={on} className={cn("inline-flex h-9 items-center justify-center rounded-lg border px-3 text-sm font-medium transition-colors", FOCUS_RING, on ? "border-[#2563EB] bg-[#2563EB]/12 text-[#1D4ED8]" : "border-[#E5E5E5] bg-[#FFFFFF] text-[#0D0D0D] hover:bg-[#F7F7F8]", className)} {...props} onClick={composeEventHandlers(onClick, () => setOn(!on))} />;
}

const ToggleGroupCtx = React.createContext<ValueCtx | null>(null);
export interface ToggleGroupProps extends RadioGroupProps {}
export const ToggleGroup = makeValueGroup(ToggleGroupCtx, "inline-flex items-center gap-1", "ToggleGroup", "group");
export interface ToggleGroupItemProps extends React.ButtonHTMLAttributes<HTMLButtonElement> { value: string; }
export function ToggleGroupItem({ value, ...props }: ToggleGroupItemProps) {
  const ctx = React.useContext(ToggleGroupCtx);
  return <Toggle pressed={ctx?.value === value} onPressedChange={() => ctx?.setValue(value)} {...props} />;
}

export const Field = makeEl("div", "flex flex-col gap-1.5", "Field");
export const FieldDescription = makeEl("p", "text-xs text-[#6E6E80]", "FieldDescription");
export const FieldError = makeEl("p", "text-xs font-medium text-[#DC2626]", "FieldError", { role: "alert" });
export const Form = makeEl("form", "space-y-4", "Form");
export const FormControl = makeEl("div", "w-full", "FormControl");
export { Label as FieldLabel, Field as FormItem, Label as FormLabel, FieldDescription as FormDescription, FieldError as FormMessage };

// --- 6. Accordion, Collapsible, Tabs, Table ---

const AccordionCtx = React.createContext<{ openValue: string; toggle: (v: string) => void } | null>(null);
const AccordionItemCtx = React.createContext<string>("");
export interface AccordionProps extends React.HTMLAttributes<HTMLDivElement> { defaultValue?: string; }
export function Accordion({ defaultValue = "", className, children, ...props }: AccordionProps) {
  const [openValue, setOpenValue] = React.useState(defaultValue);
  const toggle = React.useCallback((v: string) => setOpenValue((prev) => (prev === v ? "" : v)), []);
  return <AccordionCtx.Provider value={{ openValue, toggle }}><div className={cn("divide-y divide-[#E5E5E5] rounded-xl border border-[#E5E5E5] bg-[#FFFFFF]", className)} {...props}>{children}</div></AccordionCtx.Provider>;
}
export function AccordionItem({ value, className, children, ...props }: React.HTMLAttributes<HTMLDivElement> & { value: string }) {
  return <AccordionItemCtx.Provider value={value}><div className={cn("px-4", className)} {...props}>{children}</div></AccordionItemCtx.Provider>;
}
export function AccordionTrigger({ onClick, className, children, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  const ctx = React.useContext(AccordionCtx);
  const itemVal = React.useContext(AccordionItemCtx);
  const open = ctx?.openValue === itemVal;
  return (
    <button type="button" aria-expanded={open} className={cn("flex w-full items-center justify-between py-3 text-left text-sm font-medium text-[#0D0D0D] hover:text-[#2563EB]", className)} {...props} onClick={composeEventHandlers(onClick, () => ctx?.toggle(itemVal))}>
      <span>{children}</span><span className="text-xs text-[#6E6E80]">{open ? "−" : "+"}</span>
    </button>
  );
}
export function AccordionContent({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  if (React.useContext(AccordionCtx)?.openValue !== React.useContext(AccordionItemCtx)) return null;
  return <div className={cn("pb-3 text-xs leading-5 text-[#4B5563]", className)} {...props} />;
}

const CollapsibleCtx = React.createContext<DisclosureCtx | null>(null);
export interface CollapsibleProps extends React.HTMLAttributes<HTMLDivElement> { open?: boolean; defaultOpen?: boolean; onOpenChange?: (open: boolean) => void; }
export function Collapsible({ open, defaultOpen = false, onOpenChange, className, children, ...props }: CollapsibleProps) {
  const [isOpen, setOpen] = useControllableState(open, defaultOpen, onOpenChange);
  return <CollapsibleCtx.Provider value={{ open: isOpen, setOpen }}><div className={cn("w-full", className)} {...props}>{children}</div></CollapsibleCtx.Provider>;
}
export const CollapsibleTrigger = makeDisclosureButton(CollapsibleCtx, "inline-flex items-center gap-2 text-sm font-medium text-[#0D0D0D]", "CollapsibleTrigger");
export const CollapsibleContent = makeDisclosureContent(CollapsibleCtx, "pt-2", "CollapsibleContent");

const TabsCtx = React.createContext<ValueCtx | null>(null);
export interface TabsProps extends RadioGroupProps {}
export const Tabs = makeValueGroup(TabsCtx, "w-full", "Tabs");
export function TabsList({ onKeyDown, className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft" && e.key !== "Home" && e.key !== "End") return;
    const tabs = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]:not([disabled])'));
    const cur = tabs.indexOf(document.activeElement as HTMLButtonElement);
    if (tabs.length === 0 || cur === -1) return;
    e.preventDefault();
    const nextIdx = e.key === "Home" ? 0 : e.key === "End" ? tabs.length - 1 : (cur + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    tabs[nextIdx]?.focus();
    tabs[nextIdx]?.click();
  };
  return <div role="tablist" className={cn("inline-flex items-center gap-1 rounded-lg bg-[#F7F7F8] p-1 border border-[#E5E5E5]", className)} {...props} onKeyDown={composeEventHandlers(onKeyDown, handleKeyDown)} />;
}
export interface TabsTriggerProps extends React.ButtonHTMLAttributes<HTMLButtonElement> { value: string; }
export function TabsTrigger({ value, onClick, className, ...props }: TabsTriggerProps) {
  const ctx = React.useContext(TabsCtx);
  const active = ctx?.value === value;
  return <button type="button" role="tab" aria-selected={active} tabIndex={active ? 0 : -1} className={cn("inline-flex items-center justify-center rounded-md px-3 py-1.5 text-xs font-medium transition-colors", active ? "bg-[#FFFFFF] text-[#0D0D0D] shadow-xs" : "text-[#6E6E80] hover:text-[#0D0D0D]", className)} {...props} onClick={composeEventHandlers(onClick, () => ctx?.setValue(value))} />;
}
export interface TabsContentProps extends React.HTMLAttributes<HTMLDivElement> { value: string; }
export function TabsContent({ value, className, ...props }: TabsContentProps) {
  if (React.useContext(TabsCtx)?.value !== value) return null;
  return <div role="tabpanel" className={cn("mt-3", className)} {...props} />;
}

export function Table({ className, ...props }: React.TableHTMLAttributes<HTMLTableElement>) {
  return <div className="w-full overflow-auto rounded-lg border border-[#E5E5E5]"><table className={cn("w-full caption-bottom text-sm text-[#0D0D0D]", className)} {...props} /></div>;
}
export const TableHeader = makeEl("thead", "bg-[#F7F7F8] [&_tr]:border-b [&_tr]:border-[#E5E5E5]", "TableHeader");
export const TableBody = makeEl("tbody", "[&_tr:last-child]:border-0", "TableBody");
export const TableFooter = makeEl("tfoot", "border-t border-[#E5E5E5] bg-[#F7F7F8] font-medium", "TableFooter");
export const TableRow = makeEl("tr", "border-b border-[#E5E5E5] transition-colors hover:bg-[#F7F7F8]/60", "TableRow");
export const TableHead = makeEl("th", "h-9 px-3 text-left align-middle text-xs font-medium text-[#6E6E80]", "TableHead");
export const TableCell = makeEl("td", "px-3 py-2 align-middle text-xs", "TableCell");
export const TableCaption = makeEl("caption", "mt-2 text-xs text-[#6E6E80]", "TableCaption");

// --- 7. Overlays: Dialog, AlertDialog, Drawer, Sheet, Popover, Menus, HoverCard, Tooltip ---

const DialogCtx = React.createContext<ModalDialogCtx | null>(null);
const FOCUSABLE = 'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';
type ModalPlacement = "dialog" | "drawer" | "sheet-right" | "sheet-left";

const MODAL_LAYOUT: Record<ModalPlacement, { backdrop: string; panel: string }> = {
  dialog: { backdrop: "fixed inset-0 z-50 flex items-center justify-center bg-[#0D0D0D]/40 p-4", panel: "relative w-full max-w-lg rounded-xl border border-[#E5E5E5] bg-[#FFFFFF] p-6 shadow-lg focus:outline-none" },
  drawer: { backdrop: "fixed inset-0 z-50 flex items-end justify-center bg-[#0D0D0D]/40", panel: "relative w-full max-w-xl rounded-t-2xl border-t border-[#E5E5E5] bg-[#FFFFFF] p-6 shadow-xl focus:outline-none" },
  "sheet-right": { backdrop: "fixed inset-0 z-50 flex justify-end bg-[#0D0D0D]/40", panel: "relative h-full w-80 max-w-full border-l border-[#E5E5E5] bg-[#FFFFFF] p-6 shadow-xl focus:outline-none" },
  "sheet-left": { backdrop: "fixed inset-0 z-50 flex justify-start bg-[#0D0D0D]/40", panel: "relative h-full w-80 max-w-full border-r border-[#E5E5E5] bg-[#FFFFFF] p-6 shadow-xl focus:outline-none" },
};

function ModalSurface({ placement, showCloseButton = false, className, onKeyDown, children, ...props }: React.HTMLAttributes<HTMLDivElement> & { placement: ModalPlacement; showCloseButton?: boolean }) {
  const ctx = React.useContext(DialogCtx);
  const panelRef = React.useRef<HTMLDivElement | null>(null);
  const open = ctx?.open ?? false;

  React.useEffect(() => {
    if (!open || typeof document === "undefined") return;
    const prevFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const panel = panelRef.current;
    if (panel) (panel.querySelector<HTMLElement>(FOCUSABLE) ?? panel).focus();
    return () => { prevFocus?.focus(); };
  }, [open]);

  if (!open || !ctx) return null;

  const trapTab = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== "Tab" || !panelRef.current) return;
    const panel = panelRef.current;
    const nodes = Array.from(panel.querySelectorAll<HTMLElement>(FOCUSABLE));
    if (nodes.length === 0) { e.preventDefault(); panel.focus(); return; }
    if (e.shiftKey && (document.activeElement === nodes[0] || document.activeElement === panel)) { e.preventDefault(); nodes[nodes.length - 1]!.focus(); }
    else if (!e.shiftKey && document.activeElement === nodes[nodes.length - 1]) { e.preventDefault(); nodes[0]!.focus(); }
  };

  return (
    <div className={MODAL_LAYOUT[placement].backdrop} onMouseDown={(e) => { if (e.target === e.currentTarget) ctx.setOpen(false); }}>
      <div ref={panelRef} role="dialog" aria-modal="true" aria-labelledby={ctx.titleId} aria-describedby={ctx.descriptionId} tabIndex={-1} className={cn(MODAL_LAYOUT[placement].panel, className)} {...props} onKeyDown={composeEventHandlers(onKeyDown, trapTab)}>
        {showCloseButton ? <button type="button" aria-label="Close panel" onClick={() => ctx.setOpen(false)} className={cn("absolute right-4 top-4 inline-flex h-7 w-7 items-center justify-center rounded-md border border-[#E5E5E5] bg-[#FFFFFF] text-xs text-[#6E6E80] transition-colors hover:bg-[#F7F7F8] hover:text-[#0D0D0D]", FOCUS_RING)}>✕</button> : null}
        {children}
      </div>
    </div>
  );
}

export interface OverlayRootProps { open?: boolean; defaultOpen?: boolean; onOpenChange?: (open: boolean) => void; children?: React.ReactNode; }

export function Dialog({ open, defaultOpen = false, onOpenChange, children }: OverlayRootProps) {
  const [isOpen, setOpen] = useControllableState(open, defaultOpen, onOpenChange);
  const titleId = React.useId();
  const descriptionId = React.useId();
  useEscapeClose(isOpen, () => setOpen(false));
  return <DialogCtx.Provider value={{ open: isOpen, setOpen, titleId, descriptionId }}>{children}</DialogCtx.Provider>;
}
export function DialogTrigger({ onClick, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  const ctx = React.useContext(DialogCtx);
  return <Button variant="outline" {...props} onClick={composeEventHandlers(onClick, () => ctx?.setOpen(true))} />;
}
export function DialogContent(props: React.HTMLAttributes<HTMLDivElement>) { return <ModalSurface placement="dialog" {...props} />; }
export const DialogHeader = makeEl("div", "flex flex-col space-y-1.5 text-left", "DialogHeader");
export const DialogFooter = makeEl("div", "mt-4 flex justify-end gap-2", "DialogFooter");
export function DialogTitle({ id, className, ...props }: React.HTMLAttributes<HTMLHeadingElement>) {
  return <h2 id={id ?? React.useContext(DialogCtx)?.titleId} className={cn("text-base font-semibold text-[#0D0D0D]", className)} {...props} />;
}
export function DialogDescription({ id, className, ...props }: React.HTMLAttributes<HTMLParagraphElement>) {
  return <p id={id ?? React.useContext(DialogCtx)?.descriptionId} className={cn("text-xs text-[#6E6E80]", className)} {...props} />;
}
function ModalCloseButton({ variant, onClick, ...props }: ButtonProps) {
  const ctx = React.useContext(DialogCtx);
  return <Button variant={variant} {...props} onClick={composeEventHandlers(onClick, () => ctx?.setOpen(false))} />;
}
export function AlertDialogAction(props: ButtonProps) { return <ModalCloseButton variant="default" {...props} />; }
export function AlertDialogCancel(props: ButtonProps) { return <ModalCloseButton variant="outline" {...props} />; }
export function DrawerContent(props: React.HTMLAttributes<HTMLDivElement>) { return <ModalSurface placement="drawer" {...props} />; }
export function SheetContent({ side = "right", ...props }: React.HTMLAttributes<HTMLDivElement> & { side?: "left" | "right" }) {
  return <ModalSurface placement={side === "right" ? "sheet-right" : "sheet-left"} showCloseButton {...props} />;
}
export {
  Dialog as AlertDialog, DialogTrigger as AlertDialogTrigger, DialogContent as AlertDialogContent,
  DialogHeader as AlertDialogHeader, DialogTitle as AlertDialogTitle, DialogDescription as AlertDialogDescription, DialogFooter as AlertDialogFooter,
  Dialog as Drawer, DialogTrigger as DrawerTrigger, DialogHeader as DrawerHeader, DialogTitle as DrawerTitle, DialogDescription as DrawerDescription, DialogFooter as DrawerFooter,
  Dialog as Sheet, DialogTrigger as SheetTrigger, DialogHeader as SheetHeader, DialogTitle as SheetTitle, DialogDescription as SheetDescription,
};

const PopoverCtx = React.createContext<DisclosureCtx | null>(null);
export function Popover({ open, defaultOpen = false, onOpenChange, children }: OverlayRootProps) {
  const [isOpen, setOpen] = useControllableState(open, defaultOpen, onOpenChange);
  useEscapeClose(isOpen, () => setOpen(false));
  return <PopoverCtx.Provider value={{ open: isOpen, setOpen }}><div className="relative inline-block">{children}</div></PopoverCtx.Provider>;
}
export function PopoverTrigger({ onClick, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  const ctx = React.useContext(PopoverCtx);
  return <Button variant="outline" aria-expanded={ctx?.open ?? false} {...props} onClick={composeEventHandlers(onClick, () => ctx?.setOpen(!ctx.open))} />;
}
export const PopoverContent = makeDisclosureContent(PopoverCtx, "absolute left-0 z-50 mt-2 w-72 rounded-xl border border-[#E5E5E5] bg-[#FFFFFF] p-4 shadow-md", "PopoverContent");
export const DropdownMenuContent = makeDisclosureContent(PopoverCtx, "absolute left-0 z-50 mt-1.5 min-w-44 rounded-lg border border-[#E5E5E5] bg-[#FFFFFF] p-1 shadow-md", "DropdownMenuContent", "menu");
export function DropdownMenuItem({ className, onClick, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  const ctx = React.useContext(PopoverCtx);
  return <button type="button" role="menuitem" className={cn("flex w-full items-center rounded-md px-2.5 py-1.5 text-left text-xs text-[#0D0D0D] hover:bg-[#F7F7F8]", className)} {...props} onClick={composeEventHandlers(onClick, () => ctx?.setOpen(false))} />;
}
export const DropdownMenuSeparator = makeEl("div", "my-1 h-px bg-[#E5E5E5]", "DropdownMenuSeparator");

export function ContextMenu({ children }: { children?: React.ReactNode }) {
  const [open, setOpen] = React.useState(false);
  useEscapeClose(open, () => setOpen(false));
  return <PopoverCtx.Provider value={{ open, setOpen }}><div className="relative inline-block" onContextMenu={(e) => { e.preventDefault(); setOpen(true); }}>{children}</div></PopoverCtx.Provider>;
}
export const ContextMenuTrigger = makeEl("div", "cursor-context-menu", "ContextMenuTrigger");

export function HoverCard({ children }: { children?: React.ReactNode }) {
  const [open, setOpen] = React.useState(false);
  return <PopoverCtx.Provider value={{ open, setOpen }}><div className="relative inline-block" onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}>{children}</div></PopoverCtx.Provider>;
}
export const HoverCardTrigger = makeEl("span", "inline-flex items-center", "HoverCardTrigger");
export {
  Popover as DropdownMenu, PopoverTrigger as DropdownMenuTrigger,
  DropdownMenuContent as ContextMenuContent, DropdownMenuItem as ContextMenuItem,
  PopoverContent as HoverCardContent,
};

const TooltipCtx = React.createContext<(DisclosureCtx & { contentId: string }) | null>(null);
export function Tooltip({ content, children, className }: { content?: React.ReactNode; children?: React.ReactNode; className?: string }) {
  const [open, setOpen] = React.useState(false);
  const contentId = React.useId();
  useEscapeClose(open, () => setOpen(false));
  return (
    <TooltipCtx.Provider value={{ open, setOpen, contentId }}>
      <span className={cn("relative inline-flex items-center", className)} onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)} onFocus={() => setOpen(true)} onBlur={() => setOpen(false)}>
        {children}{content ? <TooltipContent>{content}</TooltipContent> : null}
      </span>
    </TooltipCtx.Provider>
  );
}
export function TooltipTrigger({ className, ...props }: React.HTMLAttributes<HTMLSpanElement>) {
  const ctx = React.useContext(TooltipCtx);
  return <span aria-describedby={ctx?.open ? ctx.contentId : undefined} className={cn("inline-flex items-center", className)} {...props} />;
}
export function TooltipContent({ id, className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  const ctx = React.useContext(TooltipCtx);
  if (ctx && !ctx.open) return null;
  return <div id={id ?? ctx?.contentId} role="tooltip" className={cn("pointer-events-none absolute bottom-full left-1/2 z-50 mb-1.5 -translate-x-1/2 whitespace-nowrap rounded-md bg-[#0D0D0D] px-2 py-1 text-[11px] text-[#FFFFFF] shadow-sm", className)} {...props} />;
}

// --- 8. Navigation: Breadcrumb, Menubar, NavigationMenu, Pagination, Sidebar ---

export const Breadcrumb = makeEl("nav", "text-xs text-[#6E6E80]", "Breadcrumb", { "aria-label": "Breadcrumb" });
export const BreadcrumbList = makeEl("ol", "flex flex-wrap items-center gap-1.5", "BreadcrumbList");
export const BreadcrumbItem = makeEl("li", "inline-flex items-center gap-1.5", "BreadcrumbItem");
export const BreadcrumbLink = makeEl("a", "transition-colors hover:text-[#0D0D0D]", "BreadcrumbLink");
export const BreadcrumbPage = makeEl("span", "font-medium text-[#0D0D0D]", "BreadcrumbPage", { "aria-current": "page" });
export function BreadcrumbSeparator({ className, children = "/", ...props }: React.LiHTMLAttributes<HTMLLIElement>) {
  return <li aria-hidden="true" className={cn("text-[#9CA3AF]", className)} {...props}>{children}</li>;
}

export const Menubar = makeEl("div", "inline-flex h-9 items-center gap-1 rounded-lg border border-[#E5E5E5] bg-[#FFFFFF] p-1", "Menubar", { role: "menubar" });
export const MenubarTrigger = makeDisclosureButton(PopoverCtx, "rounded-md px-2.5 py-1 text-xs font-medium text-[#0D0D0D] hover:bg-[#F7F7F8]", "MenubarTrigger", "menuitem");
export { Popover as MenubarMenu, DropdownMenuContent as MenubarContent, DropdownMenuItem as MenubarItem };

export const NavigationMenu = makeEl("nav", "flex items-center gap-2", "NavigationMenu", { "aria-label": "Main" });
export const NavigationMenuList = makeEl("ul", "flex items-center gap-1", "NavigationMenuList");
export const NavigationMenuItem = makeEl("li", "list-none", "NavigationMenuItem");
export const NavigationMenuLink = makeEl("a", "inline-flex h-8 items-center rounded-md px-3 text-xs font-medium text-[#0D0D0D] hover:bg-[#F7F7F8]", "NavigationMenuLink");

export const Pagination = makeEl("nav", "flex items-center justify-center", "Pagination", { "aria-label": "Pagination" });
export const PaginationContent = makeEl("ul", "flex items-center gap-1", "PaginationContent");
export const PaginationItem = makeEl("li", "list-none", "PaginationItem");
export function PaginationLink({ isActive, className, ...props }: React.AnchorHTMLAttributes<HTMLAnchorElement> & { isActive?: boolean }) {
  return <a aria-current={isActive ? "page" : undefined} className={cn("inline-flex h-8 min-w-8 items-center justify-center rounded-md border px-2.5 text-xs font-medium", isActive ? "border-[#0D0D0D] bg-[#0D0D0D] text-[#FFFFFF]" : "border-[#E5E5E5] bg-[#FFFFFF] text-[#0D0D0D] hover:bg-[#F7F7F8]", className)} {...props} />;
}
export function PaginationPrevious(props: React.AnchorHTMLAttributes<HTMLAnchorElement>) { return <PaginationLink {...props}>Prev</PaginationLink>; }
export function PaginationNext(props: React.AnchorHTMLAttributes<HTMLAnchorElement>) { return <PaginationLink {...props}>Next</PaginationLink>; }

export const Sidebar = makeEl("aside", "flex w-60 flex-col border-r border-[#E5E5E5] bg-[#F7F7F8] p-3 text-sm text-[#0D0D0D]", "Sidebar", { "aria-label": "Sidebar" });
export const SidebarHeader = makeEl("div", "mb-3 px-2 font-semibold text-[#0D0D0D]", "SidebarHeader");
export const SidebarContent = makeEl("div", "flex-1 space-y-1", "SidebarContent");
export const SidebarFooter = makeEl("div", "mt-3 border-t border-[#E5E5E5] pt-3", "SidebarFooter");
export const SidebarGroup = makeEl("div", "space-y-1 py-1", "SidebarGroup");
export function SidebarMenuItem({ active, className, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement> & { active?: boolean }) {
  return <button type="button" className={cn("flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-xs font-medium transition-colors", active ? "bg-[#FFFFFF] text-[#0D0D0D] shadow-xs" : "text-[#4B5563] hover:bg-[#ECECF1]", className)} {...props} />;
}

// --- 9. Chat & Code Primitives ---

export interface AttachmentProps extends React.HTMLAttributes<HTMLDivElement> { name?: string; sizeLabel?: string; }
export function Attachment({ name = "document.ts", sizeLabel, className, ...props }: AttachmentProps) {
  return (
    <div className={cn("inline-flex items-center gap-2 rounded-lg border border-[#E5E5E5] bg-[#F7F7F8] px-3 py-1.5 text-xs text-[#0D0D0D]", className)} {...props}>
      <span className="font-mono font-medium">{name}</span>
      {sizeLabel ? <span className="text-[#6E6E80]">{sizeLabel}</span> : null}
    </div>
  );
}

export interface BubbleProps extends React.HTMLAttributes<HTMLDivElement> { roleType?: "user" | "assistant" | "system"; }
export const Bubble = makeVariant<NonNullable<BubbleProps["roleType"]>, BubbleProps>(
  "div", "max-w-prose rounded-2xl px-4 py-2.5 text-sm leading-6", "roleType", "assistant",
  { user: "bg-[#0D0D0D] text-[#FFFFFF]", system: "border border-[#E5E5E5] bg-[#F7F7F8] text-[#4B5563]", assistant: "border border-[#E5E5E5] bg-[#FFFFFF] text-[#0D0D0D]" },
  "Bubble"
);

export interface CodeBlockProps extends React.HTMLAttributes<HTMLPreElement> { code?: string; language?: string; }
export function CodeBlock({ code = "", language = "ts", className, children, ...props }: CodeBlockProps) {
  return (
    <div className="overflow-hidden rounded-xl border border-[#E5E5E5] bg-[#F7F7F8]">
      <div className="flex items-center justify-between border-b border-[#E5E5E5] px-3 py-1.5 font-mono text-[11px] text-[#6E6E80]"><span>{language}</span></div>
      <pre className={cn("overflow-x-auto p-3.5 font-mono text-xs leading-5 text-[#0D0D0D]", className)} {...props}><code>{children ?? code}</code></pre>
    </div>
  );
}

export interface MessageProps extends React.HTMLAttributes<HTMLDivElement> { author?: string; roleType?: "user" | "assistant" | "system"; }
export function Message({ author, roleType = "assistant", className, children, ...props }: MessageProps) {
  return (
    <div className={cn("flex flex-col gap-1.5", roleType === "user" ? "items-end" : "items-start", className)} {...props}>
      {author ? <span className="text-[11px] font-medium text-[#6E6E80]">{author}</span> : null}
      {children}
    </div>
  );
}
export const MessageHeader = makeEl("div", "flex items-center gap-2 text-xs text-[#6E6E80]", "MessageHeader");
export const MessageContent = makeEl("div", "text-sm leading-6 text-[#0D0D0D]", "MessageContent");

export interface QuestionnaireOption { id: string; label: string; }
export interface QuestionnaireProps extends Omit<React.HTMLAttributes<HTMLDivElement>, "onSelect"> {
  question?: string;
  options?: QuestionnaireOption[];
  selectedId?: string;
  onSelect?: (id: string) => void;
}
export function Questionnaire({ question = "Choose an execution target", options = [], selectedId, onSelect, className, ...props }: QuestionnaireProps) {
  const [selected, setSelected] = useControllableState(selectedId, "", onSelect);
  return (
    <div className={cn("rounded-xl border border-[#E5E5E5] bg-[#FFFFFF] p-4", className)} {...props}>
      <p className="mb-3 text-sm font-medium text-[#0D0D0D]">{question}</p>
      <div className="flex flex-col gap-2">
        {options.map((opt) => {
          const active = selected === opt.id;
          return (
            <button key={opt.id} type="button" aria-pressed={active} onClick={() => setSelected(opt.id)} className={cn("flex items-center justify-between rounded-lg border px-3 py-2 text-left text-xs font-medium transition-colors", active ? "border-[#2563EB] bg-[#2563EB]/10 text-[#1D4ED8]" : "border-[#E5E5E5] bg-[#FFFFFF] text-[#0D0D0D] hover:bg-[#F7F7F8]")}>
              <span>{opt.label}</span>
              {active ? <span>✓</span> : null}
            </button>
          );
        })}
      </div>
    </div>
  );
}
