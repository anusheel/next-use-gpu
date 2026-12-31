import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

export function composeEventHandlers<E extends { defaultPrevented: boolean }>(
  theirHandler?: (event: E) => void,
  ourHandler?: (event: E) => void
): (event: E) => void {
  return (event: E) => {
    theirHandler?.(event);
    if (!event.defaultPrevented) {
      ourHandler?.(event);
    }
  };
}
