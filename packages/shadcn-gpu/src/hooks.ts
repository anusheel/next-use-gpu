"use client";

import * as React from "react";
import {
  PgoScratchSlab,
  SpeculativeLookAhead,
  type LookAheadStats,
} from "next-use-gpu";

export function useControllableState<T>(
  controlled: T | undefined,
  defaultValue: T,
  onChange?: (next: T) => void
): [T, (next: T) => void] {
  const [uncontrolled, setUncontrolled] = React.useState<T>(defaultValue);
  const value = controlled !== undefined ? controlled : uncontrolled;
  const setValue = React.useCallback(
    (next: T) => {
      if (controlled === undefined) setUncontrolled(next);
      onChange?.(next);
    },
    [controlled, onChange]
  );
  return [value, setValue];
}

export function useHydrated(): boolean {
  const [hydrated, setHydrated] = React.useState(false);
  React.useEffect(() => {
    setHydrated(true);
  }, []);
  return hydrated;
}

export interface GpuLookAheadTargetProps {
  onPointerEnter: () => void;
  onPointerDown: () => void;
  onPointerLeave: () => void;
}

/**
 * React hook for touch-down / hover speculative look-ahead backed by a zero-malloc PgoScratchSlab.
 * Pre-computes heavy ShadCN view transitions during the ~80 ms tap window so clicks swap in <0.1 ms.
 */
export function useGpuLookAhead<K = string, V = unknown>(slabBytes = 256 * 1024): {
  prefetch: (key: K, compute: () => V) => V;
  commit: (key: K, compute: () => V) => { value: V; hit: boolean; swapMs: number; computeMs: number };
  cancel: (key?: K) => boolean;
  bindTarget: (key: K, compute: () => V) => GpuLookAheadTargetProps;
  isWarm: (key: K) => boolean;
  stats: LookAheadStats<K>;
} {
  const controllerRef = React.useRef<SpeculativeLookAhead<K, V> | null>(null);
  if (!controllerRef.current) {
    controllerRef.current = new SpeculativeLookAhead<K, V>(new PgoScratchSlab(slabBytes));
  }
  const [stats, setStats] = React.useState<LookAheadStats<K>>(() => controllerRef.current!.stats());

  const prefetch = React.useCallback((key: K, compute: () => V): V => {
    const val = controllerRef.current!.prefetch(key, compute);
    setStats(controllerRef.current!.stats());
    return val;
  }, []);

  const commit = React.useCallback((key: K, compute: () => V) => {
    const res = controllerRef.current!.commit(key, compute);
    setStats(controllerRef.current!.stats());
    return res;
  }, []);

  const cancel = React.useCallback((key?: K): boolean => {
    const cancelled = controllerRef.current!.cancel(key);
    if (cancelled) setStats(controllerRef.current!.stats());
    return cancelled;
  }, []);

  const bindTarget = React.useCallback(
    (key: K, compute: () => V): GpuLookAheadTargetProps => ({
      onPointerEnter: () => {
        if (!controllerRef.current!.isWarm(key)) prefetch(key, compute);
      },
      onPointerDown: () => {
        if (!controllerRef.current!.isWarm(key)) prefetch(key, compute);
      },
      onPointerLeave: () => {
        cancel(key);
      },
    }),
    [prefetch, cancel]
  );

  const isWarm = React.useCallback((key: K) => controllerRef.current!.isWarm(key), []);

  return { prefetch, commit, cancel, bindTarget, isWarm, stats };
}
