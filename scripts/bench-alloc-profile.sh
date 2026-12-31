#!/usr/bin/env bash
set -euo pipefail

# Cross-platform Linux + macOS allocator & lock-contention profiler for next-use-gpu.
#
# - Linux: uses bpftrace (libc malloc/calloc/realloc/free + futex contention count & wait-time histogram)
#          with zero SIP friction.
# - macOS: default uses a SIP-safe SIGUSR2-armed DYLD_INTERPOSE probe (exact libmalloc malloc/calloc/realloc/free
#          + pthread_mutex_lock total/contended counts & wait time strictly inside the hot loop).
#          Also supports --xctrace (Xcode Instruments Allocations) and --dtrace (if SIP debugging disabled).
#
# Usage:
#   ./scripts/bench-alloc-profile.sh [--rows 250000] [--iters 40] [--threads 4] [--xctrace] [--dtrace]

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

ROWS=250000
ITERS=40
THREADS=4
USE_XCTRACE=0
USE_DTRACE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rows) ROWS="$2"; shift 2 ;;
    --iters) ITERS="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --xctrace) USE_XCTRACE=1; shift ;;
    --dtrace) USE_DTRACE=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

echo "==> Building next-use-gpu & shadcn-gpu packages..."
npm run build --workspace=next-use-gpu >/dev/null
npm run build --workspace=shadcn-gpu >/dev/null

WORKLOAD="$ROOT_DIR/scripts/bench-alloc-workload.mjs"
OS="$(uname -s)"
MODES=("js-objects" "js-typed" "wasm-base" "wasm-arena")

run_linux_bpftrace() {
  local mode="$1"
  local libc
  libc="$(ldd /bin/ls | awk '/libc\.so/{print $3}')"
  local tmpdir
  tmpdir="$(mktemp -d)"
  local ready="$tmpdir/ready.pid"
  local go="$tmpdir/go.flag"
  local done_flag="$tmpdir/done.flag"
  local release_flag="$tmpdir/release.flag"
  local bpf_log="$tmpdir/bpf.log"
  local app_log="$tmpdir/app.log"

  node --expose-gc "$WORKLOAD" --mode "$mode" --rows "$ROWS" --iters "$ITERS" --threads "$THREADS" \
    --ready-file "$ready" --wait-go-file "$go" --done-file "$done_flag" --release-file "$release_flag" >"$app_log" 2>&1 &
  local pid=$!

  for _ in $(seq 1 100); do
    [[ -f "$ready" ]] && break
    sleep 0.05
  done

  sudo bpftrace -p "$pid" -e "
    uprobe:${libc}:malloc  /pid == $pid/ { @malloc_calls = count(); @malloc_bytes = sum(arg0); }
    uprobe:${libc}:calloc  /pid == $pid/ { @calloc_calls = count(); @malloc_bytes = sum(arg0 * arg1); }
    uprobe:${libc}:realloc /pid == $pid/ { @realloc_calls = count(); @malloc_bytes = sum(arg1); }
    uprobe:${libc}:free    /pid == $pid/ { @free_calls = count(); }
    tracepoint:syscalls:sys_enter_futex /pid == $pid/ {
      @futex_enter[tid] = nsecs;
      @futex_calls = count();
    }
    tracepoint:syscalls:sys_exit_futex /pid == $pid && @futex_enter[tid]/ {
      \$us = (nsecs - @futex_enter[tid]) / 1000;
      @futex_wait_us = hist(\$us);
      @futex_total_us = sum(\$us);
      delete(@futex_enter[tid]);
    }
  " >"$bpf_log" 2>&1 &
  local bpf_pid=$!

  for _ in $(seq 1 80); do
    if grep -q "Attaching" "$bpf_log" 2>/dev/null; then
      sleep 0.25
      break
    fi
    sleep 0.05
  done

  touch "$go"
  # Stop bpftrace via SIGINT the instant the hot-loop done flag appears (BEFORE worker teardown!)
  for _ in $(seq 1 600); do
    if [[ -f "$done_flag" ]] || ! kill -0 "$pid" 2>/dev/null; then
      break
    fi
    sleep 0.01
  done
  sudo kill -INT "$bpf_pid" 2>/dev/null || true
  wait "$bpf_pid" 2>/dev/null || true
  touch "$release_flag"
  wait "$pid" || true

  echo ""
  echo "================================================================"
  echo "LINUX KERNEL PROFILE | mode=${mode} | threads=${THREADS} | rows=${ROWS} x ${ITERS}"
  echo "================================================================"
  cat "$app_log"
  echo "--- bpftrace (libc malloc/free + futex lock contention) ---"
  grep -E "^@(malloc|calloc|realloc|free|futex)|^\[|\|" "$bpf_log" || cat "$bpf_log"
  rm -rf "$tmpdir"
}

build_macos_probe() {
  local dylib="$1"
  local src="${dylib}.c"
  cat << 'CEOF' > "$src"
#define _DARWIN_C_SOURCE
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <signal.h>
#include <pthread.h>
#include <errno.h>
#include <time.h>
#include <unistd.h>

#define DYLD_INTERPOSE(_replacement, _replacee) \
  __attribute__((used)) static struct { const void* replacement; const void* replacee; } \
  _interpose_##_replacee __attribute__((section("__DATA,__interpose"))) = { \
    (const void*)(unsigned long)&_replacement, (const void*)(unsigned long)&_replacee \
  };

static _Atomic int g_armed = 0;
static _Atomic uint64_t g_malloc_calls = 0;
static _Atomic uint64_t g_calloc_calls = 0;
static _Atomic uint64_t g_realloc_calls = 0;
static _Atomic uint64_t g_free_calls = 0;
static _Atomic uint64_t g_alloc_bytes = 0;
static _Atomic uint64_t g_mutex_locks = 0;
static _Atomic uint64_t g_mutex_contended = 0;
static _Atomic uint64_t g_mutex_wait_ns = 0;

static void on_toggle(int sig) {
  (void)sig;
  int cur = atomic_load_explicit(&g_armed, memory_order_acquire);
  atomic_store_explicit(&g_armed, cur ? 0 : 1, memory_order_release);
}

__attribute__((constructor))
static void probe_init(void) {
  struct sigaction sa;
  sa.sa_handler = on_toggle;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = SA_RESTART;
  sigaction(SIGUSR2, &sa, NULL);
}

static void *my_malloc(size_t sz) {
  if (atomic_load_explicit(&g_armed, memory_order_relaxed)) {
    atomic_fetch_add_explicit(&g_malloc_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_alloc_bytes, (uint64_t)sz, memory_order_relaxed);
  }
  return malloc(sz);
}

static void *my_calloc(size_t n, size_t sz) {
  if (atomic_load_explicit(&g_armed, memory_order_relaxed)) {
    atomic_fetch_add_explicit(&g_calloc_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_alloc_bytes, (uint64_t)(n * sz), memory_order_relaxed);
  }
  return calloc(n, sz);
}

static void *my_realloc(void *p, size_t sz) {
  if (atomic_load_explicit(&g_armed, memory_order_relaxed)) {
    atomic_fetch_add_explicit(&g_realloc_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_alloc_bytes, (uint64_t)sz, memory_order_relaxed);
  }
  return realloc(p, sz);
}

static void my_free(void *p) {
  if (atomic_load_explicit(&g_armed, memory_order_relaxed)) {
    atomic_fetch_add_explicit(&g_free_calls, 1, memory_order_relaxed);
  }
  free(p);
}

static int my_pthread_mutex_lock(pthread_mutex_t *m) {
  if (!atomic_load_explicit(&g_armed, memory_order_relaxed)) {
    return pthread_mutex_lock(m);
  }
  atomic_fetch_add_explicit(&g_mutex_locks, 1, memory_order_relaxed);
  int tr = pthread_mutex_trylock(m);
  if (tr == 0) return 0;
  if (tr != EBUSY) return tr;
  atomic_fetch_add_explicit(&g_mutex_contended, 1, memory_order_relaxed);
  uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  int rc = pthread_mutex_lock(m);
  uint64_t t1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  atomic_fetch_add_explicit(&g_mutex_wait_ns, t1 - t0, memory_order_relaxed);
  return rc;
}

DYLD_INTERPOSE(my_malloc, malloc)
DYLD_INTERPOSE(my_calloc, calloc)
DYLD_INTERPOSE(my_realloc, realloc)
DYLD_INTERPOSE(my_free, free)
DYLD_INTERPOSE(my_pthread_mutex_lock, pthread_mutex_lock)

__attribute__((destructor))
static void probe_report(void) {
  dprintf(STDERR_FILENO,
    "MAC_PROBE_JSON={\"mallocCalls\":%llu,\"callocCalls\":%llu,\"reallocCalls\":%llu,\"freeCalls\":%llu,\"allocBytes\":%llu,\"mutexLocks\":%llu,\"mutexContended\":%llu,\"mutexWaitUs\":%.2f}\n",
    (unsigned long long)atomic_load(&g_malloc_calls),
    (unsigned long long)atomic_load(&g_calloc_calls),
    (unsigned long long)atomic_load(&g_realloc_calls),
    (unsigned long long)atomic_load(&g_free_calls),
    (unsigned long long)atomic_load(&g_alloc_bytes),
    (unsigned long long)atomic_load(&g_mutex_locks),
    (unsigned long long)atomic_load(&g_mutex_contended),
    (double)atomic_load(&g_mutex_wait_ns) / 1000.0
  );
}
CEOF
  clang -O2 -dynamiclib -o "$dylib" "$src"
  rm -f "$src"
}

run_macos_profile() {
  local mode="$1"
  local probe_dylib="$2"
  echo ""
  echo "================================================================"
  echo "MACOS PROFILE | mode=${mode} | threads=${THREADS} | rows=${ROWS} x ${ITERS}"
  echo "================================================================"
  if [[ "$USE_XCTRACE" -eq 1 ]] && command -v xctrace >/dev/null 2>&1; then
    local trace_out="/tmp/next-use-gpu-${mode}-t${THREADS}.trace"
    rm -rf "$trace_out"
    xctrace record --template 'Allocations' --output "$trace_out" \
      --launch -- node --expose-gc "$WORKLOAD" --mode "$mode" --rows "$ROWS" --iters "$ITERS" --threads "$THREADS"
    xctrace export --input "$trace_out" --toc 2>/dev/null | head -n 30 || true
  elif [[ "$USE_DTRACE" -eq 1 ]] && sudo -n dtrace -n 'BEGIN { exit(0); }' >/dev/null 2>&1; then
    sudo dtrace -n '
      pid$target::malloc:entry { @malloc_calls = count(); @malloc_bytes = sum(arg0); }
      pid$target::free:entry   { @free_calls = count(); }
      syscall::psynch_mutexwait:entry /pid == $target/ { self->ts = timestamp; @mutex_waits = count(); }
      syscall::psynch_mutexwait:return /pid == $target && self->ts/ {
        @mutex_wait_us = quantize((timestamp - self->ts) / 1000);
        @mutex_total_us = sum((timestamp - self->ts) / 1000);
        self->ts = 0;
      }
      END {
        printa("OS malloc calls:    %@d\n", @malloc_calls);
        printa("OS malloc bytes:    %@d\n", @malloc_bytes);
        printa("OS free calls:      %@d\n", @free_calls);
        printa("Mutex lock waits:   %@d\n", @mutex_waits);
        printa("Mutex wait total us:%@d\n", @mutex_total_us);
      }
    ' -c "node --expose-gc $WORKLOAD --mode $mode --rows $ROWS --iters $ITERS --threads $THREADS"
  elif [[ -n "$probe_dylib" ]]; then
    MAC_PROBE_SIGNALS=1 DYLD_INSERT_LIBRARIES="$probe_dylib" \
      node --expose-gc "$WORKLOAD" --mode "$mode" --rows "$ROWS" --iters "$ITERS" --threads "$THREADS"
  else
    node --expose-gc "$WORKLOAD" --mode "$mode" --rows "$ROWS" --iters "$ITERS" --threads "$THREADS"
  fi
}

if [[ "$OS" == "Linux" ]]; then
  if command -v bpftrace >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    for mode in "${MODES[@]}"; do
      run_linux_bpftrace "$mode"
    done
  else
    for mode in "${MODES[@]}"; do
      node --expose-gc "$WORKLOAD" --mode "$mode" --rows "$ROWS" --iters "$ITERS" --threads "$THREADS"
    done
  fi
elif [[ "$OS" == "Darwin" ]]; then
  PROBE_DYLIB=""
  if [[ "$USE_XCTRACE" -eq 0 && "$USE_DTRACE" -eq 0 ]] && command -v clang >/dev/null 2>&1; then
    PROBE_DYLIB="$(mktemp /tmp/libnext_use_gpu_probe_XXXXXX.dylib)"
    build_macos_probe "$PROBE_DYLIB"
    trap 'rm -f "$PROBE_DYLIB"' EXIT
  fi
  for mode in "${MODES[@]}"; do
    run_macos_profile "$mode" "$PROBE_DYLIB"
  done
else
  for mode in "${MODES[@]}"; do
    node --expose-gc "$WORKLOAD" --mode "$mode" --rows "$ROWS" --iters "$ITERS" --threads "$THREADS"
  done
fi
