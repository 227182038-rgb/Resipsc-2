import { NextRequest, NextResponse } from "next/server";

interface WindowEntry {
  count: number;
  resetAt: number;
}

const g = globalThis as unknown as {
  __resipscRateLimits?: Map<string, WindowEntry>;
  __resipscConcurrency?: Map<string, number>;
};

const buckets = (g.__resipscRateLimits ??= new Map<string, WindowEntry>());
const activeSlots = (g.__resipscConcurrency ??= new Map<string, number>());

export function getClientIp(req: NextRequest): string {
  const xff = req.headers.get("x-forwarded-for");
  if (xff) {
    const first = xff.split(",")[0]?.trim();
    if (first) return first.slice(0, 64);
  }
  const realIp = req.headers.get("x-real-ip")?.trim();
  if (realIp) return realIp.slice(0, 64);
  return "local";
}

export function checkRateLimit(
  req: NextRequest,
  scope: string,
  maxRequests: number,
  windowMs: number,
): NextResponse | null {
  const now = Date.now();
  if (buckets.size > 5000) {
    for (const [k, v] of buckets.entries()) {
      if (v.resetAt <= now) buckets.delete(k);
    }
  }

  const key = `${scope}:${getClientIp(req)}`;
  const existing = buckets.get(key);
  if (!existing || existing.resetAt <= now) {
    buckets.set(key, { count: 1, resetAt: now + windowMs });
    return null;
  }

  if (existing.count >= maxRequests) {
    const retryAfterSec = Math.max(1, Math.ceil((existing.resetAt - now) / 1000));
    return NextResponse.json(
      { error: { code: "RATE_LIMITED", message: "Too many requests. Try again shortly." } },
      { status: 429, headers: { "Retry-After": String(retryAfterSec) } },
    );
  }

  existing.count += 1;
  return null;
}

export function acquireConcurrencySlot(scope: string, maxConcurrent: number): (() => void) | null {
  const current = activeSlots.get(scope) ?? 0;
  if (current >= maxConcurrent) return null;
  activeSlots.set(scope, current + 1);
  let released = false;
  return () => {
    if (released) return;
    released = true;
    const prev = activeSlots.get(scope) ?? 1;
    if (prev <= 1) activeSlots.delete(scope);
    else activeSlots.set(scope, prev - 1);
  };
}
