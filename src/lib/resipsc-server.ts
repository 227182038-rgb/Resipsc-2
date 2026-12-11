/**
 * Shared server-side helpers for resipsc API routes.
 *
 * Implements the critical patterns from the build specification:
 *  - PROJECT_ROOT resolution that works in dev AND standalone builds (PART 3.2)
 *  - memory guard before spawning Python (PART 3.6)
 *  - strict environment allowlist for Python child processes (never leaks secrets or DATABASE_URL)
 *  - cross-platform path sanitization under PROJECT_ROOT (symlink + case-safe)
 *  - Python subprocess execution with last-line JSON parsing
 */

import { spawn } from "child_process";
import { existsSync, realpathSync } from "fs";
import { freemem } from "os";
import path from "path";

export const ALLOWED_DATA_EXTENSIONS = [
  ".h5ad",
  ".h5",
  ".zarr",
  ".csv",
  ".tsv",
  ".mtx",
  ".txt",
  ".parquet",
] as const;

const SAFE_PYTHON_ENV_KEYS = [
  "PATH",
  "Path",
  "PATHEXT",
  "SYSTEMROOT",
  "SystemRoot",
  "COMSPEC",
  "ComSpec",
  "WINDIR",
  "windir",
  "TEMP",
  "TMP",
  "TMPDIR",
  "HOME",
  "USERPROFILE",
  "APPDATA",
  "LOCALAPPDATA",
  "LANG",
  "LC_ALL",
  "LC_CTYPE",
  "VIRTUAL_ENV",
  "CONDA_PREFIX",
  "PYTHONPATH",
  "PYTHONHOME",
  "RESIPSC_PYTHON",
  "RESIPSC_DATA_DIR",
  "RESIPSC_MODEL_DIR",
  "RESIPSC_RESULTS_DIR",
  "RESIPSC_ZARR_CACHE",
  "RESIPSC_MAX_CELLS",
  "RESIPSC_CHUNK_SIZE",
  "OMP_NUM_THREADS",
  "MKL_NUM_THREADS",
  "OPENBLAS_NUM_THREADS",
  "NUMBA_CACHE_DIR",
  "MPLCONFIGDIR",
] as const;

/** Build a sanitized child environment containing only non-secret runtime variables. */
export function buildSubprocessEnv(extra?: Record<string, string>): NodeJS.ProcessEnv {
  const env: Record<string, string> = {};
  for (const key of SAFE_PYTHON_ENV_KEYS) {
    const val = process.env[key];
    if (typeof val === "string" && val.length > 0) {
      env[key] = val;
    }
  }
  env.PYTHONWARNINGS = "ignore";
  env.PYTHONUNBUFFERED = "1";
  env.OMP_NUM_THREADS = env.OMP_NUM_THREADS || "4";
  env.MKL_NUM_THREADS = env.MKL_NUM_THREADS || "4";
  env.OPENBLAS_NUM_THREADS = env.OPENBLAS_NUM_THREADS || "4";
  env.HDF5_USE_FILE_LOCKING = "FALSE";
  if (extra) {
    Object.assign(env, extra);
  }
  return env as unknown as NodeJS.ProcessEnv;
}

/** Validate an uploaded filename against ALLOWED_DATA_EXTENSIONS and return a sanitized basename or null. */
export function sanitizeUploadedDataFilename(rawName: string | null | undefined): string | null {
  const candidate = (rawName || "upload.h5ad").trim();
  const base = path.basename(candidate);
  const safeName = base
    .replace(/[^a-zA-Z0-9._-]/g, "_")
    .replace(/^\.+/, "")
    .replace(/\.\.+/g, ".")
    .slice(-80);
  if (!safeName) return null;
  const ext = path.extname(safeName).toLowerCase();
  if (!(ALLOWED_DATA_EXTENSIONS as readonly string[]).includes(ext)) {
    return null;
  }
  return safeName;
}

/** Sanitize and validate a batchId or CLI identifier against option-injection and unsafe chars. */
export function sanitizeBatchId(raw: unknown, fallback = "BATCH-000"): string | null {
  if (raw === undefined || raw === null || raw === "") return fallback;
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed) return fallback;
  if (trimmed.startsWith("-") || !/^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(trimmed)) {
    return null;
  }
  return trimmed;
}

/** Resolve the project root: works in dev, standalone (.next/standalone), and Docker. */
export function projectRoot(): string {
  const starts = [process.cwd(), __dirname];
  for (const start of starts) {
    let cur = path.resolve(/*turbopackIgnore: true*/ start);
    for (let depth = 0; depth < 8; depth++) {
      if (
        existsSync(/*turbopackIgnore: true*/ path.join(/*turbopackIgnore: true*/ cur, "results")) &&
        existsSync(/*turbopackIgnore: true*/ path.join(/*turbopackIgnore: true*/ cur, "scripts"))
      ) {
        return cur;
      }
      const parent = path.dirname(cur);
      if (parent === cur) break;
      cur = parent;
    }
  }
  if (existsSync(/*turbopackIgnore: true*/ "/home/z/my-project/results")) {
    return "/home/z/my-project";
  }
  return process.cwd();
}

export const PROJECT_ROOT = projectRoot();

function normalizeForPlatformCompare(p: string): string {
  const normalized = path.normalize(p);
  return process.platform === "win32" ? normalized.toLowerCase() : normalized;
}

function resolveRealWithMissingLeaf(targetPath: string): string {
  const abs = path.resolve(targetPath);
  if (existsSync(/*turbopackIgnore: true*/ abs)) {
    return realpathSync(/*turbopackIgnore: true*/ abs);
  }
  const missingParts: string[] = [];
  let current = abs;
  while (!existsSync(/*turbopackIgnore: true*/ current)) {
    const parent = path.dirname(current);
    if (parent === current) break;
    missingParts.unshift(path.basename(current));
    current = parent;
  }
  const realBase = existsSync(/*turbopackIgnore: true*/ current)
    ? realpathSync(/*turbopackIgnore: true*/ current)
    : current;
  return path.join(/*turbopackIgnore: true*/ realBase, ...missingParts);
}

export interface SanitizePathOptions {
  /** Restrict path to one of these relative subdirectories under PROJECT_ROOT. */
  subdirs?: string[];
  /** Restrict allowed file extensions (lowercase, including leading dot). */
  extensions?: string[];
}

/**
 * Validate and resolve a user-supplied path strictly within PROJECT_ROOT.
 * Guards against traversal (`..`), null bytes, control characters, Windows drive-letter
 * case mismatches, and symlinks pointing outside allowed roots.
 */
export function sanitizePathUnderRoot(
  rawPath: string,
  options?: SanitizePathOptions,
): string | null {
  if (!rawPath || typeof rawPath !== "string") return null;
  const trimmed = rawPath.trim();
  if (!trimmed) return null;
  if (/[\x00-\x1f]/.test(trimmed)) return null;

  // Reject any '..' segment regardless of separator style
  const segments = trimmed.split(/[\\/]+/);
  if (segments.includes("..")) return null;

  const candidate = path.isAbsolute(trimmed)
    ? path.resolve(trimmed)
    : path.resolve(/*turbopackIgnore: true*/ PROJECT_ROOT, trimmed);

  let rootReal: string;
  let targetReal: string;
  try {
    rootReal = realpathSync(/*turbopackIgnore: true*/ PROJECT_ROOT);
    targetReal = resolveRealWithMissingLeaf(candidate);
  } catch {
    return null;
  }

  const rootCmp = normalizeForPlatformCompare(rootReal);
  const targetCmp = normalizeForPlatformCompare(targetReal);

  // Never resolve to PROJECT_ROOT itself; target must be strictly under rootReal
  if (!targetCmp.startsWith(rootCmp + path.sep)) {
    return null;
  }

  if (options?.subdirs && options.subdirs.length > 0) {
    const inAllowedSubdir = options.subdirs.some((sub) => {
      const subReal = normalizeForPlatformCompare(
        resolveRealWithMissingLeaf(path.join(/*turbopackIgnore: true*/ rootReal, sub)),
      );
      return targetCmp.startsWith(subReal + path.sep);
    });
    if (!inAllowedSubdir) return null;
  }

  if (options?.extensions && options.extensions.length > 0) {
    const ext = path.extname(targetReal).toLowerCase();
    if (!options.extensions.includes(ext)) return null;
  }

  return targetReal;
}

/** Locate the Python interpreter that has the ML stack installed. */
export function pythonBin(): string {
  const envPy = process.env.RESIPSC_PYTHON?.trim();
  if (envPy) {
    const resolved = path.isAbsolute(envPy)
      ? envPy
      : path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, envPy);
    if (existsSync(/*turbopackIgnore: true*/ resolved)) return resolved;
    if (existsSync(/*turbopackIgnore: true*/ envPy)) return envPy;
  }
  const candidates = [
    path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "venv", "Scripts", "python.exe"),
    path.join(/*turbopackIgnore: true*/ PROJECT_ROOT, "venv", "bin", "python3"),
    "/home/z/.venv/bin/python3",
    "/usr/bin/python3",
    process.platform === "win32" ? "python" : "python3",
  ];
  for (const c of candidates) {
    if ((c.includes("/") || c.includes("\\")) && existsSync(/*turbopackIgnore: true*/ c)) {
      return c;
    }
  }
  return process.platform === "win32" ? "python" : "python3";
}

export interface SpawnResult {
  code: number;
  stdout: string;
  stderr: string;
  ok: boolean;
}

/** Run a Python script, collecting output. Never throws. */
export function runPython(
  args: string[],
  timeoutMs = 300_000,
): Promise<SpawnResult> {
  return new Promise((resolve) => {
    const bin = pythonBin();
    const proc = spawn(/*turbopackIgnore: true*/ bin, args, {
      cwd: PROJECT_ROOT,
      env: buildSubprocessEnv(),
    });

    let stdout = "";
    let stderr = "";
    let done = false;
    const timer = setTimeout(() => {
      if (!done) {
        done = true;
        try {
          proc.kill("SIGKILL");
        } catch {
          /* already dead */
        }
        resolve({ code: -1, stdout, stderr: `${stderr}\nProcess timed out`, ok: false });
      }
    }, timeoutMs);

    proc.stdout.on("data", (d: Buffer) => {
      stdout += d.toString();
      if (stdout.length > 20_000_000) stdout = stdout.slice(-10_000_000);
    });
    proc.stderr.on("data", (d: Buffer) => {
      stderr += d.toString();
      if (stderr.length > 2_000_000) stderr = stderr.slice(-1_000_000);
    });
    proc.on("error", (err) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      resolve({ code: -1, stdout, stderr: `${stderr}\n${err}`, ok: false });
    });
    proc.on("close", (code) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      resolve({ code: code ?? -1, stdout, stderr, ok: code === 0 });
    });
  });
}

/** Parse the LAST non-empty stdout line as JSON. Returns null on failure. */
export function parseLastJsonLine<T = unknown>(stdout: string): T | null {
  const lines = stdout.split("\n").map((l) => l.trim()).filter(Boolean);
  for (let i = lines.length - 1; i >= 0; i--) {
    try {
      return JSON.parse(lines[i]) as T;
    } catch {
      // keep walking backwards
    }
  }
  return null;
}

/** Free RAM in MB. */
export function freeRamMb(): number {
  return freemem() / 1e6;
}

/** Insufficient-RAM response (PART 3.6 — 507 when < 400 MB free). */
export class LowMemoryError extends Error {
  constructor(public freeMb: number) {
    super(`Insufficient RAM: ${Math.round(freeMb)} MB free (< 400 MB required)`);
  }
}

export function assertMemory(): void {
  const free = freeRamMb();
  if (free < 400) throw new LowMemoryError(free);
}

/** Safe string coercion for PDF/report params. */
export function safeStr(v: unknown, maxLen = 300): string {
  if (typeof v === "string") return v.slice(0, maxLen);
  if (typeof v === "number" || typeof v === "boolean") return String(v);
  return "";
}

/** Join with the turbopackIgnore hint (PART 3.9). */
export function pj(...parts: string[]): string {
  return path.join(/*turbopackIgnore: true*/ ...parts);
}
