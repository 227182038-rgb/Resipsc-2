/**
 * Security tests for joblib_utils
 *
 * Tests verify:
 * 1. Hash verification for model integrity
 * 2. Type whitelist enforcement for safe types
 * 3. Rejection of tampered models
 * 4. Path traversal protection
 */

import { describe, it, before, after } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { pathToFileURL } from "node:url";
import { createJiti } from "jiti";

const TEST_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "resipsc-joblib-test-"));
const jiti = createJiti(pathToFileURL(path.join(process.cwd(), "tests/security/joblib_utils.test.ts")).href, {
  alias: { "@": path.join(process.cwd(), "src") },
});
const { sanitizePathUnderRoot } = (await jiti.import("../../src/lib/resipsc-server.ts")) as typeof import("../../src/lib/resipsc-server");

function findPython(): string {
  const winVenv = path.join(process.cwd(), "venv", "Scripts", "python.exe");
  if (fs.existsSync(winVenv)) return winVenv;
  const nixVenv = path.join(process.cwd(), "venv", "bin", "python3");
  if (fs.existsSync(nixVenv)) return nixVenv;
  return process.platform === "win32" ? "python" : "python3";
}

function computeConsistentHash(data: string): string {
  return createHash("sha256").update(data).digest("hex");
}

describe("Joblib Security Utilities", () => {
  before(() => {
    if (!fs.existsSync(TEST_DIR)) {
      fs.mkdirSync(TEST_DIR, { recursive: true });
    }
  });

  after(() => {
    if (fs.existsSync(TEST_DIR)) {
      fs.rmSync(TEST_DIR, { recursive: true, force: true });
    }
  });

  describe("SAFE_MODEL_TYPES whitelist", () => {
    it("should contain known sklearn and resipsc model types in Python", () => {
      const py = findPython();
      const out = execFileSync(
        py,
        [
          "-c",
          "import json; from resipsc.utils.joblib_utils import SAFE_MODEL_TYPES; print(json.dumps(sorted(SAFE_MODEL_TYPES)))",
        ],
        { cwd: process.cwd(), encoding: "utf-8" },
      ).trim();
      const safeTypes = JSON.parse(out) as string[];
      assert.ok(safeTypes.length >= 8);
      assert.ok(safeTypes.includes("sklearn.ensemble._forest.RandomForestClassifier"));
      assert.ok(safeTypes.includes("resipsc.models.ensemble.ResipscEnsemble"));
    });
  });

  describe("Hash verification", () => {
    it("should compute consistent SHA-256 hashes matching Python", () => {
      const testFile = path.join(TEST_DIR, "hash_probe.bin");
      const testData = "test model data";
      fs.writeFileSync(testFile, testData, "utf-8");
      const tsHash = computeConsistentHash(testData);
      const py = findPython();
      const pyHash = execFileSync(
        py,
        [
          "-c",
          "import sys; from resipsc.utils.joblib_utils import compute_model_hash; print(compute_model_hash(sys.argv[1]))",
          testFile,
        ],
        { cwd: process.cwd(), encoding: "utf-8" },
      ).trim();
      assert.equal(tsHash, pyHash);
      assert.match(tsHash, /^[a-f0-9]{64}$/);
    });

    it("should detect tampered files via Python load_joblib hash check", () => {
      const py = findPython();
      const targetModel = path.join(TEST_DIR, "tamper_probe.joblib");
      execFileSync(
        py,
        [
          "-c",
          [
            "import sys",
            "from sklearn.linear_model import LogisticRegression",
            "from resipsc.utils.joblib_utils import save_joblib",
            "save_joblib(LogisticRegression(), sys.argv[1])",
          ].join("\n"),
          targetModel,
        ],
        { cwd: process.cwd(), encoding: "utf-8" },
      );
      assert.throws(() => {
        execFileSync(
          py,
          [
            "-c",
            "import sys; from resipsc.utils.joblib_utils import load_joblib; load_joblib(sys.argv[1], expected_hash='0'*64)",
            targetModel,
          ],
          { cwd: process.cwd(), encoding: "utf-8" },
        );
      });
    });
  });

  describe("Path traversal protection (real sanitizePathUnderRoot)", () => {
    it("should reject null byte injection", () => {
      const maliciousPath = "data/model.pkl\x00.exe";
      assert.equal(sanitizePathUnderRoot(maliciousPath), null);
    });

    it("should reject directory traversal", () => {
      const maliciousPath = "data/../../../etc/passwd";
      assert.equal(sanitizePathUnderRoot(maliciousPath), null);
    });
  });

  describe("RestrictedNumpyUnpickler protection", () => {
    it("should reject arbitrary pickle globals before executing __reduce__", () => {
      const py = findPython();
      const marker = path.join(TEST_DIR, "pwned.txt");
      const evilPkl = path.join(TEST_DIR, "evil.pkl");
      execFileSync(
        py,
        [
          "-c",
          [
            "import joblib, pathlib, sys",
            "class Evil:",
            "    def __reduce__(self):",
            "        return (pathlib.Path(sys.argv[2]).write_text, ('pwned',))",
            "joblib.dump(Evil(), sys.argv[1])",
          ].join("\n"),
          evilPkl,
          marker,
        ],
        { cwd: process.cwd(), encoding: "utf-8" },
      );

      assert.throws(() => {
        execFileSync(
          py,
          [
            "-c",
            "import sys; from resipsc.utils.io import load_pickle; load_pickle(sys.argv[1])",
            evilPkl,
          ],
          { cwd: process.cwd(), encoding: "utf-8" },
        );
      });
      assert.equal(fs.existsSync(marker), false);
    });

    it("should safely load results/final_model.pkl when present", () => {
      const modelPath = path.join(process.cwd(), "results", "final_model.pkl");
      if (!fs.existsSync(modelPath)) return;
      const py = findPython();
      const cls = execFileSync(
        py,
        [
          "-c",
          "import sys; from resipsc.utils.io import load_pickle; m = load_pickle(sys.argv[1]); print(m.__class__.__name__)",
          modelPath,
        ],
        { cwd: process.cwd(), encoding: "utf-8" },
      ).trim();
      assert.equal(cls, "ResipscEnsemble");
    });
  });
});