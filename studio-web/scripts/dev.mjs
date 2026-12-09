import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(__dirname, "..");
const repoDir = path.resolve(webDir, "..");

const apiHost = "127.0.0.1";
const apiPort = process.env.MORPH_API_PORT || "8643";
const webPort = process.env.MORPH_WEB_PORT || "5173";
const dataDir = process.env.MORPH_STUDIO_DATA_DIR || path.join(repoDir, "runs", "react-studio");

function resolvePython() {
  if (process.env.MORPH_PYTHON) return process.env.MORPH_PYTHON;
  const venvUnix = path.join(repoDir, ".venv", "bin", "python");
  if (existsSync(venvUnix)) return venvUnix;
  const venvWin = path.join(repoDir, ".venv", "Scripts", "python.exe");
  if (existsSync(venvWin)) return venvWin;
  return "python3";
}

const python = resolvePython();
const apiProc = spawn(
  python,
  ["-m", "morph.react_studio", "--host", apiHost, "--port", apiPort, "--data-dir", dataDir],
  { cwd: repoDir, stdio: "inherit", env: { ...process.env } }
);

const viteBin = path.join(webDir, "node_modules", ".bin", process.platform === "win32" ? "vite.cmd" : "vite");
const webProc = spawn(
  viteBin,
  ["--host", "127.0.0.1", "--port", webPort],
  {
    cwd: webDir,
    stdio: "inherit",
    env: {
      ...process.env,
      MORPH_API_URL: `http://${apiHost}:${apiPort}`,
    },
  }
);

let exiting = false;
function shutdown(code = 0) {
  if (exiting) return;
  exiting = true;
  if (!apiProc.killed) apiProc.kill("SIGTERM");
  if (!webProc.killed) webProc.kill("SIGTERM");
  setTimeout(() => process.exit(code), 150);
}

process.on("SIGINT", () => shutdown(0));
process.on("SIGTERM", () => shutdown(0));

apiProc.on("exit", (code) => {
  if (!exiting) shutdown(code ?? 1);
});
webProc.on("exit", (code) => {
  if (!exiting) shutdown(code ?? 1);
});
