import type { JobState, PresetData, ProjectState, ProjectSummary } from "./types";

async function parseJson<T>(res: Response): Promise<T> {
  const data = await res.json().catch(() => ({ error: "unexpected server response" }));
  if (!res.ok) {
    throw new Error(typeof data?.error === "string" ? data.error : `request failed (${res.status})`);
  }
  return data as T;
}

export async function getSupportedFormats(): Promise<string[]> {
  const res = await fetch("/api/formats");
  const data = await parseJson<{ extensions: string[] }>(res);
  return data.extensions;
}

export async function listProjects(): Promise<ProjectSummary[]> {
  const res = await fetch("/api/projects");
  const data = await parseJson<{ projects: ProjectSummary[] }>(res);
  return data.projects;
}

export async function createProject(): Promise<ProjectState> {
  const res = await fetch("/api/projects", { method: "POST" });
  return parseJson<ProjectState>(res);
}

export async function getProject(projectId: string): Promise<ProjectState> {
  const res = await fetch(`/api/projects/${encodeURIComponent(projectId)}`);
  return parseJson<ProjectState>(res);
}

export async function getJob(projectId: string): Promise<JobState> {
  const res = await fetch(`/api/projects/${encodeURIComponent(projectId)}/job`);
  return parseJson<JobState>(res);
}

export async function uploadPhoto(
  projectId: string,
  file: File,
  skipBody = false
): Promise<{ ok: boolean; filename?: string; error?: string }> {
  const url = `/api/projects/${encodeURIComponent(projectId)}/photos`;
  const uploadId =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
  const init: RequestInit = {
    method: "POST",
    headers: {
      "Content-Type": "application/octet-stream",
      "X-Filename": encodeURIComponent(file.name),
      "X-Upload-Id": uploadId,
    },
    body: skipBody ? new Blob([]) : file,
  };
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch (err) {
    // Retry once on transient loopback/proxy socket resets (e.g. Firefox NetworkError).
    await new Promise((r) => setTimeout(r, 400));
    res = await fetch(url, init).catch(() => {
      throw err;
    });
  }
  const data = await res.json().catch(() => null);
  const isRecordedUnreadable =
    res.status === 422 &&
    data?.ok === false &&
    typeof data?.filename === "string" &&
    typeof data?.error === "string";
  if (!res.ok && !isRecordedUnreadable) {
    throw new Error(typeof data?.error === "string" ? data.error : `request failed (${res.status})`);
  }
  return data ?? { ok: false, filename: file.name, error: "upload failed" };
}

export async function startAnalyze(projectId: string): Promise<JobState> {
  const res = await fetch(`/api/projects/${encodeURIComponent(projectId)}/analyze`, {
    method: "POST",
  });
  return parseJson<JobState>(res);
}

export async function uploadReference(
  projectId: string,
  photoName: string,
  file: File
): Promise<{ ok: boolean; photo: string; edit_filename: string; confirmed: boolean }> {
  const res = await fetch(`/api/projects/${encodeURIComponent(projectId)}/references`, {
    method: "POST",
    headers: {
      "Content-Type": "application/octet-stream",
      "X-Photo-Name": encodeURIComponent(photoName),
      "X-Filename": encodeURIComponent(file.name),
    },
    body: file,
  });
  return parseJson(res);
}

export async function confirmReference(projectId: string, photoName: string): Promise<{ ok: boolean }> {
  const res = await fetch(`/api/projects/${encodeURIComponent(projectId)}/references/confirm`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ photo: photoName }),
  });
  return parseJson(res);
}

export async function removeReference(projectId: string, photoName: string): Promise<{ ok: boolean }> {
  const res = await fetch(
    `/api/projects/${encodeURIComponent(projectId)}/references/${encodeURIComponent(photoName)}`,
    { method: "DELETE" }
  );
  return parseJson(res);
}

export async function setSceneSkipped(
  projectId: string,
  sceneId: string,
  skipped: boolean
): Promise<{ ok: boolean; skipped_scenes: string[] }> {
  const res = await fetch(`/api/projects/${encodeURIComponent(projectId)}/scenes/skip`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scene_id: sceneId, skipped }),
  });
  return parseJson(res);
}

export async function startApply(projectId: string): Promise<JobState> {
  const res = await fetch(`/api/projects/${encodeURIComponent(projectId)}/apply`, {
    method: "POST",
  });
  return parseJson<JobState>(res);
}

export function mediaUrl(
  projectId: string,
  kind: "thumb" | "orig" | "ref-target" | "ref-fitted" | "edited" | "edited-thumb",
  photoName: string,
  bust?: string | number
): string {
  const base = `/api/projects/${encodeURIComponent(projectId)}/media/${kind}/${encodeURIComponent(photoName)}`;
  return bust ? `${base}?v=${encodeURIComponent(String(bust))}` : base;
}

export function exportZipUrl(projectId: string): string {
  return `/api/projects/${encodeURIComponent(projectId)}/export.zip`;
}

export async function getPresets(projectId: string): Promise<PresetData> {
  const res = await fetch(`/api/projects/${encodeURIComponent(projectId)}/presets`);
  return parseJson<PresetData>(res);
}

export function presetUrl(
  projectId: string,
  kind: "photo" | "scene",
  fmt: "json" | "xmp" | "cube",
  target: string
): string {
  return `/api/projects/${encodeURIComponent(projectId)}/presets/${kind}/${fmt}/${encodeURIComponent(target)}`;
}

export function presetsZipUrl(projectId: string): string {
  return `/api/projects/${encodeURIComponent(projectId)}/presets.zip`;
}
