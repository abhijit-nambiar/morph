export interface ImportedPhoto {
  name: string;
  original_name: string;
  width: number;
  height: number;
  size_bytes: number;
  sha256: string;
}

export interface UnreadableFile {
  filename: string;
  reason: string;
}

export interface SceneInfo {
  id: string;
  photos: string[];
  representative: string;
  label: string;
  skipped: boolean;
  has_confirmed_reference: boolean;
  reference_count: number;
}

export interface PhotoInfo {
  name: string;
  scene: string;
  width: number;
  height: number;
  faces: number;
}

export interface ReferenceInfo {
  name: string;
  scene: string;
  source: string;
  edit_filename: string;
  confirmed: boolean;
  guard: {
    verdict: string;
    reasons: string[];
    edge_f1?: number;
    structure_ok?: number;
  } | null;
  fit: {
    de_before?: number;
    de_after?: number;
  } | null;
}

export interface ExportFailedItem {
  photo: string;
  error: string;
}

export interface ExportInfo {
  status: "none" | "complete" | "partial" | "failed";
  exported_count: number;
  total_count: number;
  failed: ExportFailedItem[];
  files: Record<string, string>;
  zip_ready: boolean;
  zip_bytes: number;
  error: string | null;
  updated_at: string | null;
}

export interface JobState {
  state: "idle" | "running" | "done" | "error";
  kind: "analyze" | "apply" | null;
  stage: string | null;
  stage_label: string;
  i: number;
  n: number;
  photo?: string;
  indeterminate: boolean;
  error?: string | null;
  updated_at?: string;
}

export interface ProjectState {
  id: string;
  created_at: string;
  imported: ImportedPhoto[];
  unreadable: UnreadableFile[];
  analyzed: boolean;
  scenes: SceneInfo[] | null;
  photos: Record<string, PhotoInfo>;
  references: Record<string, ReferenceInfo>;
  confirmed_reference_count: number;
  skipped_scenes: string[];
  export: ExportInfo;
  job: JobState;
}

export interface RecipeJson {
  global: Record<string, number>;
  local: Record<string, Record<string, number>>;
  meta: {
    role?: string;
    photos?: number;
    [key: string]: unknown;
  };
}

export interface PhotoPreset {
  scene: string;
  role: "reference" | "propagated";
  summary: string[];
  omissions: string[];
  recipe: RecipeJson;
}

export interface ScenePreset {
  source: "reference" | "average";
  reference: string | null;
  summary: string[];
  omissions: string[];
  recipe: RecipeJson;
}

export interface PresetData {
  photos: Record<string, PhotoPreset>;
  scenes: Record<string, ScenePreset>;
}

export interface ProjectSummary {
  id: string;
  created_at: string;
  photo_count: number;
  analyzed: boolean;
  export_status: string;
}

export interface WorkflowExampleMeta {
  reference: { photo: string; scene: string };
  propagated: { photo: string; scene: string };
  scenes: Array<{ id: string; representative: string; photos: string[] }>;
}
