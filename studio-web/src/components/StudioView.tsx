import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  confirmReference,
  createProject,
  exportZipUrl,
  getJob,
  getPresets,
  getProject,
  getSupportedFormats,
  mediaUrl,
  presetUrl,
  presetsZipUrl,
  removeReference,
  setSceneSkipped,
  startAnalyze,
  startApply,
  uploadPhoto,
  uploadReference,
} from "../api";
import type { JobState, PresetData, ProjectState, RecipeJson, SceneInfo } from "../types";

export type StudioStep = "import" | "group" | "references" | "review" | "download";

const STEPS: Array<{ id: StudioStep; label: string }> = [
  { id: "import", label: "1. import" },
  { id: "group", label: "2. group" },
  { id: "references", label: "3. add references" },
  { id: "review", label: "4. apply and review" },
  { id: "download", label: "5. download" },
];

interface StudioViewProps {
  projectId: string | null;
  onProjectChange: (projectId: string) => void;
  onGoLanding: () => void;
}

const PRESET_LIGHT_KEYS = ["exposure", "contrast", "highlights", "shadows", "whites", "blacks"];
const PRESET_COLOUR_KEYS = ["temperature", "tint", "saturation", "vibrance", "hue"];
const PRESET_CURVE_KEYS = ["curve_shadows", "curve_darks", "curve_lights", "curve_highlights"];
const PRESET_DETAIL_KEYS = ["dehaze", "clarity", "texture", "noise_reduction"];
const PRESET_EFFECT_KEYS = ["sharpen", "grain", "vignette"];
const PRESET_HSL_BANDS = ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"];
const PRESET_GRADE_ZONES = ["shadows", "midtones", "highlights"];

function activePresetValues(values: Record<string, number>, keys: string[]): Array<[string, number]> {
  return keys.flatMap((key) =>
    typeof values[key] === "number" && Math.abs(values[key]) >= 0.005 ? [[key, values[key]] as [string, number]] : []
  );
}

function PresetRows({ values }: { values: Array<[string, number]> }) {
  if (!values.length) return null;
  return (
    <dl className="preset-value-list">
      {values.map(([key, value]) => (
        <div key={key}>
          <dt>{key.replaceAll("_", " ")}</dt>
          <dd>
            {value >= 0 ? "+" : ""}
            {value.toFixed(2)}
            {key === "exposure" ? " ev" : ""}
          </dd>
        </div>
      ))}
    </dl>
  );
}

function PresetValues({ recipe }: { recipe: RecipeJson }) {
  const global = recipe.global;
  const groups: Array<[string, string[]]> = [
    ["light", PRESET_LIGHT_KEYS],
    ["colour", PRESET_COLOUR_KEYS],
    ["curve", PRESET_CURVE_KEYS],
    ["detail", PRESET_DETAIL_KEYS],
    ["effects", PRESET_EFFECT_KEYS],
  ];
  const hsl = PRESET_HSL_BANDS.map((band) => ({
    band,
    values: activePresetValues(global, [`hsl_${band}_hue`, `hsl_${band}_sat`, `hsl_${band}_lum`]).map(
      ([key, value]) => [key.slice(`hsl_${band}_`.length), value] as [string, number]
    ),
  })).filter((group) => group.values.length);
  const grading = PRESET_GRADE_ZONES.map((zone) => ({
    zone,
    values: activePresetValues(global, [`grade_${zone}_x`, `grade_${zone}_y`]).map(([key, value]) => [
      key.slice(`grade_${zone}_`.length),
      value,
    ] as [string, number]),
  })).filter((group) => group.values.length);
  const regions = Object.entries(recipe.local)
    .map(([region, values]) => ({
      region,
      values: activePresetValues(values, Object.keys(values)),
    }))
    .filter((group) => group.values.length)
    .sort((a, b) => a.region.localeCompare(b.region));

  return (
    <div className="preset-values">
      {groups.map(([title, keys]) => {
        const values = activePresetValues(global, keys);
        return values.length ? (
          <section className="preset-value-group" key={title}>
            <h3>{title}</h3>
            <PresetRows values={values} />
          </section>
        ) : null;
      })}
      {hsl.length ? (
        <section className="preset-value-group">
          <h3>hsl</h3>
          {hsl.map((group) => (
            <div className="preset-subgroup" key={group.band}>
              <h4>{group.band}</h4>
              <PresetRows values={group.values} />
            </div>
          ))}
        </section>
      ) : null}
      {grading.length ? (
        <section className="preset-value-group">
          <h3>colour grading</h3>
          {grading.map((group) => (
            <div className="preset-subgroup" key={group.zone}>
              <h4>{group.zone}</h4>
              <PresetRows values={group.values} />
            </div>
          ))}
        </section>
      ) : null}
      {regions.length ? (
        <section className="preset-value-group">
          <h3>regions</h3>
          {regions.map((group) => (
            <div className="preset-subgroup" key={group.region}>
              <h4>{group.region}</h4>
              <PresetRows values={group.values} />
            </div>
          ))}
        </section>
      ) : null}
    </div>
  );
}

function PresetPanel({
  projectId,
  selectedPhoto,
  sceneId,
  exportUpdatedAt,
  onClose,
}: {
  projectId: string;
  selectedPhoto: string | null;
  sceneId: string | null;
  exportUpdatedAt: string | null;
  onClose: () => void;
}) {
  const [data, setData] = useState<PresetData | null>(null);
  const [tab, setTab] = useState<"photo" | "scene">("photo");
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [copyError, setCopyError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setData(null);
    setLoading(true);
    setLoadError(null);
    setCopyError(null);
    getPresets(projectId)
      .then((next) => {
        if (!cancelled) setData(next);
      })
      .catch((err) => {
        if (!cancelled) setLoadError(err instanceof Error ? err.message : "could not load presets");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [projectId, exportUpdatedAt]);

  const preset = tab === "photo" ? (selectedPhoto ? data?.photos[selectedPhoto] : undefined) : sceneId ? data?.scenes[sceneId] : undefined;
  const scenePhotos = Number(preset?.recipe.meta.photos || 0);
  const copyJson = async () => {
    if (!preset) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(preset.recipe, null, 2));
      setCopied(true);
      setCopyError(null);
    } catch {
      setCopyError("could not copy preset json");
    }
  };
  const source =
    tab === "photo"
      ? preset && "role" in preset
        ? preset.role === "reference"
          ? "reference edit"
          : "adapted from your references"
        : ""
      : preset && "source" in preset
        ? preset.source === "reference"
          ? `from reference ${preset.reference || ""}`
          : `average of ${scenePhotos} ${scenePhotos === 1 ? "photo" : "photos"}`
        : "";
  const target = tab === "photo" ? selectedPhoto || "" : sceneId || "";

  return (
    <aside className="preset-panel" aria-label="preset panel">
      <div className="preset-panel-head">
        <h2>preset</h2>
        <button type="button" className="btn btn-ghost btn-sm" aria-label="close preset panel" onClick={onClose}>
          close
        </button>
      </div>
      <div className="filter-pills preset-tabs" role="tablist" aria-label="preset target">
        <button
          type="button"
          role="tab"
          aria-selected={tab === "photo"}
          className={`pill${tab === "photo" ? " active" : ""}`}
          onClick={() => {
            setTab("photo");
            setCopied(false);
            setCopyError(null);
          }}
        >
          this photo
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "scene"}
          className={`pill${tab === "scene" ? " active" : ""}`}
          onClick={() => {
            setTab("scene");
            setCopied(false);
            setCopyError(null);
          }}
        >
          this scene
        </button>
      </div>
      {loading ? <p className="preset-muted">loading presets...</p> : null}
      {!loading && loadError ? <div className="alert alert-error">{loadError}</div> : null}
      {!loading && !loadError && !preset ? <p className="preset-muted">no preset is available for this selection.</p> : null}
      {!loading && !loadError && preset ? (
        <>
          <p className="preset-source">{source}</p>
          <div className="preset-downloads">
            <a className="btn btn-outline btn-sm" href={presetUrl(projectId, tab, "xmp", target)} download>
              lightroom / camera raw (.xmp)
            </a>
            <a className="btn btn-outline btn-sm" href={presetUrl(projectId, tab, "cube", target)} download>
              lut (.cube)
            </a>
            <a className="btn btn-outline btn-sm" href={presetUrl(projectId, tab, "json", target)} download>
              morph json
            </a>
            <button type="button" className="btn btn-outline btn-sm" onClick={() => void copyJson()}>
              {copied ? "copied json" : "copy json"}
            </button>
          </div>
          <p className="preset-note">presets are a close starting point, not a pixel match — other editors render differently.</p>
          {copyError ? <p className="preset-error">{copyError}</p> : null}
          <PresetValues recipe={preset.recipe} />
          <section className="preset-omissions">
            <h3>not in the lightroom preset:</h3>
            {preset.omissions.length ? (
              <ul>
                {preset.omissions.map((omission) => (
                  <li key={omission}>{omission}</li>
                ))}
              </ul>
            ) : (
              <p>none</p>
            )}
          </section>
        </>
      ) : null}
    </aside>
  );
}

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 b";
  if (bytes < 1024) return `${bytes} b`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} kb`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} mb`;
}

function JobProgressCard({ job }: { job: JobState }) {
  const hasCount = !job.indeterminate && job.n > 0;
  const pct = hasCount ? Math.min(100, Math.round((job.i / job.n) * 100)) : 0;

  return (
    <div className="progress-box" role="status" aria-live="polite">
      <div className="progress-head">
        <span className="progress-stage">{job.stage_label || "working..."}</span>
        <span className="progress-count">
          {hasCount ? `${job.i} of ${job.n} (${pct}%)` : "in progress"}
        </span>
      </div>
      <div className="progress-track">
        {job.indeterminate || !hasCount ? (
          <div className="progress-fill indeterminate" />
        ) : (
          <div className="progress-fill" style={{ width: `${pct}%` }} />
        )}
      </div>
      {job.photo ? (
        <div style={{ fontSize: 13, color: "var(--muted)" }}>current photo: {job.photo}</div>
      ) : null}
    </div>
  );
}

export function StudioView({ projectId, onProjectChange, onGoLanding }: StudioViewProps) {
  const [project, setProject] = useState<ProjectState | null>(null);
  const [step, setStep] = useState<StudioStep>("import");
  const [formats, setFormats] = useState<string[]>([]);
  const [formatsFromServer, setFormatsFromServer] = useState(false);
  const [busyMessage, setBusyMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Import state
  const [uploading, setUploading] = useState<{ done: number; total: number; current: string } | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const filesInputRef = useRef<HTMLInputElement | null>(null);

  // References state: selected photo per scene, upload busy & per-scene errors
  const [selectedByScene, setSelectedByScene] = useState<Record<string, string>>({});
  const [refUploadingPhoto, setRefUploadingPhoto] = useState<string | null>(null);
  const [refErrorByScene, setRefErrorByScene] = useState<Record<string, string>>({});
  const [mediaVersion, setMediaVersion] = useState<number>(1);
  const refInputRefs = useRef<Record<string, HTMLInputElement | null>>({});

  // Review state
  const [sceneFilter, setSceneFilter] = useState<string>("all");
  const [selectedReviewPhoto, setSelectedReviewPhoto] = useState<string | null>(null);
  const [reviewMode, setReviewMode] = useState<"side" | "original" | "edited">("side");
  const [presetPanelOpen, setPresetPanelOpen] = useState(false);

  const initDoneRef = useRef<string | null>(null);
  const createInFlightRef = useRef<Promise<ProjectState> | null>(null);
  const createOnce = () => (createInFlightRef.current ??= createProject());

  const pickDefaultReviewPhoto = useCallback((st: ProjectState): string | null => {
    const names = Object.keys(st.photos);
    if (!names.length) return null;
    const exportedNames = names.filter((n) => Boolean(st.export.files[n]));
    const candidates = exportedNames.length > 0 ? exportedNames : names;
    const confirmedRefs = new Set(
      Object.values(st.references)
        .filter((r) => r.confirmed)
        .map((r) => r.name)
    );
    // Open review on a non-reference photo when available
    const nonRef = candidates.find((n) => !confirmedRefs.has(n));
    return nonRef || candidates[0];
  }, []);

  const syncStepFromState = useCallback(
    (st: ProjectState, initialLoad: boolean) => {
      if (st.job.state === "running") {
        if (st.job.kind === "analyze") setStep("group");
        if (st.job.kind === "apply") setStep("review");
        return;
      }
      if (!initialLoad) return;
      if (st.export.status === "complete" || st.export.status === "partial") {
        setStep("review");
        setSelectedReviewPhoto(pickDefaultReviewPhoto(st));
      } else if (st.analyzed && st.scenes && st.scenes.length > 0) {
        setStep("references");
      } else {
        setStep("import");
      }
    },
    [pickDefaultReviewPhoto]
  );

  // Load supported formats once
  useEffect(() => {
    getSupportedFormats()
      .then((exts) => {
        setFormats(exts);
        setFormatsFromServer(true);
      })
      .catch(() => {
        setFormats([".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"]);
        setFormatsFromServer(false);
      });
  }, []);

  // Load existing project or create a fresh empty project
  useEffect(() => {
    let cancelled = false;
    async function loadOrCreate() {
      setError(null);
      try {
        if (projectId) {
          if (initDoneRef.current === projectId) return;
          const st = await getProject(projectId);
          if (cancelled) return;
          initDoneRef.current = st.id;
          setProject(st);
          syncStepFromState(st, true);
          return;
        }
        const created = await createOnce();
        if (cancelled) return;
        initDoneRef.current = created.id;
        setProject(created);
        setStep("import");
        onProjectChange(created.id);
      } catch {
        // Stored project id may no longer exist; create a fresh empty project
        try {
          const created = await createOnce();
          if (cancelled) return;
          initDoneRef.current = created.id;
          setProject(created);
          setStep("import");
          onProjectChange(created.id);
        } catch (err) {
          if (!cancelled) {
            setError(err instanceof Error ? err.message : "could not connect to local morph server");
          }
        }
      }
    }
    loadOrCreate();
    return () => {
      cancelled = true;
    };
  }, [projectId, onProjectChange, syncStepFromState]);

  // Keep default selected photo per scene synced to each scene's representative
  useEffect(() => {
    if (!project?.scenes) return;
    setSelectedByScene((prev) => {
      const next = { ...prev };
      let changed = false;
      for (const s of project.scenes || []) {
        if (!next[s.id] || !s.photos.includes(next[s.id])) {
          next[s.id] = s.representative;
          changed = true;
        }
      }
      return changed ? next : prev;
    });
  }, [project?.scenes]);

  // Poll active background job (and resume cleanly after refresh)
  const isJobRunning = project?.job.state === "running";
  const isGrouped = Boolean(project?.analyzed || project?.scenes?.length);
  const activeProjectId = project?.id || null;

  useEffect(() => {
    if (!activeProjectId || !isJobRunning) return;
    let cancelled = false;
    let timer = 0;

    const poll = async () => {
      try {
        const job = await getJob(activeProjectId);
        if (cancelled) return;
        if (job.state === "running") {
          setProject((prev) => (prev ? { ...prev, job } : prev));
          timer = window.setTimeout(poll, 450);
        } else {
          const fresh = await getProject(activeProjectId);
          if (cancelled) return;
          setProject(fresh);
          setMediaVersion((v) => v + 1);
          if (job.kind === "apply" && (fresh.export.status === "complete" || fresh.export.status === "partial")) {
            setSceneFilter("all");
            setSelectedReviewPhoto(pickDefaultReviewPhoto(fresh));
            setStep("review");
          }
        }
      } catch {
        if (!cancelled) {
          timer = window.setTimeout(poll, 1000);
        }
      }
    };

    timer = window.setTimeout(poll, 350);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [activeProjectId, isJobRunning, pickDefaultReviewPhoto]);

  const handleNewAlbum = async () => {
    setError(null);
    setBusyMessage("creating empty album...");
    try {
      const created = await createProject();
      initDoneRef.current = created.id;
      setProject(created);
      setSelectedByScene({});
      setRefErrorByScene({});
      setSelectedReviewPhoto(null);
      setSceneFilter("all");
      setStep("import");
      onProjectChange(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "could not create new album");
    } finally {
      setBusyMessage(null);
    }
  };

  const handleImportFiles = async (fileList: FileList | null) => {
    if (!project || !fileList || fileList.length === 0) return;
    setError(null);
    const files = Array.from(fileList).filter((f) => !f.name.startsWith("."));
    if (files.length === 0) {
      setError("no files were selected");
      return;
    }
    const supported = new Set(formats.map((ext) => ext.toLowerCase()));
    const isUnsupportedExt = (name: string) => {
      if (!formatsFromServer || supported.size === 0) return false;
      const trimmed = name.trim();
      const dot = trimmed.lastIndexOf(".");
      const ext = dot >= 0 ? trimmed.slice(dot).toLowerCase() : "";
      return !supported.has(ext);
    };

    const projectIdForBatch = project.id;
    const total = files.length;
    const concurrency = Math.min(3, total);
    let nextIdx = 0;
    let done = 0;
    let lastRefresh = Date.now();
    let refreshInFlight = false;
    let fatalError: string | null = null;
    const failedFiles: string[] = [];

    const refreshProjectIncremental = async () => {
      if (refreshInFlight) return;
      refreshInFlight = true;
      try {
        const fresh = await getProject(projectIdForBatch);
        setProject(fresh);
        setMediaVersion((v) => v + 1);
      } catch {
        // final refresh after batch will report if server is unreachable
      } finally {
        refreshInFlight = false;
        lastRefresh = Date.now();
      }
    };

    setUploading({ done: 0, total, current: files[0].name });
    try {
      const worker = async () => {
        while (!fatalError) {
          const i = nextIdx++;
          if (i >= total) return;
          const file = files[i];
          setUploading({ done, total, current: file.name });
          try {
            await uploadPhoto(projectIdForBatch, file, isUnsupportedExt(file.name));
          } catch (err) {
            const msg = err instanceof Error ? err.message : "upload interrupted";
            if (msg.includes("already grouped") || msg.includes("current job")) {
              fatalError = msg;
              return;
            }
            failedFiles.push(`${file.name} (${msg})`);
          }
          done += 1;
          setUploading({ done, total, current: done < total ? file.name : "" });
          if (done < total && Date.now() - lastRefresh >= 800) {
            void refreshProjectIncremental();
          }
        }
      };

      await Promise.all(Array.from({ length: concurrency }, () => worker()));

      if (fatalError) {
        setError(fatalError);
      } else if (failedFiles.length > 0) {
        const preview = failedFiles.slice(0, 3).join(", ");
        const extra = failedFiles.length > 3 ? ` and ${failedFiles.length - 3} more` : "";
        setError(`could not upload ${failedFiles.length} ${failedFiles.length === 1 ? "file" : "files"}: ${preview}${extra}`);
      }
    } finally {
      try {
        const fresh = await getProject(projectIdForBatch);
        setProject(fresh);
        setMediaVersion((v) => v + 1);
      } catch (err) {
        if (!fatalError && failedFiles.length === 0) {
          setError(err instanceof Error ? err.message : "upload interrupted");
        }
      }
      setUploading(null);
      if (folderInputRef.current) folderInputRef.current.value = "";
      if (filesInputRef.current) filesInputRef.current.value = "";
    }
  };

  const handleStartAnalyze = async () => {
    if (!project || uploading) return;
    setError(null);
    try {
      const job = await startAnalyze(project.id);
      setProject((prev) => (prev ? { ...prev, job } : prev));
      setStep("group");
    } catch (err) {
      setError(err instanceof Error ? err.message : "could not start album analysis");
    }
  };

  const handleUploadReference = async (sceneId: string, photoName: string, file: File | null) => {
    if (!project || !file) return;
    setRefErrorByScene((prev) => {
      const next = { ...prev };
      delete next[sceneId];
      return next;
    });
    setRefUploadingPhoto(photoName);
    try {
      await uploadReference(project.id, photoName, file);
      const fresh = await getProject(project.id);
      setProject(fresh);
      setMediaVersion((v) => v + 1);
    } catch (err) {
      setRefErrorByScene((prev) => ({
        ...prev,
        [sceneId]: err instanceof Error ? err.message : "could not fit reference edit",
      }));
    } finally {
      setRefUploadingPhoto(null);
      const inp = refInputRefs.current[`${sceneId}:${photoName}`];
      if (inp) inp.value = "";
    }
  };

  const handleConfirmReference = async (sceneId: string, photoName: string) => {
    if (!project) return;
    setRefErrorByScene((prev) => {
      const next = { ...prev };
      delete next[sceneId];
      return next;
    });
    try {
      await confirmReference(project.id, photoName);
      const fresh = await getProject(project.id);
      setProject(fresh);
    } catch (err) {
      setRefErrorByScene((prev) => ({
        ...prev,
        [sceneId]: err instanceof Error ? err.message : "could not confirm reference",
      }));
    }
  };

  const handleRemoveReference = async (sceneId: string, photoName: string) => {
    if (!project) return;
    try {
      await removeReference(project.id, photoName);
      const fresh = await getProject(project.id);
      setProject(fresh);
      setMediaVersion((v) => v + 1);
    } catch (err) {
      setRefErrorByScene((prev) => ({
        ...prev,
        [sceneId]: err instanceof Error ? err.message : "could not remove reference",
      }));
    }
  };

  const handleToggleSkipScene = async (scene: SceneInfo) => {
    if (!project) return;
    try {
      await setSceneSkipped(project.id, scene.id, !scene.skipped);
      const fresh = await getProject(project.id);
      setProject(fresh);
    } catch (err) {
      setError(err instanceof Error ? err.message : "could not update scene skip state");
    }
  };

  const handleStartApply = async () => {
    if (!project) return;
    setError(null);
    try {
      const job = await startApply(project.id);
      setProject((prev) => (prev ? { ...prev, job } : prev));
      setStep("review");
    } catch (err) {
      setError(err instanceof Error ? err.message : "could not apply edits to album");
    }
  };

  // Filtered photos for step 4 review
  const reviewPhotos = useMemo(() => {
    if (!project?.scenes) return [];
    if (sceneFilter === "all") {
      return project.scenes.flatMap((s) => s.photos);
    }
    const sc = project.scenes.find((s) => s.id === sceneFilter);
    return sc ? sc.photos : [];
  }, [project?.scenes, sceneFilter]);
  const hasEditedVersion = (name: string) => Boolean(project?.export.files[name]);
  const isExportFailure = (name: string) =>
    Boolean(project && project.export.status !== "none" && !hasEditedVersion(name));

  useEffect(() => {
    if (step !== "review" || !project) return;
    if (reviewPhotos.length === 0) return;
    if (!selectedReviewPhoto || !reviewPhotos.includes(selectedReviewPhoto)) {
      const exportedPhotos = reviewPhotos.filter((n) => Boolean(project.export.files[n]));
      const candidates = exportedPhotos.length > 0 ? exportedPhotos : reviewPhotos;
      const confirmedRefs = new Set(
        Object.values(project.references)
          .filter((r) => r.confirmed)
          .map((r) => r.name)
      );
      const nonRef = candidates.find((n) => !confirmedRefs.has(n));
      setSelectedReviewPhoto(nonRef || candidates[0]);
    }
  }, [step, project, reviewPhotos, selectedReviewPhoto]);

  const canVisitStep = (target: StudioStep): boolean => {
    if (!project) return target === "import";
    if (uploading) return target === "import";
    if (project.job.state === "running") {
      return (project.job.kind === "analyze" && target === "group") || (project.job.kind === "apply" && target === "review");
    }
    if (target === "import") return true;
    if (target === "group") return project.imported.length > 0;
    if (target === "references") return project.analyzed && Boolean(project.scenes?.length);
    if (target === "review") return project.confirmed_reference_count > 0 || project.export.status !== "none";
    if (target === "download") return project.export.status !== "none";
    return false;
  };

  const acceptAttr = formats.length ? formats.join(",") : ".jpg,.jpeg,.png,.tif,.tiff,.webp";

  return (
    <div className="page-shell">
      <header className="topbar">
        <button type="button" className="topbar-brand" onClick={onGoLanding}>
          <span className="topbar-wordmark">morph</span>
          <span className="topbar-sub">album studio</span>
        </button>
        <div className="topbar-actions">
          <button
            type="button"
            className="btn btn-ghost"
            onClick={handleNewAlbum}
            disabled={isJobRunning || Boolean(uploading) || Boolean(busyMessage)}
          >
            new album
          </button>
          <button type="button" className="btn btn-ghost" onClick={onGoLanding}>
            landing
          </button>
        </div>
      </header>

      <nav className="stepper" aria-label="album studio steps">
        {STEPS.map((s) => (
          <button
            key={s.id}
            type="button"
            className={`step-tab${step === s.id ? " active" : ""}`}
            disabled={!canVisitStep(s.id)}
            onClick={() => setStep(s.id)}
          >
            {s.label}
          </button>
        ))}
      </nav>

      <main className="container">
        {error ? <div className="alert alert-error">{error}</div> : null}
        {busyMessage ? <div className="alert">{busyMessage}</div> : null}

        {!project ? (
          <div className="progress-box">
            <div className="progress-head">
              <span className="progress-stage">preparing studio workspace</span>
            </div>
            <div className="progress-track">
              <div className="progress-fill indeterminate" />
            </div>
          </div>
        ) : null}

        {/* ---------------- STEP 1: IMPORT ---------------- */}
        {project && step === "import" ? (
          <section aria-label="import album">
            <div className="section-header">
              <div>
                <h1 className="section-title">import your album</h1>
                <p className="section-lead">
                  choose a folder or select individual photos from your computer. your original files stay intact in
                  this album&apos;s local project directory.
                </p>
              </div>
              {project.imported.length > 0 ? (
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={Boolean(uploading) || isJobRunning}
                  onClick={handleStartAnalyze}
                >
                  group album ({project.imported.length})
                </button>
              ) : null}
            </div>

            <div className="import-drop">
              <div style={{ fontSize: 16, fontWeight: 400 }}>
                {project.imported.length === 0
                  ? "start from an empty project by importing your photos"
                  : `${project.imported.length} ${project.imported.length === 1 ? "photo" : "photos"} imported — add more or continue to grouping`}
              </div>
              <div className="import-actions">
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={Boolean(uploading) || isJobRunning || isGrouped}
                  onClick={() => folderInputRef.current?.click()}
                >
                  choose album
                </button>
                <button
                  type="button"
                  className="btn btn-outline"
                  disabled={Boolean(uploading) || isJobRunning || isGrouped}
                  onClick={() => filesInputRef.current?.click()}
                >
                  select photos
                </button>
              </div>
              {isGrouped ? (
                <div style={{ fontSize: 12.5, color: "var(--muted)" }}>
                  this album is already grouped. start a new album to add more photos.
                </div>
              ) : null}
              <div style={{ fontSize: 12.5, color: "var(--subtle)" }}>
                supports jpeg, png, tiff, webp, heic, avif, and camera raw formats decoded by morph.
              </div>

              <input
                ref={folderInputRef}
                type="file"
                className="sr-only"
                multiple
                webkitdirectory=""
                disabled={isGrouped || isJobRunning}
                onChange={(e) => handleImportFiles(e.target.files)}
              />
              <input
                ref={filesInputRef}
                type="file"
                className="sr-only"
                multiple
                accept={acceptAttr}
                disabled={isGrouped || isJobRunning}
                onChange={(e) => handleImportFiles(e.target.files)}
              />
            </div>

            {uploading ? (
              <div style={{ marginTop: 18 }}>
                <JobProgressCard
                  job={{
                    state: "running",
                    kind: null,
                    stage: "importing",
                    stage_label: "importing photos",
                    i: uploading.done,
                    n: uploading.total,
                    photo: uploading.current,
                    indeterminate: false,
                  }}
                />
              </div>
            ) : null}

            {project.unreadable.length > 0 ? (
              <div className="alert alert-warn" role="alert">
                <div>
                  {project.unreadable.length} unreadable {project.unreadable.length === 1 ? "file" : "files"} skipped:
                </div>
                <ul className="unreadable-list">
                  {project.unreadable.map((u, idx) => (
                    <li key={`${u.filename}-${idx}`}>
                      <strong>{u.filename}</strong> — {u.reason}
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}

            {project.imported.length > 0 ? (
              <>
                <div className="thumb-grid">
                  {project.imported.map((ph) => (
                    <div key={ph.name} className="thumb-item">
                      <div className="thumb-frame">
                        <img
                          src={mediaUrl(project.id, "thumb", ph.name, mediaVersion)}
                          alt={ph.name}
                          loading="lazy"
                        />
                      </div>
                      <span className="thumb-label" title={ph.name}>
                        {ph.name}
                      </span>
                      <span className="thumb-sub">
                        {ph.width} × {ph.height}
                      </span>
                    </div>
                  ))}
                </div>

                <div className="footer-bar">
                  <span style={{ fontSize: 13.5, color: "var(--muted)" }}>
                    {project.imported.length} readable {project.imported.length === 1 ? "photo" : "photos"} ready
                  </span>
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={Boolean(uploading) || isJobRunning}
                    onClick={handleStartAnalyze}
                  >
                    group album
                  </button>
                </div>
              </>
            ) : null}
          </section>
        ) : null}

        {/* ---------------- STEP 2: GROUP ---------------- */}
        {project && step === "group" ? (
          <section aria-label="group album">
            <div className="section-header">
              <div>
                <h1 className="section-title">group by lighting and scene</h1>
                <p className="section-lead">
                  morph analyzes each photo locally and clusters similar lighting settings with a suggested
                  representative.
                </p>
              </div>
              {project.analyzed && !isJobRunning ? (
                <button type="button" className="btn btn-primary" onClick={() => setStep("references")}>
                  add references
                </button>
              ) : null}
            </div>

            {project.job.state === "running" && project.job.kind === "analyze" ? (
              <JobProgressCard job={project.job} />
            ) : null}

            {project.job.state === "error" && project.job.kind === "analyze" ? (
              <div className="alert alert-error">
                <div>analysis failed: {project.job.error || "unexpected error"}</div>
                <div style={{ marginTop: 12, display: "flex", gap: 10 }}>
                  <button type="button" className="btn btn-primary btn-sm" disabled={Boolean(uploading) || isJobRunning} onClick={handleStartAnalyze}>
                    retry analysis
                  </button>
                  <button type="button" className="btn btn-ghost btn-sm" onClick={() => setStep("import")}>
                    back to import
                  </button>
                </div>
              </div>
            ) : null}

            {!project.analyzed && project.job.state !== "running" ? (
              <div className="panel" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 16, flexWrap: "wrap" }}>
                <span style={{ color: "var(--muted)", fontSize: 14 }}>
                  {project.imported.length} imported {project.imported.length === 1 ? "photo" : "photos"} waiting for
                  analysis.
                </span>
                <button type="button" className="btn btn-primary" disabled={Boolean(uploading) || isJobRunning} onClick={handleStartAnalyze}>
                  start analysis
                </button>
              </div>
            ) : null}

            {project.analyzed && project.scenes && project.job.state !== "running" ? (
              <>
                <div className="stat-row" style={{ marginBottom: 18 }}>
                  <span>
                    <strong>{Object.keys(project.photos).length}</strong> photos analyzed
                  </span>
                  <span>
                    <strong>{project.scenes.length}</strong> {project.scenes.length === 1 ? "scene" : "scenes"} grouped
                  </span>
                </div>

                <div className="scene-list">
                  {project.scenes.map((sc) => (
                    <article key={sc.id} className="scene-card">
                      <div className="scene-card-head">
                        <div className="scene-heading">
                          <h3>{sc.id}</h3>
                          <span className="scene-status">
                            {sc.photos.length} {sc.photos.length === 1 ? "photo" : "photos"}
                          </span>
                          <span className="scene-status">suggested representative: {sc.representative}</span>
                        </div>
                      </div>

                      <div className="thumb-grid" style={{ marginTop: 0 }}>
                        {sc.photos.map((name) => (
                          <div key={name} className="thumb-item">
                            <div
                              className="thumb-frame"
                              style={name === sc.representative ? { borderColor: "#ffffff" } : undefined}
                            >
                              <img
                                src={mediaUrl(project.id, "thumb", name, mediaVersion)}
                                alt={name}
                                loading="lazy"
                              />
                            </div>
                            <span className="thumb-label" title={name}>
                              {name}
                            </span>
                            {name === sc.representative ? (
                              <span className="thumb-sub" style={{ color: "#ffffff" }}>
                                suggested representative
                              </span>
                            ) : null}
                          </div>
                        ))}
                      </div>
                    </article>
                  ))}
                </div>

                <div className="footer-bar">
                  <button type="button" className="btn btn-ghost" onClick={() => setStep("import")}>
                    back to import
                  </button>
                  <button type="button" className="btn btn-primary" onClick={() => setStep("references")}>
                    continue to references
                  </button>
                </div>
              </>
            ) : null}
          </section>
        ) : null}

        {/* ---------------- STEP 3: ADD REFERENCES ---------------- */}
        {project && step === "references" && project.scenes ? (
          <section aria-label="add references">
            <div className="section-header">
              <div>
                <h1 className="section-title">add reference edits</h1>
                <p className="section-lead">
                  we recommend a reference per distinct lighting setting, especially for very different scenes. only one
                  confirmed reference across the album is required — you can skip any scene or add multiple references.
                </p>
              </div>
              <button
                type="button"
                className="btn btn-primary"
                disabled={project.confirmed_reference_count < 1 || isJobRunning}
                onClick={handleStartApply}
              >
                apply to album ({project.confirmed_reference_count} confirmed)
              </button>
            </div>

            <div className="scene-list">
              {project.scenes.map((sc) => {
                const selectedPhoto = selectedByScene[sc.id] || sc.representative;
                const ref = project.references[selectedPhoto];
                const sceneRefs = sc.photos.map((p) => project.references[p]).filter(Boolean);
                const confirmedInScene = sceneRefs.filter((r) => r.confirmed);
                const isUploadingThis = refUploadingPhoto === selectedPhoto;
                const sceneError = refErrorByScene[sc.id];

                return (
                  <article key={sc.id} className="scene-card">
                    <div className="scene-card-head">
                      <div className="scene-heading">
                        <h3>{sc.id}</h3>
                        <span className="scene-status">
                          {sc.photos.length} {sc.photos.length === 1 ? "photo" : "photos"}
                        </span>
                        {!sc.skipped && confirmedInScene.length > 0 ? (
                          <span className="scene-status is-ok">
                            {confirmedInScene.length} confirmed{" "}
                            {confirmedInScene.length === 1 ? "reference" : "references"}
                          </span>
                        ) : (
                          <span className="scene-status is-muted">using edits from other scenes.</span>
                        )}
                      </div>

                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        onClick={() => handleToggleSkipScene(sc)}
                      >
                        {sc.skipped ? "include scene" : "skip scene"}
                      </button>
                    </div>

                    {sc.skipped ? (
                      <div style={{ fontSize: 13.5, color: "var(--muted)" }}>
                        scene skipped — using edits from other scenes.
                      </div>
                    ) : (
                      <>
                        <div>
                          <div style={{ fontSize: 12.5, color: "var(--muted)", marginBottom: 8 }}>
                            choose any original in this scene that you have already edited (suggested:{" "}
                            <span style={{ color: "#ffffff" }}>{sc.representative}</span>)
                          </div>
                          <div className="photo-picker-strip">
                            {sc.photos.map((name) => {
                              const pRef = project.references[name];
                              const isSelected = name === selectedPhoto;
                              return (
                                <button
                                  key={name}
                                  type="button"
                                  className={`picker-thumb${isSelected ? " selected" : ""}`}
                                  onClick={() => setSelectedByScene((prev) => ({ ...prev, [sc.id]: name }))}
                                >
                                  <div className="picker-thumb-img">
                                    <img
                                      src={mediaUrl(project.id, "thumb", name, mediaVersion)}
                                      alt={name}
                                      loading="lazy"
                                    />
                                  </div>
                                  <span className="picker-thumb-name" title={name}>
                                    {name}
                                  </span>
                                  <span className="picker-thumb-tag">
                                    {pRef?.confirmed
                                      ? "confirmed reference"
                                      : pRef
                                        ? "awaiting confirmation"
                                        : name === sc.representative
                                          ? "suggested"
                                          : "original"}
                                  </span>
                                </button>
                              );
                            })}
                          </div>
                        </div>

                        <div className="ref-editor">
                          <p className="ref-instruction">upload your edited version of this same photo.</p>

                          <div className="pair-grid">
                            <div className="photo-card">
                              <div className="photo-box">
                                <img
                                  src={mediaUrl(project.id, "orig", selectedPhoto, mediaVersion)}
                                  alt={`original ${selectedPhoto}`}
                                />
                              </div>
                              <div className="photo-meta">
                                <span>original</span>
                                <span className="photo-filename">{selectedPhoto}</span>
                              </div>
                            </div>

                            <div className="photo-card">
                              {ref ? (
                                <>
                                  <div className="photo-box">
                                    <img
                                      src={mediaUrl(project.id, "ref-target", selectedPhoto, mediaVersion)}
                                      alt={`your edit of ${selectedPhoto}`}
                                    />
                                  </div>
                                  <div className="photo-meta">
                                    <span>your edit</span>
                                    <span className="photo-filename">{ref.edit_filename}</span>
                                  </div>
                                </>
                              ) : (
                                <>
                                  <div className="ref-upload-placeholder">
                                    <span>
                                      {isUploadingThis
                                        ? "checking and fitting your edit..."
                                        : "no edited version uploaded yet"}
                                    </span>
                                    <button
                                      type="button"
                                      className="btn btn-outline btn-sm"
                                      disabled={Boolean(refUploadingPhoto)}
                                      onClick={() => refInputRefs.current[`${sc.id}:${selectedPhoto}`]?.click()}
                                    >
                                      {isUploadingThis ? "fitting..." : "upload edit"}
                                    </button>
                                  </div>
                                  <div className="photo-meta">
                                    <span>your edit</span>
                                    <span>same photo required</span>
                                  </div>
                                </>
                              )}
                            </div>
                          </div>

                          <input
                            ref={(el) => {
                              refInputRefs.current[`${sc.id}:${selectedPhoto}`] = el;
                            }}
                            type="file"
                            className="sr-only"
                            accept={acceptAttr}
                            onChange={(e) =>
                              handleUploadReference(sc.id, selectedPhoto, e.target.files?.[0] || null)
                            }
                          />

                          {sceneError ? (
                            <div className="alert alert-error" style={{ marginTop: 0 }}>
                              {sceneError}
                            </div>
                          ) : null}

                          {ref ? (
                            <div className="ref-actions">
                              {!ref.confirmed ? (
                                <button
                                  type="button"
                                  className="btn btn-primary btn-sm"
                                  onClick={() => handleConfirmReference(sc.id, selectedPhoto)}
                                >
                                  confirm pair
                                </button>
                              ) : (
                                <span style={{ fontSize: 13, color: "var(--ok)" }}>reference pair confirmed</span>
                              )}
                              <button
                                type="button"
                                className="btn btn-outline btn-sm"
                                disabled={Boolean(refUploadingPhoto)}
                                onClick={() => refInputRefs.current[`${sc.id}:${selectedPhoto}`]?.click()}
                              >
                                {isUploadingThis ? "fitting..." : "replace edit"}
                              </button>
                              <button
                                type="button"
                                className="btn btn-ghost btn-sm"
                                disabled={Boolean(refUploadingPhoto)}
                                onClick={() => handleRemoveReference(sc.id, selectedPhoto)}
                              >
                                remove
                              </button>
                            </div>
                          ) : null}
                        </div>
                      </>
                    )}
                  </article>
                );
              })}
            </div>

            <div className="footer-bar">
              <button type="button" className="btn btn-ghost" onClick={() => setStep("group")}>
                back to scenes
              </button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={project.confirmed_reference_count < 1 || isJobRunning}
                onClick={handleStartApply}
              >
                apply to album ({project.confirmed_reference_count} confirmed)
              </button>
            </div>
          </section>
        ) : null}

        {/* ---------------- STEP 4: APPLY AND REVIEW ---------------- */}
        {project && step === "review" ? (
          <section aria-label="apply and review">
            <div className="section-header">
              <div>
                <h1 className="section-title">apply and review</h1>
                <p className="section-lead">
                  compare original and edited photos across scenes. you can revise references and rerun anytime.
                </p>
              </div>
              {!isJobRunning ? (
                <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                  <button type="button" className="btn btn-outline btn-sm" onClick={() => setStep("references")}>
                    revise references
                  </button>
                  {project.export.zip_ready ? (
                    <button type="button" className="btn btn-primary btn-sm" onClick={() => setStep("download")}>
                      download zip
                    </button>
                  ) : null}
                  {project.export.zip_ready ? (
                    <a className="btn btn-outline btn-sm" href={presetsZipUrl(project.id)} download>
                      download all presets
                    </a>
                  ) : null}
                </div>
              ) : null}
            </div>

            {project.job.state === "running" && project.job.kind === "apply" ? (
              <JobProgressCard job={project.job} />
            ) : null}

            {project.job.state === "error" && project.job.kind === "apply" ? (
              <div className="alert alert-error">
                <div>apply failed: {project.job.error || "unexpected error"}</div>
                <div style={{ marginTop: 12, display: "flex", gap: 10, flexWrap: "wrap" }}>
                  <button type="button" className="btn btn-primary btn-sm" onClick={handleStartApply}>
                    retry apply
                  </button>
                  <button type="button" className="btn btn-ghost btn-sm" onClick={() => setStep("references")}>
                    revise references
                  </button>
                </div>
              </div>
            ) : null}

            {!isJobRunning && project.export.status === "partial" ? (
              <div className="alert alert-warn" style={{ marginBottom: 18 }}>
                partial export: {project.export.exported_count} of {project.export.total_count} photos exported.{" "}
                {project.export.failed.length} failed.
              </div>
            ) : null}

            {!isJobRunning && (project.export.status === "complete" || project.export.status === "partial") && project.scenes ? (
              <>
                <div className="filter-bar">
                  <div className="filter-pills" role="group" aria-label="scene filter">
                    <button
                      type="button"
                      className={`pill${sceneFilter === "all" ? " active" : ""}`}
                      onClick={() => setSceneFilter("all")}
                    >
                      all scenes ({Object.keys(project.photos).length})
                    </button>
                    {project.scenes.map((sc) => (
                      <button
                        key={sc.id}
                        type="button"
                        className={`pill${sceneFilter === sc.id ? " active" : ""}`}
                        onClick={() => setSceneFilter(sc.id)}
                      >
                        {sc.id} ({sc.photos.length})
                      </button>
                    ))}
                  </div>

                  <div className="filter-pills" role="group" aria-label="comparison view">
                    <button
                      type="button"
                      className={`pill${reviewMode === "side" ? " active" : ""}`}
                      onClick={() => setReviewMode("side")}
                    >
                      side by side
                    </button>
                    <button
                      type="button"
                      className={`pill${reviewMode === "original" ? " active" : ""}`}
                      onClick={() => setReviewMode("original")}
                    >
                      original
                    </button>
                    <button
                      type="button"
                      className={`pill${reviewMode === "edited" ? " active" : ""}`}
                      onClick={() => setReviewMode("edited")}
                    >
                      edited
                    </button>
                  </div>
                  <button
                    type="button"
                    className={`btn btn-outline btn-sm preset-toolbar-button${presetPanelOpen ? " active" : ""}`}
                    aria-pressed={presetPanelOpen}
                    onClick={() => setPresetPanelOpen((open) => !open)}
                  >
                    preset
                  </button>
                </div>

                <div className={`preset-layout${presetPanelOpen ? " preset-layout-open" : ""}`}>
                  <div className="preset-layout-main">
                {selectedReviewPhoto ? (
                  <div className="review-stage">
                    <div className="photo-meta">
                      <span className="photo-filename">{selectedReviewPhoto}</span>
                      <span>
                        {project.photos[selectedReviewPhoto]?.scene || ""}
                        {project.references[selectedReviewPhoto]?.confirmed ? " · reference" : " · propagated"}
                      </span>
                    </div>

                    {reviewMode === "side" ? (
                      <div className="pair-grid">
                        <div className="photo-card">
                          <div className="photo-box">
                            <img
                              src={mediaUrl(project.id, "orig", selectedReviewPhoto, mediaVersion)}
                              alt={`original ${selectedReviewPhoto}`}
                            />
                          </div>
                          <div className="photo-meta">
                            <span>original</span>
                          </div>
                        </div>
                        <div className="photo-card">
                          <div className="photo-box">
                            {hasEditedVersion(selectedReviewPhoto) ? (
                              <img
                                src={mediaUrl(project.id, "edited", selectedReviewPhoto, mediaVersion)}
                                alt={`edited ${selectedReviewPhoto}`}
                              />
                            ) : (
                              <div className="no-edited-version">
                                {isExportFailure(selectedReviewPhoto)
                                  ? "no edited version — this photo failed to export."
                                  : "no edited version yet."}
                              </div>
                            )}
                          </div>
                          <div className="photo-meta">
                            <span>edited</span>
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="photo-card">
                        <div className="photo-box" style={{ maxHeight: 560 }}>
                          {reviewMode === "original" || hasEditedVersion(selectedReviewPhoto) ? (
                            <img
                              src={mediaUrl(
                                project.id,
                                reviewMode === "original" ? "orig" : "edited",
                                selectedReviewPhoto,
                                mediaVersion
                              )}
                              alt={`${reviewMode} ${selectedReviewPhoto}`}
                            />
                            ) : (
                              <div className="no-edited-version">
                                {isExportFailure(selectedReviewPhoto)
                                  ? "no edited version — this photo failed to export."
                                  : "no edited version yet."}
                              </div>
                            )}
                        </div>
                        <div className="photo-meta">
                          <span>{reviewMode}</span>
                        </div>
                      </div>
                    )}
                  </div>
                ) : null}

                <div className="review-strip" aria-label="album thumbnail strip">
                  {reviewPhotos.map((name) => {
                    const isRef = Boolean(project.references[name]?.confirmed);
                    const isSelected = name === selectedReviewPhoto;
                    const hasEdited = hasEditedVersion(name);
                    const failed = isExportFailure(name);
                    return (
                      <button
                        key={name}
                        type="button"
                        className={`picker-thumb${isSelected ? " selected" : ""}${failed ? " failed-export" : ""}${!hasEdited && !failed ? " pending-export" : ""}`}
                        onClick={() => setSelectedReviewPhoto(name)}
                      >
                        <div className="picker-thumb-img">
                          {hasEdited ? (
                            <img
                              src={mediaUrl(project.id, "edited-thumb", name, mediaVersion)}
                              alt={name}
                              loading="lazy"
                            />
                          ) : (
                            <span className={failed ? "failed-export-placeholder" : "pending-export-placeholder"}>
                              {failed ? "failed" : "pending"}
                            </span>
                          )}
                        </div>
                        <span className="picker-thumb-name" title={name}>
                          {name}
                        </span>
                        <span className="picker-thumb-tag">
                          {hasEdited ? (isRef ? "reference" : "edited") : failed ? "failed" : "pending"}
                        </span>
                      </button>
                    );
                  })}
                </div>
                  </div>
                  {presetPanelOpen ? (
                    <PresetPanel
                      projectId={project.id}
                      selectedPhoto={selectedReviewPhoto}
                      sceneId={selectedReviewPhoto ? project.photos[selectedReviewPhoto]?.scene || null : null}
                      exportUpdatedAt={project.export.updated_at}
                      onClose={() => setPresetPanelOpen(false)}
                    />
                  ) : null}
                </div>

                <div className="footer-bar">
                  <button type="button" className="btn btn-outline" onClick={() => setStep("references")}>
                    revise references &amp; rerun
                  </button>
                  <button type="button" className="btn btn-primary" onClick={() => setStep("download")}>
                    continue to download
                  </button>
                </div>
              </>
            ) : null}
          </section>
        ) : null}

        {/* ---------------- STEP 5: DOWNLOAD ---------------- */}
        {project && step === "download" ? (
          <section aria-label="download album">
            <div className="section-header">
              <div>
                <h1 className="section-title">download edited album</h1>
                <p className="section-lead">
                  full-resolution edited images packaged in a zip archive with exif metadata and color profiles
                  preserved.
                </p>
              </div>
            </div>

            <div className="download-panel">
              {project.export.status === "complete" ? (
                <div className="alert alert-ok" style={{ marginTop: 0 }}>
                  export complete — all {project.export.exported_count} full-resolution{" "}
                  {project.export.exported_count === 1 ? "photo is" : "photos are"} ready to download.
                </div>
              ) : null}

              {project.export.status === "partial" ? (
                <div className="alert alert-warn" style={{ marginTop: 0 }}>
                  <div>
                    partial export — {project.export.exported_count} of {project.export.total_count} photos succeeded;{" "}
                    {project.export.failed.length} failed.
                  </div>
                  <ul className="unreadable-list">
                    {project.export.failed.map((f) => (
                      <li key={f.photo}>
                        <strong>{f.photo}</strong> — {f.error}
                      </li>
                    ))}
                  </ul>
                </div>
              ) : null}

              {project.export.status === "failed" || project.export.status === "none" ? (
                <div className="alert alert-error" style={{ marginTop: 0 }}>
                  {project.export.error || "no completed export is available yet."}
                </div>
              ) : null}

              <div className="stat-row">
                <span>
                  status: <strong>{project.export.status}</strong>
                </span>
                <span>
                  exported: <strong>{project.export.exported_count}</strong> / {project.export.total_count}
                </span>
                {project.export.zip_ready ? (
                  <span>
                    archive size: <strong>{formatBytes(project.export.zip_bytes)}</strong>
                  </span>
                ) : null}
              </div>

              <div style={{ display: "flex", gap: 12, flexWrap: "wrap", alignItems: "center" }}>
                {project.export.zip_ready ? (
                  <a className="btn btn-primary" href={exportZipUrl(project.id)} download>
                    {project.export.status === "partial" ? "download partial zip" : "download zip"}
                  </a>
                ) : null}
                <button type="button" className="btn btn-outline" onClick={() => setStep("review")}>
                  back to review
                </button>
                <button type="button" className="btn btn-ghost" onClick={() => setStep("references")}>
                  revise references &amp; rerun
                </button>
              </div>
            </div>
          </section>
        ) : null}
      </main>
    </div>
  );
}
