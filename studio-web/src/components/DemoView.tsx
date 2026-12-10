import { useEffect, useMemo, useRef, useState } from "react";

type DemoStep = "album" | "scenes" | "reference" | "review";
type StyleId = "sunlit" | "coastal" | "soft-film";
type CompareMode = "split" | "side";

interface DemoStyle {
  id: StyleId;
  name: string;
  description: string;
  settings: Record<string, number>;
}

interface DemoScene {
  id: string;
  label: string;
  reference: string;
  photos: string[];
  totalInFullAlbum: number;
}

interface DemoPhoto {
  id: string;
  name: string;
  scene: string;
  isReference: boolean;
  source: string;
  thumb: string;
  styles: Record<StyleId, { result: string; thumb: string }>;
}

interface DemoManifest {
  hero: string;
  styles: DemoStyle[];
  reference: {
    id: string;
    source: string;
    styles: Record<StyleId, { target: string; result: string }>;
  };
  scenes: DemoScene[];
  photos: DemoPhoto[];
}

interface DemoViewProps {
  onBack: () => void;
  onViewWorkflow: () => void;
  onOpenStudio: () => void;
}

const SETTING_LABELS: Record<string, string> = {
  exposure: "exposure",
  contrast: "contrast",
  highlights: "highlights",
  shadows: "shadows",
  whites: "whites",
  blacks: "blacks",
  temp: "temperature",
  tint: "tint",
  vibrance: "vibrance",
  saturation: "saturation",
};

function formatSetting(key: string, value: number): string {
  const sign = value > 0 ? "+" : "";
  if (key === "exposure") return `${sign}${value.toFixed(2)} ev`;
  return `${sign}${Math.round(value * 100)}`;
}

function SplitCompare({
  beforeSrc,
  afterSrc,
  beforeLabel,
  afterLabel,
  alt,
}: {
  beforeSrc: string;
  afterSrc: string;
  beforeLabel: string;
  afterLabel: string;
  alt: string;
}) {
  const [split, setSplit] = useState(50);

  return (
    <div className="demo-split-wrap">
      <div className="demo-split-stage">
        <img className="demo-split-img" src={afterSrc} alt={`${alt} (${afterLabel})`} draggable={false} />
        <div
          className="demo-split-before"
          style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
        >
          <img className="demo-split-img" src={beforeSrc} alt={`${alt} (${beforeLabel})`} draggable={false} />
        </div>
        <div className="demo-split-line" style={{ left: `${split}%` }}>
          <div className="demo-split-knob" aria-hidden="true">
            ‹ ›
          </div>
        </div>
        <span className="demo-split-badge demo-split-badge-left">{beforeLabel}</span>
        <span className="demo-split-badge demo-split-badge-right">{afterLabel}</span>
        <input
          type="range"
          min={0}
          max={100}
          value={split}
          aria-label="before and after split position"
          className="demo-split-range"
          onChange={(e) => setSplit(Number(e.target.value))}
        />
      </div>
    </div>
  );
}

export function DemoView({ onBack, onViewWorkflow, onOpenStudio }: DemoViewProps) {
  const [manifest, setManifest] = useState<DemoManifest | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [step, setStep] = useState<DemoStep>("album");
  const [styleId, setStyleId] = useState<StyleId>("sunlit");
  const [sceneFilter, setSceneFilter] = useState<string>("all");
  const [selectedPhotoId, setSelectedPhotoId] = useState<string | null>(null);
  const [compareMode, setCompareMode] = useState<CompareMode>("split");
  const [showPreset, setShowPreset] = useState<boolean>(true);
  const filmstripRef = useRef<HTMLDivElement | null>(null);
  const filmBtnRefs = useRef<Map<string, HTMLButtonElement>>(new Map());

  useEffect(() => {
    let active = true;
    fetch("/demo-showcase/manifest.json")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<DemoManifest>;
      })
      .then((data) => {
        if (!active) return;
        setManifest(data);
        const firstPropagated = data.photos.find((p) => !p.isReference) || data.photos[0];
        setSelectedPhotoId(firstPropagated?.id ?? null);
      })
      .catch((err) => {
        if (active) setLoadError(err instanceof Error ? err.message : "failed to load demo data");
      });
    return () => {
      active = false;
    };
  }, []);

  const filteredPhotos = useMemo(() => {
    if (!manifest) return [];
    if (sceneFilter === "all") return manifest.photos;
    return manifest.photos.filter((p) => p.scene === sceneFilter);
  }, [manifest, sceneFilter]);

  const selectedPhoto = useMemo(() => {
    if (!manifest || filteredPhotos.length === 0) return null;
    return filteredPhotos.find((p) => p.id === selectedPhotoId) || filteredPhotos[0];
  }, [manifest, filteredPhotos, selectedPhotoId]);

  const activeStyle = useMemo(() => {
    return manifest?.styles.find((s) => s.id === styleId) || manifest?.styles[0] || null;
  }, [manifest, styleId]);

  const sceneById = useMemo(() => {
    const map = new Map<string, DemoScene>();
    manifest?.scenes.forEach((s) => map.set(s.id, s));
    return map;
  }, [manifest]);

  useEffect(() => {
    if (step !== "review" || filteredPhotos.length === 0 || !selectedPhoto) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const idx = filteredPhotos.findIndex((p) => p.id === selectedPhoto.id);
      const next =
        e.key === "ArrowRight"
          ? filteredPhotos[(idx + 1) % filteredPhotos.length]
          : filteredPhotos[(idx - 1 + filteredPhotos.length) % filteredPhotos.length];
      setSelectedPhotoId(next.id);
      if (filmstripRef.current && filmstripRef.current.contains(document.activeElement)) {
        filmBtnRefs.current.get(next.id)?.focus({ preventScroll: true });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [step, filteredPhotos, selectedPhoto]);

  const steps: { id: DemoStep; label: string }[] = [
    { id: "album", label: "1. album" },
    { id: "scenes", label: "2. scenes" },
    { id: "reference", label: "3. reference" },
    { id: "review", label: "4. review" },
  ];

  const settingEntries = useMemo(() => {
    if (!activeStyle) return [];
    return Object.entries(activeStyle.settings).filter(([, v]) => typeof v === "number" && Math.abs(v) >= 0.005);
  }, [activeStyle]);

  return (
    <div className="page-shell">
      <header className="topbar">
        <button type="button" className="topbar-brand" onClick={onBack}>
          <span className="topbar-wordmark">morph</span>
          <span className="topbar-sub">interactive demo · precomputed edits</span>
        </button>

        <nav className="demo-stepper" aria-label="demo steps">
          {steps.map((s) => (
            <button
              key={s.id}
              type="button"
              className={`pill${step === s.id ? " active" : ""}`}
              onClick={() => setStep(s.id)}
            >
              {s.label}
            </button>
          ))}
        </nav>

        <div className="topbar-actions">
          <button type="button" className="btn btn-ghost" onClick={onViewWorkflow}>
            workflow
          </button>
          <button type="button" className="btn btn-ghost" onClick={onOpenStudio}>
            local studio
          </button>
        </div>
      </header>

      <main className="container">
        {loadError && (
          <div className="panel" style={{ borderColor: "var(--danger-border)", color: "var(--danger)" }}>
            could not load precomputed demo data: {loadError}
          </div>
        )}

        {!manifest && !loadError && (
          <div className="panel" style={{ color: "var(--muted)" }}>
            loading precomputed album…
          </div>
        )}

        {manifest && step === "album" && (
          <>
            <div className="section-header">
              <div>
                <h1 className="section-title">pre-loaded shoot ({manifest.photos.length} photos).</h1>
                <p className="section-lead">
                  unedited originals from a real multi-location campus shoot. click group to see how morph clusters
                  them by lighting and location, or jump straight to review.
                </p>
              </div>
              <div style={{ display: "flex", gap: 10 }}>
                <button type="button" className="btn btn-outline" onClick={() => setStep("review")}>
                  jump to results
                </button>
                <button type="button" className="btn btn-primary" onClick={() => setStep("scenes")}>
                  group into {manifest.scenes.length} scenes →
                </button>
              </div>
            </div>

            <div className="demo-thumb-grid">
              {manifest.photos.map((photo) => (
                <button
                  key={photo.id}
                  type="button"
                  className="photo-card demo-card-btn"
                  onClick={() => {
                    setSceneFilter("all");
                    setSelectedPhotoId(photo.id);
                    setStep("review");
                  }}
                >
                  <div className="photo-box demo-thumb-box">
                    <img src={photo.thumb} alt={photo.name} loading="lazy" />
                  </div>
                  <div className="photo-meta">
                    <span className="photo-filename">{photo.name}</span>
                    <span>original</span>
                  </div>
                </button>
              ))}
            </div>
          </>
        )}

        {manifest && step === "scenes" && (
          <>
            <div className="section-header">
              <div>
                <h1 className="section-title">grouped into {manifest.scenes.length} lighting scenes.</h1>
                <p className="section-lead">
                  morph groups photos that share lighting and environment so one reference edit adapts cleanly across
                  the whole shoot.
                </p>
              </div>
              <button type="button" className="btn btn-primary" onClick={() => setStep("reference")}>
                choose reference edit →
              </button>
            </div>

            <div className="demo-scenes-list">
              {manifest.scenes.map((sc, idx) => {
                const scPhotos = manifest.photos.filter((p) => p.scene === sc.id);
                return (
                  <section key={sc.id} className="panel demo-scene-panel">
                    <div className="demo-scene-head">
                      <div>
                        <span className="demo-mono-tag">scene 0{idx + 1}</span>
                        <h2 className="demo-scene-title">{sc.label}</h2>
                      </div>
                      <span className="demo-mono-tag">
                        {scPhotos.length} shown · {sc.totalInFullAlbum} in full album
                      </span>
                    </div>
                    <div className="demo-scene-strip">
                      {scPhotos.map((p) => (
                        <button
                          key={p.id}
                          type="button"
                          className="photo-card demo-card-btn"
                          onClick={() => {
                            setSceneFilter(sc.id);
                            setSelectedPhotoId(p.id);
                            setStep("review");
                          }}
                        >
                          <div className="photo-box demo-thumb-box">
                            <img src={p.thumb} alt={p.name} loading="lazy" />
                          </div>
                          <div className="photo-meta">
                            <span className="photo-filename">{p.name}</span>
                            {p.isReference && <span className="demo-ref-pill">reference</span>}
                          </div>
                        </button>
                      ))}
                    </div>
                  </section>
                );
              })}
            </div>
          </>
        )}

        {manifest && step === "reference" && activeStyle && (
          <>
            <div className="section-header">
              <div>
                <h1 className="section-title">pick a reference edit.</h1>
                <p className="section-lead">
                  choose one of three precomputed reference looks on {manifest.reference.id}.jpg. morph fits the
                  exact tone, color, and local adjustments before propagating across every scene.
                </p>
              </div>
              <button type="button" className="btn btn-primary" onClick={() => setStep("review")}>
                apply across all {manifest.photos.length} photos →
              </button>
            </div>

            <div className="demo-style-cards">
              {manifest.styles.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className={`demo-style-card${styleId === s.id ? " active" : ""}`}
                  onClick={() => setStyleId(s.id)}
                >
                  <div className="demo-style-name">{s.name}</div>
                  <div className="demo-style-desc">{s.description}</div>
                </button>
              ))}
            </div>

            <div className="demo-ref-layout">
              <div className="panel" style={{ padding: 16 }}>
                <SplitCompare
                  beforeSrc={manifest.reference.source}
                  afterSrc={manifest.reference.styles[styleId].target}
                  beforeLabel="original"
                  afterLabel={`reference · ${activeStyle.name}`}
                  alt={manifest.reference.id}
                />
                <div className="photo-meta" style={{ marginTop: 12 }}>
                  <span>drag slider to compare original vs photographer reference edit</span>
                  <span className="photo-filename">{manifest.reference.id}.jpg</span>
                </div>
              </div>

              <aside className="panel demo-preset-panel">
                <div className="demo-mono-tag">extracted look parameters</div>
                <h3 className="demo-preset-title">{activeStyle.name}</h3>
                <p className="demo-style-desc" style={{ marginBottom: 16 }}>
                  {activeStyle.description}
                </p>
                <dl className="demo-preset-list">
                  {settingEntries.map(([k, v]) => (
                    <div key={k} className="demo-preset-row">
                      <dt>{SETTING_LABELS[k] || k}</dt>
                      <dd>{formatSetting(k, v)}</dd>
                    </div>
                  ))}
                </dl>
              </aside>
            </div>
          </>
        )}

        {manifest && step === "review" && activeStyle && selectedPhoto && (
          <>
            <div className="section-header" style={{ marginBottom: 16 }}>
              <div>
                <h1 className="section-title">propagated album review.</h1>
                <p className="section-lead">
                  switch styles or scenes instantaneously — every photo below was precomputed by morph from the
                  single reference look.
                </p>
              </div>
              <div className="filter-pills">
                {manifest.styles.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    className={`pill${styleId === s.id ? " active" : ""}`}
                    onClick={() => setStyleId(s.id)}
                  >
                    {s.name}
                  </button>
                ))}
              </div>
            </div>

            <div className="demo-review-controls">
              <div className="filter-pills">
                <button
                  type="button"
                  className={`pill${sceneFilter === "all" ? " active" : ""}`}
                  onClick={() => setSceneFilter("all")}
                >
                  all scenes ({manifest.photos.length})
                </button>
                {manifest.scenes.map((sc) => (
                  <button
                    key={sc.id}
                    type="button"
                    className={`pill${sceneFilter === sc.id ? " active" : ""}`}
                    onClick={() => setSceneFilter(sc.id)}
                  >
                    {sc.label} ({sc.photos.length})
                  </button>
                ))}
              </div>

              <div className="filter-pills">
                <button
                  type="button"
                  className={`pill${compareMode === "split" ? " active" : ""}`}
                  onClick={() => setCompareMode("split")}
                >
                  split slider
                </button>
                <button
                  type="button"
                  className={`pill${compareMode === "side" ? " active" : ""}`}
                  onClick={() => setCompareMode("side")}
                >
                  side by side
                </button>
                <button
                  type="button"
                  className={`pill${showPreset ? " active" : ""}`}
                  onClick={() => setShowPreset((v) => !v)}
                >
                  preset
                </button>
              </div>
            </div>

            <div className={showPreset ? "demo-ref-layout" : ""}>
              <div className="panel" style={{ padding: 16 }}>
                {compareMode === "split" ? (
                  <SplitCompare
                    beforeSrc={selectedPhoto.source}
                    afterSrc={selectedPhoto.styles[styleId].result}
                    beforeLabel="original"
                    afterLabel={`morph · ${activeStyle.name}`}
                    alt={selectedPhoto.name}
                  />
                ) : (
                  <div className="pair-grid">
                    <div className="photo-card">
                      <div className="photo-box">
                        <img src={selectedPhoto.source} alt={`original ${selectedPhoto.name}`} />
                      </div>
                      <div className="photo-meta">
                        <span>original</span>
                        <span className="photo-filename">{selectedPhoto.name}</span>
                      </div>
                    </div>
                    <div className="photo-card">
                      <div className="photo-box">
                        <img
                          src={selectedPhoto.styles[styleId].result}
                          alt={`edited ${selectedPhoto.name}`}
                        />
                      </div>
                      <div className="photo-meta">
                        <span>morph · {activeStyle.name}</span>
                        <span className="photo-filename">{selectedPhoto.name}</span>
                      </div>
                    </div>
                  </div>
                )}

                <div className="photo-meta" style={{ marginTop: 12 }}>
                  <span>
                    {sceneById.get(selectedPhoto.scene)?.label || selectedPhoto.scene}
                    {selectedPhoto.isReference ? " · reference photo" : " · propagated photo"}
                  </span>
                  <span className="photo-filename">
                    {selectedPhoto.name} ({filteredPhotos.findIndex((p) => p.id === selectedPhoto.id) + 1}/
                    {filteredPhotos.length})
                  </span>
                </div>
              </div>

              {showPreset && (
                <aside className="panel demo-preset-panel">
                  <div className="demo-mono-tag">applied look</div>
                  <h3 className="demo-preset-title">{activeStyle.name}</h3>
                  <p className="demo-style-desc" style={{ marginBottom: 16 }}>
                    {activeStyle.description}
                  </p>
                  <dl className="demo-preset-list">
                    {settingEntries.map(([k, v]) => (
                      <div key={k} className="demo-preset-row">
                        <dt>{SETTING_LABELS[k] || k}</dt>
                        <dd>{formatSetting(k, v)}</dd>
                      </div>
                    ))}
                  </dl>
                  <div className="demo-preset-note">
                    precomputed by morph from 1 reference edit ({manifest.reference.id}.jpg) and applied across all 5
                    scenes.
                  </div>
                </aside>
              )}
            </div>

            <div ref={filmstripRef} className="demo-filmstrip" role="listbox" aria-label="album photos">
              {filteredPhotos.map((p) => {
                const active = p.id === selectedPhoto.id;
                return (
                  <button
                    key={p.id}
                    ref={(el) => {
                      if (el) filmBtnRefs.current.set(p.id, el);
                      else filmBtnRefs.current.delete(p.id);
                    }}
                    type="button"
                    role="option"
                    aria-selected={active}
                    className={`demo-film-item${active ? " active" : ""}`}
                    onClick={() => setSelectedPhotoId(p.id)}
                  >
                    <img src={p.styles[styleId].thumb} alt={p.name} loading="lazy" />
                    <span className="demo-film-name">{p.name}</span>
                  </button>
                );
              })}
            </div>
          </>
        )}
      </main>
    </div>
  );
}
