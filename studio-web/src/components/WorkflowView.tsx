import { useEffect, useState } from "react";
import type { WorkflowExampleMeta } from "../types";

interface WorkflowViewProps {
  onBack: () => void;
  onOpenDemo: () => void;
  onOpenStudio: () => void;
}

export function WorkflowView({ onBack, onOpenDemo, onOpenStudio }: WorkflowViewProps) {
  const [meta, setMeta] = useState<WorkflowExampleMeta | null>(null);
  const [compareMode, setCompareMode] = useState<"side" | "original" | "edited">("side");

  useEffect(() => {
    fetch("/examples/example.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setMeta(d);
      })
      .catch(() => {});
  }, []);

  const refName = meta?.reference.photo || "DSC_0906-4.jpg";
  const targetName = meta?.propagated.photo || "DSC_0901-1.jpg";

  return (
    <div className="page-shell">
      <header className="topbar">
        <button type="button" className="topbar-brand" onClick={onBack}>
          <span className="topbar-wordmark">morph</span>
          <span className="topbar-sub">workflow example</span>
        </button>
        <div className="topbar-actions">
          <button type="button" className="btn btn-ghost" onClick={onBack}>
            back
          </button>
          <button type="button" className="btn btn-primary btn-sm" onClick={onOpenDemo}>
            try interactive demo
          </button>
          <button type="button" className="btn btn-ghost" onClick={onOpenStudio}>
            local studio
          </button>
        </div>
      </header>

      <main className="container">
        <div className="section-header">
          <div>
            <h1 className="section-title">one edit, carried across the album.</h1>
            <p className="section-lead">
              morph learns your color and tone adjustments from a single reference pair and applies that look
              consistently to every other photo without altering geometry or structure.
            </p>
          </div>
        </div>

        <section className="panel">
          <div className="section-header" style={{ marginBottom: 16 }}>
            <div>
              <h2 style={{ margin: 0, fontSize: 18, fontWeight: 500 }}>1. reference pair</h2>
              <p className="section-lead" style={{ fontSize: 13.5 }}>
                original photo paired with your edited version ({refName}).
              </p>
            </div>
          </div>
          <div className="pair-grid">
            <div className="photo-card">
              <div className="photo-box">
                <img src="/examples/ref-original.jpg" alt={`original ${refName}`} />
              </div>
              <div className="photo-meta">
                <span>original</span>
                <span className="photo-filename">{refName}</span>
              </div>
            </div>
            <div className="photo-card">
              <div className="photo-box">
                <img src="/examples/ref-edited.jpg" alt={`your edit of ${refName}`} />
              </div>
              <div className="photo-meta">
                <span>your edit</span>
                <span className="photo-filename">{refName}</span>
              </div>
            </div>
          </div>
        </section>

        <section className="panel">
          <div className="section-header" style={{ marginBottom: 16 }}>
            <div>
              <h2 style={{ margin: 0, fontSize: 18, fontWeight: 500 }}>2. propagated to another photo</h2>
              <p className="section-lead" style={{ fontSize: 13.5 }}>
                a different photo from the album ({targetName}) rendered automatically by morph from the reference above.
              </p>
            </div>
            <div className="filter-pills">
              <button
                type="button"
                className={`pill${compareMode === "side" ? " active" : ""}`}
                onClick={() => setCompareMode("side")}
              >
                side by side
              </button>
              <button
                type="button"
                className={`pill${compareMode === "original" ? " active" : ""}`}
                onClick={() => setCompareMode("original")}
              >
                original
              </button>
              <button
                type="button"
                className={`pill${compareMode === "edited" ? " active" : ""}`}
                onClick={() => setCompareMode("edited")}
              >
                edited
              </button>
            </div>
          </div>

          {compareMode === "side" ? (
            <div className="pair-grid">
              <div className="photo-card">
                <div className="photo-box">
                  <img src="/examples/target-original.jpg" alt={`original ${targetName}`} />
                </div>
                <div className="photo-meta">
                  <span>original</span>
                  <span className="photo-filename">{targetName}</span>
                </div>
              </div>
              <div className="photo-card">
                <div className="photo-box">
                  <img src="/examples/target-edited.jpg" alt={`morph edited ${targetName}`} />
                </div>
                <div className="photo-meta">
                  <span>morph edited</span>
                  <span className="photo-filename">{targetName}</span>
                </div>
              </div>
            </div>
          ) : (
            <div className="photo-card">
              <div className="photo-box" style={{ maxHeight: 540 }}>
                <img
                  src={compareMode === "original" ? "/examples/target-original.jpg" : "/examples/target-edited.jpg"}
                  alt={`${compareMode} ${targetName}`}
                />
              </div>
              <div className="photo-meta">
                <span>{compareMode === "original" ? "original" : "morph edited"}</span>
                <span className="photo-filename">{targetName}</span>
              </div>
            </div>
          )}
        </section>

        <section className="workflow-steps" aria-label="studio steps">
          <div className="workflow-step-card">
            <h3>1. import</h3>
            <p>choose a folder or select photos directly from your computer. originals stay untouched.</p>
          </div>
          <div className="workflow-step-card">
            <h3>2. group</h3>
            <p>morph analyzes lighting and scenes locally and suggests a representative for each group.</p>
          </div>
          <div className="workflow-step-card">
            <h3>3. add references</h3>
            <p>upload your edited version for one or more photos. skip any scenes you want.</p>
          </div>
          <div className="workflow-step-card">
            <h3>4. apply and review</h3>
            <p>compare originals and edited renders across scenes, revise references, and rerun anytime.</p>
          </div>
          <div className="workflow-step-card">
            <h3>5. download</h3>
            <p>download full-resolution edited images in a zip archive with metadata and color preserved.</p>
          </div>
        </section>

        <div className="footer-bar">
          <button type="button" className="btn btn-ghost" onClick={onBack}>
            back to landing
          </button>
          <button type="button" className="btn btn-primary" onClick={onOpenStudio}>
            open studio
          </button>
        </div>
      </main>
    </div>
  );
}
