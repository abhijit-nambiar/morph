import { useCallback, useEffect, useState } from "react";
import { ParticleButterfly } from "./ParticleButterfly";

const SEEN_KEY = "morph_landing_seen";

interface LandingViewProps {
  onOpenDemo: () => void;
  onOpenStudio: () => void;
  onViewWorkflow: () => void;
}

export function LandingView({ onOpenDemo, onOpenStudio, onViewWorkflow }: LandingViewProps) {
  const [shouldAnimate, setShouldAnimate] = useState<boolean>(() => {
    if (typeof window === "undefined") return false;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const seen = window.localStorage.getItem(SEEN_KEY) === "1";
    return !reduced && !seen;
  });

  const [revealed, setRevealed] = useState<boolean>(() => !shouldAnimate);

  const finishIntro = useCallback(() => {
    setShouldAnimate(false);
    setRevealed(true);
    try {
      window.localStorage.setItem(SEEN_KEY, "1");
    } catch {
      // ignore storage errors
    }
  }, []);

  useEffect(() => {
    if (!shouldAnimate) return;
    const onSkip = () => finishIntro();
    window.addEventListener("pointerdown", onSkip, { once: true });
    window.addEventListener("keydown", onSkip, { once: true });
    const timer = window.setTimeout(finishIntro, 1180);
    return () => {
      window.removeEventListener("pointerdown", onSkip);
      window.removeEventListener("keydown", onSkip);
      window.clearTimeout(timer);
    };
  }, [shouldAnimate, finishIntro]);

  const hidden = revealed ? "" : " is-hidden";

  return (
    <main className="landing">
      <div className="landing-overlay">
        <ParticleButterfly animate={shouldAnimate} onSettled={finishIntro} />
      </div>

      <header className={`landing-top${hidden}`}>
        <div className="landing-brand">
          <span className="landing-brand-mark">morph</span>
          <span className="landing-mono">scene grouping · reference fitting · full-resolution export</span>
        </div>
        <div className="landing-mono landing-mono-right">
          local album studio
          <br />
          one edit, matched across every scene.
        </div>
      </header>

      <section className={`landing-center${hidden}`} aria-label="morph introduction">
        <h1 className="landing-wordmark">morph.</h1>
        <p className="landing-tagline">your edit, across the album.</p>
        <div className="landing-actions">
          <button type="button" className="landing-btn landing-btn-primary" onClick={onOpenDemo}>
            try interactive demo
          </button>
          <button type="button" className="landing-btn landing-btn-outline" onClick={onViewWorkflow}>
            view workflow
          </button>
          <button type="button" className="landing-btn landing-btn-outline" onClick={onOpenStudio}>
            local studio
          </button>
        </div>
      </section>

      <footer className={`landing-bottom${hidden}`}>
        <ul className="landing-steps">
          <li>import the album.</li>
          <li>add the photos you already edited.</li>
          <li>download the rest, matched.</li>
        </ul>
        <div className="landing-mono landing-mono-right">
          runs on your machine
          <br />
          real morph engine
          <br />
          originals never modified
        </div>
      </footer>
    </main>
  );
}
