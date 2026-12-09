import { useCallback, useEffect, useState } from "react";
import { ParticleButterfly } from "./ParticleButterfly";

const SEEN_KEY = "morph_landing_seen";

interface LandingViewProps {
  onOpenStudio: () => void;
  onViewWorkflow: () => void;
}

export function LandingView({ onOpenStudio, onViewWorkflow }: LandingViewProps) {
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
    // Allow click or keyboard skip during the ~1.2s intro
    const onSkip = () => finishIntro();
    window.addEventListener("pointerdown", onSkip, { once: true });
    window.addEventListener("keydown", onSkip, { once: true });
    // Reveal wordmark & actions right after butterfly settles (~1.2s total sequence)
    const timer = window.setTimeout(finishIntro, 1180);
    return () => {
      window.removeEventListener("pointerdown", onSkip);
      window.removeEventListener("keydown", onSkip);
      window.clearTimeout(timer);
    };
  }, [shouldAnimate, finishIntro]);

  return (
    <main className="landing">
      <div className="landing-grid">
        <section className={`landing-left${revealed ? "" : " is-hidden"}`} aria-label="morph introduction">
          <h1 className="landing-wordmark">morph</h1>
          <p className="landing-tagline">your edit, across the album.</p>
          <div className="landing-actions">
            <button type="button" className="btn btn-primary" onClick={onOpenStudio}>
              open studio
            </button>
            <button type="button" className="btn btn-outline" onClick={onViewWorkflow}>
              view workflow
            </button>
          </div>
        </section>

        <section className="landing-right" aria-label="morph preview">
          <ParticleButterfly animate={shouldAnimate} onSettled={finishIntro} />

          <div className={`landing-compare${revealed ? "" : " is-hidden"}`}>
            <div className="compare-tile">
              <div className="compare-frame">
                <img src="/examples/target-original.jpg" alt="original photograph before morph edit" />
              </div>
              <span className="compare-caption">original</span>
            </div>
            <div className="compare-tile">
              <div className="compare-frame">
                <img src="/examples/target-edited.jpg" alt="edited photograph rendered by morph" />
              </div>
              <span className="compare-caption">edited</span>
            </div>
          </div>
        </section>
      </div>
    </main>
  );
}
