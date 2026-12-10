import { useCallback, useEffect, useState } from "react";
import { DemoView } from "./components/DemoView";
import { LandingView } from "./components/LandingView";
import { StudioView } from "./components/StudioView";
import { WorkflowView } from "./components/WorkflowView";

type Route =
  | { view: "landing" }
  | { view: "demo" }
  | { view: "workflow" }
  | { view: "studio"; projectId: string | null };

const LAST_PROJECT_KEY = "morph_active_project_id";

function parseHash(): Route {
  const hash = window.location.hash.replace(/^#/, "");
  if (hash === "/demo") return { view: "demo" };
  if (hash === "/workflow") return { view: "workflow" };
  if (hash === "/studio" || hash.startsWith("/studio/")) {
    const id = hash.startsWith("/studio/") ? decodeURIComponent(hash.slice("/studio/".length)) : null;
    if (id) return { view: "studio", projectId: id };
    const saved = window.localStorage.getItem(LAST_PROJECT_KEY);
    return { view: "studio", projectId: saved || null };
  }
  return { view: "landing" };
}

export function App() {
  const [route, setRoute] = useState<Route>(() => parseHash());

  useEffect(() => {
    const onHash = () => setRoute(parseHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const navigate = useCallback((next: Route) => {
    setRoute(next);
    if (next.view === "landing") {
      window.location.hash = "";
    } else if (next.view === "demo") {
      window.location.hash = "#/demo";
    } else if (next.view === "workflow") {
      window.location.hash = "#/workflow";
    } else {
      window.location.hash = next.projectId ? `#/studio/${encodeURIComponent(next.projectId)}` : "#/studio";
    }
  }, []);

  const handleOpenStudio = useCallback(() => {
    // Open studio starting from an empty project (fresh session)
    try {
      window.localStorage.removeItem(LAST_PROJECT_KEY);
    } catch {
      // ignore
    }
    navigate({ view: "studio", projectId: null });
  }, [navigate]);

  const handleProjectChange = useCallback((projectId: string) => {
    try {
      window.localStorage.setItem(LAST_PROJECT_KEY, projectId);
    } catch {
      // ignore
    }
    window.history.replaceState(null, "", `#/studio/${encodeURIComponent(projectId)}`);
    setRoute({ view: "studio", projectId });
  }, []);

  if (route.view === "demo") {
    return (
      <DemoView
        onBack={() => navigate({ view: "landing" })}
        onViewWorkflow={() => navigate({ view: "workflow" })}
        onOpenStudio={handleOpenStudio}
      />
    );
  }

  if (route.view === "workflow") {
    return (
      <WorkflowView
        onBack={() => navigate({ view: "landing" })}
        onOpenDemo={() => navigate({ view: "demo" })}
        onOpenStudio={handleOpenStudio}
      />
    );
  }

  if (route.view === "studio") {
    return (
      <StudioView
        projectId={route.projectId}
        onProjectChange={handleProjectChange}
        onGoLanding={() => navigate({ view: "landing" })}
      />
    );
  }

  return (
    <LandingView
      onOpenDemo={() => navigate({ view: "demo" })}
      onOpenStudio={handleOpenStudio}
      onViewWorkflow={() => navigate({ view: "workflow" })}
    />
  );
}
