import { useEffect, useState } from "react";
import Home from "./Home.jsx";
import ForecastTab from "./ForecastTab.jsx";
import AgentTab from "./AgentTab.jsx";
import About from "./About.jsx";

const PAGES = [
  { id: "home", label: "Home" },
  { id: "forecast", label: "Forecast" },
  { id: "agent", label: "Data agent" },
  { id: "about", label: "How it works" },
];

// The page lives in the URL hash (#/forecast), so refresh and the back button keep your place.
const pageFromHash = () => {
  const id = window.location.hash.replace(/^#\/?/, "").split("?")[0]; // e.g. #/agent?job=abc
  return PAGES.some((p) => p.id === id) ? id : "home";
};

export default function App() {
  const [page, setPage] = useState(pageFromHash);

  useEffect(() => {
    const onHash = () => { setPage(pageFromHash()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const go = (id) => { window.location.hash = `/${id}`; };

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="#/home">
            <svg width="28" height="28" viewBox="0 0 32 32" aria-hidden="true">
              <circle cx="16" cy="13" r="2.4" fill="currentColor" />
              <path d="M16 13 L16 2.5 Q19 7 16 13 Z M16 13 L25.5 18.5 Q20 19.5 16 13 Z M16 13 L6.5 18.5 Q9 13.5 16 13 Z" fill="currentColor" />
              <path d="M15 15 L14 30 H18 L17 15 Z" fill="currentColor" />
            </svg>
            <span>Energy Forecast Agent</span>
          </a>
          <nav className="nav" aria-label="Pages">
            {PAGES.map((p) => (
              <a key={p.id} href={`#/${p.id}`} aria-current={page === p.id ? "page" : undefined}>{p.label}</a>
            ))}
          </nav>
        </div>
      </header>

      <main className="container">
        {page === "home" && <Home go={go} />}
        {/* The two tools stay mounted, so a running agent job keeps polling while you browse. */}
        <div hidden={page !== "forecast"}><ForecastTab /></div>
        <div hidden={page !== "agent"}><AgentTab /></div>
        {page === "about" && <About />}
      </main>

      <footer className="footer">
        <div className="container">
          <span>Final-year project · Sarah Thomas · B.Tech, Electronics and Computer Engineering</span>
          <span>
            Data: <a href="https://open-power-system-data.org/" target="_blank" rel="noreferrer">Open Power System Data</a>,{" "}
            <a href="https://open-meteo.com/" target="_blank" rel="noreferrer">Open-Meteo</a> (ERA5).
            Historical data, for research and learning; not a trading strategy.
          </span>
        </div>
      </footer>
    </>
  );
}
