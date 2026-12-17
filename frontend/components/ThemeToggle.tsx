"use client";

import { useEffect, useState } from "react";
import {
  THEME_STORAGE_KEY,
  parsePreference,
  resolveTheme,
  type ThemePreference,
} from "@/lib/theme";
import { cn } from "@/lib/utils";

const options: { value: ThemePreference; label: string; title: string }[] = [
  { value: "system", label: "Auto", title: "Follow your system setting" },
  { value: "light", label: "Day", title: "Day edition: light newsprint" },
  { value: "dark", label: "Night", title: "Night edition: dark newsprint" },
];

const darkQuery = "(prefers-color-scheme: dark)";

function applyTheme(preference: ThemePreference) {
  const dark = resolveTheme(preference, window.matchMedia(darkQuery).matches) === "dark";
  const root = document.documentElement;
  root.classList.toggle("dark", dark);
  root.style.colorScheme = dark ? "dark" : "light";
}

/** Auto / Day / Night switch set in the masthead's edition line. */
export function ThemeToggle() {
  // Null until hydrated, so the server render never claims a choice.
  const [preference, setPreference] = useState<ThemePreference | null>(null);

  useEffect(() => {
    let stored: string | null = null;
    try {
      stored = localStorage.getItem(THEME_STORAGE_KEY);
    } catch {
      // Storage can be blocked; fall back to the system setting.
    }
    setPreference(parsePreference(stored));
  }, []);

  useEffect(() => {
    if (preference !== "system") return;
    const media = window.matchMedia(darkQuery);
    const follow = () => applyTheme("system");
    media.addEventListener("change", follow);
    return () => media.removeEventListener("change", follow);
  }, [preference]);

  function choose(next: ThemePreference) {
    setPreference(next);
    try {
      if (next === "system") localStorage.removeItem(THEME_STORAGE_KEY);
      else localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch {
      // Not persisted, but still applied for this page view.
    }
    applyTheme(next);
  }

  return (
    <div aria-label="Colour theme" className="flex items-center gap-0.5" role="radiogroup">
      {options.map((option, index) => {
        const selected = preference === option.value;
        return (
          <span className="flex items-center" key={option.value}>
            {index > 0 && <span aria-hidden className="px-1 text-border">/</span>}
            <button
              aria-checked={selected}
              className={cn(
                "cursor-pointer uppercase transition-colors hover:text-foreground focus-visible:text-foreground focus-visible:outline-none focus-visible:underline",
                selected && "text-kicker hover:text-kicker underline decoration-1 underline-offset-4",
              )}
              onClick={() => choose(option.value)}
              role="radio"
              title={option.title}
              type="button"
            >
              {option.label}
            </button>
          </span>
        );
      })}
    </div>
  );
}
