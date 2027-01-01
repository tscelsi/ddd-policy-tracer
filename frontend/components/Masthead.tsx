"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { cn } from "@/lib/utils";
import { ThemeToggle } from "@/components/ThemeToggle";

const sections = [
  { href: "/", label: "Front page", match: (path: string) => path === "/" },
  { href: "/sittings", label: "Latest sitting", match: (path: string) => path.startsWith("/sittings") },
  { href: "/speeches", label: "Speeches", match: (path: string) => path.startsWith("/speeches") },
  { href: "/claims", label: "Claims", match: (path: string) => path.startsWith("/claims") },
  { href: "/members", label: "Members", match: (path: string) => path.startsWith("/members") },
  { href: "/bills/summary", label: "Bills", match: (path: string) => path.startsWith("/bills") },
  { href: "/divisions", label: "Divisions", match: (path: string) => path.startsWith("/divisions") },
  { href: "/ask", label: "Ask", match: (path: string) => path.startsWith("/ask") },
];

/** Today's date as the reader's edition line, filled in after hydration. */
function EditionDate() {
  const [today, setToday] = useState("");
  useEffect(() => {
    setToday(
      new Date().toLocaleDateString("en-AU", {
        weekday: "long",
        day: "numeric",
        month: "long",
        year: "numeric",
      }),
    );
  }, []);
  return <span>{today}</span>;
}

/** Newspaper-style nameplate and section navigation shared by every page. */
export function Masthead() {
  const pathname = usePathname() ?? "/";

  return (
    <header className="mx-auto w-[min(100%-2rem,1180px)] pt-3">
      <div className="label-caps flex items-center justify-between gap-4 border-b border-border pb-2">
        <EditionDate />
        <div className="flex items-center gap-4">
          <span className="hidden md:inline">The Australian parliamentary record</span>
          <ThemeToggle />
        </div>
      </div>
      <div className="py-5 text-center sm:py-7">
        <Link
          className="font-display text-[clamp(2.4rem,7vw,4.6rem)] leading-none font-semibold tracking-[-0.03em] hover:no-underline"
          href="/"
        >
          Hansard Insights
        </Link>
        <p className="mt-2 font-serif text-sm text-muted-foreground italic sm:text-base">
          Speeches, members and bills, read from the floor of Parliament
        </p>
      </div>
      <div className="rule-double" />
      <nav
        aria-label="Main navigation"
        className="flex justify-start gap-x-1 overflow-x-auto border-b border-rule font-sans whitespace-nowrap sm:justify-center text-[12px] font-semibold tracking-[0.1em] uppercase"
      >
        {sections.map((section) => {
          const active = section.match(pathname);
          return (
            <Link
              aria-current={active ? "page" : undefined}
              className={cn(
                "px-2.5 py-2.5 transition-colors hover:text-kicker sm:px-5",
                active && "text-kicker underline decoration-2 underline-offset-[10px]",
              )}
              href={section.href}
              key={section.href}
            >
              {section.label}
            </Link>
          );
        })}
      </nav>
    </header>
  );
}
