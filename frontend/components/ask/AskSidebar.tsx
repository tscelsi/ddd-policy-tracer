"use client";

import Link from "next/link";
import { Button } from "@/components/ui/button";
import { ConversationView } from "./ConversationView";
import { useConversation } from "./ConversationProvider";

/** A collapsible Ask panel beside every browse page. */
export function AskSidebar() {
  const { sidebarOpen, setSidebarOpen, offeredPage } = useConversation();

  if (!sidebarOpen) {
    return (
      <Button
        aria-expanded={false}
        className="fixed right-5 bottom-5 z-10 h-auto px-4 py-2.5 font-sans tracking-[0.08em] uppercase shadow-[4px_4px_0_var(--kicker)]"
        onClick={() => setSidebarOpen(true)}
        type="button"
      >
        Ask{offeredPage ? " about this page" : ""}
      </Button>
    );
  }

  return (
    <aside
      aria-label="Ask about parliament"
      className="ask-sidebar fixed top-0 right-0 z-20 flex h-screen w-[min(100vw,420px)] flex-col border-l-2 border-rule bg-background min-[901px]:w-[400px]"
    >
      <div className="flex items-center justify-between border-b border-rule px-4 py-3">
        <div>
          <p className="kicker">Inquiry desk</p>
          <strong className="font-display text-xl font-semibold">Ask the record</strong>
        </div>
        <div className="flex gap-1">
          <Button asChild className="font-sans text-xs" size="sm" variant="ghost">
            <Link href="/ask">Full view</Link>
          </Button>
          <Button
            aria-expanded
            aria-label="Collapse the Ask panel"
            className="font-sans text-xs"
            onClick={() => setSidebarOpen(false)}
            size="sm"
            type="button"
            variant="outline"
          >
            Collapse
          </Button>
        </div>
      </div>
      <ConversationView variant="sidebar" />
    </aside>
  );
}
