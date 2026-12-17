"use client";

import Link from "next/link";
import { ConversationView } from "./ConversationView";
import { useConversation } from "./ConversationProvider";

/** A collapsible Ask panel beside every browse page. */
export function AskSidebar() {
  const { sidebarOpen, setSidebarOpen, offeredPage } = useConversation();

  if (!sidebarOpen) {
    return (
      <button
        aria-expanded={false}
        className="ask-sidebar-toggle"
        onClick={() => setSidebarOpen(true)}
        type="button"
      >
        Ask{offeredPage ? " about this page" : ""}
      </button>
    );
  }

  return (
    <aside aria-label="Ask about parliament" className="ask-sidebar">
      <div className="ask-sidebar-header">
        <strong>Ask</strong>
        <div>
          <Link className="text-button" href="/ask">
            Full view
          </Link>
          <button
            aria-expanded
            aria-label="Collapse the Ask panel"
            className="text-button"
            onClick={() => setSidebarOpen(false)}
            type="button"
          >
            Collapse
          </button>
        </div>
      </div>
      <ConversationView variant="sidebar" />
    </aside>
  );
}
