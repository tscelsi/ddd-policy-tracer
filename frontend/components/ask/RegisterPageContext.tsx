"use client";

import { useEffect } from "react";
import type { PageContextKind } from "@/lib/completion";
import { useConversation } from "./ConversationProvider";

/** Offer this speech, member, or bill page as context for new questions while it is shown. */
export function RegisterPageContext({
  kind,
  id,
  label,
}: {
  kind: PageContextKind;
  id: string;
  label: string;
}) {
  const { registerPage, unregisterPage } = useConversation();

  useEffect(() => {
    const page = { kind, id, label };
    registerPage(page);
    return () => unregisterPage(page);
    // registerPage and unregisterPage change identity on every provider render.
  }, [kind, id, label]);

  return null;
}
