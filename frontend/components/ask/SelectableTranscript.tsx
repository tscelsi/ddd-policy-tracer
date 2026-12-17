"use client";

import { useEffect, useRef, useState } from "react";
import { type PassageRef, trimSelection } from "@/lib/conversation";
import { Button } from "@/components/ui/button";
import { useConversation } from "./ConversationProvider";

/** Character offset of a point within an element's text. */
function textOffset(container: Element, node: Node, offset: number): number {
  const range = document.createRange();
  range.selectNodeContents(container);
  range.setEnd(node, offset);
  return range.toString().length;
}

function partTextElement(node: Node | null): HTMLElement | null {
  const element = node instanceof Element ? node : node?.parentElement;
  return element?.closest<HTMLElement>("[data-part-id] [data-part-text]") ?? null;
}

/** Read the current selection as a passage within the speech part where it starts. */
function selectedPassage(root: HTMLElement): PassageRef | null {
  const selection = window.getSelection();
  if (!selection || selection.isCollapsed || selection.rangeCount === 0) {
    return null;
  }
  const range = selection.getRangeAt(0);
  const startText = partTextElement(range.startContainer);
  if (!startText || !root.contains(startText)) {
    return null;
  }
  const partId = startText.closest<HTMLElement>("[data-part-id]")?.dataset.partId;
  if (!partId) {
    return null;
  }
  const partText = startText.textContent ?? "";
  const start = textOffset(startText, range.startContainer, range.startOffset);
  const endText = partTextElement(range.endContainer);
  const end =
    endText === startText ? textOffset(startText, range.endContainer, range.endOffset) : null;
  return trimSelection(partId, partText, start, end);
}

/** Let readers highlight text in a transcript and add it to their next question. */
export function SelectableTranscript({ children }: { children: React.ReactNode }) {
  const root = useRef<HTMLDivElement>(null);
  const [candidate, setCandidate] = useState<PassageRef | null>(null);
  const { addPassage } = useConversation();

  useEffect(() => {
    function update() {
      setCandidate(root.current ? selectedPassage(root.current) : null);
    }
    document.addEventListener("selectionchange", update);
    return () => document.removeEventListener("selectionchange", update);
  }, []);

  return (
    <div ref={root}>
      {candidate && (
        <div
          className="sticky top-2 z-5 mb-2 flex flex-wrap items-center gap-2.5"
          role="status"
        >
          <Button
            className="shadow-[3px_3px_0_var(--kicker)]"
            size="sm"
            onMouseDown={(event) => event.preventDefault()}
            onClick={() => {
              addPassage(candidate);
              window.getSelection()?.removeAllRanges();
              setCandidate(null);
            }}
            type="button"
          >
            Add selection to question
          </Button>
          {candidate.truncated && (
            <span className="label-caps">
              Trimmed to one speaker’s words and at most 2,000 characters.
            </span>
          )}
        </div>
      )}
      {children}
    </div>
  );
}
