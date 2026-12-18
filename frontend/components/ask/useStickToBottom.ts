"use client";

import { type RefObject, useCallback, useEffect, useRef } from "react";

/** How close to the bottom, in pixels, still counts as "at the bottom". */
const STICK_THRESHOLD = 48;

/**
 * Keep a scroll container pinned to its bottom while its content grows, the way
 * a chat does. Scrolling up unpins it; scrolling back to the bottom pins it again.
 */
export function useStickToBottom(
  scrollRef: RefObject<HTMLElement | null>,
  contentRef: RefObject<HTMLElement | null>,
  enabled: boolean,
) {
  const stuck = useRef(true);

  const scrollToBottom = useCallback(() => {
    const scroller = scrollRef.current;
    if (scroller) {
      scroller.scrollTop = scroller.scrollHeight;
    }
  }, [scrollRef]);

  /** Pin to the bottom again, e.g. when the reader sends a new question. */
  const stick = useCallback(() => {
    stuck.current = true;
    scrollToBottom();
  }, [scrollToBottom]);

  useEffect(() => {
    const scroller = scrollRef.current;
    const content = contentRef.current;
    if (!enabled || !scroller || !content) {
      return;
    }

    function handleScroll() {
      if (!scroller) return;
      const distance = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
      stuck.current = distance <= STICK_THRESHOLD;
    }

    const observer = new ResizeObserver(() => {
      if (stuck.current) {
        scrollToBottom();
      }
    });

    observer.observe(content);
    observer.observe(scroller);
    scroller.addEventListener("scroll", handleScroll, { passive: true });
    stuck.current = true;
    scrollToBottom();

    return () => {
      observer.disconnect();
      scroller.removeEventListener("scroll", handleScroll);
    };
  }, [enabled, scrollRef, contentRef, scrollToBottom]);

  return { stick };
}
