"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  type AppliedFilters,
  type StatedPageContextRole,
  completionErrorMessage,
  parseCompletionResponse,
} from "@/lib/completion";
import {
  CONVERSATION_STORAGE_KEY,
  type ConversationState,
  type PageContextRef,
  type PassageRef,
  type PendingRequest,
  beginQuestion,
  beginRoleSwap,
  emptyConversation,
  receiveResult,
  restoreConversation,
  serializeConversation,
  startFilterCorrection,
  startFreshQuestion,
} from "@/lib/conversation";

const SIDEBAR_STORAGE_KEY = "ask-sidebar-open";

interface ConversationContextValue {
  conversation: ConversationState;
  isLoading: boolean;
  error: string | null;
  /** The speech, member, or bill page being viewed, if any. */
  currentPage: PageContextRef | null;
  /** The page that will go with the next new question, unless dismissed. */
  offeredPage: PageContextRef | null;
  passage: PassageRef | null;
  sidebarOpen: boolean;
  ask: (text: string) => Promise<boolean>;
  swapRole: (threadId: string, role: StatedPageContextRole) => Promise<void>;
  correctFilters: (threadId: string, filters: AppliedFilters) => void;
  startFresh: () => void;
  registerPage: (page: PageContextRef) => void;
  unregisterPage: (page: PageContextRef) => void;
  dismissPage: () => void;
  restorePage: () => void;
  addPassage: (passage: PassageRef) => void;
  removePassage: () => void;
  setSidebarOpen: (open: boolean) => void;
}

const ConversationContext = createContext<ConversationContextValue | null>(null);

/** Read the shared Ask conversation; must be rendered inside the provider. */
export function useConversation(): ConversationContextValue {
  const value = useContext(ConversationContext);
  if (!value) {
    throw new Error("useConversation must be used inside ConversationProvider.");
  }
  return value;
}

/** Send one completion request and parse its answer or clarification. */
async function sendCompletion(pending: PendingRequest) {
  const response = await fetch("/api/completion", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(pending.body),
  });
  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new Error("The completion service returned an unreadable response.");
  }
  if (!response.ok) {
    throw new Error(completionErrorMessage(payload, response.status));
  }
  return parseCompletionResponse(payload);
}

/** Hold one Ask conversation across navigation, persisted for the browser tab. */
export function ConversationProvider({ children }: { children: React.ReactNode }) {
  const [conversation, setConversation] = useState<ConversationState>(emptyConversation);
  const [restored, setRestored] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [currentPage, setCurrentPage] = useState<PageContextRef | null>(null);
  const [dismissed, setDismissed] = useState(false);
  const [passage, setPassage] = useState<PassageRef | null>(null);
  const [sidebarOpen, setSidebarOpenState] = useState(false);
  const conversationRef = useRef(conversation);
  conversationRef.current = conversation;

  useEffect(() => {
    setConversation(restoreConversation(sessionStorage.getItem(CONVERSATION_STORAGE_KEY)));
    setSidebarOpenState(sessionStorage.getItem(SIDEBAR_STORAGE_KEY) === "true");
    setRestored(true);
  }, []);

  useEffect(() => {
    if (restored) {
      sessionStorage.setItem(CONVERSATION_STORAGE_KEY, serializeConversation(conversation));
    }
  }, [conversation, restored]);

  const setSidebarOpen = useCallback((open: boolean) => {
    setSidebarOpenState(open);
    sessionStorage.setItem(SIDEBAR_STORAGE_KEY, String(open));
  }, []);

  const run = useCallback(async (pending: PendingRequest) => {
    setConversation(pending.state);
    setIsLoading(true);
    setError(null);
    try {
      const result = await sendCompletion(pending);
      setConversation((current) => receiveResult(current, pending, result));
      return true;
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "The request failed. Please try again.",
      );
      return false;
    } finally {
      setIsLoading(false);
    }
  }, []);

  const offeredPage = dismissed ? null : currentPage;

  const ask = useCallback(
    async (text: string) => {
      if (isLoading) {
        return false;
      }
      let pending: PendingRequest;
      try {
        pending = beginQuestion(conversationRef.current, text, {
          page: offeredPage,
          passage: offeredPage?.kind === "speech" ? passage : null,
        });
      } catch (startError) {
        setError(startError instanceof Error ? startError.message : String(startError));
        return false;
      }
      const sent = await run(pending);
      if (sent) {
        setPassage(null);
      }
      return sent;
    },
    [isLoading, offeredPage, passage, run],
  );

  const swapRole = useCallback(
    async (threadId: string, role: StatedPageContextRole) => {
      if (!isLoading) {
        await run(beginRoleSwap(conversationRef.current, threadId, role));
      }
    },
    [isLoading, run],
  );

  const value = useMemo<ConversationContextValue>(
    () => ({
      conversation,
      isLoading,
      error,
      currentPage,
      offeredPage,
      passage,
      sidebarOpen,
      ask,
      swapRole,
      correctFilters: (threadId, filters) => {
        setError(null);
        setConversation((current) => startFilterCorrection(current, threadId, filters));
      },
      startFresh: () => {
        setError(null);
        setConversation((current) => startFreshQuestion(current));
      },
      registerPage: (page) => {
        setCurrentPage(page);
        setDismissed(false);
        setPassage(null);
      },
      unregisterPage: (page) => {
        setCurrentPage((current) =>
          current && current.kind === page.kind && current.id === page.id ? null : current,
        );
        setPassage(null);
      },
      dismissPage: () => {
        setDismissed(true);
        setPassage(null);
      },
      restorePage: () => setDismissed(false),
      addPassage: (selected) => {
        setPassage(selected);
        setDismissed(false);
        setSidebarOpen(true);
      },
      removePassage: () => setPassage(null),
      setSidebarOpen,
    }),
    [
      conversation,
      isLoading,
      error,
      currentPage,
      offeredPage,
      passage,
      sidebarOpen,
      ask,
      swapRole,
      setSidebarOpen,
    ],
  );

  return <ConversationContext.Provider value={value}>{children}</ConversationContext.Provider>;
}
