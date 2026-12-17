"use client";

import { Button } from "@/components/ui/button";

/** Show an actionable failure when a dashboard request cannot load its data. */
export default function DashboardError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <section
      className="my-8 border-y-2 border-destructive py-5 text-destructive"
      role="alert"
    >
      <p className="kicker">Stop press</p>
      <strong className="mt-1 block font-display text-2xl">
        The speech browser could not load this view.
      </strong>
      <p className="mt-2 text-foreground">{error.message}</p>
      <p className="mt-2 text-foreground">
        Confirm the Python API is running and `RAG_DATABASE_PATH` points to a
        SQLite database with saved Hansard speech parts (run
        `ddd-policy-tracer hansard save-parts` to save them).
      </p>
      <Button className="mt-4" onClick={reset} type="button" variant="outline">
        Try again
      </Button>
    </section>
  );
}
