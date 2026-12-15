"use client";

/** Show an actionable failure when a dashboard request cannot load its data. */
export default function DashboardError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <section className="dashboard-error" role="alert">
      <strong>The chunk browser could not load this view.</strong>
      <p>{error.message}</p>
      <p>
        Confirm the Python API is running and `RAG_DATABASE_PATH` points to a
        SQLite database containing `document_chunks`.
      </p>
      <button className="dashboard-button" onClick={reset} type="button">
        Try again
      </button>
    </section>
  );
}
