# Hansard Insights Frontend

This Next.js app provides a chunk browser for the Python API and a chat
interface for question completion.

## Run locally

1. Start the API using the repository's normal setup (by default, it listens on `http://127.0.0.1:5000`).
2. From this directory, install the frontend dependencies and start the dev server:

   ```sh
   npm install
   npm run dev
   ```

3. Open `http://localhost:3000`.

The dashboard pages read chunk, speaker, and bill-reference views from the Python
API. The chat sends `POST /api/completion` through the same API. The service
defaults to `http://127.0.0.1:5000`; set `COMPLETION_API_BASE_URL` in the
frontend environment to use a different API origin. See `.env.example`.

The dashboard presents stored text chunks as excerpts, not as full speeches.
Bill IDs and related debate headings come from chunk metadata; the dataset does
not include the bill analytics or AI sentiment summaries from the reference app.
The Python API must be configured with `RAG_DATABASE_PATH` pointing to the
SQLite database that contains `document_chunks`.

New questions are independent searches. When the API needs clarification, the
reply continues that search; completed answers also provide a **Correct
filters** action for a contextual rerun. The UI keeps the transcript and active
search state in memory only, and both clear on refresh. The API receives only
the original question, current applied filters, and the active clarification or
correction context; it does not persist conversations.

The frontend displays the resolved speaker, bill, and date filters used for
each completed answer, including abstentions. Clarification responses are
shown before retrieval and do not claim that filters were applied. A search
can return at most two clarification prompts; if another clarification is
needed, the user is asked to rephrase in a fresh question context.

See [`../docs/COMPLETION_CLARIFICATION_UI.md`](../docs/COMPLETION_CLARIFICATION_UI.md)
for the request/response contract and interaction details.

## Styling

The UI uses Tailwind CSS v4 and [shadcn/ui](https://ui.shadcn.com) components,
which live as editable source in `components/ui/` (see `components.json`). The
broadsheet theme (newsprint palette, serif headlines, hairline rules) is defined
as CSS variables in `app/globals.css`; shared page pieces such as the masthead,
page headings, filter forms and list entries are in `components/Masthead.tsx`
and `components/ExplorerComponents.tsx`.

A night edition (dark mode) lives in the `.dark` block of `app/globals.css`.
The masthead's Auto / Day / Night switch (`components/ThemeToggle.tsx`) sets a
`.dark` class on `<html>`; Auto follows the system setting, and an explicit
choice is kept in `localStorage`. An inline script in `app/layout.tsx` applies
it before first paint. Use `dark:` utilities or add dark token values there.

## Checks

```sh
npm test
npm run typecheck
npm run build
```
