# Completion Chat Frontend

This Next.js app provides a chat interface for the Python completion API.

## Run locally

1. Start the API using the repository's normal setup (by default, it listens on `http://127.0.0.1:5000`).
2. From this directory, install the frontend dependencies and start the dev server:

   ```sh
   npm install
   npm run dev
   ```

3. Open `http://localhost:3000`.

The browser sends `POST /api/completion` to Next.js on port 3000. The Next.js server then proxies it to the Python API, which defaults to `http://127.0.0.1:5000`; set `COMPLETION_API_BASE_URL` in the frontend environment to use a different API origin. See `.env.example`.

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

## Checks

```sh
npm test
npm run typecheck
npm run build
```
