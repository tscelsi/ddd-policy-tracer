import { ConversationView } from "@/components/ask/ConversationView";

/** Full-width view of the same Ask conversation the sidebar shows. */
export default function AskPage() {
  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            P
          </span>
          <span>PARLIAMENTARY RECORD</span>
        </div>
        <nav className="top-nav" aria-label="Main navigation">
          <a className="nav-item nav-item-active" href="/ask">
            Ask
          </a>
          <a className="nav-item" href="/speeches">
            Speeches
          </a>
        </nav>
      </header>

      <section className="chat-frame" aria-label="Parliament question and answer">
        <div className="chat-heading">
          <div>
            <p className="eyebrow">COMPLETION</p>
            <h1>Ask Parliament</h1>
            <p className="intro">Explore what was said and which bills were discussed.</p>
          </div>
          <span className="session-note">Same conversation as the Ask panel</span>
        </div>
        <ConversationView variant="full" />
        <p className="privacy-note">
          Answers are based on available parliamentary records and may not cover every debate.
        </p>
      </section>
    </main>
  );
}
