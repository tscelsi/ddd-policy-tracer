import { ConversationView } from "@/components/ask/ConversationView";
import { Masthead } from "@/components/Masthead";

/** Full-width view of the same Ask conversation the sidebar shows. */
export default function AskPage() {
  return (
    <div className="min-h-screen pb-10">
      <Masthead />
      <main className="mx-auto w-[min(100%-2rem,900px)]">
        <section
          aria-label="Parliament question and answer"
          className="mt-8 flex min-h-[min(720px,calc(100vh-280px))] flex-col border border-rule bg-background"
        >
          <div className="flex flex-col gap-3 border-b border-rule px-6 py-5 sm:flex-row sm:items-start sm:justify-between sm:px-8">
            <div>
              <p className="kicker">Inquiry desk</p>
              <h1 className="mt-1 font-display text-4xl font-semibold tracking-[-0.02em]">
                Ask Parliament
              </h1>
              <p className="mt-1 text-muted-foreground italic">
                Explore what was said and which bills were discussed.
              </p>
            </div>
            <span className="label-caps self-start border border-border px-2 py-1">
              Same conversation as the Ask panel
            </span>
          </div>
          <ConversationView variant="full" />
          <p className="mx-6 mt-3 mb-5 text-center font-sans text-[11px] text-muted-foreground sm:mx-8">
            Answers are based on available parliamentary records and may not cover every debate.
          </p>
        </section>
      </main>
    </div>
  );
}
