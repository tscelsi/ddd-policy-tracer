import Link from "next/link";
import {
  PageHeading,
  StatCard,
} from "@/components/ExplorerComponents";
import { fetchExplore, parseOverview } from "@/lib/explore";

export const dynamic = "force-dynamic";

/** Summarize the current corpus and link to its main browse views. */
export default async function DashboardHome() {
  const overview = await fetchExplore("overview", parseOverview);
  const largestPartyCount = Math.max(
    1,
    ...overview.party_counts.map((item) => item.speech_count),
  );

  return (
    <>
      <PageHeading
        eyebrow="Australian parliamentary proceedings"
        title="Explore the record"
        description="Read whole parliamentary speeches with their interjections, and follow the members and bills behind them."
      />
      <section aria-label="Corpus overview" className="dashboard-section">
        <div className="dashboard-grid">
          <StatCard
            label="Speeches"
            value={overview.speech_count.toLocaleString("en-AU")}
            detail="Rebuilt from Hansard speech parts"
          />
          <StatCard
            label="Speakers"
            value={overview.speaker_count.toLocaleString("en-AU")}
            detail="Members who gave a speech"
          />
          <StatCard
            label="Sitting days"
            value={overview.sitting_day_count.toLocaleString("en-AU")}
          />
          <StatCard
            label="Bill references"
            value={overview.bill_count.toLocaleString("en-AU")}
            detail="From the debates speeches were given in"
          />
        </div>
        <p className="metadata-row" style={{ marginTop: 12 }}>
          Coverage: {overview.first_date?.slice(0, 10) ?? "unknown"} to{" "}
          {overview.latest_date?.slice(0, 10) ?? "unknown"}
        </p>
      </section>

      <section className="dashboard-section">
        <h2>Explore by</h2>
        <div className="dashboard-grid">
          <Link className="stat-card" href="/speeches">
            <span className="metadata-label">Debate</span>
            <strong>Speeches</strong>
            <span>Read whole speeches, interjections included.</span>
          </Link>
          <Link className="stat-card" href="/members">
            <span className="metadata-label">People</span>
            <strong>Members</strong>
            <span>Browse members and the speeches they gave.</span>
          </Link>
          <Link className="stat-card" href="/bills/summary">
            <span className="metadata-label">Legislation</span>
            <strong>Bills</strong>
            <span>Follow bills through the speeches made on them.</span>
          </Link>
        </div>
      </section>

      {overview.party_counts.length > 0 && (
        <section className="dashboard-section">
          <h2>Speeches by party</h2>
          <div className="party-bars">
            {overview.party_counts.slice(0, 10).map((party) => (
              <div className="party-bar" key={party.party}>
                <span>{party.party}</span>
                <div
                  aria-label={`${party.party}: ${party.speech_count} speeches`}
                  className="party-bar-track"
                  role="img"
                >
                  <div
                    className="party-bar-fill"
                    style={{
                      width: `${(party.speech_count / largestPartyCount) * 100}%`,
                    }}
                  />
                </div>
                <span>{party.speech_count.toLocaleString("en-AU")}</span>
              </div>
            ))}
          </div>
          <p className="metadata-row" style={{ marginTop: 10 }}>
            Counts are speeches given by each party&apos;s members, using their latest recorded party.
          </p>
        </section>
      )}
    </>
  );
}
