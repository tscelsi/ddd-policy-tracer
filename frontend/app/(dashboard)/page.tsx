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
    ...overview.party_counts.map((item) => item.chunk_count),
  );

  return (
    <>
      <PageHeading
        eyebrow="Australian parliamentary proceedings"
        title="Explore the record"
        description="Browse speeches through their stored text chunks, follow the speakers and bill references, and inspect the source metadata behind each passage."
      />
      <section aria-label="Corpus overview" className="dashboard-section">
        <div className="dashboard-grid">
          <StatCard
            label="Current chunks"
            value={overview.chunk_count.toLocaleString("en-AU")}
            detail="Stored text passages"
          />
          <StatCard
            label="Speakers"
            value={overview.speaker_count.toLocaleString("en-AU")}
            detail="With current indexed chunks"
          />
          <StatCard
            label="Source records"
            value={overview.source_document_count.toLocaleString("en-AU")}
          />
          <StatCard
            label="Bill references"
            value={overview.bill_count.toLocaleString("en-AU")}
            detail="Extracted from chunk metadata"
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
            <span className="metadata-label">Evidence</span>
            <strong>Speech chunks</strong>
            <span>Search passages with speaker and source details.</span>
          </Link>
          <Link className="stat-card" href="/members">
            <span className="metadata-label">People</span>
            <strong>Members</strong>
            <span>Browse speakers represented in the chunk corpus.</span>
          </Link>
          <Link className="stat-card" href="/bills/summary">
            <span className="metadata-label">Legislation</span>
            <strong>Bills</strong>
            <span>Follow bill identifiers linked to chunks.</span>
          </Link>
        </div>
      </section>

      {overview.party_counts.length > 0 && (
        <section className="dashboard-section">
          <h2>Chunks by party</h2>
          <div className="party-bars">
            {overview.party_counts.slice(0, 10).map((party) => (
              <div className="party-bar" key={party.party}>
                <span>{party.party}</span>
                <div
                  aria-label={`${party.party}: ${party.chunk_count} chunks`}
                  className="party-bar-track"
                  role="img"
                >
                  <div
                    className="party-bar-fill"
                    style={{
                      width: `${(party.chunk_count / largestPartyCount) * 100}%`,
                    }}
                  />
                </div>
                <span>{party.chunk_count.toLocaleString("en-AU")}</span>
              </div>
            ))}
          </div>
          <p className="metadata-row" style={{ marginTop: 10 }}>
            Counts are chunks, not speeches or sentiment scores.
          </p>
        </section>
      )}
    </>
  );
}
