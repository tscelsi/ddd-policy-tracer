import Link from "next/link";
import {
  PageHeading,
  formatDate,
  formatHouse,
  formatLabel,
} from "@/components/ExplorerComponents";
import { fetchExplore, parseChunk } from "@/lib/explore";

export const dynamic = "force-dynamic";

/** Present one chunk excerpt with the provenance stored alongside it. */
export default async function SpeechChunkDetailPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const chunk = await fetchExplore(
    `chunks/${encodeURIComponent(id)}`,
    parseChunk,
  );
  const heading =
    chunk.debate_titles[0] ??
    chunk.debate_category ??
    `Speech passage ${chunk.chunk_index + 1}`;

  return (
    <>
      <p className="metadata-row" style={{ padding: "12px 0" }}>
        <Link href="/speeches">Speech chunks</Link>
        <span aria-hidden="true"> / </span>
        {chunk.chunk_id}
      </p>
      <PageHeading
        eyebrow={`Chunk ${chunk.chunk_index + 1} · ${chunk.source_id}`}
        title={heading}
        description="This page shows the stored text chunk and its available provenance. It does not represent the complete speech."
      />
      <div className="detail-note">
        Source excerpt only — the original full speech is not stored in this
        chunk browse view.
      </div>
      <section className="detail-panel">
        <p className="detail-text">{chunk.chunk_text}</p>
      </section>
      <section aria-label="Chunk metadata" className="detail-panel">
        <p className="eyebrow">PROVENANCE</p>
        <dl className="metadata-grid">
          <Metadata label="Speaker" value={chunk.speaker_name} href={
            chunk.talker_id
              ? `/members/${encodeURIComponent(chunk.talker_id)}`
              : undefined
          } />
          <Metadata label="Date" value={formatDate(chunk.published_at)} />
          <Metadata label="Party" value={chunk.party} />
          <Metadata label="Electorate" value={chunk.electorate} />
          <Metadata label="House" value={formatHouse(chunk.house)} />
          <Metadata label="Chamber" value={formatLabel(chunk.chamber)} />
          <Metadata label="Category" value={chunk.debate_category} />
          <Metadata label="Source record" value={chunk.source_document_id} />
          <Metadata label="Chunk ID" value={chunk.chunk_id} />
          <Metadata label="Speech ID" value={chunk.speech_id} />
        </dl>
        {chunk.bill_ids.length > 0 && (
          <div className="chip-row" style={{ marginTop: 14 }}>
            <span className="metadata-label">Bill references</span>
            {chunk.bill_ids.map((billId) => (
              <Link
                className="chip chip-link"
                href={`/bills/details/${encodeURIComponent(billId)}`}
                key={billId}
              >
                {billId}
              </Link>
            ))}
          </div>
        )}
      </section>
    </>
  );
}

/** Display one non-empty metadata value with an optional internal link. */
/** Display one non-empty metadata value with an optional internal link. */
function Metadata({
  label,
  value,
  href,
}: {
  label: string;
  value: string | null;
  href?: string;
}) {
  if (!value) {
    return null;
  }
  return (
    <div>
      <dt className="metadata-label">{label}</dt>
      <dd>{href ? <Link href={href}>{value}</Link> : value}</dd>
    </div>
  );
}
