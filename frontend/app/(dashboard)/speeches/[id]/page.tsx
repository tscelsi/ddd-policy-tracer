import Link from "next/link";
import { RegisterPageContext } from "@/components/ask/RegisterPageContext";
import { SelectableTranscript } from "@/components/ask/SelectableTranscript";
import {
  PageHeading,
  formatChamber,
  formatDate,
  formatHouse,
  pluralize,
  speechTitle,
} from "@/components/ExplorerComponents";
import { fetchExplore, parseSpeech, type SpeechPart } from "@/lib/explore";

export const dynamic = "force-dynamic";

/** Present a whole speech, with interjections and continuations, in spoken order. */
export default async function SpeechDetailPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const speech = await fetchExplore(
    `speeches/${encodeURIComponent(id)}`,
    parseSpeech,
  );
  const title = speechTitle(speech);
  const interjections = speech.parts.filter(
    (part) => part.speech_part_type === "interjection",
  ).length;
  const speakerDetails = [speech.party, speech.electorate]
    .filter((value): value is string => Boolean(value))
    .join(" · ");

  return (
    <>
      <RegisterPageContext
        kind="speech"
        id={speech.speech_id}
        label={[title, speech.speaker_name, speech.date].filter(Boolean).join(" · ")}
      />
      <p className="metadata-row" style={{ padding: "12px 0" }}>
        <Link href="/speeches">Speeches</Link>
        <span aria-hidden="true"> / </span>
        {title}
      </p>
      <PageHeading
        eyebrow={[
          speech.debate_category,
          ...speech.debate_titles.slice(1),
        ].join(" · ")}
        title={title}
        description={`${speech.speaker_name ?? "Speaker not recorded"}${
          speakerDetails ? ` (${speakerDetails})` : ""
        } · ${formatDate(speech.date)} · ${pluralize(interjections, "interjection")}`}
      />
      <SelectableTranscript>
        <section aria-label="Speech transcript" className="transcript">
          {speech.parts.map((part) => (
            <TranscriptPart
              key={part.part_id}
              mainTalkerId={speech.talker_id}
              part={part}
            />
          ))}
        </section>
      </SelectableTranscript>
      <section aria-label="Speech details" className="detail-panel">
        <p className="eyebrow">DETAILS</p>
        <dl className="metadata-grid">
          <Metadata
            label="Speaker"
            value={speech.speaker_name}
            href={`/members/${encodeURIComponent(speech.talker_id)}`}
          />
          <Metadata label="Date" value={formatDate(speech.date)} />
          <Metadata label="Party" value={speech.party} />
          <Metadata label="Electorate" value={speech.electorate} />
          <Metadata label="House" value={formatHouse(speech.house)} />
          <Metadata label="Chamber" value={formatChamber(speech.chamber)} />
          <Metadata label="Category" value={speech.debate_category} />
          <Metadata label="Speech ID" value={speech.speech_id} />
        </dl>
        {speech.bill_ids.length > 0 && (
          <div className="chip-row" style={{ marginTop: 14 }}>
            <span className="metadata-label">Bill references</span>
            {speech.bill_ids.map((billId) => (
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

/** Show one part of the transcript, setting other members' interjections apart. */
function TranscriptPart({
  part,
  mainTalkerId,
}: {
  part: SpeechPart;
  mainTalkerId: string;
}) {
  const isInterjection =
    part.speech_part_type === "interjection" ||
    (part.talker_id !== null && part.talker_id !== mainTalkerId);
  const speaker =
    part.speaker_name ??
    (part.talker_id ? `Member ${part.talker_id}` : "Members interjecting");
  const detail = [part.party, part.electorate]
    .filter((value): value is string => Boolean(value))
    .join(" · ");
  const label =
    part.speech_part_type === "continuation"
      ? "continues"
      : isInterjection
        ? "interjects"
        : null;

  return (
    <article
      data-part-id={part.part_id}
      className={`transcript-part${
        isInterjection ? " transcript-part-interjection" : ""
      }`}
    >
      <p className="transcript-speaker">
        {part.talker_id && part.speaker_name ? (
          <Link href={`/members/${encodeURIComponent(part.talker_id)}`}>
            {speaker}
          </Link>
        ) : (
          <span>{speaker}</span>
        )}
        {detail && <span className="metadata-label">{detail}</span>}
        {label && <span className="metadata-label">{label}</span>}
      </p>
      {part.content && <p className="transcript-text" data-part-text>
          {part.content}
        </p>}
    </article>
  );
}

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
