import Link from "next/link";
import { RegisterPageContext } from "@/components/ask/RegisterPageContext";
import { SelectableTranscript } from "@/components/ask/SelectableTranscript";
import {
  Breadcrumb,
  PageHeading,
  formatChamber,
  formatDate,
  formatHouse,
  pluralize,
  searchValue,
  speechTitle,
  type SearchParams,
} from "@/components/ExplorerComponents";
import { Badge } from "@/components/ui/badge";
import { splitQuote, type QuoteSplit } from "@/lib/claims";
import { debateHref, fetchExplore, parseSpeech, type SpeechPart } from "@/lib/explore";
import { cn } from "@/lib/utils";

export const dynamic = "force-dynamic";

/** Present a whole speech, with interjections and continuations, in spoken order. */
export default async function SpeechDetailPage({
  params,
  searchParams,
}: {
  params: Promise<{ id: string }>;
  searchParams: Promise<SearchParams>;
}) {
  const [{ id }, query] = await Promise.all([params, searchParams]);
  const quotedPart = searchValue(query, "part");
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
      <Breadcrumb current={title} href="/speeches" section="Speeches" />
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
      <div className="grid grid-cols-1 gap-x-10 @4xl:grid-cols-[minmax(0,1fr)_280px]">
        <SelectableTranscript>
          <section aria-label="Speech transcript" className="py-6">
            {speech.parts.map((part, index) => (
              <TranscriptPart
                key={part.part_id}
                leading={index === 0}
                mainTalkerId={speech.talker_id}
                part={part}
                quote={
                  part.part_id === quotedPart
                    ? splitQuote(part.content, searchValue(query, "start"), searchValue(query, "end"))
                    : null
                }
              />
            ))}
          </section>
        </SelectableTranscript>
        <aside
          aria-label="Speech details"
          className="border-t border-rule py-6 @4xl:sticky @4xl:top-4 @4xl:self-start @4xl:border-t-0 @4xl:border-l @4xl:border-border @4xl:pl-6"
        >
          <p className="kicker">Details</p>
          <dl className="mt-3 grid grid-cols-1 gap-3 @md:grid-cols-2 @4xl:grid-cols-1">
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
          <div className="mt-5 border-t border-border pt-4">
            <span className="label-caps">In the debate</span>
            <Link
              className="mt-1 block font-sans text-[13px] font-semibold text-kicker hover:underline"
              href={debateHref(speech.debate_id, { speech: speech.speech_id, billIds: speech.bill_ids })}
            >
              Read it in order, with the speeches and divisions around it →
            </Link>
          </div>
          {speech.bill_ids.length > 0 && (
            <div className="mt-5 border-t border-border pt-4">
              <span className="label-caps">Bill references</span>
              <div className="mt-2 flex flex-wrap gap-2">
                {speech.bill_ids.map((billId) => (
                  <Badge asChild className="font-sans" key={billId} variant="outline">
                    <Link href={`/bills/details/${encodeURIComponent(billId)}`}>
                      {billId}
                    </Link>
                  </Badge>
                ))}
              </div>
            </div>
          )}
        </aside>
      </div>
    </>
  );
}

/** Show one part of the transcript, setting other members' interjections apart. */
function TranscriptPart({
  part,
  mainTalkerId,
  leading,
  quote,
}: {
  part: SpeechPart;
  mainTalkerId: string;
  leading: boolean;
  quote: QuoteSplit | null;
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
      className={cn(
        "max-w-[90ch] py-4",
        isInterjection &&
          "my-2 ml-6 border-l-2 border-kicker bg-card px-4 py-3 @md:ml-10",
      )}
    >
      <p className="mb-2 flex flex-wrap items-baseline gap-x-3 gap-y-1 font-sans text-[12px] font-bold tracking-[0.06em] uppercase">
        {part.talker_id && part.speaker_name ? (
          <Link
            className="decoration-1 underline-offset-4 hover:underline"
            href={`/members/${encodeURIComponent(part.talker_id)}`}
          >
            {speaker}
          </Link>
        ) : (
          <span>{speaker}</span>
        )}
        {detail && <span className="label-caps font-normal">{detail}</span>}
        {label && <span className="label-caps font-normal text-kicker">{label}</span>}
      </p>
      {part.content && (
        <p
          className={cn(
            "text-[17.5px] leading-[1.75] whitespace-pre-wrap",
            isInterjection && "text-[15.5px] italic",
            leading && !isInterjection && "drop-cap",
          )}
          data-part-text
        >
          {quote ? (
            <>
              {quote.before}
              <mark className="scroll-mt-24 bg-highlight text-foreground" id="quote">
                {quote.quote}
              </mark>
              {quote.after}
            </>
          ) : (
            part.content
          )}
        </p>
      )}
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
      <dt className="label-caps">{label}</dt>
      <dd className="mt-0.5 text-[15px] [overflow-wrap:anywhere]">
        {href ? (
          <Link className="underline decoration-1 underline-offset-4 hover:text-kicker" href={href}>
            {value}
          </Link>
        ) : (
          value
        )}
      </dd>
    </div>
  );
}
