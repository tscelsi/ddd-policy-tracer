import Link from "next/link";
import { pluralize } from "@/components/ExplorerComponents";
import { BLOC_LABELS, BLOC_ORDER } from "@/lib/billSummary";
import type { Quarter } from "@/lib/claims";

/** Show how many matching claims each side made per quarter; a quarter opens its claims. */
export function ClaimTimeline({
  quarters,
  hrefFor,
}: {
  quarters: Quarter[];
  hrefFor: (quarter: Quarter) => string;
}) {
  const highest = Math.max(...quarters.map((quarter) => quarter.total));
  const shown = BLOC_ORDER.filter((bloc) =>
    quarters.some((quarter) => quarter.blocs.some((entry) => entry.bloc === bloc)),
  );
  return (
    <figure className="border-b border-border pt-2 pb-5">
      <figcaption className="flex flex-wrap items-center gap-x-5 gap-y-1 font-sans text-[12px]">
        <span className="label-caps">Claims per quarter</span>
        {shown.map((bloc) => (
          <span className="flex items-center gap-1.5" key={bloc}>
            <span
              aria-hidden="true"
              className="size-2.5 rounded-[2px]"
              style={{ background: `var(--party-${bloc})` }}
            />
            {BLOC_LABELS[bloc]}
          </span>
        ))}
      </figcaption>
      <ol className="mt-4 flex items-end gap-1 overflow-x-auto">
        {quarters.map((quarter) => {
          const [months, year] = quarter.label.split(" ");
          const detail = quarter.blocs
            .map((entry) => `${BLOC_LABELS[entry.bloc]} ${entry.count.toLocaleString("en-AU")}`)
            .join(", ");
          const summary = `${quarter.label}: ${pluralize(quarter.total, "claim")}${
            detail ? ` (${detail})` : ""
          }`;
          const column = (
            <>
              <span className="mb-1 block tabular-nums">
                {quarter.total.toLocaleString("en-AU")}
              </span>
              <span
                aria-hidden="true"
                className="mx-auto flex h-28 w-full max-w-10 flex-col justify-end gap-0.5 border-b border-rule"
              >
                {[...quarter.blocs].reverse().map((entry) => (
                  <span
                    className="block min-h-[3px] w-full first:rounded-t-[4px]"
                    key={entry.bloc}
                    style={{
                      background: `var(--party-${entry.bloc})`,
                      height: `${(entry.count / highest) * 100}%`,
                    }}
                  />
                ))}
              </span>
              <span className="mt-1.5 block whitespace-nowrap">{months}</span>
              <span className="block text-muted-foreground">{year}</span>
            </>
          );
          return (
            <li
              className="min-w-14 flex-1 text-center font-sans text-[11px]"
              key={quarter.key}
            >
              {quarter.total > 0 ? (
                <Link
                  aria-label={summary}
                  className="block py-1 hover:bg-card"
                  href={hrefFor(quarter)}
                  title={summary}
                >
                  {column}
                </Link>
              ) : (
                <div className="py-1 text-muted-foreground">{column}</div>
              )}
            </li>
          );
        })}
      </ol>
    </figure>
  );
}
