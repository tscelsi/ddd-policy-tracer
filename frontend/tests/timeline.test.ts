import { strict as assert } from "node:assert";
import { describe, it } from "node:test";
import { parseSpeakingTimeline } from "../lib/explore";
import {
  axisTicks,
  timelineLanes,
  timelineScale,
  timelineUnit,
  unitNoun,
} from "../lib/timeline";

describe("sitting timeline", () => {
  it("groups by day, week or month as the span grows", () => {
    assert.equal(timelineUnit(["2025-02-04", "2025-06-30"]), "day");
    assert.equal(timelineUnit(["2023-02-04", "2025-02-04"]), "week");
    assert.equal(timelineUnit(["2016-07-01", "2025-02-04"]), "month");
    assert.equal(unitNoun("week"), "a week of sittings");
  });

  it("adds a chamber's sittings in the same week into one bar", () => {
    const lanes = timelineLanes(
      [
        // Tuesday and Thursday of one week, then the next Monday.
        { date: "2025-02-04", house: "hor", chamber: "main", speech_count: 2, speaker_count: 1 },
        { date: "2025-02-06", house: "hor", chamber: "main", speech_count: 3, speaker_count: 1 },
        { date: "2025-02-10", house: "hor", chamber: "main", speech_count: 1, speaker_count: 1 },
        { date: "2025-02-05", house: "senate", chamber: "unknown", speech_count: 4 },
      ],
      "week",
    );
    assert.deepEqual(
      lanes.map((lane) => [lane.lane, lane.speech_count]),
      [
        ["house", 6],
        ["senate", 4],
      ],
    );
    const [first, second] = lanes[0].bars;
    assert.equal(first.label, "Week of 3 February 2025");
    assert.deepEqual([first.from_date, first.to_date], ["2025-02-03", "2025-02-09"]);
    assert.deepEqual([first.speech_count, first.day_count], [5, 2]);
    // Speakers on separate days may be the same people, so a week does not sum them.
    assert.equal(first.speaker_count, undefined);
    assert.equal(second.from_date, "2025-02-10");
  });

  it("names a month bar and keeps a single day's speaker count", () => {
    const [month] = timelineLanes(
      [{ date: "2024-11-27", house: "hor", chamber: "main", speech_count: 2 }],
      "month",
    )[0].bars;
    assert.equal(month.label, "November 2024");
    assert.deepEqual([month.from_date, month.to_date], ["2024-11-01", "2024-11-30"]);

    const [day] = timelineLanes(
      [{ date: "2024-11-27", house: "hor", chamber: "federation", speech_count: 2, speaker_count: 2 }],
      "day",
    )[0].bars;
    assert.equal(day.label, "27 November 2024");
    assert.equal(day.speaker_count, 2);
  });

  it("places bars inside the axis and labels long spans by year", () => {
    const lanes = timelineLanes(
      [
        { date: "2016-08-30", house: "hor", chamber: "main", speech_count: 1 },
        { date: "2025-02-04", house: "hor", chamber: "main", speech_count: 1 },
      ],
      "month",
    );
    const scale = timelineScale(lanes);
    for (const bar of lanes[0].bars) {
      assert.ok(scale.position(bar.start) > 0 && scale.position(bar.end) < 100);
    }
    const ticks = axisTicks(scale.start, scale.end);
    assert.ok(ticks.length <= 6);
    assert.ok(ticks.every((tick) => /^\d{4}$/.test(tick.label)));
  });

  it("validates a member's speaking timeline", () => {
    const timeline = parseSpeakingTimeline({
      talker_id: "a",
      sittings: [{ date: "2025-02-04", house: "hor", chamber: "main", speech_count: 2 }],
      topics: [
        { title: "Housing Bill 2025", speech_count: 2, first_date: "2025-02-04", latest_date: "2025-02-04" },
      ],
    });
    assert.equal(timeline.topics[0].title, "Housing Bill 2025");
    assert.throws(() => parseSpeakingTimeline({ talker_id: "a", sittings: [{}], topics: [] }));
  });
});
