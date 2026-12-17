import { strict as assert } from "node:assert";
import { describe, it } from "node:test";
import { parseMemberActivity, type MemberActivity } from "../lib/explore";
import {
  activityGrid,
  activityStandfirst,
  changeLabel,
  memberCells,
  periodDays,
  periodPresets,
} from "../lib/memberActivity";

const member = {
  talker_id: "M1",
  speaker_name: "Alex Example",
  party: "ALP",
  electorate: "Seat A",
  speech_count: 5,
  word_count: 1200,
  sitting_day_count: 3,
  interjections_made: 2,
  interjections_received: 4,
  previous_speech_count: 2,
  days: [
    { date: "2025-02-04", speech_count: 2 },
    { date: "2025-02-06", speech_count: 1 },
    { date: "2025-03-11", speech_count: 2 },
  ],
};

const payload = {
  date_from: "2024-12-12",
  date_to: "2025-03-11",
  previous_from: "2024-09-13",
  previous_to: "2024-12-11",
  sitting_dates: ["2025-02-04", "2025-02-05", "2025-02-06", "2025-03-11"],
  speech_count: 9,
  speaker_count: 2,
  word_count: 2000,
  interjection_count: 3,
  members: [member],
  risers: [member],
  interjectors: [member],
  interrupted: [member],
  bills: [
    {
      bill_id: "r1",
      title: "Housing Bill 2025",
      speech_count: 4,
      speaker_count: 2,
      word_count: 900,
      latest_date: "2025-03-11",
      voices: [
        { talker_id: "M1", speaker_name: "Alex Example", party: "ALP", speech_count: 3, word_count: 700 },
      ],
    },
  ],
  parties: [{ party: "ALP", speech_count: 5, speaker_count: 1, word_count: 1200 }],
};

describe("member activity", () => {
  it("validates the activity payload", () => {
    const activity = parseMemberActivity(payload);
    assert.equal(activity.members[0].days.length, 3);
    assert.equal(activity.bills[0].voices[0].word_count, 700);
    assert.throws(() => parseMemberActivity({ ...payload, members: "none" }));
  });

  it("gives each sitting day a heatmap column while there are few", () => {
    const grid = activityGrid(payload.sitting_dates);
    assert.equal(grid.unit, "day");
    assert.deepEqual(
      grid.columns.map((column) => column.from_date),
      payload.sitting_dates,
    );
    assert.deepEqual(memberCells(member, grid), [2, 0, 1, 2]);
  });

  it("groups many sitting days into weeks, then months", () => {
    const days = Array.from({ length: 60 }, (_, index) =>
      new Date(Date.UTC(2025, 0, 6) + index * 3 * 86_400_000).toISOString().slice(0, 10),
    );
    const weekly = activityGrid(days);
    assert.equal(weekly.unit, "week");
    assert.equal(weekly.columns[0].from_date, "2025-01-06");
    assert.equal(weekly.columns[0].to_date, "2025-01-12");
    const yearly = Array.from({ length: 200 }, (_, index) =>
      new Date(Date.UTC(2022, 0, 3) + index * 7 * 86_400_000).toISOString().slice(0, 10),
    );
    assert.equal(activityGrid(yearly).unit, "month");
  });

  it("offers preset periods that end on the latest sitting day", () => {
    const presets = periodPresets("2025-03-11");
    assert.deepEqual(
      presets.map((preset) => [preset.label, preset.date_from]),
      [
        ["4 weeks", "2025-02-12"],
        ["3 months", "2024-12-12"],
        ["12 months", "2024-03-12"],
      ],
    );
    assert.equal(periodDays("2024-12-12", "2025-03-11"), 90);
  });

  it("writes signed changes and a standfirst", () => {
    assert.equal(changeLabel(3), "+3");
    assert.equal(changeLabel(-2), "−2");
    assert.equal(changeLabel(0), "no change");
    const standfirst = activityStandfirst(parseMemberActivity(payload) as MemberActivity);
    assert.match(standfirst, /^Between 12 December 2024 and 11 March 2025, 2 members gave 9 speeches over 4 sitting days\./);
    assert.match(standfirst, /Alex Example \(ALP\) said the most, with 60% of all words\./);
    assert.match(standfirst, /The busiest bill was the Housing Bill 2025/);
    assert.match(standfirst, /giving 5 speeches after 2 in the 90 days before\./);
  });
});
