# Real-world check with OpenStreetMap: feasibility

[README](../README.md) · [NAIP demo](demo/README.md) · [NAIP diagnosis](naip-diagnosis.md) · [Decision log](decisions.md)

**Question:** can OpenStreetMap history label the new buildings in the NAIP demo areas well enough to score the
models? The count to check is the OSM buildings that existed at the 2022 NAIP date but not at the 2018 date.

**Answer for now: no.** At the 2022 NAIP dates, OSM had almost none of the new houses visible in the imagery.
No protocol is proposed and nothing is scored; see the last section for the option that remains.

## Source

- **API:** the [Overpass API](https://overpass-api.de/) (keyless). The `[date:…]` setting returns the OSM state
  at a past moment. The [ohsome API](https://docs.ohsome.org/ohsome-api/v2/) was the first choice for OSM
  history, but its v1 is retired and v2 needs an API key.
- **What counts as a building:** a way or relation with a `building=*` tag that intersects the area's bounds.
- **"New by the 2022 date":** present at the after date and absent at the before date, by OSM type and id.
- **Not touching 2018:** not intersecting any building that was in OSM at the 2018 date. This avoids counting a
  redrawn old building as new.
- **Credit:** OSM data © OpenStreetMap contributors, under the
  [Open Database License (ODbL 1.0)](https://opendatacommons.org/licenses/odbl/1-0/).
- **OSM edit dates are not construction dates.** A building appears in OSM when someone maps it, which can be
  years after it was built. A house built before 2018 but mapped later looks new to OSM.

## Counts

| Area | NAIP dates | In OSM at the 2018 date | In OSM at the 2022 date | New by the 2022 date (and not touching 2018) | In OSM today | Added after the 2022 date (not touching 2018) |
|---|---|---|---|---|---|---|
| Hutto | 2018-11-01 → 2022-06-11 | 0 | 11 | **11** (11) | 794 | 783 |
| Manor | 2018-11-01 → 2022-06-11 | 186 | 186 | **0** (0) | 325 | 142 |
| Princeton | 2018-11-26 → 2022-07-04 | 2 | 25 | **23** (23) | 698 | 676 |

"Today" is the Overpass database state on 2026-12-20; exact timestamps are in [counts.json](osm/counts.json).

The overlays below draw OSM on the 2022 NAIP image:
- **cyan:** buildings in OSM at the 2022 date;
- **yellow:** buildings added to OSM after the 2022 date that don't touch any 2018 OSM building.

![Princeton OSM](osm/princeton_tx.jpg)
![Hutto OSM](osm/hutto_tx.jpg)
![Manor OSM](osm/manor_tx.jpg)

**What they show:**
- **Princeton:** the hundreds of houses visible in July 2022 were added to OSM later. At the 2022 date only 25 buildings
  were mapped: the big-box store, a few houses on the northern edge, and 2 from 2018.
- **Hutto:** 11 of several hundred houses were mapped by June 2022.
- **Manor:** OSM at the 2022 date has the existing east-side subdivision (mapped before 2018) and none of the new
  south-west row houses or apartment buildings. Those were added later.
- **Later additions:** they line up closely with the houses in the 2022 image. Some, such as the commercial
  buildings in the north of Princeton, stand on what was still a construction site in 2022, so they were built
  after the image.

**Conclusion:** measured at the NAIP dates, OSM covers 11 of the new houses in Hutto, 0 in Manor and 23 in
Princeton. Hundreds are visible in each area. Recall measured against this would be nearly empty, and a
"predictions not touching any 2022 OSM building" precision proxy would call almost every correct detection a
false alarm. **Too thin to measure anything.**

## The option that remains (for your decision; not done)

OSM *today* maps the houses in these areas well. A check could therefore use today's OSM buildings, minus those
touching 2018 OSM buildings, as "new since 2018". Its known problems:
- **Buildings built after the 2022 image** are counted as new. That understates recall, and needs a filter: for
  example a later NAIP year, or excluding buildings on bare ground in 2022, which itself needs a rule.
- **Buildings that stood in 2018 but were mapped later** are counted as new, wherever 2018 OSM was incomplete.
- **Choosing areas by mapping completeness** could favour places that are easy to map.

Whether to build a protocol on this is a decision for review. Nothing has been scored.

## Reproduce

```bash
uv run python scripts/osm_check.py fetch    # 9 Overpass queries (3 areas x 2018 date, 2022 date, today) -> exports/osm/
uv run python scripts/osm_check.py render   # docs/osm/counts.json and the overlays
```

"Today" changes as OSM is edited, so a rerun will give different "today" counts.
