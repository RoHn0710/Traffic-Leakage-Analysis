# Live Traffic Collector (Chennai by default, Bangalore optional)

Polls TomTom (flow, incidents) and Open-Meteo (weather) for 16 road points
(8 areas x 2 roads, the same shape as the Bangalore dataset) and stores
everything in SQLite, for the two-month real-data validation in the paper's
Future Work.

## Quick start
```bash
pip install requests pandas
export TOMTOM_API_KEY=your_key          # Windows: set TOMTOM_API_KEY=your_key
export TRAFFIC_CITY=chennai             # or bangalore (default: chennai)

python collector.py --verify            # FIRST: check each point landed on the right road
python collector.py --plan              # budget-safe polling interval
python collector.py --once              # one real cycle; check data/collector.log
python collector.py                     # run continuously; Ctrl+C stops cleanly

python collector.py --status            # progress: rows, days, gaps, API budget used

# when you want results (from the project folder, not traffic_collector):
python run_live.py                      # status + export CSV + live analysis in one step
# or step by step:
python traffic_collector/export.py --out Chennai_traffic_live.csv
python live_analysis.py --data Chennai_traffic_live.csv
python traffic_collector/test_collector.py     # offline tests, no key needed
```
Offline trial of everything: add `--mock` to `collector.py`.

## Using it with the rest of the project
* `export.py` writes the **same column names as `Banglore_traffic_Dataset.csv`**
  (`Area Name`, `Road/Intersection Name`, `Weather Conditions`,
  `Roadwork and Construction Activity`, `Incident Reports`, ...), plus extra
  columns (Hour, Weekday, Is Peak Hour, Precipitation mm, ...).
* **Mapping:** Average Speed and Travel Time Index come from TomTom flow.
  Incident Reports = accidents/hazards in the area (jams and roadworks excluded).
  Roadwork = "Yes" when TomTom reports an active road-works incident in the area.
  Weather Conditions = Clear / Overcast / Fog / Rain / Windy from Open-Meteo.
* **Not available from any free API**, so exported empty: Traffic Volume, Road
  Capacity Utilization, Environmental Impact, Public Transport Usage, Traffic
  Signal Compliance, Parking Usage, Pedestrian and Cyclist Count.
  `common.load_data()` and the scripts built on it need those columns, so they
  will not run on the live file. `live_analysis.py` is the live-data equivalent:
  Model A vs Model B, random 5-fold, temporal split and grouped-by-road 5-fold.

## Read before using the results in the paper
1. **Congestion Level is derived from speed** (`(1 - speed/free_flow) * 100`);
   there is no native label. Average Speed and Travel Time Index therefore
   define the label, so Model A is leaking by construction here (the same
   pattern as your derived-cause analysis). The informative result is Model B:
   how far context-only features (incidents, weather, time of day, area) beat
   the majority baseline. `live_analysis.py` also reports Model B without the
   time features, so you can see how much of it is just rush hour.
2. **TomTom jam incidents (category 6) are excluded** from Incident Reports
   because they describe congestion itself. They are stored in a separate
   column labelled "not a feature".
3. **Class balance will differ.** Most readings are free-flowing, so expect
   mostly Mild and few Critical rows. Compare against the majority baseline.
4. **Check terms of use** for storing TomTom data and for Open-Meteo's
   non-commercial tier. I did not verify TomTom's data-retention terms.

## Budget
TomTom's pricing page lists 20K Flow Segment Data and 2.5K Incident Details
requests per month on the free tier. With 16 points that allows a cycle about
every 39 minutes (~37/day, ~2,200 cycles in two months). The collector refuses
a shorter `--interval` unless you pass `--force`, and stops calling an API once
its monthly budget is used. Confirm your own plan's limits in the TomTom
dashboard and edit `MONTHLY_*_BUDGET` in `config.py`. Run it on an always-on
machine; gaps are harmless but shrink the dataset.

## Point coordinates
The road names and coordinates in `config.py` are approximate, written from
memory of the city's layout, not surveyed. `--verify` prints, for each point,
how far TomTom's matched road segment is from your point and its road class.
Anything marked CHECK should be fixed: open the point in a map, drop a pin on
the road you want, and paste the lat/lon back into `config.py`.

The incidents endpoint is the most likely thing to need adjusting: TomTom's docs
navigation marks one Incident Details variant as deprecated. If the first real
cycle logs `incidents failed`, flow and weather still collect.

## Files
`config.py` cities, points, budgets · `providers.py` API clients + mock ·
`storage.py` SQLite · `collector.py` loop, `--verify`, `--plan` ·
`export.py` CSV in the project's schema · `test_collector.py` offline tests ·
`../live_analysis.py` the analysis on live data · `../run_live.py` export + analysis in one command
