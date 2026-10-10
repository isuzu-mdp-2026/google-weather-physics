# Model E External Data Check — Short Report

2026-09-22. Model E was not changed.

## Findings

- The [Öko-Institut eActros study](https://www.oeko.de/fileadmin/oekodoc/Real-world-data-analysis-of-battery-electric-trucks.pdf) offers broad trends (R² ≈ 0.47), but no downloadable trip-level data were found. Its two-axis scatter plot cannot supply six-input Isuzu training records.
- [Fleet DNA](https://www.nlr.gov/transportation/fleettest-fleet-dna) Class 5 truck days have a median average speed of **30.4 km/h**, versus **49.8 km/h** for synthetic Model E segments. Different record units and diesel vehicles limit this to an input-bias signal. [Summary](../../analysis/results/fleet_dna_input_check.json).
- On a 5 km, 4% downhill leg, Model E gives **−0.999 kWh**. The physics generator gives **0 kWh after clamping**; neither is measured truth. Regression cases now capture this defect.
- [Amazon Last Mile](https://registry.opendata.aws/amazon-last-mile-challenges/) can support future offline tests of route order, travel time, time windows, and planned service time. It has no battery-energy labels.

## Next steps

Prevent negative energy in the future API, retaining the raw value and a warning. More data from the same synthetic generator cannot fix missing traffic and driver effects. Work with Donghua on stop, speed-variation, acceleration, and idle-time features, supported by Isuzu telemetry. Use Amazon to test routing and schedules, not energy accuracy.
