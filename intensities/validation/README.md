# External carbon-intensity consistency check

This artifact checks whether the ENTSO-E-derived model produces credible national carbon-intensity levels and trends for Germany, France, and Poland. It is an external consistency check, not a claim that either reference series is ground truth.

## The validation checks

### 1. Ember benchmark: are the national levels and annual trends plausible?

**Why:** [Ember Yearly Electricity Data](https://files.ember-energy.org/public-downloads/yearly_full_release_long_format.csv) is the closest public match to the model: both use national, production-based lifecycle emissions.

**Calculation:** For 2018–2024, the artifact compares generation-weighted national means and the seven annual values. It reports the signed level difference and Pearson and Spearman correlations.

**Result:** The model preserves the PL > DE > FR ordering. Its annual values follow Ember closely (Pearson \(r=0.985\)–\(0.998\)). Its period means differ by -4.8% for Germany, -27.4% for France, and +2.0% for Poland. Part of France's gap comes from the hydropower factor: with UNECE's average of its two plants (81 instead of 11), the French gap would be 14.0%. This is the primary paper result; `out/paper_table.csv` contains its unrounded values.

### 2. EEA check: do the annual trends agree with a second source?

**Why:** [EEA ENER038](https://www.eea.europa.eu/en/analysis/indicators/greenhouse-gas-emission-intensity-of-1) provides an independent trend check, but it is not an equivalent level benchmark. EEA measures combustion-related emissions over gross generation and assigns zero to nuclear and renewables, whereas the model uses lifecycle factors and ENTSO-E generation.

**Calculation:** The artifact compares paired annual values for finalized 2018–2023 data and then repeats the check including EEA's 2024 early estimate. The pinned EEA data do not contain annual generation denominators, so EEA period means and period-level differences are deliberately left blank.

**Result:** The annual correlations remain high (approximately 0.963–1.000). This supports trend consistency under a different data source, but not absolute calibration.

### 3. CCS sensitivity: how much would the capture variants change?

**Why:** UNECE assesses each coal and gas plant with and without carbon capture and storage (CCS). The study uses only the plants without it, because power plants with capture are rare and the three countries have none at commercial scale. Until December 2026 the study averaged both kinds, which lowered the factors.

**Calculation:** The `with_ccs` profile puts the capture variants back into the averages: 933 to 630 gCO2e/kWh for hard coal and coal-derived gas, and 430 to 280 gCO2e/kWh for gas and its fossil proxies. `factors.csv` pins both profiles.

**Result:** Relative to Ember, the capture variants would change the period differences from -4.8% to -17.5% for Germany, from -27.4% to -47.4% for France, and from +2.0% to -19.8% for Poland.

### 4. 2025 supplement: does one additional year change the conclusion?

**Why:** Extending the period checks whether the result depends on ending the analysis in 2024.

**Calculation:** The artifact repeats the Ember comparison over 2018–2025.

**Result:** The offsets and correlations change little. However, Ember's latest-year estimates may use monthly ENTSO-E data for France and Poland, so 2025 is less independent and is excluded from the paper result.

### 5. Fuel harmonization: is the gap mainly caused by emission factors?

**Why:** A difference in national intensity can come from different fuel factors or from different generation data. This check separates those explanations as far as the available categories allow.

**Calculation:** ENTSO-E sources are grouped into Ember's nine fuel categories. Ember's effective country-year factor for each fuel is then applied to the model's generation mix. The analysis covers 2018–2024; some provisional 2025 fuel rows have zero generation and zero emissions, making their effective factors undefined.

**Result:** After harmonization, the annual residual is about -5.3% to -0.4% for Germany and +2.4% to +5.2% for Poland, but remains -24.5% to -17.0% for France. The study factors already leave Germany and Poland close to this residual. In France, most of the gap remains after harmonization, so it comes from the generation data rather than from the factors. The French residual may also involve category mapping, source coverage, within-category technologies, and net-versus-gross accounting; the decomposition cannot identify one unique cause.

### 6. Generation coverage: are the datasets accounting for the same amount of electricity?

**Why:** Even identical emission factors can produce different national results if the two datasets cover different generation totals.

**Calculation:** `generation_coverage_pct` divides included ENTSO-E generation by Ember's reported national generation.

**Result:** Coverage is approximately 85–88% for Germany, 91–92% for France, and 89–92% for Poland. This is an energy-total comparison, not missing calendar time: the modeled series still contains a complete 15-minute calendar. Coverage differences may reflect source scope and net-versus-gross accounting, and their effect on intensity depends on which generation is absent.

## Run the validation

From the `experimental-artifacts` repository root:

```sh
python intensities/validate_carbon.py --output-dir intensities/validation/out
```

The command runs offline from committed inputs and replaces the generated files in `intensities/validation/out/`:

- `country_year.csv`: annual model, Ember, and EEA values by country and factor profile;
- `summary.csv`: primary and supplementary agreement statistics;
- `decomposition.csv`: factor sensitivity, fuel harmonization, and generation coverage for 2018–2024;
- `trace_reproduction.csv`: checks against the tracked four-decimal carbon traces;
- `paper_table.csv`: unrounded values for the compact paper table.

Run the offline regression suite with:

```sh
python -m unittest discover -s intensities/validation/tests -v
```

## Inputs and provenance

The filtered reference snapshots are committed as:

- `reference/ember_2026_de_fr_pl.csv`;
- `reference/eea_ener038_de_fr_pl.csv`.

`reference/sources.json` records the source URLs, retrieval dates, methodology versions, licenses, transformations, qualifications, and SHA-256 checksums. The standard validation requires no network access.

## Aggregation

For country \(c\), year \(y\), and factor profile \(p\), modeled national intensity is total modeled emissions divided by total included generation:

\[
I_{c,y,p} =
\frac{
  \sum_{t \in \mathcal{T}_{c,y}} \sum_f G_{c,t,f} EF_{p,f}\,\Delta t
}{
  \sum_{t \in \mathcal{T}_{c,y}} \sum_f G_{c,t,f}\,\Delta t
}.
\]

Here, \(\mathcal{T}_{c,y}\) contains the complete 15-minute local-calendar timestamps for country \(c\) in year \(y\).

In the equation:

- \(G_{c,t,f}\) is the generation reported for country \(c\), timestamp \(t\), and ENTSO-E production source \(f\), measured as average power in MW;
- \(EF_{p,f}\) is the lifecycle carbon-emission factor assigned to source \(f\) under factor profile \(p\), in gCO2e/kWh;
- \(\Delta t\) is the duration represented by one sample: 0.25 hours for the 15-minute series. Thus, \(G_{c,t,f}\Delta t\) is the generated energy for that interval, with the common MW-to-kWh conversion cancelling between the numerator and denominator.

The 2018–2024 period means use the same total-emissions-over-total-generation construction across years. They are not arithmetic means of the 15-minute intensity samples; that temporal mean is a scheduler-facing signal descriptor, not the national benchmark statistic.

## Interpretation and limits

The comparison can support two limited observations: the model preserves the PL > DE > FR ordering, and its annual variation follows the external series closely. Under the documented study factors, the level is within 5% of Ember for Germany and Poland and 27% below it for France.

The check does not validate:

- absolute calibration or 15-minute fluctuations;
- marginal or consumption-based emissions;
- imported electricity or avoided real-world emissions;
- water intensity.

Observed gaps may reflect emission factors, fuel-category mapping, incomplete generation coverage, and net-versus-gross accounting. The results should therefore be described as external consistency evidence rather than complete validation of the environmental model.
