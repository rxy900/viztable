#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import polars as pl

DATA_ROOT = Path(os.environ.get("VIZTABLE_DATA_ROOT", "data"))

DATASETS = {
    "co2": {
        "name": "OWID CO2 (50K rows × 79 cols)",
        "data": str(DATA_ROOT / "co2-data/owid-co2-data.csv"),
        "metadata": str(DATA_ROOT / "co2-data/owid-co2-codebook.csv"),
    },
    "abalone": {
        "name": "Abalone (4177 rows × 9 cols)",
        "data": str(DATA_ROOT / "abalone/abalone.data"),
        "metadata": str(DATA_ROOT / "abalone/abalone.names"),
    },
    "wine": {
        "name": "Wine (178 rows × 14 cols)",
        "data": str(DATA_ROOT / "wine/wine.data"),
        "metadata": str(DATA_ROOT / "wine/wine.names"),
    },
}

DEFAULT_DATASET = "co2"

DEFAULT_HOST = os.environ.get("LOCALLM_HOST", "localhost")
DEFAULT_PORT = int(os.environ.get("LOCALLM_PORT", "11434"))

ENGINE_CHOICES = ("direct", "compute", "auto", "dfagent")

MAX_METADATA_CHARS = 16000

DATASET_GROUPS = {
    "co2": ["cA", "cB", "cC", "cD", "cE"],
    "abalone": ["aA", "aB", "aC", "aD", "aE"],
    "wine": ["wA", "wB", "wC", "wD", "wE"],
}

GROUP_A_FACTUAL_RETRIEVAL = {
    "name": "Factual Retrieval (CO2)",
    "description": "Exact value lookups from specific rows. Requires finding a precise value for a given entity and time.",
    "questions": [
        {"id": "A1", "q": "What is Australia's CO2 emissions in the year 2020?", "truth": "~398.5 Mt"},
        {"id": "A2", "q": "What is China's population in 2022?", "truth": "~1.412 billion"},
        {"id": "A3", "q": "What is the GDP of Germany in 2019?", "truth": "Check gdp column, country=Germany, year=2019"},
        {"id": "A4", "q": "What is India's CO2 per capita in 2021?", "truth": "~1.9 t/person"},
        {"id": "A5", "q": "What is the cement CO2 emissions of Japan in 2018?", "truth": "Check cement_co2, country=Japan, year=2018"},
        {"id": "A6", "q": "What is Brazil's share of global CO2 in 2020?", "truth": "Check share_global_co2, country=Brazil, year=2020"},
        {"id": "A7", "q": "How much CO2 did Russia emit from gas in 2015?", "truth": "Check gas_co2, country=Russia, year=2015"},
        {"id": "A8", "q": "What is the United Kingdom's cumulative CO2 as of 2023?", "truth": "~80,000 Mt"},
        {"id": "A9", "q": "What is France's CO2 per unit energy in 2019?", "truth": "Check co2_per_unit_energy, country=France, year=2019"},
        {"id": "A10", "q": "What is Canada's total greenhouse gas emissions (total_ghg) in 2022?", "truth": "Check total_ghg, country=Canada, year=2022"},
    ],
}

GROUP_B_COMPUTATIONAL = {
    "name": "Computational (CO2)",
    "description": "Aggregations, rankings, ratios, and comparisons requiring exact computation across many rows.",
    "questions": [
        {"id": "B1", "q": "Which 5 countries have the highest cumulative CO2 emissions? Exclude aggregate regions (filter: iso_code is not null).", "truth": "USA, China, Russia, Germany, UK"},
        {"id": "B2", "q": "What is the total global CO2 emissions in 2022? Sum only country-level rows (iso_code not null).", "truth": "~37,000 Mt"},
        {"id": "B3", "q": "What percentage of global cumulative CO2 does the United States account for?", "truth": "~25%"},
        {"id": "B4", "q": "Which country had the highest CO2 growth rate (co2_growth_prct) in 2023? Exclude rows where iso_code is null.", "truth": "Varies — check data"},
        {"id": "B5", "q": "Compare per-capita CO2 emissions of China, United States, India, and Germany in 2022.", "truth": "US ~14, China ~8, Germany ~8, India ~2 t/person"},
        {"id": "B6", "q": "What are the top 10 countries by CO2 emissions from coal in 2022?", "truth": "China, India, USA, Japan, ... (check coal_co2)"},
        {"id": "B7", "q": "How many countries have cumulative CO2 emissions exceeding 10,000 million tonnes?", "truth": "Count where cumulative_co2 > 10000 and iso_code not null"},
        {"id": "B8", "q": "What is the average CO2 per GDP across all countries in 2020? Exclude nulls.", "truth": "Check mean of co2_per_gdp where year=2020 and iso_code not null"},
        {"id": "B9", "q": "Which 5 countries reduced their CO2 emissions the most (largest negative co2_growth_abs) in 2020?", "truth": "Likely pandemic-affected countries"},
        {"id": "B10", "q": "What is the ratio of China's CO2 to the United States' CO2 in 2022?", "truth": "~2.3:1"},
    ],
}

GROUP_C_PATTERN_INSIGHT = {
    "name": "Pattern & Insight (CO2)",
    "description": "Trends, anomalies, and structural observations requiring analysis across time or categories.",
    "questions": [
        {"id": "C1", "q": "How has India's annual CO2 emissions changed from 2000 to 2023? Describe the trend.", "truth": "Roughly tripled from ~1000 to ~3000 Mt, steady increase"},
        {"id": "C2", "q": "In which year did the United Kingdom's CO2 emissions peak, and what was the value?", "truth": "~1971, ~660 Mt"},
        {"id": "C3", "q": "Has global CO2 emissions been increasing or decreasing in the last 5 years (2019-2023)?", "truth": "Dip in 2020 (COVID), recovery and increase since"},
        {"id": "C4", "q": "Which countries show a consistent decline in CO2 emissions over the last 20 years?", "truth": "UK, Germany, France, US (partially)"},
        {"id": "C5", "q": "Is there a correlation between GDP and CO2 emissions across countries in 2022?", "truth": "Positive but not linear — high GDP countries vary widely in per-capita CO2"},
        {"id": "C6", "q": "How has the share of coal CO2 vs oil CO2 changed globally from 1990 to 2022?", "truth": "Coal share increased (driven by China/India), oil relatively stable"},
        {"id": "C7", "q": "What was the impact of COVID-19 on global CO2 emissions in 2020?", "truth": "~5-6% drop globally, recovered by 2021"},
        {"id": "C8", "q": "Which continent has shown the fastest CO2 growth over the last decade?", "truth": "Asia (driven by China and India)"},
        {"id": "C9", "q": "How does CO2 per capita change as countries develop (GDP increases)?", "truth": "Generally increases with GDP, but peaks and declines for highest-income countries (EKC hypothesis)"},
        {"id": "C10", "q": "Are there any countries where CO2 emissions have decoupled from GDP growth since 2000?", "truth": "UK, Germany, Sweden — GDP grew while emissions fell"},
    ],
}

GROUP_D_EXPLORATORY_OPEN = {
    "name": "Exploratory & Open-ended (CO2)",
    "description": "Descriptive, structural, and multi-faceted questions requiring broad understanding of the dataset.",
    "questions": [
        {"id": "D1", "q": "What does this dataset contain? Describe its structure and key dimensions.", "truth": "50K rows, 79 cols, country/year/emissions data from 1750-2024"},
        {"id": "D2", "q": "Which columns have the most missing data, and why might that be?", "truth": "Many emission sub-categories are null for early years/small countries"},
        {"id": "D3", "q": "What are the main data sources used in this dataset?", "truth": "Global Carbon Budget, Maddison Project, EIA, Energy Institute"},
        {"id": "D4", "q": "How is this dataset organised — what are the primary key columns?", "truth": "country + year as composite key; iso_code for country identification"},
        {"id": "D5", "q": "What types of emissions are tracked in this dataset?", "truth": "CO2 by source (coal, oil, gas, cement, flaring, land-use), plus total GHG"},
        {"id": "D6", "q": "What time period does this dataset cover, and how has coverage changed?", "truth": "1750-2024; sparse before 1900, comprehensive after 1950"},
        {"id": "D7", "q": "What are the aggregate regions in this dataset and how can they be identified?", "truth": "World, OECD, EU-27, etc. — identified by null iso_code"},
        {"id": "D8", "q": "What normalised metrics are available (per capita, per GDP, per unit energy)?", "truth": "co2_per_capita, co2_per_gdp, co2_per_unit_energy, share_global_*"},
        {"id": "D9", "q": "What is the relationship between the different CO2 measurement columns?", "truth": "co2 = fossil only; co2_including_luc adds land-use; cumulative_co2 = running total"},
        {"id": "D10", "q": "If I wanted to study emissions inequality between countries, which columns would be most useful?", "truth": "co2_per_capita, share_global_co2, population, gdp, cumulative share columns"},
    ],
}

ALL_GROUPS = {
    "cA": GROUP_A_FACTUAL_RETRIEVAL,
    "cB": GROUP_B_COMPUTATIONAL,
    "cC": GROUP_C_PATTERN_INSIGHT,
    "cD": GROUP_D_EXPLORATORY_OPEN,
}

ABALONE_A_FACTUAL = {
    "name": "Factual Retrieval (Abalone)",
    "description": "Exact lookups and value extraction from the abalone dataset.",
    "questions": [
        {"id": "aA1", "q": "How many abalone samples are in the dataset?", "truth": "4177"},
        {"id": "aA2", "q": "What is the maximum number of rings in the dataset?", "truth": "29"},
        {"id": "aA3", "q": "What is the minimum height recorded?", "truth": "0.0"},
        {"id": "aA4", "q": "How many male (M) abalone are in the dataset?", "truth": "1528"},
        {"id": "aA5", "q": "How many female (F) abalone are there?", "truth": "1307"},
        {"id": "aA6", "q": "How many infant (I) abalone are there?", "truth": "1342"},
        {"id": "aA7", "q": "What is the heaviest whole weight in the dataset?", "truth": "2.8255"},
        {"id": "aA8", "q": "What is the mean shell weight?", "truth": "~0.239"},
        {"id": "aA9", "q": "What is the longest shell measurement (Length) recorded?", "truth": "0.815"},
        {"id": "aA10", "q": "How many abalone have exactly 9 rings?", "truth": "689"},
    ],
}

ABALONE_B_COMPUTATIONAL = {
    "name": "Computational (Abalone)",
    "description": "Aggregations, rankings, and statistical computations on abalone data.",
    "questions": [
        {"id": "aB1", "q": "What is the average number of rings for each sex category (M, F, I)?", "truth": "M~10.7, F~11.1, I~7.9"},
        {"id": "aB2", "q": "Which sex category has the highest average whole weight?", "truth": "F (female)"},
        {"id": "aB3", "q": "What is the correlation between shell weight and rings?", "truth": "~0.628"},
        {"id": "aB4", "q": "What is the ratio of shucked weight to whole weight on average?", "truth": "~0.43"},
        {"id": "aB5", "q": "What are the top 5 heaviest abalone by whole weight? Report their sex and rings.", "truth": "Various, whole_weight > 2.5"},
        {"id": "aB6", "q": "What is the standard deviation of length for each sex?", "truth": "M~0.10, F~0.10, I~0.11"},
        {"id": "aB7", "q": "How many abalone have rings greater than 15 (i.e., age > 16.5 years)?", "truth": "Count where rings > 15"},
        {"id": "aB8", "q": "What percentage of the dataset are infants?", "truth": "~32.1%"},
        {"id": "aB9", "q": "What is the median diameter for female abalone?", "truth": "~0.435"},
        {"id": "aB10", "q": "Which ring count (age class) has the most specimens?", "truth": "9 rings (689 specimens)"},
    ],
}

ABALONE_C_PATTERN = {
    "name": "Pattern & Insight (Abalone)",
    "description": "Patterns, relationships, and analytical observations in abalone data.",
    "questions": [
        {"id": "aC1", "q": "How does whole weight change as the number of rings increases? Describe the trend.", "truth": "Increases with rings up to ~15, then plateaus or slight decline"},
        {"id": "aC2", "q": "Is there a size difference between male and female abalone? Compare length and diameter.", "truth": "Females slightly larger on average"},
        {"id": "aC3", "q": "Are there any outliers in height? What makes them unusual?", "truth": "A few with height > 0.5 (normal range 0-0.25) — likely measurement errors"},
        {"id": "aC4", "q": "Which physical measurement is the best predictor of rings (age)?", "truth": "Shell weight (correlation 0.628)"},
        {"id": "aC5", "q": "Do infants follow the same weight-to-size ratio as adults?", "truth": "Similar ratio but infants are more compact"},
        {"id": "aC6", "q": "Is there a plateau in growth? At what ring count does growth appear to slow?", "truth": "Around 10-12 rings, size growth rate decreases"},
        {"id": "aC7", "q": "What is the relationship between viscera weight and whole weight?", "truth": "Strong positive correlation (~0.9), viscera ~22% of whole weight"},
        {"id": "aC8", "q": "Are there any abalone with 0 height? How many and what might explain them?", "truth": "2 records with height=0.0 — likely data entry errors"},
        {"id": "aC9", "q": "How does the sex distribution change across different ring counts?", "truth": "Infants dominate low rings (3-7), adults dominate high rings"},
        {"id": "aC10", "q": "Is whole weight approximately the sum of shucked + viscera + shell weights?", "truth": "Close but whole > sum (includes water/blood loss during shucking)"},
    ],
}

ABALONE_D_EXPLORATORY = {
    "name": "Exploratory & Open-ended (Abalone)",
    "description": "Descriptive and structural questions about the abalone dataset.",
    "questions": [
        {"id": "aD1", "q": "What does this dataset contain? Describe its structure and purpose.", "truth": "4177 abalone specimens, 8 physical measurements + rings (age proxy)"},
        {"id": "aD2", "q": "What is the target variable and how does it relate to the animal's age?", "truth": "Rings; age = rings + 1.5 years"},
        {"id": "aD3", "q": "Are there any missing values in this dataset?", "truth": "No (all complete)"},
        {"id": "aD4", "q": "What measurement units are used for each column?", "truth": "Length/Diameter/Height: mm (scaled/200), Weights: grams (scaled/200), Rings: integer count"},
        {"id": "aD5", "q": "What are the three sex categories and what do they represent?", "truth": "M=male, F=female, I=infant (sex not determined)"},
        {"id": "aD6", "q": "Is this dataset balanced across sex categories?", "truth": "Roughly: M=1528, F=1307, I=1342"},
        {"id": "aD7", "q": "What is the range of ages (years) represented?", "truth": "2.5 years (1 ring) to 30.5 years (29 rings)"},
        {"id": "aD8", "q": "Which columns are weight measurements and which are size measurements?", "truth": "Size: Length, Diameter, Height; Weight: Whole, Shucked, Viscera, Shell"},
        {"id": "aD9", "q": "What would be a good approach to predict age from this data?", "truth": "Regression on physical measurements; shell weight is strongest predictor"},
        {"id": "aD10", "q": "What are the main challenges in predicting abalone age from this data?", "truth": "Overlapping distributions, plateau at older ages, outliers in height"},
    ],
}

ABALONE_GROUPS = {
    "aA": ABALONE_A_FACTUAL,
    "aB": ABALONE_B_COMPUTATIONAL,
    "aC": ABALONE_C_PATTERN,
    "aD": ABALONE_D_EXPLORATORY,
}

ALL_GROUPS.update(ABALONE_GROUPS)

WINE_A_FACTUAL = {
    "name": "Factual Retrieval (Wine)",
    "description": "Exact lookups and single-value extraction from the wine dataset.",
    "questions": [
        {"id": "wA1", "q": "How many wine samples are in the dataset?", "truth": "178"},
        {"id": "wA2", "q": "How many samples belong to Class 1?", "truth": "59"},
        {"id": "wA3", "q": "How many samples belong to Class 2?", "truth": "71"},
        {"id": "wA4", "q": "How many samples belong to Class 3?", "truth": "48"},
        {"id": "wA5", "q": "What is the highest Alcohol value in the dataset?", "truth": "14.83"},
        {"id": "wA6", "q": "What is the lowest Alcohol value in the dataset?", "truth": "11.03"},
        {"id": "wA7", "q": "What is the maximum Proline value recorded?", "truth": "1680"},
        {"id": "wA8", "q": "What is the minimum Proline value recorded?", "truth": "278"},
        {"id": "wA9", "q": "What is the mean Magnesium content across all samples?", "truth": "99.74"},
        {"id": "wA10", "q": "What is the lowest Hue value in the dataset?", "truth": "0.48"},
    ],
}

WINE_B_COMPUTATIONAL = {
    "name": "Computational (Wine)",
    "description": "Aggregations, rankings, and statistics requiring computation across rows.",
    "questions": [
        {"id": "wB1", "q": "What is the mean Alcohol content for each Class (1, 2, 3)?", "truth": "1:13.74, 2:12.28, 3:13.15"},
        {"id": "wB2", "q": "What is the mean Proline for each Class?", "truth": "1:1116, 2:520, 3:630"},
        {"id": "wB3", "q": "What is the mean Flavanoids for each Class?", "truth": "1:2.98, 2:2.08, 3:0.78"},
        {"id": "wB4", "q": "Which Class has the highest average Alcohol content?", "truth": "Class 1 (13.74)"},
        {"id": "wB5", "q": "How many samples have Proline greater than 1000?", "truth": "43"},
        {"id": "wB6", "q": "What percentage of the dataset belongs to Class 2?", "truth": "39.9%"},
        {"id": "wB7", "q": "What is the correlation between Total phenols and Flavanoids?", "truth": "0.865"},
        {"id": "wB8", "q": "What is the standard deviation of Alcohol within each Class?", "truth": "1:0.46, 2:0.54, 3:0.53"},
        {"id": "wB9", "q": "What is the median Hue for each Class?", "truth": "1:1.07, 2:1.04, 3:0.66"},
        {"id": "wB10", "q": "What are the three highest Proline values, and which Class does each belong to?", "truth": "1680, 1547, 1515 — all Class 1"},
    ],
}

WINE_C_PATTERN = {
    "name": "Pattern & Insight (Wine)",
    "description": "Relationships, separability, and analytical observations across features.",
    "questions": [
        {"id": "wC1", "q": "Which two chemical measurements are most strongly positively correlated?", "truth": "Total phenols & Flavanoids (0.865)"},
        {"id": "wC2", "q": "Which pair of measurements shows the strongest negative correlation?", "truth": "Malic acid & Hue (-0.561)"},
        {"id": "wC3", "q": "Which single measurement best separates the three Classes?", "truth": "Flavanoids (largest between/within spread)"},
        {"id": "wC4", "q": "How does Flavanoids content differ across the three Classes? Describe the trend.", "truth": "Declines sharply: 2.98 -> 2.08 -> 0.78"},
        {"id": "wC5", "q": "Is Class 2 intermediate between Classes 1 and 3 on Alcohol content?", "truth": "No — Class 2 is lowest (12.28); order is 1 > 3 > 2"},
        {"id": "wC6", "q": "Are Alcohol and Proline related? Describe the relationship.", "truth": "Positive, moderate (r=0.644)"},
        {"id": "wC7", "q": "Which Class has the most distinctive Proline signature, and why?", "truth": "Class 1 — mean 1116 vs 520/630"},
        {"id": "wC8", "q": "Do Color intensity and Hue move together or in opposition?", "truth": "Opposition (r=-0.522)"},
        {"id": "wC9", "q": "Which measurements show almost no ability to distinguish the Classes?", "truth": "Ash and Magnesium (lowest separation ratios)"},
        {"id": "wC10", "q": "Based on the data, would a classifier separating these three cultivars be easy or hard? Justify.", "truth": "Easy — several features separate classes cleanly (documented as well-posed)"},
    ],
}

WINE_D_EXPLORATORY = {
    "name": "Exploratory & Open-ended (Wine)",
    "description": "Descriptive and structural questions about the wine dataset.",
    "questions": [
        {"id": "wD1", "q": "What does this dataset contain? Describe its structure and purpose.", "truth": "178 wines, 13 chemical measures, 3 cultivars from one Italian region"},
        {"id": "wD2", "q": "What is the target variable and what do its values mean?", "truth": "Class (1/2/3) — three different cultivars"},
        {"id": "wD3", "q": "Are there any missing values in this dataset?", "truth": "None"},
        {"id": "wD4", "q": "How many features are available for classification, excluding the class label?", "truth": "13"},
        {"id": "wD5", "q": "Where does this data come from and how was it produced?", "truth": "Chemical analysis; Forina et al., PARVUS, Genoa Italy; via Aeberhard 1991"},
        {"id": "wD6", "q": "Is the dataset balanced across the three Classes?", "truth": "Mildly imbalanced: 59 / 71 / 48"},
        {"id": "wD7", "q": "Which measurements are on very different numerical scales, and why does that matter?", "truth": "Proline (hundreds-thousands) vs Hue/phenols (~0-4); standardisation advised for scale-sensitive classifiers"},
        {"id": "wD8", "q": "What preprocessing would you recommend before modelling this data?", "truth": "Standardise features (documented recommendation)"},
        {"id": "wD9", "q": "What kinds of research question is this dataset suited to?", "truth": "Multiclass classification, chemometrics, classifier benchmarking"},
        {"id": "wD10", "q": "What are the limitations of this dataset for drawing broader conclusions?", "truth": "Small n, single region, only 13 of ~30 original variables retained"},
    ],
}

WINE_GROUPS = {
    "wA": WINE_A_FACTUAL,
    "wB": WINE_B_COMPUTATIONAL,
    "wC": WINE_C_PATTERN,
    "wD": WINE_D_EXPLORATORY,
}

GROUP_E_PROVENANCE = {
    "name": "Provenance & Documentation (CO2)",
    "description": "Questions answerable only from the codebook: sources, units, "
                   "definitions, licensing. No query plan can express these.",
    "questions": [
        {"id": "E1",  "q": "What is the data source for the co2 column?",
         "truth": "Global Carbon Budget (2025)"},
        {"id": "E2",  "q": "Which organisation provides the population figures in this dataset?",
         "truth": "Population based on various sources (2024), via Our World in Data"},
        {"id": "E3",  "q": "According to the documentation, what is the unit of the co2 column?",
         "truth": "Million tonnes (Mt) of CO2"},
        {"id": "E4",  "q": "Where does the GDP data come from?",
         "truth": "Bolt and van Zanden - Maddison Project Database 2023"},
        {"id": "E5",  "q": "How does the codebook define co2_including_luc?",
         "truth": "Annual CO2 emissions including land-use change"},
        {"id": "E6",  "q": "What is the documented source of the energy-related columns?",
         "truth": "U.S. Energy Information Administration - International Energy Data; Energy Institute"},
        {"id": "E7",  "q": "How should this dataset be cited?",
         "truth": "Our World in Data CO2 and Greenhouse Gas Emissions dataset; Global Carbon Budget"},
        {"id": "E8",  "q": "What does the documentation say the iso_code column contains?",
         "truth": "ISO 3166-1 alpha-3 three-letter country codes"},
        {"id": "E9",  "q": "Which source is credited for the national contributions to climate change data?",
         "truth": "Jones et al. - National contributions to climate change (2025)"},
        {"id": "E10", "q": "What is the documented description of the country column?",
         "truth": "Geographic location"},
    ],
}

ABALONE_E_PROVENANCE = {
    "name": "Provenance & Documentation (Abalone)",
    "description": "Questions answerable only from abalone.names: origin, donor, "
                   "prior usage, units. No query plan can express these.",
    "questions": [
        {"id": "aE1",  "q": "Who were the original owners of this database?",
         "truth": "Marine Resources Division, Marine Research Laboratories - Taroona, "
                  "Dept of Primary Industry and Fisheries, Tasmania"},
        {"id": "aE2",  "q": "Who donated this dataset and from which institution?",
         "truth": "Sam Waugh, Department of Computer Science, University of Tasmania"},
        {"id": "aE3",  "q": "When was this dataset received?",
         "truth": "December 1995"},
        {"id": "aE4",  "q": "In which country was this data collected?",
         "truth": "Australia (Tasmania)"},
        {"id": "aE5",  "q": "According to the documentation, what scaling was applied to the measurements?",
         "truth": "Continuous values scaled by dividing by 200"},
        {"id": "aE6",  "q": "What prior published work used this dataset?",
         "truth": "Waugh (1995) PhD thesis 'Extending and benchmarking Cascade-Correlation'"},
        {"id": "aE7",  "q": "What test-set performance did Cascade-Correlation achieve according to the documentation?",
         "truth": "24.86% (no hidden nodes), 26.25% (5 hidden nodes)"},
        {"id": "aE8",  "q": "How does the documentation say age is derived from the rings measurement?",
         "truth": "Age in years = rings + 1.5"},
        {"id": "aE9",  "q": "What does the documentation say about missing attribute values?",
         "truth": "None"},
        {"id": "aE10", "q": "What train/test split does the documentation describe for prior usage?",
         "truth": "First 3133 examples for training, final 1044 for testing"},
    ],
}

WINE_E_PROVENANCE = {
    "name": "Provenance & Documentation (Wine)",
    "description": "Questions answerable only from wine.names: sources, prior "
                   "usage, reported classifier results. No query plan applies.",
    "questions": [
        {"id": "wE1",  "q": "Who are the original sources of this dataset?",
         "truth": "Forina, M. et al, PARVUS, Institute of Pharmaceutical and Food "
                  "Analysis and Technologies, Genoa, Italy"},
        {"id": "wE2",  "q": "In which city and country was this data produced?",
         "truth": "Genoa, Italy"},
        {"id": "wE3",  "q": "According to the documentation section 2 (Sources), who is "
                            "the contact for this dataset and what date is given?",
         "truth": "Stefan Aeberhard (stefan@coral.cs.jcu.edu.au); July 1991"},
        {"id": "wE4",  "q": "What is the full title of this database according to the documentation?",
         "truth": "Wine recognition data"},
        {"id": "wE5",  "q": "What classification accuracy does the documentation report for RDA?",
         "truth": "100% correct classification"},
        {"id": "wE6",  "q": "Which classifiers are compared in the documented past usage, and with what results?",
         "truth": "RDA 100%, QDA 99.4%, LDA 98.9%, 1NN 96.1%"},
        {"id": "wE7",  "q": "What validation technique did the documented prior results use?",
         "truth": "Leave-one-out"},
        {"id": "wE8",  "q": "How does the documentation characterise the difficulty of this problem?",
         "truth": "Well posed with well behaved class structures; good for first "
                  "testing of a classifier but not very challenging"},
        {"id": "wE9",  "q": "Who is credited in the documentation with donating the "
                            "attribute list?",
         "truth": "Riccardo Leardi (riclea@anchem.unige.it)"},
        {"id": "wE10", "q": "Which institution are the authors of the documented past usage affiliated with?",
         "truth": "James Cook University of North Queensland"},
    ],
}

ALL_GROUPS.update(WINE_GROUPS)

ALL_GROUPS.update({
    "cE": GROUP_E_PROVENANCE,
    "aE": ABALONE_E_PROVENANCE,
    "wE": WINE_E_PROVENANCE,
})

GROUP_ALIASES = {"A": "cA", "B": "cB", "C": "cC", "D": "cD"}

def resolve_group_key(key: str) -> str:
    return GROUP_ALIASES.get(key, key)

def build_metadata_context(metadata_path: str) -> str:
    path = Path(metadata_path)
    if not path.exists():
        return ""

    if path.suffix in ('.csv', '.tsv'):
        md = pd.read_csv(metadata_path)
        lines = ["## Column Metadata (codebook)\n"]
        for _, row in md.iterrows():
            first_col = row.iloc[0] if 'column' not in md.columns else row['column']
            parts = [f"**{first_col}**"]
            for field in ("title", "description", "unit", "source"):
                val = row.get(field, "")
                if pd.notna(val) and str(val).strip():
                    parts.append(f"{field}: {val}")
            lines.append("  - " + " | ".join(parts))
        return "\n".join(lines)

    text = path.read_text(errors='replace')
    if len(text) > MAX_METADATA_CHARS:
        text = text[:MAX_METADATA_CHARS] + "\n... (truncated)"
    return f"## Dataset Documentation\n\n```\n{text}\n```"

def load_dataset(dataset_key: str) -> tuple:
    ds = DATASETS[dataset_key]
    data_path = ds["data"]
    metadata_path = ds["metadata"]

    df_polars = pl.read_csv(data_path, infer_schema_length=10000)
    df_pandas = df_polars.to_pandas()

    metadata_context = build_metadata_context(metadata_path)

    info_str = f"{ds['name']}: {df_polars.shape[0]:,} rows × {df_polars.shape[1]} cols"
    return df_polars, df_pandas, metadata_context, info_str

def setup_locallm(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, model: str | None = None):
    import sys as _sys, os as _osp; _sys.path.insert(0, _osp.path.dirname(_osp.path.dirname(_osp.path.abspath(__file__))))  # repo root (script moved under benchmark/)
    from viztable.llm import get_llm
    return get_llm(host=host, port=port, model=model)

def list_served_models(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> list:
    import json as _json
    from urllib.error import URLError
    from urllib.request import Request, urlopen

    url = f"http://{host}:{port}/v1/models"
    try:
        with urlopen(Request(url, method="GET"), timeout=10) as resp:
            data = _json.loads(resp.read().decode("utf-8"))
    except (URLError, OSError, _json.JSONDecodeError):
        return []
    return [m.get("id") for m in data.get("data", [])]

def served_ok(expected_model: str, served_ids: list) -> bool:
    needle = (expected_model or "").lower()
    if not needle:
        return True
    return any(needle in (s or "").lower() for s in served_ids)

def setup_dfagent(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
    from langchain_openai import ChatOpenAI
    from dfagent import DFAgent
    llm = ChatOpenAI(base_url=f"http://{host}:{port}/v1", api_key="llamacpp",
                     model="ignore", temperature=0.3, max_tokens=4096)
    return DFAgent(llm=llm)

def setup_pandasai(metadata_context: str = '',
                   host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                   model: str | None = None):
    from viztable.llm.pandasai_adapter import build_pandasai
    return build_pandasai(metadata_context=metadata_context,
                          host=host, port=port, model=model)

def run_direct(llm, df_pandas, question, metadata_context, max_rows=None):
    from viztable.llm.analysis import direct_query
    t0 = time.time()
    answer = direct_query(llm, df_pandas, question, metadata_context=metadata_context,
                          max_rows=max_rows)
    return {"answer": answer, "time_s": time.time() - t0, "engine": "direct"}

def run_compute(llm, df_polars, question, metadata_context):
    from viztable.llm.compute import compute_query
    t0 = time.time()
    answer = compute_query(llm, df_polars, question,
                           metadata_context=metadata_context)
    return {"answer": answer, "time_s": time.time() - t0, "engine": "compute"}

def run_auto(llm, df_polars, question, metadata_context,
             context_rows=None, context_budget=None, classifier=None):
    from viztable.llm.compute import auto_query
    t0 = time.time()
    answer = auto_query(llm, df_polars, question,
                        metadata_context=metadata_context,
                        context_rows=context_rows, context_budget=context_budget,
                        classifier=classifier)
    return {"answer": answer, "time_s": time.time() - t0, "engine": "auto"}

def run_dfagent(agent, df_pandas, question, metadata_context):
    q = f"{metadata_context}\n\n{question}" if metadata_context else question
    t0 = time.time()
    answer, thinking = agent.query_with_thinking(df_pandas, q)
    return {"answer": answer, "thinking": thinking, "time_s": time.time() - t0, "engine": "dfagent"}

def run_pandasai(agent, df_pandas, question, metadata_context):
    t0 = time.time()
    answer, _ = agent.query_with_thinking(df_pandas, question)
    return {"answer": answer, "time_s": time.time() - t0, "engine": "pandasai"}

def run_dataset(dataset, groups, engines, max_questions, output_file,
                host=DEFAULT_HOST, port=DEFAULT_PORT,
                context_rows=None, context_budget=None, expected_model=None):
    print(f"{'='*70}")
    print(f"viztable Question Group Benchmark")
    print(f"{'='*70}")
    print(f"Dataset:   {dataset} — {DATASETS[dataset]['name']}")
    print(f"Data file: {DATASETS[dataset]['data']}")
    print(f"Metadata:  {DATASETS[dataset]['metadata']}")
    print(f"Groups:    {groups}")
    print(f"Engines:   {engines}")
    print(f"Questions: {max_questions or 10} per group")
    print(f"Server:    http://{host}:{port}")
    if context_rows:
        print(f"Context rows: {context_rows} (in-prompt inlining)")
    if context_budget and 'auto' in engines:
        print(f"Context budget: {context_budget} tokens (auto routes data→direct when it fits)")
    print(f"{'='*70}\n")

    print("Loading data + metadata...", end=" ", flush=True)
    df_polars, df_pandas, metadata_context, info_str = load_dataset(dataset)
    print(f"done")
    print(f"  Data:     {info_str}")
    print(f"  Metadata: {len(metadata_context)} chars")
    print()

    locallm, dfagent_inst = None, None
    if "direct" in engines or "compute" in engines:
        print("Setting up LocalLLM...", end=" ", flush=True)
        locallm = setup_locallm(host=host, port=port); print("done")
        served = list_served_models(host, port)
        served_ids = served or [locallm.model]
        if expected_model and not served_ok(expected_model, served_ids):
            raise RuntimeError(
                f"expected model '{expected_model}' is not served at "
                f"http://{host}:{port}; served: {served_ids or 'unknown'}"
            )
    if "dfagent" in engines:
        print("Setting up DFAgent...", end=" ", flush=True)
        dfagent_inst = setup_dfagent(host=host, port=port); print("done")
    print()

    all_results = {}
    total_start = time.time()

    for group_key in groups:
        group = ALL_GROUPS.get(group_key)
        if not group:
            print(f"Unknown group: {group_key}")
            continue

        questions = group["questions"][:max_questions] if max_questions else group["questions"]
        print(f"\n{'─'*70}")
        print(f"Group {group_key}: {group['name']}")
        print(f"  {group['description']}")
        print(f"{'─'*70}")

        group_results = []
        for i, qd in enumerate(questions, 1):
            qid, question = qd["id"], qd["q"]
            print(f"\n  [{qid}] {question[:75]}{'...' if len(question) > 75 else ''}")

            q_result = {"id": qid, "question": question,
                        "ground_truth": qd["truth"], "engines": {}}

            for engine in engines:
                try:
                    if engine == "direct":
                        r = run_direct(locallm, df_pandas, question, metadata_context,
                                       max_rows=context_rows)
                    elif engine == "compute":
                        r = run_compute(locallm, df_polars, question, metadata_context)
                    elif engine == "auto":
                        r = run_auto(locallm, df_polars, question, metadata_context,
                                     context_rows=context_rows,
                                     context_budget=context_budget)
                    elif engine == "dfagent":
                        r = run_dfagent(dfagent_inst, df_pandas, question, metadata_context)
                    else:
                        continue

                    q_result["engines"][engine] = r
                    ans_short = r["answer"].replace("\n", " ")[:55]
                    print(f"    {engine:8s} {r['time_s']:5.1f}s | {ans_short}...")

                except Exception as e:
                    q_result["engines"][engine] = {
                        "answer": f"ERROR: {e}", "time_s": 0, "engine": engine, "error": str(e)
                    }
                    print(f"    {engine:8s} ERROR: {str(e)[:60]}")

            group_results.append(q_result)
        all_results[group_key] = group_results

    total_elapsed = time.time() - total_start

    print(f"\n\n{'='*70}")
    print("SUMMARY: Average time (s) per group × engine")
    print(f"{'='*70}")
    print(f"{'Group':<25} ", end="")
    for e in engines:
        print(f"{e:<12}", end="")
    print()
    print("-" * (25 + 12 * len(engines)))

    for group_key in groups:
        group = ALL_GROUPS.get(group_key, {})
        results = all_results.get(group_key, [])
        print(f"{group_key}: {group.get('name',''):<20} ", end="")
        for engine in engines:
            times = [r["engines"][engine]["time_s"]
                     for r in results
                     if engine in r["engines"] and "error" not in r["engines"][engine]]
            avg = sum(times) / len(times) if times else -1
            if avg >= 0:
                print(f"{avg:>8.1f}s   ", end="")
            else:
                print(f"{'err':>8}    ", end="")
        print()

    print(f"\nTotal elapsed: {total_elapsed:.0f}s")

    model_id = locallm.model if locallm is not None else None
    served_ids = list_served_models(host, port) if locallm is not None else []
    output = {
        "metadata": {
            "dataset": dataset,
            "dataset_name": DATASETS[dataset]["name"],
            "data_file": DATASETS[dataset]["data"],
            "metadata_file": DATASETS[dataset]["metadata"],
            "model": model_id,
            "served_models": served_ids,
            "expected_model": expected_model,
            "data_shape": list(df_polars.shape),
            "metadata_chars": len(metadata_context),
            "groups_tested": groups,
            "engines_tested": engines,
            "questions_per_group": max_questions or 10,
            "total_time_s": total_elapsed,
            "server": f"http://{host}:{port}",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "context_rows": context_rows,
            "context_budget": context_budget,
        },
        "group_definitions": {k: {"name": v["name"], "description": v["description"]}
                              for k, v in ALL_GROUPS.items() if k in groups},
        "results": all_results,
    }
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to: {output_file}")
    return output, total_elapsed

def main():
    parser = argparse.ArgumentParser(description="Benchmark: Question Groups × Engines")
    parser.add_argument("--groups", type=str, default=None,
                        help="Comma-separated groups (CO2: cA..cD, Abalone: aA..aD, "
                             "Wine: wA..wD; default: auto from dataset). Only valid "
                             "with a single --dataset.")
    parser.add_argument("--engines", type=str, default="direct,compute,dfagent",
                        help="Comma-separated engines to test")
    parser.add_argument("--questions", type=int, default=None,
                        help="Max questions per group (default: all 10)")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET,
                        help="Dataset(s) to benchmark: co2, abalone, wine, "
                             "a comma-separated list, or 'all'")
    parser.add_argument("--output", type=str, default=None,
                        help="Output file. With multiple datasets this is treated as a "
                             "directory (default: current dir), one file per dataset.")
    parser.add_argument("--host", type=str, default=DEFAULT_HOST,
                        help=f"llama.cpp server host (default: {DEFAULT_HOST}, "
                             "or $LOCALLM_HOST)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"llama.cpp server port (default: {DEFAULT_PORT}, "
                             f"or $LOCALLM_PORT)")
    parser.add_argument("--model", type=str, default=None,
                        help="Expected model id served at --host:--port. If set, "
                             "the run fails when the served model does not match, "
                             "so a benchmark cannot silently run against the wrong "
                             "model. Matches case-insensitively against any served "
                             "id (including aliases).")
    parser.add_argument("--context-rows", type=int, default=None,
                        help="Inline up to N rows in the in-prompt engines "
                             "(`direct`, and `auto`'s in-prompt path). Long-context "
                             "experiment; default uses the 200-row cap / 50+50 sample.")
    parser.add_argument("--context-budget", type=int, default=None,
                        help="Token budget for `auto`: route a data question to the "
                             "in-prompt engine when the slab it would send fits B "
                             "tokens (long-context routing). Default off = published "
                             "baseline (data questions always query-plan).")
    args = parser.parse_args()

    if args.dataset.strip().lower() == "all":
        datasets = list(DATASETS.keys())
    else:
        datasets = [d.strip() for d in args.dataset.split(",") if d.strip()]

    unknown = [d for d in datasets if d not in DATASETS]
    if unknown:
        parser.error(f"unknown dataset(s): {', '.join(unknown)}. "
                     f"Choose from: {', '.join(DATASETS)}, or 'all'")
    if not datasets:
        parser.error("no dataset specified")

    if args.groups and len(datasets) > 1:
        parser.error("--groups cannot be combined with multiple datasets; "
                     "run one dataset at a time to select groups")

    engines = [e.strip() for e in args.engines.split(",")]

    bad_engines = [e for e in engines if e not in ENGINE_CHOICES]
    if bad_engines:
        parser.error(f"unknown engine(s): {', '.join(bad_engines)}. "
                     f"Choose from: {', '.join(ENGINE_CHOICES)}")

    def _is_dir_output(path_str: str | None) -> bool:
        if path_str is None:
            return True
        return not path_str.endswith(".json")

    if len(datasets) == 1 and not _is_dir_output(args.output):
        outputs = {datasets[0]: args.output}
    else:
        out_dir = Path(args.output) if args.output else Path(".")
        out_dir.mkdir(parents=True, exist_ok=True)
        outputs = {d: str(out_dir / f"benchmark_{d}_results.json") for d in datasets}

    if len(datasets) > 1:
        print(f"{'#'*70}")
        print(f"# Multi-dataset benchmark: {', '.join(datasets)}")
        print(f"# Engines: {', '.join(engines)}")
        print(f"# Server:  http://{args.host}:{args.port}")
        print(f"# Output:  {outputs[datasets[0]]}  (+{len(datasets)-1} more)")
        print(f"{'#'*70}\n")

    suite_start = time.time()
    summary = {}

    for n, dataset in enumerate(datasets, 1):
        if len(datasets) > 1:
            print(f"\n\n{'#'*70}")
            print(f"# [{n}/{len(datasets)}] Dataset: {dataset}")
            print(f"{'#'*70}\n")

        groups = ([resolve_group_key(g.strip()) for g in args.groups.split(",")]
                  if args.groups else DATASET_GROUPS[dataset])

        try:
            _, elapsed = run_dataset(dataset, groups, engines,
                                     args.questions, outputs[dataset],
                                     host=args.host, port=args.port,
                                     context_rows=args.context_rows,
                                     context_budget=args.context_budget,
                                     expected_model=args.model)
            summary[dataset] = {"status": "ok", "elapsed_s": elapsed,
                                "output": outputs[dataset]}
        except KeyboardInterrupt:
            print(f"\nInterrupted during '{dataset}'. Completed: "
                  f"{[d for d, s in summary.items() if s['status'] == 'ok']}")
            raise
        except Exception as e:
            print(f"\n!! Dataset '{dataset}' FAILED: {type(e).__name__}: {e}")
            summary[dataset] = {"status": "failed", "error": str(e),
                                "output": None}

    if len(datasets) > 1:
        total = time.time() - suite_start
        print(f"\n\n{'#'*70}")
        print("# SUITE SUMMARY")
        print(f"{'#'*70}")
        print(f"{'Dataset':<12}{'Status':<10}{'Time':>10}   Output")
        print("-" * 70)
        for d in datasets:
            s = summary.get(d, {"status": "skipped"})
            t = f"{s['elapsed_s']:.0f}s" if s.get("elapsed_s") else "-"
            print(f"{d:<12}{s['status']:<10}{t:>10}   {s.get('output') or ''}")
        print("-" * 70)
        print(f"Total elapsed: {total:.0f}s ({total/3600:.2f} h)")

        failed = [d for d, s in summary.items() if s["status"] != "ok"]
        if failed:
            print(f"\nFAILED: {', '.join(failed)}")
            return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
