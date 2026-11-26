# Predicting Consumer-Loan Default at Origination

**Project Specification — Week 1**

Clément · Richard · Oussama · Adrian
Major: Data & Artificial Intelligence
ESILV — Machine Learning 2026 — N. Mellouli — 25 November 2026

> Markdown mirror of `report/Week1_Project_Specification.pdf`, compiled from
> `report/latex/week1_specification.tex`.

---

## 1. Topic and its link to the major

Our topic is **credit-risk scoring for consumer loans**: predicting, at the moment a loan
application is received, whether the borrower will default. The applied domain is finance, but the
work that makes it a Data & AI project is methodological and transfers to any tabular problem built
on records that accumulate over time:

- an audit of *what is genuinely known at decision time*, column by column, which is the only
  defence against target leakage on a dataset of this kind;
- an *out-of-time* validation protocol (train on past loan vintages, test on later ones) rather
  than the random split that the i.i.d. assumption would license;
- a controlled comparison of model families — linear, tree ensembles, one deep tabular
  architecture — under an identical hyper-parameter search budget;
- a *measurement* of how much leakage inflates a score, obtained by running the same pipeline with
  and without post-outcome columns, rather than a claim that we avoided it.

The team of four is organised into four chained modules, each consuming the previous one's output:
Oussama (data engineering and data quality), Clément (validation protocol and baseline), Richard
(AutoML pipeline), Adrian (advanced algorithm and evaluation). Reviews run in a cycle so that
nobody reviews their own upstream dependency.

## 2. Problem statement and research question

A marketplace lender assessing a 36-month unsecured consumer loan has, at the moment of the
application, only the information the applicant and the credit bureau provide. Lending Club
summarises its own view in a letter grade from A to G. We rebuild that assessment as a supervised
learning problem: estimate, from information available at that instant and from nothing else, the
probability that the borrower will fail to repay. The output is a *risk-ranking aid for a human
underwriter*, not an automatic approval, rejection or pricing system — the snapshot contains
accepted loans only, so it cannot speak for rejected applicants.

> *Can an automated, leakage-controlled machine-learning pipeline, restricted to information
> available at origination, rank 36-month loan applicants by default risk better than the lender's
> own credit grade — and does that advantage survive when the model is evaluated on later loan
> vintages than the ones it was trained on?*

**Why it matters.** The two errors are asymmetric — a charge-off destroys principal and harms the
borrower, a false alarm denies credit to someone who would have repaid — but this snapshot carries
no loss-given-default, no funding cost and therefore no defensible cost ratio, so we do not claim to
optimise profit or to pick a deployment threshold from these data. One consequence is still fixed
now, so that it cannot be rationalised away later: *accuracy is not an admissible metric here*,
since predicting "never defaults" for everyone already scores 85.97 % on the cohort.

**Formalisation.** Let $x_i$ be the feature vector of application $i$, built only from fields
recorded at or before its origination date $t_i$, and let $y_i = 1$ if the loan's recorded status at the December 2018 snapshot is
`Charged Off` or `Default`, and $y_i = 0$ if it is `Fully Paid`. We estimate

$$f(x) \approx \mathbb{P}(Y = 1 \mid X = x), \qquad \text{fitted on } \{t_i \le T_{\text{train}}\},
\quad \text{evaluated on } \{t_i > T_{\text{valid}}\}.$$

The task is binary classification with a calibrated probabilistic output, under the constraint that
every feature be measurable at $t_i$ — guaranteed by a column-by-column audit, not by reading
column names.

## 3. Dataset

The data has been collected and verified; the checksum below is recorded because a different
snapshot of the "same" dataset silently changes every number we report.

| | |
|---|---|
| Name | Lending Club accepted loans, 2007–2018 Q4 (published loan book of a US lender) |
| Access | Kaggle `wordsforthewise/lending-club` (version 3), also mirrored uncompressed at Hugging Face `codesignal/lending-club-loan-accepted`; listing metadata gives CC0 1.0 |
| File | `accepted_2007_to_2018Q4.csv` — 1.56 GiB, SHA-256 `3eae03c2…33d1f36a` |
| Raw size | 2,260,701 data lines (2,260,668 loans + 33 aggregate rows) × 151 columns, June 2007 to December 2018 |

We chose it for four reasons. Every loan carries its origination month, so an out-of-time split is
possible — without it the research question cannot even be asked. A large block of the 151 columns
(payments, recoveries, last FICO pull, settlements) exists only because the loan has already run,
which turns the leakage audit into a real exercise with a measurable answer. The class imbalance is
realistic (14 % defaults) without becoming anomaly detection. And the features are interpretable:
FICO band, income, debt-to-income, credit-history depth. We rejected *UCI Default of Credit Card
Clients* (a single snapshot, no origination date, no post-outcome columns) and *UCI German Credit*
(1,000 rows, far too small to separate two models).

**From the raw file to the modelling cohort.** Each filter changes the population the model is
valid for, so each is recorded with its cost.

| | Filter | Rows after | Removed | Why |
|---|---|---:|---:|---|
| F0 | drop non-loan summary lines | 2,260,668 | 33 | aggregate rows interleaved in the file |
| F1 | `term == 36 months` | 1,609,754 | 28.8 % | one outcome horizon for every row |
| F2 | `application_type == Individual` | 1,539,983 | 4.3 % | joint applications are a different product, almost all post-2015 |
| F3 | resolved outcome | 1,004,500 | 34.8 % | `Current` and `Late` loans have no final outcome |
| F4 | issued 2012-01 to 2015-12 | **589,249** | 41.3 % | fully matured before the 2018-12 snapshot |

The cohort holds **589,249 loans** worth USD 7.45 bn, with a **14.03 % default rate**. The target is
1 for `Charged Off` or `Default` and 0 for `Fully Paid`; every other status is excluded by F3, never
relabelled. F4 is the filter that matters: keeping only resolved loans without controlling for how
long each has had to default would turn "not yet defaulted" into "repaid". We measured it — the
resolved-status filter keeps essentially all of the 2012-2015 issuance but only 71.9 % of 2016,
40.6 % of 2017 and 12.1 % of 2018 — which is why the window closes at the end of 2015.

## 4. Initial exploratory analysis

1. **The default rate drifts inside our window**: in the training block it peaks at 15.6 %
   (June 2012), falls to 11.8 % (December 2013) and is back to 13.8 % by December 2014; the
   validation block averages 15.1 %. A random split would leak future
   conditions into training; this alone justifies an out-of-time protocol.
2. **Volume grows fifteenfold** over the window (about 2,000 loans a month in early 2012 against 30,000
   in late 2015), so the split is defined by date rather than by a share of rows:

   | Block | Vintages | Loans | Default rate |
   |---|---|---:|---:|
   | Train | 2012-01 to 2014-12 | 306,462 | 13.25 % |
   | Validation | 2015-01 to 2015-06 | 120,790 | 15.12 % |
   | Test | 2015-07 to 2015-12 | 161,997 | 14.70 % |

3. **The lender's own grade is a strong benchmark.** On the training block, default rates rise monotonically
   from 5.5 % (grade A) to 33.5 % (grade G), and the grade ordering alone reaches 0.231 average precision (ROC-AUC 0.664)
   on the validation block.
4. **No single borrower feature comes close to the lender's own scorecard.** Sign-aligned
   univariate ROC-AUC on the training block: interest rate 0.647 (the platform's own price), FICO
   0.597, annual income 0.585, accounts opened in the last 24 months 0.568, debt-to-income 0.563.
   The problem is genuinely multivariate.
5. **Missingness is structural, and three defects were found by checking.** In the raw file, 44 of
   the 151 columns are more than half empty — mostly joint-applicant or hardship fields that
   exist only for a small subpopulation. Inside the cohort, 17 fields are 100 % empty, 14 are
   collected only from December 2015, and six more are over half empty, such as
   `mths_since_last_record` (83.5 %, missing exactly when there is no public record). The remaining
   fields top out at 11.7 %. Any imputation is fitted inside the pipeline, with a missingness
   indicator. We also found 33 aggregate
   rows that are not loans, a `member_id` column that is 100 % empty, and a `policy_code` column
   that is constant.

*Supporting plots produced during this analysis are kept in `report/figures/` for the final report;
they are not part of this specification.*

## 5. Objectives and success criteria

The primary metric is **average precision** (the area under the precision-recall curve) on the test
vintages: the decision consumes a ranking of the minority class, and under a 14 % positive rate
average precision is the summary that moves when positive-class retrieval changes. ROC-AUC, the
Brier score and a calibration curve are reported beside it. Average precision has a different chance
level in each block — it equals that block's own prevalence, so the test reference is 0.147, not a
single cohort-wide figure. "A beats B" means the 95 % bootstrap interval *on the difference*
excludes zero, which is not the same test as two individual intervals failing to overlap.

| Reference (validation block, 2015-H1) | Avg. precision | ROC-AUC |
|---|---:|---:|
| Chance (block prevalence) | 0.151 | 0.500 |
| Lending Club grade (A–G) | 0.231 | 0.664 |
| Lending Club interest rate | **0.252** | **0.675** |

These are not literature values: we computed them this week on our own cohort and split. A model
that cannot beat the interest rate on the same rows adds no ranking value to what the lender already
knew. The test block is absent from this table: no model has been scored on it, and it is kept for
week 4. For transparency, an earlier draft scored the two lender references on it (ROC-AUC 0.670 and
0.681); they have no fitted parameter. The grade and the rate are *grey-zone* features
— available at decision time, but encoding the platform's own scorecard — so we will report two
variants, with and without them, rather than quietly keeping the flattering one.

**The project succeeds if** (i) the final model beats the lender's interest rate in average precision on
the same test rows (0.252 is its validation value), with the bootstrap interval on the difference excluding zero and an improvement in at least two of the
three seeds, (ii) no transformation is ever fitted outside the pipeline and the temporal
split is enforced by an automated test, and (iii) a clean clone of the repository reproduces every
reported figure. Loss-given-default modelling, rate optimisation, 60-month loans, reject inference
and fairness remediation are explicitly out of scope.

## 6. Initial work plan

| Week | Milestone | Main deliverables | Owner |
|---|---|---|---|
| 1 | Definition and dataset | this specification; snapshot collected and verified; initial exploratory analysis | Oussama |
| 2 | Preparation and baseline | availability-at-decision audit of all 151 columns; justified preprocessing; frozen split protocol; logistic-regression baseline; state-of-the-art benchmarks | Oussama, Clément |
| 3 | Models and experiments | AutoML v0.1 to v0.3 (standard, tuned, ensemble); evaluation protocol and risk register; v0.4, one out-of-course deep tabular model | Richard, Adrian |
| 4 | Report and defence | comparison against both baselines with confidence intervals; leakage-inflation measurement; report in English; governance files | all |

Three risks are already on the register: target leakage through a post-outcome column, which would
invalidate every result; a preprocessing step fitted before the split, which produces optimistic and
irreproducible scores; and the vintage drift measured above, handled by the out-of-time split and by
reporting performance per vintage rather than only in aggregate.

**References.**
[1] Lessmann, S., Baesens, B., Seow, H.-V., Thomas, L. C. (2015). Benchmarking state-of-the-art
classification algorithms for credit scoring. *EJOR* 247(1), 124–136.
[2] Kaufman, S., Rosset, S., Perlich, C., Stitelman, O. (2012). Leakage in data mining:
formulation, detection, and avoidance. *ACM TKDD* 6(4).
[3] Hand, D. J. (2009). Measuring classifier performance: a coherent alternative to the area under
the ROC curve. *Machine Learning* 77(1), 103–123.
[4] Grinsztajn, L., Oyallon, E., Varoquaux, G. (2022). Why do tree-based models still outperform
deep learning on typical tabular data? *NeurIPS 35*.
[5] Lending Club loan statistics 2007–2018 Q4, Hugging Face mirror
`codesignal/lending-club-loan-accepted` (CC0 1.0).
