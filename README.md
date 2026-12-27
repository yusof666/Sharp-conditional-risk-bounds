# Sharp conditional risk bounds for ranked prediction changes under random audits

Research data and numerical checks for the article by Xiaotang Yang and Junsheng Wang.

An audit determines both which ranked changes pass review and which corrections remain available for automatic use. This repository contains the derived observations, policy weights and programs used to compute the risk bounds and compare the resulting decisions.

## Reproduce the results

Use Python 3.12 and NumPy 2.2.6 in a writable checkout. The first two commands use only the Python standard library. The study checks generate results in their own directories. Run all four commands from the repository root, with assertions enabled.

~~~shell
python -I -S -B enumerate_checks.py
python -I -S -B policy_replay.py
python -B study1/verify_bundle.py
python -B study2/verify_bundle.py
~~~

The checks run offline on a CPU. The first command checks 30,960 small design and history pairs and 241,092 audit subsets, then verifies the ten pilot threshold counterexamples. The second integrates the policies over random splits and audits and checks 12 rows against the supplied tables. The other two programs verify the study-specific inputs, calculations and results. On Windows, keep the line endings in the checkout unchanged so that file hashes remain valid.

## Where to find the numbers

| Analysis | Files | Unit |
|---|---|---|
| Risk bounds and fitted gates | [Frontier vertices](study1/results/vertices.json), [policy weights](study2/ijar02/baseline/) | Ranked list |
| Minimum valid pilot counts | [Threshold checks](study2/ijar02/related/checks.json), [independent enumeration](enumerate_checks.py) | Pilot drawn without replacement |
| Question answering | [Plain inputs](plain_inputs/), [profile outcomes](tables/details.csv), [policy means](tables/arms.csv) | One source and recipient per list |
| Discussion threads | [Batch outcomes](tables/batches.csv), [recorded later pilot](tables/temporal.json) | Fixed collection and recorded split |
| Certification and retained gain | [Threshold results](tables/value.csv), [pilot distribution](tables/pilot_distribution.csv), [policy check](policy_replay.json) | All random splits and audits |
| Supplementary Material S1 | [Profiles](tables/details.csv), [means](tables/arms.csv), [retained gain](tables/value.csv) | Additional releases and gains per original batch |

The **recorded** later pilot had 13 releases against a threshold of 16, so the policy made zero automatic corrections on that draw. The **expected** gain of 3.03 at the same threshold averages over all possible splits and reviews of those 40 batches.

## Data dictionary

The eight files under [plain_inputs](plain_inputs/) have 8,001 rows each. The stems test_new, test_ext, sciq and logiqa denote RACE, Cosmos QA, SciQ and LogiQA. The suffixes q17 and phi identify the Qwen and Phi recipients. Rows for the two recipients are paired within each source. The original NumPy arrays used by the verification programs are also included.

| Field | Meaning |
|---|---|
| W | Ordinal feature for selecting requests |
| U0 and U1 | Ordinal features for ranking changes |
| changed | Indicator that the proposed answer differs from the initial one |
| group | Passage cluster within a source |
| sign | Change in correctness, with 1 for repair, 0 for unchanged correctness and -1 for harm |

In the result tables, ij01 and ij02 identify the original and transfer question sources. The six policies scalar, random, same, exact, joint and resize follow the row order of Table 5. A missing conditional risk indicates zero release probability. See [Study 1](study1/) and [Study 2](study2/) for the numerical checks.

## Provenance and scope

The replay starts from derived rankings, relative row positions, ternary outcomes and recorded decisions. It excludes original question texts, answer keys, user posts, account identifiers, model weights and inference caches. The article describes the source datasets and model inference in Sections 5 and 6 and Appendices C and D. These checks reproduce the numerical analyses from the derived inputs.

The later [Hacker News collection](https://huggingface.co/datasets/adhikasp/hackernews/tree/63a963924d58b193b12ed6a4777b37c4d1f95590) uses the archive's UTC+7 calendar dates. The [sentence encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) is identified by its revision. The [ConvoKit Reddit corpus](https://www.convokit.cornell.edu/documentation/subreddit.html) supplies the historical forum data.

To regenerate the four manuscript figures, install ReportLab and run python artwork/plots.py from the repository root. This uses the stored plot coordinates. The optional study-specific scripts have separate instructions.

The SHA256SUMS file inventories the release files. The study manifests cover the public reproduction inputs, scripts and documentation. Numerical data and expected result hashes are unchanged from the study runs. Internal planning notes are excluded. The stress-test specification is retained because its digest is checked by the replay. To cite this dataset, use a permanent link to the particular Git commit you used.
