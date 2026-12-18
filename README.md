# Face++ Algorithm Audit
I used Python and Excel to evaluate Face++ face detection, age estimation, and agreement with course-provided gender labels. I compared age-estimation performance across combinations of reference race/ethnicity and gender and tested how a two-year tolerance affected the results.

**Full report:** [Face++ Algorithm Audit Report (PDF)](report/FacePlusPlus_Audit_Report.pdf)

## Key findings
- Face++ returned exactly one face for 786 of 795 valid API responses (98.9%).
- 245 of 786 scorable age estimates (31.2%) fell within the reference age range. Allowing a two-year tolerance increased measured accuracy to 348 of 786 (44.3%) on the same predictions.
- Face++’s gender output agreed with the course label for 691 of 786 scorable images (87.9%).
- The largest within-group gender gap in age accuracy was 14.8 percentage points for the Latino/Hispanic group. The direction of the gap reversed in the White group.
![Face++ age accuracy by reference race/ethnicity and gender](figures/age_accuracy_heatmap.png)

## Limitations
The free API quota stopped the run after 796 of 1,000 planned submissions. The analysis reflects the images processed before that cutoff. Demographic categories are course-provided reference labels, and subgroup comparisons are descriptive
