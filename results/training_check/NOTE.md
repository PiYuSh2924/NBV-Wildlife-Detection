Training-seed (1-4) comparison used to choose between two planner variants BEFORE the final test run.
Method names in these CSVs predate a rename: `proposed_nbv` here = the variant WITH found-animal suppression
(now `proposed_nbv_suppress`), and `proposed_nbv_raw` here = the variant WITHOUT suppression (now the main `proposed_nbv`).
Result (mean recall over seeds 1-4): geometry 0.875, visibility 0.859, with-suppression 0.781, without-suppression 0.891.
Suppression was therefore rejected as the main method and kept as an ablation. Seeds 1000-1004 had been partially viewed
in an aborted earlier run, so the final test uses fresh seeds 2000-2009.
