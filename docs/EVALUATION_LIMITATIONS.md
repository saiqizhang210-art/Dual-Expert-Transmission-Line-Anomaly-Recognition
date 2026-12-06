# Evaluation limitations

The fixed system-level evaluation set contains 201 images (59 strand damage, 15 foreign object, 12 bird nest, 115 normal). The supplied audit compared the fixed set with nine historical training/validation datasets using file SHA-256 and heuristic filename/source-group matching.

- 73 distinct evaluation filenames had exact file matches in early task-specific training or validation datasets; 69 were matched to training records and 4 only to validation records.
- 110 additional evaluation filenames were flagged by heuristic source-group matching. These are candidates, not confirmed duplicates.
- The six checked final fine-tuning, ablation, unified and controlled datasets had zero matches by these two checks. This does not establish absence of all transformed or near-duplicate images.

The final experts inherit task-specific checkpoints from earlier stages. Accordingly, these findings limit the interpretation of the archived results; they are not unbiased estimates of performance on unseen images. Different historical exposure may confound comparisons. No independent replacement evaluation or retraining has been conducted as part of this draft.

The original audit outputs are preserved in `audit/summary.csv` and `audit/overlap_details.csv`. The counts are deduplicated by evaluation filename, not by the number of overlapping training records. Historical split reconstructions are not included in this draft; the earlier split recovery verified selected test filenames, not byte-for-byte equivalence of all historical train/validation contents.
