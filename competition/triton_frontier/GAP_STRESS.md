# Four better rows

Exploratory follow-up after the first GPU pass. All 138 false accepts were on centered normalization or softmax. The first probe and all its measurements remain frozen. Before running the new CPU check:

* Pick the real test shape with the largest padding fraction divided by width, using (next_power_of_two(width) - width) / width². Mean-square contamination in centered sums from zero padding scales like this when inputs have unit variance. This rule also favors narrower softmax tasks.
* Use the original generated tensors. Select four distinct rows by descending absolute mean of x + a residual, absolute mean of x × gate + a residual, peak of x + a residual, then largest absolute x. Use the same functions for all formulas. Read the scalar a from the task spec. Use neither the candidate source nor correctness or timing labels. Preserve the weight vector. These are row-local tasks.
* Run all natural groups and all precision controls, including failures. Time the entire proxy including data generation and row selection. Count any false rejects. Re-evaluate the same targeted audit rule on the new proxy and compare against each raw proxy, full and matched GPU-only. Report opportunity including ties and cases with no valid generated answer.
* This is a post hoc diagnostic on known tasks and widths. Any new result needs a fresh external panel before generalizing.
