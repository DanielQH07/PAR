# Internal prospective predictions, 2026-12-22, before the new queue
Post-hoc motivation from the original PAR runs. Primary outcome = held-out AP in percentage points averaged over seeds within each of the same 38 supported queries, then equally over queries. Secondary = all 51, domain means, Early, Middle, Late and source selector sensitivity. Original cells use source H, new cells record H, mAP and final. For PA compare like selectors within reruns. Keep historical results separately.
1. C4 exceeds C5 in AP on PA under source mAP and final on each architecture.
2. For the mass-by-target cross, predict a positive mean change in AP replacing C5 mass by C4 mass, holding targets fixed. Test both directions and interaction. Switching targets changes both positive and negative effective targets. No equivalence bound or causal attribution of the ratio alone.
3. DINOv3 (C4 - C1) - (C5 - C2) > 0 in AP.
4. MetaCLIP (LogQ1 - C1) - (C6 - C2) > 0 in AP. More stringent prediction: LogQ1 loses less than half as much AP as the historical C2 to C6 loss of 3.918 points (LogQ1 > 52.04). Failure of this secondary prediction does not change the primary estimand. Do not select seeds by outcome.
2026-12-22T23:30:17+07:00
