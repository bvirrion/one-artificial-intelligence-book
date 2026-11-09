# Logbook of run R30 (fictional, written for the weekend problem of Book 6 chapter 25)

Nothing here describes a real run, team or cluster. The run: a model of 30 billion parameters on 512 GPUs
(64 machines of 8), planned at 12 s an update for 230,000 updates, a checkpoint every 500 updates.
Entries are newest first, as the people on call wrote them; A, B and C are the three on-call roles.

## Day 40, B
Done: update 230,000 reached at 09:10. Final evaluation running. The cluster dashboard counted 23 machine
failures over the run, against the ones we relaunched for below.

## Day 37, A
Update 215,500: a machine lost a GPU. Swapped for a spare, restarted from 215,500.

## Day 35, C
Update 204,000: the gradient norm has been drifting up for two days, about 30 % above its level of day 30.
The rate is already on its way down the cosine. Leaving it alone.

## Day 33, B
Update 193,000: a GPU fell off the bus. Restarted without the machine.

## Day 31, A
Update 182,500: the job hung, no error in any log. Found at the morning check, about 5 hours after the last
update was written. Killed and restarted from 182,500; lost 5.5 hours. No cause found.

## Day 29, C
Update 171,000: memory errors on one machine; replaced, restarted.

## Day 27, B
Update 160,000: the throughput went up 3 % overnight. A cluster update had changed the image and with it one
of our libraries. The loss curve did not move. Pinned the old image and restarted; we do not want a library
change we did not test in the middle of the run.

## Day 25, A
Update 149,000: a GPU lost. Restarted.

## Day 23, C
Update 137,500: loss spike, 2.05 to 2.9 over 40 updates, gradient norm 25 times its median. Back to 2.06 within
150 updates with nothing done. Saved the checkpoints at 137,000 and 138,000 for later.

## Day 21, B
Update 126,000: two machines down at once, the same rack. Both swapped, restarted from 126,000.

## Day 19, A
Update 115,000: stuck in the evaluation for 3 hours; the evaluation's data loader waits forever when one of its
files is missing. Lost 3.5 hours. Added a timeout to the evaluation and a check that its files exist.

## Day 17, C
Update 104,000: the data loader crashed on shard 0412, which is unreadable. Restarted with the loader skipping
unreadable shards and counting them; one shard skipped so far.

## Day 15, B
Planned maintenance of the cluster: 6 hours with the job stopped, from update 93,500.

## Day 14, A
Update 88,000: lost a GPU. Restarted.

## Day 12, C
Update 77,500: the throughput fell to 13.5 s an update. Found one slow machine after 9 hours of excluding
machines one restart at a time. Replaced it.

## Day 11, B
Update 72,000: a GPU failure. The job restarted itself from 72,000.

## Day 9, A
Update 59,800: a GPU died. On the restart the latest checkpoint was 58,500: the save at 59,000 had failed for
lack of disk space and nothing told us. Cleared old checkpoints, restarted from 58,500; lost 4.3 hours.

## Day 9, A
Update 59,000: (found later) the save failed, disk full.

## Day 8, C
Update 53,000: loss spike, 2.31 to 3.9, gradient norm 40 times its median. Rolled back to 52,500 and lowered
the peak learning rate by 30 %. The loss came back to 2.30 within 300 updates. The cut fixed it.

## Day 6, B
Update 41,000: memory errors on one machine; replaced it, restarted.

## Day 5, A
Update 34,600: the job hung, no error. Found 7 hours later at the morning check. Restarted from 34,500; lost
7.5 hours. No cause found.

## Day 3, C
Update 21,000: a machine lost a GPU. Restarted without it from 20,500; the restart took 40 minutes. Lost 2.1 hours.

## Day 2, B
Update 14,000: measured 12.3 s an update over the last day; an evaluation every 2,000 updates takes 4 minutes;
a save takes 90 s.

## Day 1, A
Launched at update 0.
