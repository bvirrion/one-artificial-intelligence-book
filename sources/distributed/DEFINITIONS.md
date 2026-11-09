# Book 8 definition map (term -> defining chapter)

| term | chapter |
|---|---|
| activation checkpointing | 04-sharding-the-model |
| alert fatigue | 20-keeping-a-large-run-healthy |
| all-gather | 02-collectives-from-scratch |
| all-reduce | 02-collectives-from-scratch |
| allocation | 15-slurm |
| allocation rate | 17-scheduling-a-shared-cluster |
| Amdahl's law | 01-why-parallel-training-is-hard |
| asynchronous checkpointing | 12-distributed-checkpoints |
| asynchronous SGD | 09-reducing-communication |
| backfill scheduling | 17-scheduling-a-shared-cluster |
| binomial tree | 02-collectives-from-scratch |
| broadcast | 02-collectives-from-scratch |
| canary workload | 18-failure-modes-at-scale |
| chargeback | 25-many-clusters-many-teams |
| checkpoint manifest | 12-distributed-checkpoints |
| checkpoint storm | 11-storage |
| clock skew | 19-observability |
| cluster partition | 15-slurm |
| collective | 02-collectives-from-scratch |
| column-parallel layer | 04-sharding-the-model |
| commit marker | 12-distributed-checkpoints |
| conditional write | 11-storage |
| config hash | 23-configs-and-reproducibility |
| consistency check | 06-keeping-workers-consistent |
| controller | 16-kubernetes-for-training |
| cordon | 21-project-a-cluster-simulator |
| correlated failure | 21-project-a-cluster-simulator |
| crash loop | 13-elastic-and-fault-tolerant-training |
| data gravity | 25-many-clusters-many-teams |
| data parallelism | 03-data-parallelism |
| data stall | 10-data-loading-at-scale |
| data version | 23-configs-and-reproducibility |
| delta debugging | 23-configs-and-reproducibility |
| desynchronisation | 06-keeping-workers-consistent |
| detection delay | 20-keeping-a-large-run-healthy |
| device mesh | 05-sharding-in-jax |
| diminishing-returns regime | 08-large-batches-and-learning-rates |
| discrete-event simulation | 17-scheduling-a-shared-cluster |
| distributed sampler | 06-keeping-workers-consistent |
| distributed trace | 19-observability |
| DistributedDataParallel | 03-data-parallelism |
| dominant resource fairness | 17-scheduling-a-shared-cluster |
| elastic training | 13-elastic-and-fault-tolerant-training |
| environment capture | 23-configs-and-reproducibility |
| error feedback | 09-reducing-communication |
| experiment tracker | 22-experiment-tracking |
| exponential backoff | 13-elastic-and-fault-tolerant-training |
| external fragmentation | 17-scheduling-a-shared-cluster |
| fair share | 17-scheduling-a-shared-cluster |
| fault-injection test | 24-testing-ml-code |
| flaky link | 18-failure-modes-at-scale |
| flaky test | 24-testing-ml-code |
| fully sharded data parallelism | 04-sharding-the-model |
| game day | 20-keeping-a-large-run-healthy |
| gang restart | 13-elastic-and-fault-tolerant-training |
| gang scheduling | 16-kubernetes-for-training |
| global scheduler | 25-many-clusters-many-teams |
| golden output | 24-testing-ml-code |
| gradient bucket | 03-data-parallelism |
| gradient compression | 09-reducing-communication |
| gradient quantisation | 09-reducing-communication |
| gradient sparsification | 09-reducing-communication |
| Gustafson's law | 01-why-parallel-training-is-hard |
| heartbeat | 13-elastic-and-fault-tolerant-training |
| histogram merge | 19-observability |
| hot spare | 21-project-a-cluster-simulator |
| indexed job | 16-kubernetes-for-training |
| input pipeline | 10-data-loading-at-scale |
| job array | 15-slurm |
| job dependency | 15-slurm |
| job script | 15-slurm |
| job step | 15-slurm |
| known-good checkpoint | 20-keeping-a-large-run-healthy |
| large-batch generalisation gap | 08-large-batches-and-learning-rates |
| latency-bandwidth model | 02-collectives-from-scratch |
| layered config | 23-configs-and-reproducibility |
| lineage | 22-experiment-tracking |
| linear scaling rule | 08-large-batches-and-learning-rates |
| Little's law | 10-data-loading-at-scale |
| load imbalance | 01-why-parallel-training-is-hard |
| local SGD | 09-reducing-communication |
| lock-free training | 09-reducing-communication |
| lockfile | 23-configs-and-reproducibility |
| log sampling | 19-observability |
| lost compute | 21-project-a-cluster-simulator |
| maximal-data-parallelism regime | 08-large-batches-and-learning-rates |
| mercurial core | 18-failure-modes-at-scale |
| message framing | 07-project-ddp-from-scratch |
| metadata server | 11-storage |
| metric cardinality | 19-observability |
| model parallelism | 04-sharding-the-model |
| monorepo | 25-many-clusters-many-teams |
| multi-level checkpointing | 21-project-a-cluster-simulator |
| Nagle's algorithm | 07-project-ddp-from-scratch |
| named sharding | 05-sharding-in-jax |
| object store | 11-storage |
| page cache | 11-storage |
| parallel efficiency | 01-why-parallel-training-is-hard |
| parallel file system | 11-storage |
| parameter server | 09-reducing-communication |
| partition spec | 05-sharding-in-jax |
| peer loss | 07-project-ddp-from-scratch |
| per-rank seed | 06-keeping-workers-consistent |
| perfect-scaling regime | 08-large-batches-and-learning-rates |
| pipeline parallelism | 04-sharding-the-model |
| pod | 16-kubernetes-for-training |
| preemption | 17-scheduling-a-shared-cluster |
| prefetching | 10-data-loading-at-scale |
| process rank | 02-collectives-from-scratch |
| property-based test | 24-testing-ml-code |
| quota | 25-many-clusters-many-teams |
| ranged read | 11-storage |
| rank-order reduction | 07-project-ddp-from-scratch |
| read-after-write consistency | 11-storage |
| reconcile loop | 16-kubernetes-for-training |
| recursive doubling | 02-collectives-from-scratch |
| reduce-scatter | 02-collectives-from-scratch |
| redundant execution | 18-failure-modes-at-scale |
| rendezvous | 13-elastic-and-fault-tolerant-training |
| replica | 03-data-parallelism |
| requeue | 15-slurm |
| research platform | 26-project-a-small-research-platform |
| resharding | 12-distributed-checkpoints |
| resource request | 16-kubernetes-for-training |
| restart budget | 13-elastic-and-fault-tolerant-training |
| restart policy | 13-elastic-and-fault-tolerant-training |
| retention policy | 12-distributed-checkpoints |
| ring all-reduce | 02-collectives-from-scratch |
| rollback | 20-keeping-a-large-run-healthy |
| row-parallel layer | 04-sharding-the-model |
| run identifier | 22-experiment-tracking |
| runbook | 20-keeping-a-large-run-healthy |
| send-send deadlock | 02-collectives-from-scratch |
| sequential flooding | 10-data-loading-at-scale |
| serial fraction | 01-why-parallel-training-is-hard |
| shard assignment | 10-data-loading-at-scale |
| sharded checkpoint | 12-distributed-checkpoints |
| sharding propagation | 05-sharding-in-jax |
| shared seed | 06-keeping-workers-consistent |
| silent data corruption | 18-failure-modes-at-scale |
| single program, multiple data | 05-sharding-in-jax |
| small-file problem | 11-storage |
| span | 19-observability |
| speedup | 01-why-parallel-training-is-hard |
| square-root scaling rule | 08-large-batches-and-learning-rates |
| stale gradient | 09-reducing-communication |
| staleness | 09-reducing-communication |
| steps to target | 08-large-batches-and-learning-rates |
| straggler | 18-failure-modes-at-scale |
| striping | 11-storage |
| strong scaling | 01-why-parallel-training-is-hard |
| structured log | 19-observability |
| symptom alert | 20-keeping-a-large-run-healthy |
| synchronous SGD | 03-data-parallelism |
| tail latency | 18-failure-modes-at-scale |
| telemetry metric | 19-observability |
| tensor parallelism | 04-sharding-the-model |
| test tier | 24-testing-ml-code |
| useful utilisation | 17-scheduling-a-shared-cluster |
| walltime limit | 15-slurm |
| watchdog | 13-elastic-and-fault-tolerant-training |
| weak scaling | 01-why-parallel-training-is-hard |
| world size | 02-collectives-from-scratch |
| Young's interval | 14-project-a-fault-tolerant-trainer |
